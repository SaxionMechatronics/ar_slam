"""
ar_localizer_node.py — Node 2: online pose-graph localizer.

Reads a pre-built landmark map (CSV from ar_mapper), detects ArUco/AprilTag
markers in live camera images, runs an iSAM2 pose-graph optimizer, and
publishes the map→odom TF correction.

ROS2 interface
──────────────
Subscribers
  <image_topic>   sensor_msgs/CompressedImage or Image
  <odom_topic>    nav_msgs/Odometry

Publishers
  /tf             tf2_msgs/TFMessage           map → odom correction
  ~/path          nav_msgs/Path                optimised trajectory
  ~/pose          geometry_msgs/PoseWithCovarianceStamped
  ~/landmarks     visualization_msgs/MarkerArray  (latched)
  ~/detections    visualization_msgs/MarkerArray
  ~/camera_frames visualization_msgs/MarkerArray

Parameters: see config/ar_localizer.yaml.
"""
import collections
import csv
import math
import os
import time
import threading
from typing import Optional

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage, Image
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import MarkerArray

try:
    import cv2
    import cv2.aruco as aruco
    cv2.setNumThreads(2)  # avoid contention with ROS executor threads
    _CV2_OK = True
except ImportError:
    _CV2_OK = False

from ar_slam.detection import (
    ARUCO_DICTS,
    estimate_marker_pose_omni,
    estimate_marker_pose_pinhole,
    is_valid_marker,
    make_detector,
    raw_detect,
)
from ar_slam.factor_graph import (
    OnlinePoseGraph,
    SlidingWindowGraph,
    mat_to_pose3,
    pose3_to_mat,
)
from ar_slam.rviz_markers import (
    COLOR_AFTER,
    build_detection_event_markers,
    build_landmark_map_array,
    delete_all_marker,
    reset_id_counter,
    trajectory_marker,
)

import math as _math_mod
_isnan = _math_mod.isnan


# ---------------------------------------------------------------------------
# Quaternion helpers for TF smoothing
# ---------------------------------------------------------------------------

def _mat_to_quat(R):
    """3×3 rotation matrix → unit quaternion [x, y, z, w]."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-9 else np.array([0., 0., 0., 1.])


def _avg_quaternions(Q):
    """
    Average N unit quaternions.  Q shape: (N, 4), each row [x, y, z, w].
    Flips signs so all quaternions are on the same hemisphere as Q[0] before
    averaging — valid when the spread is < 180°.
    """
    ref = Q[0].copy()
    for i in range(1, len(Q)):
        if np.dot(Q[i], ref) < 0.0:
            Q[i] = -Q[i]
    avg = Q.mean(axis=0)
    n = np.linalg.norm(avg)
    return avg / n if n > 1e-9 else ref


def _quat_to_mat(q):
    """Unit quaternion [x, y, z, w] → 3×3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),   2*(x*z + y*w)],
        [  2*(x*y + z*w), 1 - 2*(x*x + z*z),   2*(y*z - x*w)],
        [  2*(x*z - y*w),   2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Calibration file loader  (camchain / fisheye_camsN.yaml format)
# ---------------------------------------------------------------------------

def load_calib_file(path):
    """
    Parse a Kalibr-style camchain YAML (e.g. fisheye_cams3.yaml).

    Expected top-level keys: cam0, cam1, cam2, …
    Each camera block must have:
        camera_model: omni
        distortion_model: radtan
        intrinsics: [xi, fu, fv, cu, cv]
        distortion_coeffs: [k1, k2, p1, p2]
        T_cam_imu: [[row0], [row1], [row2], [row3]]   # 4×4
        resolution: [width, height]

    Returns
    -------
    dict with keys:
        'num_cameras'   : int
        'intrinsics'    : list of np.array [xi,fu,fv,cu,cv]  per camera
        'distortion'    : list of np.array [k1,k2,p1,p2]     per camera
        'T_cam_imu'     : list of 4×4 np.ndarray             per camera
        'resolution'    : list of (width, height)             per camera
    """
    import yaml as _yaml
    with open(path, "r") as f:
        data = _yaml.safe_load(f)

    cameras = {}
    idx = 0
    while f"cam{idx}" in data:
        cameras[idx] = data[f"cam{idx}"]
        idx += 1

    if not cameras:
        raise ValueError(f"No 'cam0' key found in {path}")

    n = len(cameras)
    intrinsics = []
    distortion = []
    T_cam_imu  = []
    resolution = []

    for i in range(n):
        cam = cameras[i]
        intrinsics.append(np.array(cam["intrinsics"],       dtype=np.float64))
        distortion.append(np.array(cam["distortion_coeffs"], dtype=np.float64))
        T_cam_imu.append( np.array(cam["T_cam_imu"],         dtype=np.float64))
        resolution.append(tuple(cam["resolution"]))

    # timeshift_cam_imu: t_imu = t_cam + timeshift  (Kalibr convention).
    # Take from cam0; the fisheye board is typically hardware-synced so this
    # field is absent — default to 0.0.
    timeshift = float(cameras[0].get("timeshift_cam_imu", 0.0))

    return {
        "num_cameras":       n,
        "intrinsics":        intrinsics,
        "distortion":        distortion,
        "T_cam_imu":         T_cam_imu,
        "resolution":        resolution,
        "timeshift_cam_imu": timeshift,
    }


# ---------------------------------------------------------------------------
# Kalibr pinhole calibration loader  (mono camera)
# ---------------------------------------------------------------------------

def load_kalibr_pinhole_calib(path):
    """
    Parse a single-camera Kalibr calibration file (pinhole + radtan).

    Expected cam0 entry in the YAML (e.g. camchain-imucam.yaml):
        cam0:
          camera_model: pinhole
          distortion_model: radtan
          intrinsics: [fu, fv, cu, cv]
          distortion_coeffs: [k1, k2, r1, r2]
          T_cam_imu: [[...], [...], [...], [...]]   # 4×4
          resolution: [width, height]

    Only cam0 is read (mono camera).

    Returns
    -------
    dict with keys:
        'K'          : 3×3 np.ndarray   intrinsic matrix
        'dist'       : np.ndarray [k1, k2, r1, r2]
        'T_cam_imu'  : 4×4 np.ndarray
        'resolution' : (width, height)
    """
    import yaml as _yaml
    with open(path, "r") as f:
        data = _yaml.safe_load(f)

    cam = data.get("cam0")
    if cam is None:
        raise ValueError(f"No 'cam0' key found in {path}")

    fu, fv, cu, cv = cam["intrinsics"]
    K = np.array([[fu, 0.0, cu],
                  [0.0, fv, cv],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    dist      = np.array(cam["distortion_coeffs"], dtype=np.float64)
    T_cam_imu = np.array(cam["T_cam_imu"],         dtype=np.float64)
    # timeshift_cam_imu: t_imu = t_cam + timeshift  (Kalibr convention).
    timeshift = float(cam.get("timeshift_cam_imu", 0.0))
    return {
        "K":                 K,
        "dist":              dist,
        "T_cam_imu":         T_cam_imu,
        "resolution":        tuple(cam["resolution"]),
        "timeshift_cam_imu": timeshift,
    }


# ---------------------------------------------------------------------------
# Camera source abstraction
# ---------------------------------------------------------------------------

class CameraSource:
    """
    Runtime state for one camera source (image topic + calibration + detector).

    Two supported types
    -------------------
    quadcam_fisheye
        N sub-cameras tiled horizontally in a single combined image frame.
        Calibration: quarterCalibr / fisheye_camsN.yaml
            (Scaramuzza unified model; cam0..camN each has T_cam_imu and
            intrinsics = [xi, fu, fv, cu, cv])
        PnP method: estimate_marker_pose_omni (Scaramuzza lift → solvePnP)

    mono_pinhole
        Single camera, standard pinhole + radtan distortion.
        Calibration: Kalibr camchain-imucam.yaml
            (cam0 entry; intrinsics = [fu, fv, cu, cv], T_cam_imu)
        PnP method: estimate_marker_pose_pinhole (standard OpenCV solvePnP)

    Both calibration files must express T_cam_imu relative to the SAME
    physical IMU that is shared with the primary quadcam board.
    The extrinsic to the graph's reference frame (cam0 of camera0 source)
    is computed at runtime:
        T_cam0_camX = T_cam0_imu_ref @ inv(T_camX_imu)
    """

    def __init__(
        self, *, name, cam_type, topic, compressed, flip_rgb,
        T_cam_imu,
        # quadcam_fisheye
        num_cams=1, sub_img_width=0, intrinsics=None, distortion=None,
        # mono_pinhole
        K=None, dist_pinhole=None,
        # processing (per-source)
        clahe_enabled=False, clahe=None,
        blur_k=1, detect_every_n=1,
        min_marker_px=0, max_marker_px=100000,
        fov_center_pct=100,
        detection_scale=1.0,
        timeshift_cam_imu_s=0.0,
        detector=None, ar_dict=None, ar_params=None,
        valid_kw=None,
    ):
        self.name           = name
        self.cam_type       = cam_type          # 'quadcam_fisheye' | 'mono_pinhole'
        self.topic          = topic
        self.compressed     = compressed
        self.flip_rgb       = flip_rgb
        self.T_cam_imu      = T_cam_imu         # list of 4×4, one per sub-cam
        # quadcam_fisheye fields
        self.num_cams       = num_cams
        self.sub_img_width  = sub_img_width
        self.intrinsics     = intrinsics or []  # list of [xi,fu,fv,cu,cv] per sub-cam
        self.distortion     = distortion or []  # list of [k1,k2,p1,p2] per sub-cam
        # mono_pinhole fields
        self.K              = K                 # 3×3 np.ndarray
        self.dist_pinhole   = dist_pinhole      # np.ndarray [k1,k2,r1,r2]
        # processing state
        self.clahe_enabled  = clahe_enabled
        self.clahe          = clahe             # cv2.CLAHE object or None
        self.blur_k         = blur_k
        self.detect_every_n = detect_every_n
        self.min_marker_px  = min_marker_px     # min marker side [px] per sub-image
        self.max_marker_px  = max_marker_px     # max marker side [px] per sub-image
        self.fov_center_pct        = fov_center_pct         # only use central N% of sub-image (100=off)
        # Downscale factor applied to each sub-image BEFORE ArUco detection.
        # Corners are unscaled back to original pixel coords immediately after.
        # 1.0 = no scaling.  0.5 = half resolution → ~4x faster detection.
        # Does NOT affect PnP accuracy because intrinsics are applied to unscaled corners.
        self.detection_scale       = float(detection_scale)
        # Kalibr timeshift: t_imu = t_cam + timeshift_cam_imu_s
        # Applied when looking up the odom entry closest to an image stamp.
        self.timeshift_cam_imu_s   = timeshift_cam_imu_s
        self.timeshift_cam_imu_ns  = int(timeshift_cam_imu_s * 1e9)
        self.frame_count    = 0
        self.detector       = detector
        self.ar_dict        = ar_dict
        self.ar_params      = ar_params
        self.valid_kw       = valid_kw or {}
        self.sub            = None              # ROS subscription; set after node init


# ---------------------------------------------------------------------------
# Landmark map loader
# ---------------------------------------------------------------------------

def load_landmark_map(csv_path):
    """
    Load markers_optimized.csv produced by ar_mapper.

    Returns {marker_id: T_map_marker (4×4)}.
    """
    import math as _math
    landmark_map = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = int(row["marker_id"])
            px  = float(row["x_m"])
            py  = float(row["y_m"])
            pz  = float(row["z_m"])
            qw  = float(row["qw"])
            qx  = float(row["qx"])
            qy  = float(row["qy"])
            qz  = float(row["qz"])
            # Quaternion → rotation matrix
            R = np.array([
                [1-2*(qy**2+qz**2), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
                [2*(qx*qy+qz*qw), 1-2*(qx**2+qz**2), 2*(qy*qz-qx*qw)],
                [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx**2+qy**2)],
            ], dtype=np.float64)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3,  3] = [px, py, pz]
            landmark_map[mid] = T
    return landmark_map


# ---------------------------------------------------------------------------
# ROS2 ↔ numpy pose converters
# ---------------------------------------------------------------------------

def odom_to_mat(odom_msg):
    """nav_msgs/Odometry → 4×4."""
    p = odom_msg.pose.pose
    q = p.orientation
    R = np.array([
        [1-2*(q.y**2+q.z**2), 2*(q.x*q.y-q.z*q.w), 2*(q.x*q.z+q.y*q.w)],
        [2*(q.x*q.y+q.z*q.w), 1-2*(q.x**2+q.z**2), 2*(q.y*q.z-q.x*q.w)],
        [2*(q.x*q.z-q.y*q.w), 2*(q.y*q.z+q.x*q.w), 1-2*(q.x**2+q.y**2)],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = [p.position.x, p.position.y, p.position.z]
    return T


def mat_to_transform_stamped(T, parent_frame, child_frame, stamp):
    ts = TransformStamped()
    ts.header.stamp    = stamp
    ts.header.frame_id = parent_frame
    ts.child_frame_id  = child_frame

    t = ts.transform.translation
    q = ts.transform.rotation
    t.x, t.y, t.z = float(T[0,3]), float(T[1,3]), float(T[2,3])

    R  = T[:3, :3]
    tr = R[0,0] + R[1,1] + R[2,2]
    qw = 0.5 * math.sqrt(max(0.0, 1 + tr))
    qx = 0.5 * math.sqrt(max(0.0, 1 + R[0,0]-R[1,1]-R[2,2])) * \
         math.copysign(1.0, R[2,1]-R[1,2])
    qy = 0.5 * math.sqrt(max(0.0, 1 - R[0,0]+R[1,1]-R[2,2])) * \
         math.copysign(1.0, R[0,2]-R[2,0])
    qz = 0.5 * math.sqrt(max(0.0, 1 - R[0,0]-R[1,1]+R[2,2])) * \
         math.copysign(1.0, R[1,0]-R[0,1])
    norm = math.sqrt(qw**2+qx**2+qy**2+qz**2)
    if norm < 1e-9:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    else:
        qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm
    q.x, q.y, q.z, q.w = qx, qy, qz, qw
    return ts


def mat_to_pose_with_cov(T, frame_id, stamp):
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = frame_id
    msg.header.stamp    = stamp
    p = msg.pose.pose
    p.position.x = float(T[0, 3])
    p.position.y = float(T[1, 3])
    p.position.z = float(T[2, 3])
    R  = T[:3, :3]
    tr = R[0,0] + R[1,1] + R[2,2]
    qw = 0.5 * math.sqrt(max(0.0, 1 + tr))
    qx = 0.5 * math.sqrt(max(0.0, 1 + R[0,0]-R[1,1]-R[2,2])) * \
         math.copysign(1.0, R[2,1]-R[1,2])
    qy = 0.5 * math.sqrt(max(0.0, 1 - R[0,0]+R[1,1]-R[2,2])) * \
         math.copysign(1.0, R[0,2]-R[2,0])
    qz = 0.5 * math.sqrt(max(0.0, 1 - R[0,0]-R[1,1]+R[2,2])) * \
         math.copysign(1.0, R[1,0]-R[0,1])
    norm = math.sqrt(qw**2+qx**2+qy**2+qz**2)
    if norm < 1e-9: qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    else: qw,qx,qy,qz = qw/norm,qx/norm,qy/norm,qz/norm
    p.orientation.x = qx
    p.orientation.y = qy
    p.orientation.z = qz
    p.orientation.w = qw
    return msg


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class ArLocalizerNode(Node):

    def __init__(self):
        super().__init__("ar_localizer")
        self._declare_params()

        self._image_cbgs: list = []   # one MutuallyExclusiveCallbackGroup per camera source
        self._graph_lock  = threading.Lock()

        landmark_csv = self._p("landmark_csv")
        if not os.path.exists(landmark_csv):
            self.get_logger().error(
                f"Landmark CSV not found: {landmark_csv}  "
                "(run ar_mapper first)")
            raise FileNotFoundError(landmark_csv)

        self._landmark_map = load_landmark_map(landmark_csv)
        self.get_logger().info(
            f"Loaded {len(self._landmark_map)} landmarks from {landmark_csv}")

        # ArUco dictionary (shared across all camera sources)
        dict_key      = self._p("aruco_dict")
        self._dict_id = ARUCO_DICTS[dict_key]

        # Global detection filters
        self._odom_is_imu      = self._p("odom_is_imu")
        self._marker_max_reproj = self._p("marker_max_reproj_err")

        # Build camera sources from cameraK.* params
        self._camera_sources = self._build_camera_sources()

        # cam0's T_cam_imu is the IMU reference; all cameras' extrinsics are expressed relative to it.
        self._T_cam0_imu = self._camera_sources[0].T_cam_imu[0]
        self._T_imu_cam0 = np.linalg.inv(self._T_cam0_imu)

        # (label, T_cam0_camN) for every sub-camera across all sources
        self._cam_frame_extrinsics: list = []
        for src in self._camera_sources:
            for i in range(src.num_cams):
                T_cam0_camN = self._T_cam0_imu @ np.linalg.inv(src.T_cam_imu[i])
                self._cam_frame_extrinsics.append((f"{src.name}[{i}]", T_cam0_camN))
        self._T_cam0_imu_vis = self._T_cam0_imu

        # T_odom_cam: extrinsic from odometry (base_link) to cam0
        T_oc_flat = self._p("T_odom_cam")
        self._T_odom_cam = np.array(T_oc_flat, dtype=np.float64).reshape(4, 4)

        m_size  = self._p("marker_size")
        m_scale = self._p("marker_viz_scale")
        self._marker_size  = m_size
        self._display_size = m_size * m_scale

        # Pose graph
        noise_params = {
            "prior_odom": self._p("noise.prior_odom"),
            "odom":       self._p("noise.odom"),
            "marker":     self._p("noise.marker"),
        }
        optimizer_type = self._p("optimizer")
        if optimizer_type == "sliding_window":
            self._graph = SlidingWindowGraph(
                self._landmark_map, noise_params,
                window_size  = self._p("sliding_window.window_size"),
                T_odom_cam   = self._T_odom_cam)
        else:
            self._graph = OnlinePoseGraph(
                self._landmark_map, noise_params,
                T_odom_cam = self._T_odom_cam)

        # TF broadcaster
        self._tf_br        = TransformBroadcaster(self)
        self._static_tf_br = StaticTransformBroadcaster(self)
        self._odom_frame_bridged = False  # published static odom↔world once

        # Frames
        self._map_frame  = self._p("frames.map")
        self._odom_frame = self._p("frames.odom")
        self._base_frame = self._p("frames.base_link")
        self._cam_frame  = self._p("frames.camera")

        # Publishers
        latched = QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        sensor_reliable = QoSProfile(
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT)

        self._pub_path    = self.create_publisher(
            Path, "~/path", 10)
        self._pub_pose    = self.create_publisher(
            PoseWithCovarianceStamped, "~/pose", 10)
        self._pub_lm      = self.create_publisher(
            MarkerArray, "~/landmarks", latched)
        self._pub_dets    = self.create_publisher(
            MarkerArray, "~/detections", 10)
        self._pub_det_img = self.create_publisher(
            CompressedImage, "~/detection_image/compressed", 10)
        self._pub_cam_frames = self.create_publisher(
            MarkerArray, "~/camera_frames", 10)

        # Subscribers — one per camera source, each with its own callback group
        # so that a slow camera (e.g. quadcam processing 4 sub-images) cannot
        # block a fast camera.
        odom_topic = self._p("odom_topic")
        for cam_src in self._camera_sources:
            cbg = MutuallyExclusiveCallbackGroup()
            self._image_cbgs.append(cbg)
            if cam_src.compressed:
                cam_src.sub = self.create_subscription(
                    CompressedImage, cam_src.topic,
                    self._make_compressed_cb(cam_src), sensor_reliable,
                    callback_group=cbg)
            else:
                cam_src.sub = self.create_subscription(
                    Image, cam_src.topic,
                    self._make_raw_cb(cam_src), sensor_reliable,
                    callback_group=cbg)
            self.get_logger().info(
                f"  Subscribed {cam_src.topic} [{cam_src.cam_type}]")
        # Odom runs on its own dedicated executor thread (see main()) to avoid
        # the rclpy Humble MultiThreadedExecutor starvation bug where a
        # high-frequency subscription (100 Hz odom) floods wait_for_ready_entities
        # and prevents image callbacks from running.
        self._odom_node = rclpy.create_node("ar_localizer_odom_proxy")
        self._sub_odom = self._odom_node.create_subscription(
            Odometry, odom_topic,
            self._odom_cb, 10)

        # State
        self._latest_odom:   Optional[np.ndarray] = None
        self._T_map_odom:    np.ndarray = np.eye(4)
        self._T_map_cam:     np.ndarray = np.eye(4)
        self._path_poses:    list       = []   # kept for SlidingWindow fallback
        self._kf_stamps:    list       = []   # stamp per graph keyframe
        _max_dv = int(self._p("max_det_viz"))
        self._det_event_window: collections.deque = collections.deque(maxlen=_max_dv)
        self._latest_det_strips: dict = {}   # latest BGR detection tile per camera name
        self._odom_ring: collections.deque = collections.deque(maxlen=1000)  # (stamp_ns, node_idx)
        self._initialized: bool = False

        # Detection consistency gate
        self._marker_det_buf: dict = {}
        self._det_gate_min_obs: int   = int(self._p("detection_gate.min_observations"))
        self._det_gate_max_std: float = float(self._p("detection_gate.max_pos_std_m"))

        # TF smoothing: cam0-in-odom per node, used to re-derive T_map_odom
        # from iSAM2's retroactively updated estimates.
        self._node_odom_mat: dict = {}   # node_idx → T_cam0_in_odom (4×4)
        self._tf_smooth_window: int = int(self._p("tf_smooth_window"))
        self._T_map_odom_pub: np.ndarray = np.eye(4)
        self._tf_pub_lock    = threading.Lock()
        self._detection_count: int = 0   # cumulative gated detections
        self._last_path_pub_ns: int = 0  # throttle _publish_path to 1 Hz

        # Publish the static landmark map once
        now = self.get_clock().now().to_msg()
        ma  = build_landmark_map_array(
            self._landmark_map,
            sorted(self._landmark_map.keys()),
            self._display_size,
            self._map_frame, now)
        self._pub_lm.publish(ma)

        self.get_logger().info(
            f"ar_localizer ready.  {len(self._camera_sources)} camera source(s).  "
            f"Odom: {odom_topic}")

    # -----------------------------------------------------------------------
    # Parameter declaration
    # -----------------------------------------------------------------------

    def _declare_params(self):
        self.declare_parameter("landmark_csv",     "markers_optimized.csv")
        self.declare_parameter("aruco_dict",       "DICT_APRILTAG_36H11")
        self.declare_parameter("marker_size",      0.15)
        self.declare_parameter("marker_viz_scale", 3.0)
        self.declare_parameter("odom_is_imu",      False)
        self.declare_parameter("max_det_viz",      20)
        self.declare_parameter("odom_topic",       "/imu_propagation")
        self.declare_parameter("optimizer",        "isam2")
        # Frames
        self.declare_parameter("frames.map",       "map")
        self.declare_parameter("frames.odom",      "odom")
        self.declare_parameter("frames.base_link", "base_link")
        self.declare_parameter("frames.camera",    "camera")
        # Noise models
        self.declare_parameter("noise.prior_odom",
            [1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3])
        self.declare_parameter("noise.odom",
            [0.035, 0.035, 0.035, 0.10, 0.10, 0.10])
        self.declare_parameter("noise.marker",
            [0.5, 0.5, 0.5, 0.04, 0.04, 0.04])
        self.declare_parameter("marker_max_reproj_err", 0.02)
        self.declare_parameter("detect.min_perim_rate",   0.02)
        self.declare_parameter("detect.min_area_ratio",   0.00003)
        self.declare_parameter("detect.min_side_ratio",   0.001)
        self.declare_parameter("detect.max_side_ratio",   8.0)
        self.declare_parameter("detect.max_angle_cosine", 1.0)
        self.declare_parameter("sliding_window.window_size", 20)
        self.declare_parameter("detection_gate.min_observations", 3)
        self.declare_parameter("detection_gate.max_pos_std_m",    0.15)
        self.declare_parameter("tf_smooth_window", 10)
        self.declare_parameter("T_odom_cam", [
            1.0,0.0,0.0,0.0,
            0.0,1.0,0.0,0.0,
            0.0,0.0,1.0,0.0,
            0.0,0.0,0.0,1.0])
        for k in range(4):
            pfx = f"camera{k}"
            self.declare_parameter(f"{pfx}.type",             "")
            self.declare_parameter(f"{pfx}.topic",            "")
            self.declare_parameter(f"{pfx}.compressed",       False)
            self.declare_parameter(f"{pfx}.flip_rgb",         False)
            self.declare_parameter(f"{pfx}.calib_file",       "")
            self.declare_parameter(f"{pfx}.clahe_clip_limit", 0.0)
            self.declare_parameter(f"{pfx}.clahe_tile_size",  4)
            self.declare_parameter(f"{pfx}.blur_kernel_size", 1)
            self.declare_parameter(f"{pfx}.detect_every_n",   1)
            self.declare_parameter(f"{pfx}.min_marker_px",        0)
            self.declare_parameter(f"{pfx}.max_marker_px",        100000)
            self.declare_parameter(f"{pfx}.fov_center_pct",       100)
            self.declare_parameter(f"{pfx}.detection_scale",      1.0)   # 1.0=off, 0.5=half-res; PnP unaffected
            self.declare_parameter(f"{pfx}.timeshift_cam_imu_s",  float('nan'))  # NaN = use value from calib file

    def _p(self, name):
        return self.get_parameter(name).value

    # -----------------------------------------------------------------------
    # Camera source builder
    # -----------------------------------------------------------------------

    def _build_camera_sources(self):
        """Instantiate CameraSource objects from camera0…camera3 ROS parameters."""
        valid_kw = dict(
            min_area_ratio   = self._p("detect.min_area_ratio"),
            min_side_ratio   = self._p("detect.min_side_ratio"),
            max_side_ratio   = self._p("detect.max_side_ratio"),
            max_angle_cosine = self._p("detect.max_angle_cosine"),
        )

        sources = []
        for k in range(4):
            pfx      = f"camera{k}"
            cam_type = self._p(f"{pfx}.type").strip()
            if not cam_type:
                break   # no more slots configured

            topic = self._p(f"{pfx}.topic")
            if not topic:
                self.get_logger().warn(
                    f"{pfx}.type='{cam_type}' but topic is empty — skipping")
                continue

            calib_file = self._p(f"{pfx}.calib_file")
            if not os.path.exists(calib_file):
                self.get_logger().error(
                    f"{pfx} calib_file not found: {calib_file}")
                raise FileNotFoundError(calib_file)

            compressed     = bool(self._p(f"{pfx}.compressed"))
            flip_rgb       = bool(self._p(f"{pfx}.flip_rgb"))
            detect_every_n = max(1, int(self._p(f"{pfx}.detect_every_n")))
            min_marker_px  = int(self._p(f"{pfx}.min_marker_px"))
            max_marker_px  = int(self._p(f"{pfx}.max_marker_px"))
            fov_center_pct = max(1, min(100, int(self._p(f"{pfx}.fov_center_pct"))))
            detection_scale = max(0.1, min(1.0, float(self._p(f"{pfx}.detection_scale"))))
            _ts_override   = float(self._p(f"{pfx}.timeshift_cam_imu_s"))

            clip = float(self._p(f"{pfx}.clahe_clip_limit"))
            clahe_enabled = clip > 0.0
            clahe_obj = None
            if clahe_enabled:
                tile      = int(self._p(f"{pfx}.clahe_tile_size"))
                clahe_obj = cv2.createCLAHE(
                    clipLimit=clip, tileGridSize=(tile, tile))

            bk     = int(self._p(f"{pfx}.blur_kernel_size"))
            blur_k = bk if bk % 2 == 1 else bk + 1

            detector, ar_dict, ar_params = make_detector(
                self._dict_id,
                min_perim_rate=self._p("detect.min_perim_rate"))

            if cam_type == "quadcam_fisheye":
                calib = load_calib_file(calib_file)
                _ts = calib["timeshift_cam_imu"] if _isnan(_ts_override) else _ts_override
                self.get_logger().info(
                    f"{pfx} [quadcam_fisheye]: {calib['num_cameras']} sub-cams "
                    f"from {calib_file}  timeshift_cam_imu={_ts*1e3:.1f} ms")
                src = CameraSource(
                    name                = pfx,
                    cam_type            = cam_type,
                    topic               = topic,
                    compressed          = compressed,
                    flip_rgb            = flip_rgb,
                    T_cam_imu           = calib["T_cam_imu"],
                    num_cams            = calib["num_cameras"],
                    sub_img_width       = calib["resolution"][0][0],
                    intrinsics          = calib["intrinsics"],
                    distortion          = calib["distortion"],
                    clahe_enabled       = clahe_enabled,
                    clahe               = clahe_obj,
                    blur_k              = blur_k,
                    detect_every_n      = detect_every_n,
                    min_marker_px       = min_marker_px,
                    max_marker_px       = max_marker_px,
                    fov_center_pct      = fov_center_pct,
                    detection_scale     = detection_scale,
                    timeshift_cam_imu_s = _ts,
                    detector            = detector,
                    ar_dict             = ar_dict,
                    ar_params           = ar_params,
                    valid_kw            = valid_kw,
                )

            elif cam_type == "mono_pinhole":
                calib = load_kalibr_pinhole_calib(calib_file)
                _ts = calib["timeshift_cam_imu"] if _isnan(_ts_override) else _ts_override
                self.get_logger().info(
                    f"{pfx} [mono_pinhole]: from {calib_file}  "
                    f"timeshift_cam_imu={_ts*1e3:.1f} ms")
                src = CameraSource(
                    name                = pfx,
                    cam_type            = cam_type,
                    topic               = topic,
                    compressed          = compressed,
                    flip_rgb            = flip_rgb,
                    T_cam_imu           = [calib["T_cam_imu"]],
                    num_cams            = 1,
                    sub_img_width       = calib["resolution"][0],
                    K                   = calib["K"],
                    dist_pinhole        = calib["dist"],
                    clahe_enabled       = clahe_enabled,
                    clahe               = clahe_obj,
                    blur_k              = blur_k,
                    detect_every_n      = detect_every_n,
                    min_marker_px       = min_marker_px,
                    max_marker_px       = max_marker_px,
                    fov_center_pct      = fov_center_pct,
                    detection_scale     = detection_scale,
                    timeshift_cam_imu_s = _ts,
                    detector            = detector,
                    ar_dict             = ar_dict,
                    ar_params           = ar_params,
                    valid_kw            = valid_kw,
                )

            else:
                self.get_logger().error(
                    f"{pfx}: unknown type '{cam_type}'. "
                    "Use 'quadcam_fisheye' or 'mono_pinhole'.")
                continue

            sources.append(src)

        if not sources:
            raise RuntimeError(
                "No valid camera sources found!  "
                "Set camera0.type to 'quadcam_fisheye' or 'mono_pinhole' "
                "in ar_localizer.yaml.")
        return sources


    # -----------------------------------------------------------------------

    def _odom_cb(self, msg: Odometry):
        # Publish a one-shot static identity TF if the odom header frame
        # differs from the configured odom frame name.
        if not self._odom_frame_bridged:
            self._odom_frame_bridged = True
            actual_frame = msg.header.frame_id
            if actual_frame and actual_frame != self._odom_frame:
                ts = TransformStamped()
                ts.header.stamp    = self.get_clock().now().to_msg()
                ts.header.frame_id = self._odom_frame
                ts.child_frame_id  = actual_frame
                ts.transform.rotation.w = 1.0
                self._static_tf_br.sendTransform(ts)
                self.get_logger().info(
                    f"Bridged TF: '{self._odom_frame}' → '{actual_frame}' (identity)")

        T_odom = odom_to_mat(msg)
        self._latest_odom = T_odom

        # If odom publishes IMU pose (not cam0 pose), convert:
        #   T_odom_cam0 = T_odom_imu @ T_imu_cam0
        if self._odom_is_imu:
            T_odom = T_odom @ self._T_imu_cam0

        with self._graph_lock:
            _t_odom0 = time.perf_counter()
            T_map_cam, T_map_odom = self._graph.add_odom(T_odom)
            _t_odom1 = time.perf_counter()
            self._T_map_cam  = T_map_cam
            self._T_map_odom = T_map_odom
            self._initialized = True
            cur_idx = self._graph.current_idx
            # Store "cam0 in odom" = T_odom @ T_odom_cam per node for smoothing.
            # This matches the denominator in add_odom's T_map_odom formula.
            T_cam0_in_odom = T_odom @ self._T_odom_cam
            self._node_odom_mat[cur_idx] = T_cam0_in_odom
            if len(self._node_odom_mat) > 500:
                del self._node_odom_mat[min(self._node_odom_mat)]

        # Rate-limited odom timing log (every 150 ticks ≈ every 5 s at 30 Hz)
        if cur_idx % 150 == 0:
            self.get_logger().info(
                f"TIMING_ODOM n={cur_idx}  add_odom={(_t_odom1-_t_odom0)*1e3:.1f}ms")

        stamp    = msg.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        self._odom_ring.append((stamp_ns, cur_idx))
        cutoff_ns = stamp_ns - 2_000_000_000
        while len(self._odom_ring) > 1 and self._odom_ring[0][0] < cutoff_ns:
            self._odom_ring.popleft()
        self._kf_stamps.append(stamp)
        # TF is not published until the first gated marker detection.
        with self._tf_pub_lock:
            n_det = self._detection_count
            T_pub = self._T_map_odom_pub.copy()
        if n_det > 0:
            self._publish_tf(T_pub, stamp)
        self._publish_pose(T_map_cam, stamp)
        stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        if (self._pub_path.get_subscription_count() > 0
                and stamp_ns - self._last_path_pub_ns >= 1_000_000_000):
            self._last_path_pub_ns = stamp_ns
            self._publish_path(stamp)
        self._publish_camera_frames(T_map_cam, stamp)

    # -----------------------------------------------------------------------
    # Temporal odometry lookup
    # -----------------------------------------------------------------------

    def _lookup_odom(self, stamp, timeshift_cam_imu_ns=0):
        """
        Return (node_idx, offset_ms) for the odom entry whose stamp is
        closest to (image_stamp + timeshift_cam_imu_ns).

        Kalibr convention:  t_imu = t_cam + timeshift_cam_imu
        timeshift_cam_imu_ns converts the camera-domain image stamp to the
        equivalent IMU/odom-domain stamp before matching.

        sync_offset_ms is the residual mismatch [ms] after matching — ideally
        < half the odom message interval (e.g. < 25 ms at 20 Hz odom).
        """
        if not self._odom_ring:
            return self._graph.current_idx, 0.0
        target_ns = stamp.sec * 10**9 + stamp.nanosec + timeshift_cam_imu_ns
        best      = min(self._odom_ring, key=lambda e: abs(e[0] - target_ns))
        offset_ms = abs(best[0] - target_ns) / 1e6
        return best[1], offset_ms

    # -----------------------------------------------------------------------
    # Image callbacks  (one closure pair per camera source)
    # -----------------------------------------------------------------------

    def _make_compressed_cb(self, cam_src):
        """Return a CompressedImage callback bound to *cam_src*."""
        def cb(msg):
            if not _CV2_OK or not self._initialized:
                return
            cam_src.frame_count += 1
            if cam_src.frame_count % cam_src.detect_every_n != 0:
                return
            np_arr = np.frombuffer(msg.data, dtype=np.uint8)
            img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                return
            if cam_src.flip_rgb:
                img = img[:, :, ::-1].copy()
            self._process_image(img, msg.header.stamp, cam_src)
        return cb

    def _make_raw_cb(self, cam_src):
        """Return a raw Image callback bound to *cam_src*."""
        def cb(msg):
            if not _CV2_OK or not self._initialized:
                return
            cam_src.frame_count += 1
            if cam_src.frame_count % cam_src.detect_every_n != 0:
                return
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                msg.height, msg.width, -1)
            if msg.encoding == "rgb8" or cam_src.flip_rgb:
                img = img[:, :, ::-1].copy()
            elif msg.encoding == "mono8":
                img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
            self._process_image(img, msg.header.stamp, cam_src)
        return cb

    def _process_image(self, img, stamp, cam_src):
        """
        Core detection pipeline for one image frame from *cam_src*.

        Works for both quadcam_fisheye (N tiled sub-images, Scaramuzza PnP)
        and mono_pinhole (single image, standard OpenCV solvePnP).

        For each detected and validated marker, the pose is expressed in
        cam0 frame (first sub-cam of camera0 source) and added to the graph.
        """
        _t0 = time.perf_counter()

        # Look up the graph node whose odom stamp is closest to this image.
        # Apply per-camera timeshift so we search at equivalent IMU time.
        node_idx, sync_offset_ms = self._lookup_odom(
            stamp, cam_src.timeshift_cam_imu_ns)
        if sync_offset_ms > 10.0:
            # Rate-limited to avoid log spam when the offset is consistently large.
            # The per-frame value is also visible in the TIMING INFO line.
            if not hasattr(cam_src, '_last_sync_warn_frame') or \
                    cam_src.frame_count - cam_src._last_sync_warn_frame >= 30:
                cam_src._last_sync_warn_frame = cam_src.frame_count
                self.get_logger().warn(
                    f"SYNC {cam_src.name}: image-odom offset = {sync_offset_ms:.0f} ms "
                    f"(ring size={len(self._odom_ring)}, "
                    f"timeshift={cam_src.timeshift_cam_imu_s*1e3:.1f} ms)")
        
        with self._graph_lock:
            T_map_cam_at_img = self._graph.get_pose_at(node_idx)
        cam_pos_world    = T_map_cam_at_img[:3, 3]
        det_markers      = MarkerArray()

        # Build per-view list:
        # Each view = one sub-camera (or the whole image for mono).
        if cam_src.cam_type == "quadcam_fisheye":
            cw = cam_src.sub_img_width
            views = [
                (img[:, i*cw:(i+1)*cw], i,
                 self._T_cam0_imu @ np.linalg.inv(cam_src.T_cam_imu[i]))
                for i in range(cam_src.num_cams)
            ]
        else:  # mono_pinhole
            views = [
                (img, 0,
                 self._T_cam0_imu @ np.linalg.inv(cam_src.T_cam_imu[0]))
            ]

        all_grays   = []
        all_corners = []
        all_ids     = []
        _t_preproc_total = 0.0
        _t_detect_total  = 0.0
        _t_pnp_total     = 0.0

        # Per-marker best detection (largest apparent size wins across sub-cams).
        best_per_marker: dict = {}  # mid → {dist_m, T_cam0_marker, T_map_marker, label, ...}

        for sub_img, view_idx, T_cam0_view in views:
            T_map_view = T_map_cam_at_img @ T_cam0_view
            label      = f"{cam_src.name}[{view_idx}]"

            _tp0 = time.perf_counter()
            gray_raw = cv2.cvtColor(sub_img, cv2.COLOR_BGR2GRAY)
            enhanced = cam_src.clahe.apply(gray_raw) \
                       if cam_src.clahe_enabled else gray_raw
            gray     = cv2.GaussianBlur(
                           enhanced, (cam_src.blur_k, cam_src.blur_k), 0) \
                       if cam_src.blur_k > 1 else enhanced
            _t_preproc_total += time.perf_counter() - _tp0

            _td0 = time.perf_counter()
            # Optionally downscale the image before detection to speed up ArUco.
            # Corners are immediately unscaled back to original pixel coordinates
            # so all subsequent processing (valid_kw, FOV filter, PnP) is unaffected.
            _dsc = cam_src.detection_scale
            if _dsc < 1.0:
                gray_det = cv2.resize(
                    gray, (0, 0), fx=_dsc, fy=_dsc,
                    interpolation=cv2.INTER_AREA)
            else:
                gray_det = gray
            corners_list, ids, _ = raw_detect(
                gray_det, cam_src.detector, cam_src.ar_dict, cam_src.ar_params)
            # Unscale corners to original image coordinates.
            if _dsc < 1.0 and corners_list:
                corners_list = [c / _dsc for c in corners_list]
            _t_detect_total += time.perf_counter() - _td0

            all_grays.append(gray)
            all_corners.append(corners_list if corners_list is not None else [])
            all_ids.append(ids)

            n_raw = 0 if ids is None else len(ids)
            if n_raw > 0:
                self.get_logger().debug(
                    f"RAW {label}: ArUco found {n_raw} candidate(s) "
                    f"{[int(x) for x in ids.flatten()]}")

            if ids is None or len(ids) == 0:
                continue

            for c1x4, mid_arr in zip(corners_list, ids.flatten()):
                mid = int(mid_arr)

                if not is_valid_marker(c1x4, gray.shape, **cam_src.valid_kw):
                    self.get_logger().debug(
                        f"REJECTED {label} id={mid}: failed geometry check")
                    continue

                # FOV filter: reject markers whose centroid falls outside the
                # central fov_center_pct% of the sub-image in both axes.
                if cam_src.fov_center_pct < 100:
                    h_img, w_img = gray.shape[:2]
                    ctr = c1x4.reshape(4, 2).mean(axis=0)  # (cx, cy)
                    rel_x = abs(ctr[0] - w_img * 0.5) / (w_img * 0.5)
                    rel_y = abs(ctr[1] - h_img * 0.5) / (h_img * 0.5)
                    limit = cam_src.fov_center_pct / 100.0
                    if rel_x > limit or rel_y > limit:
                        self.get_logger().debug(
                            f"REJECTED {label} id={mid}: outside central "
                            f"{cam_src.fov_center_pct}% FOV "
                            f"(rel_x={rel_x:.2f} rel_y={rel_y:.2f})")
                        continue

                # Pixel-size pre-filter: reject before PnP if the marker is
                # too small or too large. sqrt(area) of the corner quad is a
                # cheap proxy for apparent side length in pixels.
                marker_px = float(np.sqrt(
                    cv2.contourArea(c1x4.reshape(4, 2).astype(np.float32))))
                if not (cam_src.min_marker_px <= marker_px <= cam_src.max_marker_px):
                    self.get_logger().debug(
                        f"REJECTED {label} id={mid}: "
                        f"marker_px {marker_px:.1f} out of range "
                        f"[{cam_src.min_marker_px}, {cam_src.max_marker_px}]")
                    continue

                # PnP — dispatched by camera type
                _tpnp0 = time.perf_counter()
                if cam_src.cam_type == "quadcam_fisheye":
                    rvec, tvec, T_view_marker, reproj_err = \
                        estimate_marker_pose_omni(
                            c1x4, self._marker_size,
                            cam_src.intrinsics[view_idx],
                            cam_src.distortion[view_idx])
                else:  # mono_pinhole
                    rvec, tvec, T_view_marker = estimate_marker_pose_pinhole(
                        c1x4, self._marker_size,
                        cam_src.K, cam_src.dist_pinhole)
                    if T_view_marker is not None and rvec is not None:
                        h = self._marker_size / 2.0
                        obj_pts = np.array(
                            [[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],
                            dtype=np.float64)
                        img_pts = c1x4.reshape(4, 2).astype(np.float64)
                        proj, _ = cv2.projectPoints(
                            obj_pts, rvec, tvec,
                            cam_src.K, cam_src.dist_pinhole)
                        px_err = float(np.sqrt(np.mean(
                            np.sum((img_pts - proj.reshape(-1, 2))**2,
                                   axis=1))))
                        # Normalise by focal length → comparable to omni scale
                        reproj_err = px_err / float(
                            np.sqrt(cam_src.K[0, 0] * cam_src.K[1, 1]))
                    else:
                        reproj_err = float("inf")
                _t_pnp_total += time.perf_counter() - _tpnp0

                if T_view_marker is None:
                    continue

                if reproj_err > self._marker_max_reproj:
                    self.get_logger().debug(
                        f"REJECTED {label} id={mid}: "
                        f"reproj {reproj_err:.5f} > {self._marker_max_reproj}")
                    continue
                if not (cam_src.min_marker_px <= marker_px <= cam_src.max_marker_px):
                    self.get_logger().debug(
                        f"REJECTED {label} id={mid}: "
                        f"marker_px {marker_px:.1f} out of range "
                        f"[{cam_src.min_marker_px}, {cam_src.max_marker_px}]")
                    continue

                # Keep only the closest detection per marker id.
                # "Closest" ≈ largest in image ≈ highest marker_px.
                prev = best_per_marker.get(mid)
                if prev is not None and prev["marker_px"] >= marker_px:
                    self.get_logger().debug(
                        f"DUPLICATE {label} id={mid}: "
                        f"marker_px {marker_px:.1f} <= best {prev['marker_px']:.1f} "
                        f"from {prev['label']} — skipping")
                    continue

                best_per_marker[mid] = dict(
                    marker_px    = marker_px,
                    reproj_err   = reproj_err,
                    T_cam0_marker= T_cam0_view @ T_view_marker,
                    T_map_marker = T_map_view  @ T_view_marker,
                    label        = label,
                )

        # ── Second pass: consistency gate → graph update + viz for winners ─
        _t_graph_total  = 0.0
        _gated_count    = 0  # detections that passed the gate this frame

        # Snapshot cam0-in-odom at capture time (for the gate and is stable
        # under _graph_lock since it was written by _odom_cb).
        with self._graph_lock:
            T_cam0_in_odom_at_img = self._node_odom_mat.get(node_idx)

        for mid, det in best_per_marker.items():
            self.get_logger().info(
                f"DETECTED {det['label']} id={mid} "
                f"marker_px={det['marker_px']:.1f} reproj={det['reproj_err']:.5f}")

            if T_cam0_in_odom_at_img is not None:
                gate = self._gate_detection(
                    mid, T_cam0_in_odom_at_img, det["T_cam0_marker"], node_idx)
                if gate is None:
                    buf_len = len(self._marker_det_buf.get(mid, []))
                    self.get_logger().debug(
                        f"GATED {det['label']} id={mid}: buffering "
                        f"({buf_len}/{self._det_gate_min_obs} obs, "
                        f"std_thr={self._det_gate_max_std:.2f}m)")
                    # Show viz (position still visible in RViz) but skip graph
                    T_map_marker = det["T_map_marker"]
                    half = self._marker_size / 2.0
                    corners_local = np.array(
                        [[-half,half,0],[half,half,0],
                         [half,-half,0],[-half,-half,0]], dtype=np.float64)
                    corners_world = (T_map_marker[:3, :3] @ corners_local.T).T \
                                    + T_map_marker[:3, 3]
                    det_msgs = build_detection_event_markers(
                        cam_pos_world, T_map_marker, corners_world,
                        mid, self._display_size, self._map_frame, stamp)
                    det_markers.markers.extend(det_msgs)
                    continue  # don't update graph
                # Use the representative T_cam0_marker AND its original node_idx.
                # Critical: the representative's T_cam0_marker is only valid at
                # the graph node that was current WHEN that observation was made.
                # Mixing it with the current node_idx would cause a temporal
                # mismatch that moves the robot's estimated pose to a wrong location.
                T_cam0_marker_rep, node_idx_rep = gate
            else:
                # No odom data yet — bypass gate (startup condition)
                T_cam0_marker_rep = det["T_cam0_marker"]
                node_idx_rep      = node_idx

            # ── Graph update ──────────────────────────────────────────────
            _tg0 = time.perf_counter()
            with self._graph_lock:
                self._T_map_cam, self._T_map_odom = \
                    self._graph.add_detection_at(mid, T_cam0_marker_rep, node_idx_rep)
            _t_graph_total += time.perf_counter() - _tg0
            _gated_count   += 1

            T_map_marker = det["T_map_marker"]
            half = self._marker_size / 2.0
            corners_local = np.array(
                [[-half,half,0],[half,half,0],
                 [half,-half,0],[-half,-half,0]], dtype=np.float64)
            corners_world = (T_map_marker[:3, :3] @ corners_local.T).T \
                            + T_map_marker[:3, 3]
            det_msgs = build_detection_event_markers(
                cam_pos_world, T_map_marker, corners_world,
                mid, self._display_size, self._map_frame, stamp)
            det_markers.markers.extend(det_msgs)

        if _gated_count > 0:
            _t_sm0  = time.perf_counter()
            T_smooth = self._compute_smoothed_map_odom()
            _t_sm1  = time.perf_counter()
            _t_smooth_ms = (_t_sm1 - _t_sm0) * 1e3
            with self._tf_pub_lock:
                self._T_map_odom_pub   = T_smooth
                self._detection_count += _gated_count
            self.get_logger().debug(
                f"TF_SMOOTH: {_gated_count} detection(s) committed "
                f"(window={self._tf_smooth_window})")
        else:
            _t_smooth_ms = 0.0

        if det_markers.markers:
            self._det_event_window.append(det_markers.markers)

        # Publish rolling window: DELETEALL then re-send last N events
        if self._det_event_window:
            out = MarkerArray()
            out.markers.append(
                delete_all_marker(self._map_frame, stamp, ns="ar_detection"))
            out.markers.append(
                delete_all_marker(self._map_frame, stamp, ns="ar_detection_cone"))
            for event_markers in self._det_event_window:
                out.markers.extend(event_markers)
            self._pub_dets.publish(out)

        _t_total  = time.perf_counter() - _t0
        _t_other  = _t_total - _t_preproc_total - _t_detect_total - _t_pnp_total - _t_graph_total - _t_smooth_ms*1e-3
        n_views   = len(views)
        _pct = lambda t: f"{100*t/_t_total:.0f}%" if _t_total > 0 else "n/a"
        with self._graph_lock:
            _n_nodes = self._graph.current_idx
        self.get_logger().info(
            f"TIMING {cam_src.name} #{cam_src.frame_count} n={_n_nodes} | "
            f"total={_t_total*1e3:.1f}ms  "
            f"preproc={_t_preproc_total*1e3:.1f}ms({_pct(_t_preproc_total)},{n_views}v)  "
            f"detect={_t_detect_total*1e3:.1f}ms({_pct(_t_detect_total)})  "
            f"pnp={_t_pnp_total*1e3:.1f}ms({_pct(_t_pnp_total)})  "
            f"graph={_t_graph_total*1e3:.1f}ms({_pct(_t_graph_total)})  "
            f"smooth={_t_smooth_ms:.1f}ms  "
            f"other={_t_other*1e3:.1f}ms({_pct(_t_other)})  "
            f"sync_offset={sync_offset_ms:.1f}ms  "
            f"gated={_gated_count}/{len(best_per_marker)}")

        # ── Detection image ────────────────────────────────────────────
        if self._pub_det_img.get_subscription_count() > 0:
            VIS_TILE_W, VIS_TILE_H = 320, 240
            tiles = []
            for view_idx, gray in enumerate(all_grays):
                tile   = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                c_list = all_corners[view_idx]
                id_arr = all_ids[view_idx]
                if id_arr is not None and len(id_arr) > 0:
                    for c1x4, mid_arr in zip(c_list, id_arr.flatten()):
                        pts = c1x4.reshape(4, 2).astype(np.int32)
                        cv2.polylines(tile, [pts], isClosed=True,
                                      color=(0, 255, 0), thickness=8)
                        cx, cy = pts.mean(axis=0).astype(int)
                        cv2.putText(tile, str(int(mid_arr)),
                                    (cx - 10, cy + 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (0, 255, 0), 2, cv2.LINE_AA)
                tile = cv2.resize(tile, (VIS_TILE_W, VIS_TILE_H))
                cv2.putText(tile, f"{cam_src.name}[{view_idx}]",
                            (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1)
                tiles.append(tile)
            if tiles:
                self._latest_det_strips[cam_src.name] = np.hstack(tiles)

        if self._pub_det_img.get_subscription_count() > 0 and self._latest_det_strips:
            rows = [
                self._latest_det_strips[cs.name]
                for cs in self._camera_sources
                if cs.name in self._latest_det_strips
            ]
            if rows:
                max_w    = max(r.shape[1] for r in rows)
                padded   = []
                for r in rows:
                    if r.shape[1] < max_w:
                        pad  = np.zeros((r.shape[0], max_w - r.shape[1], 3),
                                        dtype=np.uint8)
                        r    = np.hstack([r, pad])
                    padded.append(r)
                combined = np.vstack(padded)
                ok, buf = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    out_img = CompressedImage()
                    out_img.header.stamp    = stamp
                    out_img.header.frame_id = self._camera_sources[0].name
                    out_img.format = "jpeg"
                    out_img.data   = buf.tobytes()
                    self._pub_det_img.publish(out_img)

        # Publish the smoothed TF — only if at least one marker has been gated.
        with self._tf_pub_lock:
            n_det = self._detection_count
            T_pub = self._T_map_odom_pub.copy()
        if n_det > 0:
            self._publish_tf(T_pub, stamp)



    # -----------------------------------------------------------------------
    # Publishers
    # -----------------------------------------------------------------------

    def _publish_camera_frames(self, T_map_cam0, stamp):
        """
        Publish a MarkerArray showing each camera as a solid + wireframe
        pyramid cone (apex at camera origin, base pointing along +Z).
        The IMU node is shown as a sphere, and thin lines connect every
        camera back to the IMU.

        Geometry:
          CONE_HALF  – half-size of the square base [m]  →  base side = 2×HALF
          CONE_DEPTH – distance from apex to base along camera +Z [m]
        """
        if self._pub_cam_frames.get_subscription_count() == 0:
            return

        from visualization_msgs.msg import Marker
        from geometry_msgs.msg      import Point as GPoint, Vector3
        from std_msgs.msg           import ColorRGBA

        ns         = "cam_rig"
        frame      = self._map_frame
        ma         = MarkerArray()
        CONE_HALF  = 0.13   # half base side → 26 cm full width
        CONE_DEPTH = 0.18   # apex → base depth [m]
        LINE_W     = 0.014  # rig connector line width [m]
        WIRE_W     = 0.010  # cone wireframe line width [m]
        SPH_R      = 0.035  # IMU sphere radius [m]
        mid        = 0

        def _pt3(xyz):
            p = GPoint()
            p.x, p.y, p.z = float(xyz[0]), float(xyz[1]), float(xyz[2])
            return p

        def _col(r, g, b, a=1.0):
            c = ColorRGBA()
            c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
            return c

        def _cone(T_world, label, rgb):
            """
            Draw a solid semi-transparent pyramid + wireframe edges + label.

            Camera convention: +Z = optical axis (forward), +X = right, +Y = down.
            The pyramid opens along +Z.
            """
            nonlocal mid
            r, g, b = rgb
            X = T_world[:3, 0]
            Y = T_world[:3, 1]
            Z = T_world[:3, 2]
            apex       = T_world[:3, 3]
            base_ctr   = apex + Z * CONE_DEPTH

            # 4 base corners: (±X, ±Y) relative to base center
            c0 = base_ctr + X * CONE_HALF + Y * CONE_HALF   # +X +Y
            c1 = base_ctr - X * CONE_HALF + Y * CONE_HALF   # -X +Y
            c2 = base_ctr - X * CONE_HALF - Y * CONE_HALF   # -X -Y
            c3 = base_ctr + X * CONE_HALF - Y * CONE_HALF   # +X -Y

            # ── Solid faces (TRIANGLE_LIST) ──────────────────────────────
            face = Marker()
            face.header.frame_id = frame
            face.header.stamp    = stamp
            face.ns              = ns
            face.id              = mid; mid += 1
            face.type            = Marker.TRIANGLE_LIST
            face.action          = Marker.ADD
            face.scale           = Vector3(x=1.0, y=1.0, z=1.0)
            face_col             = _col(r, g, b, 0.45)
            # 4 side triangles  (apex, base_i, base_i+1)
            for a_pt, b_pt in [(c0,c1),(c1,c2),(c2,c3),(c3,c0)]:
                for pt in (apex, a_pt, b_pt):
                    face.points.append(_pt3(pt))
                    face.colors.append(face_col)
            # base quad (2 triangles)
            for pt in (c0, c1, c2):
                face.points.append(_pt3(pt))
                face.colors.append(_col(r*0.6, g*0.6, b*0.6, 0.55))
            for pt in (c0, c2, c3):
                face.points.append(_pt3(pt))
                face.colors.append(_col(r*0.6, g*0.6, b*0.6, 0.55))
            ma.markers.append(face)

            # ── Wireframe edges (LINE_LIST) ──────────────────────────────
            wire = Marker()
            wire.header.frame_id = frame
            wire.header.stamp    = stamp
            wire.ns              = ns
            wire.id              = mid; mid += 1
            wire.type            = Marker.LINE_LIST
            wire.action          = Marker.ADD
            wire.scale.x         = WIRE_W
            wire.color           = _col(r, g, b, 0.9)
            # apex → 4 base corners
            for c in (c0, c1, c2, c3):
                wire.points.append(_pt3(apex))
                wire.points.append(_pt3(c))
            # base square border
            for ca, cb in [(c0,c1),(c1,c2),(c2,c3),(c3,c0)]:
                wire.points.append(_pt3(ca))
                wire.points.append(_pt3(cb))
            ma.markers.append(wire)

            # ── Label (above base centre) ────────────────────────────────
            txt = Marker()
            txt.header.frame_id = frame
            txt.header.stamp    = stamp
            txt.ns              = ns
            txt.id              = mid; mid += 1
            txt.type            = Marker.TEXT_VIEW_FACING
            txt.action          = Marker.ADD
            # float the label above the base by one half-base step
            txt.pose.position   = _pt3(base_ctr + Y * (-CONE_HALF * 1.4))
            txt.pose.orientation.w = 1.0
            txt.scale.z         = CONE_HALF * 0.75
            txt.color           = _col(r, g, b, 1.0)
            txt.text            = label
            ma.markers.append(txt)

            return apex

        # ── IMU sphere ───────────────────────────────────────────────────
        T_map_imu = T_map_cam0 @ self._T_cam0_imu_vis
        imu_pos   = T_map_imu[:3, 3]
        sph = Marker()
        sph.header.frame_id = frame
        sph.header.stamp    = stamp
        sph.ns              = ns
        sph.id              = mid; mid += 1
        sph.type            = Marker.SPHERE
        sph.action          = Marker.ADD
        sph.pose.position   = _pt3(imu_pos)
        sph.pose.orientation.w = 1.0
        sph.scale           = Vector3(x=SPH_R, y=SPH_R, z=SPH_R)
        sph.color           = _col(0.85, 0.85, 0.85, 1.0)
        ma.markers.append(sph)
        imu_lbl = Marker()
        imu_lbl.header.frame_id = frame
        imu_lbl.header.stamp    = stamp
        imu_lbl.ns              = ns
        imu_lbl.id              = mid; mid += 1
        imu_lbl.type            = Marker.TEXT_VIEW_FACING
        imu_lbl.action          = Marker.ADD
        imu_lbl.pose.position   = _pt3(imu_pos + np.array([0, 0, SPH_R * 2]))
        imu_lbl.pose.orientation.w = 1.0
        imu_lbl.scale.z         = SPH_R * 1.2
        imu_lbl.color           = _col(0.85, 0.85, 0.85, 1.0)
        imu_lbl.text            = "IMU"
        ma.markers.append(imu_lbl)

        # ── Camera cones ─────────────────────────────────────────────────
        palette = [
            (1.0, 0.0, 0.0),  # red — all cameras
        ]
        # cam0 itself comes first in _cam_frame_extrinsics (identity offset)
        cam_apexes = []
        for k, (lbl, T_cam0_camN) in enumerate(self._cam_frame_extrinsics):
            T_map_camN = T_map_cam0 @ T_cam0_camN
            col        = palette[k % len(palette)]
            apex       = _cone(T_map_camN, str(k), col)
            cam_apexes.append(apex)

        # ── Rig connector lines: each cam apex → IMU ─────────────────────
        edges = Marker()
        edges.header.frame_id = frame
        edges.header.stamp    = stamp
        edges.ns              = ns
        edges.id              = mid; mid += 1
        edges.type            = Marker.LINE_LIST
        edges.action          = Marker.ADD
        edges.scale.x         = LINE_W
        edges.color           = _col(0.7, 0.7, 0.7, 0.5)
        for ap in cam_apexes:
            edges.points.append(_pt3(ap))
            edges.points.append(_pt3(imu_pos))
        ma.markers.append(edges)

        self._pub_cam_frames.publish(ma)

    # -----------------------------------------------------------------------
    # Detection consistency gate
    # -----------------------------------------------------------------------

    def _gate_detection(self, mid, T_cam0_in_odom, T_cam0_marker, node_idx):
        """
        Buffer this detection and return the representative measurement if the
        buffer holds enough consistent observations, otherwise return None.

        Consistency is measured in the odom frame: transform each buffered
        detection as:
            p_odom = (T_cam0_in_odom @ T_cam0_marker)[:3, 3]
        and check that max(std_dev per axis) < detection_gate.max_pos_std_m.
        This is independent of the map estimate so it works even before the
        first graph correction.

        Parameters
        ----------
        mid             : int   marker id
        T_cam0_in_odom  : 4×4  cam0 pose in odom frame at image capture time
                                (= T_odom_raw @ T_odom_cam, already IMU-converted)
        T_cam0_marker   : 4×4  marker-in-cam0 transform from PnP
        node_idx        : int  graph node index at image capture time

        Returns
        -------
        (T_cam0_marker, node_idx) for the representative observation,
        or None if the buffer is too small or detections are inconsistent.

        NOTE: the buffer is cleared on success so the gate must be re-earned
        before the next graph insertion.  This prevents flooding iSAM2 with
        a PriorFactor on every frame while the marker stays in view.
        """
        if mid not in self._marker_det_buf:
            self._marker_det_buf[mid] = collections.deque(
                maxlen=self._det_gate_min_obs * 3)
        self._marker_det_buf[mid].append((T_cam0_in_odom, T_cam0_marker, node_idx))
        buf = self._marker_det_buf[mid]
        if len(buf) < self._det_gate_min_obs:
            return None
        # Marker positions in odom frame
        positions = np.array(
            [(T_od @ T_cm)[:3, 3] for T_od, T_cm, _ in buf], dtype=np.float64)
        std = positions.std(axis=0).max()
        if std > self._det_gate_max_std:
            return None
        # Representative = observation closest to the centroid
        centroid = positions.mean(axis=0)
        best_i   = int(np.argmin(np.linalg.norm(positions - centroid, axis=1)))
        _, T_rep, nidx_rep = buf[best_i]
        # Clear the buffer so we need to re-earn the gate — avoids flooding
        # iSAM2 with a PriorFactor on every single frame while the marker is
        # continuously in view.
        self._marker_det_buf[mid].clear()
        return T_rep, nidx_rep

    # -----------------------------------------------------------------------
    # TF window smoothing
    # -----------------------------------------------------------------------

    def _compute_smoothed_map_odom(self) -> np.ndarray:
        """SE(3) average of T_map_odom over the last tf_smooth_window nodes.
        Returns the averaged 4×4 matrix, or the current raw value on failure."""
        w = self._tf_smooth_window
        with self._graph_lock:
            ring     = list(self._odom_ring)          # snapshot of (stamp_ns, idx)
            fallback = self._T_map_odom.copy()
            recent   = ring[-w:]
            translations: list = []
            quats:        list = []
            for _, idx in recent:
                T_cam0_in_odom_k = self._node_odom_mat.get(idx)
                if T_cam0_in_odom_k is None:
                    continue
                T_map_cam_k  = self._graph.get_pose_at(idx)
                # T_map_odom_k = T_map_cam_k @ inv(T_cam0_in_odom_k)
                # (same formula as in OnlinePoseGraph.add_odom)
                T_map_odom_k = T_map_cam_k @ np.linalg.inv(T_cam0_in_odom_k)
                translations.append(T_map_odom_k[:3, 3])
                quats.append(_mat_to_quat(T_map_odom_k[:3, :3]))

        if not translations:
            return fallback
        avg_t = np.mean(translations, axis=0)
        avg_q = _avg_quaternions(np.array(quats, dtype=np.float64))
        T_out = np.eye(4, dtype=np.float64)
        T_out[:3, :3] = _quat_to_mat(avg_q)
        T_out[:3,  3] = avg_t
        return T_out

    def _publish_tf(self, T_map_odom, stamp):
        ts = mat_to_transform_stamped(
            T_map_odom, self._map_frame, self._odom_frame, stamp)
        self._tf_br.sendTransform(ts)

    def _publish_pose(self, T_map_cam, stamp):
        msg = mat_to_pose_with_cov(T_map_cam, self._map_frame, stamp)
        self._pub_pose.publish(msg)

    def _publish_path(self, stamp):
        from geometry_msgs.msg import PoseStamped
        from ar_slam.rviz_markers import _mat_to_pose_msg

        _t0 = time.perf_counter()
        traj = self._graph.get_full_trajectory()  # uses cached _estimate, no lock needed
        stamps = self._kf_stamps
        n = min(len(traj), len(stamps))

        poses = []
        for i in range(n):
            ps = PoseStamped()
            ps.header.frame_id = self._map_frame
            ps.header.stamp    = stamps[i]
            ps.pose = _mat_to_pose_msg(traj[i])
            poses.append(ps)

        path = Path()
        path.header.frame_id = self._map_frame
        path.header.stamp    = stamp
        path.poses           = poses
        self._pub_path.publish(path)
        _path_ms = (time.perf_counter() - _t0) * 1e3
        self.get_logger().info(
            f"TIMING_PATH n={n}  publish_path={_path_ms:.1f}ms")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = ArLocalizerNode()

    # Odom node spins on its own thread so 100 Hz odom messages never block
    # image callbacks (rclpy Humble MultiThreadedExecutor starvation bug).
    odom_executor = SingleThreadedExecutor()
    odom_executor.add_node(node._odom_node)
    odom_thread = threading.Thread(target=odom_executor.spin, daemon=True)
    odom_thread.start()

    # Camera callbacks run on a MultiThreadedExecutor (2 threads) so camera0
    # and camera1 process frames in parallel.  The rclpy Humble MTE starvation
    # bug (issue #1452) only triggers when a HIGH-frequency subscription
    # (100 Hz odom) shares the executor with slow image callbacks.  Since odom
    # was moved to its own separate node above, the main node only holds the
    # slow camera subscriptions (10–20 fps) — MTE is safe here.
    img_executor = MultiThreadedExecutor(num_threads=2)
    img_executor.add_node(node)
    try:
        img_executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        odom_executor.shutdown()
        odom_thread.join(timeout=2.0)
        node._odom_node.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
