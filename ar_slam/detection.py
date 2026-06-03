"""
detection.py — ArUco/AprilTag marker detection.

Supports two camera models:
  pinhole  – standard OpenCV model (K, distCoeffs)  used by ar_mapper (iPhone)
  omni     – Scaramuzza unified camera model [xi, fu, fv, cu, cv] + radtan
             used by ar_localizer (Arducam quadcam)

The omni undistortion is self-contained (no opencv-contrib required): it lifts
detected pixel corners onto the unit sphere and re-projects them onto a virtual
pinhole plane, then calls the standard solvePnP on the resulting points.
"""
import os

import cv2
import cv2.aruco as aruco
import numpy as np

# ---------------------------------------------------------------------------
# Coordinate-system conventions
# ---------------------------------------------------------------------------
# Record3D (ARKit): camera looks in -Z, Y up.
# OpenCV solvePnP: camera looks in +Z, Y down.
# ROS / REP-103:   camera looks in +Z, Y down  (same as OpenCV).
#
# FLIP converts OpenCV → ARKit (used by ar_mapper with iPhone data).
# ar_localizer works in ROS convention and does NOT apply FLIP.
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])

# ---------------------------------------------------------------------------
# Supported dictionaries
# ---------------------------------------------------------------------------
ARUCO_DICTS = {
    "DICT_APRILTAG_36H11": aruco.DICT_APRILTAG_36H11,
    "DICT_APRILTAG_16H5":  aruco.DICT_APRILTAG_16H5,
    "DICT_APRILTAG_25H9":  aruco.DICT_APRILTAG_25H9,
    "DICT_APRILTAG_36H10": aruco.DICT_APRILTAG_36H10,
    "DICT_4X4_50":         aruco.DICT_4X4_50,
    "DICT_4X4_100":        aruco.DICT_4X4_100,
    "DICT_4X4_250":        aruco.DICT_4X4_250,
    "DICT_5X5_50":         aruco.DICT_5X5_50,
    "DICT_5X5_100":        aruco.DICT_5X5_100,
    "DICT_5X5_250":        aruco.DICT_5X5_250,
    "DICT_6X6_50":         aruco.DICT_6X6_50,
    "DICT_6X6_100":        aruco.DICT_6X6_100,
    "DICT_ARUCO_ORIGINAL": aruco.DICT_ARUCO_ORIGINAL,
}


# ===========================================================================
# Detector construction
# ===========================================================================

def make_detector(dict_id, min_perim_rate=0.04):
    """Return (detector_or_None, ar_dict, params).

    min_perim_rate is lowered for wide-angle cameras.
    """
    ar_dict = aruco.getPredefinedDictionary(dict_id)

    if hasattr(aruco, "DetectorParameters"):
        params = aruco.DetectorParameters()
    else:
        params = aruco.DetectorParameters_create()

    params.minMarkerPerimeterRate        = min_perim_rate
    params.maxMarkerPerimeterRate        = 4.0
    params.cornerRefinementMethod        = aruco.CORNER_REFINE_NONE
    params.cornerRefinementWinSize       = 5
    params.cornerRefinementMaxIterations = 10
    params.cornerRefinementMinAccuracy   = 0.01

    if hasattr(aruco, "ArucoDetector"):
        return aruco.ArucoDetector(ar_dict, params), ar_dict, params
    return None, ar_dict, params


def raw_detect(gray, detector, ar_dict, params):
    """Unified detectMarkers call for old/new OpenCV."""
    if detector is not None:
        return detector.detectMarkers(gray)
    return aruco.detectMarkers(gray, ar_dict, parameters=params)


# ===========================================================================
# False-positive rejection
# ===========================================================================

def is_valid_marker(corners, image_shape,
                    min_area_ratio=0.003,
                    min_side_ratio=0.04,
                    max_side_ratio=1.8,
                    max_angle_cosine=0.55):
    """Reject detections that are too small, too stretched, or not rectangular."""
    h, w = image_shape[:2]
    pts  = corners.reshape(4, 2).astype(np.float32)

    if cv2.contourArea(pts) < min_area_ratio * w * h:
        return False

    sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
    min_s, max_s = min(sides), max(sides)
    if min_s < min_side_ratio * min(w, h):
        return False
    if max_s / max(min_s, 1e-6) > max_side_ratio:
        return False

    for i in range(4):
        v1 = pts[(i - 1) % 4] - pts[i]
        v2 = pts[(i + 1) % 4] - pts[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return False
        if abs(np.dot(v1, v2) / (n1 * n2)) > max_angle_cosine:
            return False
    return True


# ===========================================================================
# Omni camera model helpers
# ===========================================================================

def omni_intrinsics_to_K(intrinsics):
    """Extract 3×3 K from omni intrinsics list [xi, fu, fv, cu, cv]."""
    _, fu, fv, cu, cv = intrinsics
    return np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]], dtype=np.float64)


def omni_undistort_points(pts_2d, intrinsics, dist_coeffs):
    """
    Lift pixel coordinates to the unit sphere then project onto Z=1 plane,
    undoing radtan distortion.  Self-contained — no opencv-contrib needed.

    Parameters
    ----------
    pts_2d       : (N, 2) pixel coordinates
    intrinsics   : [xi, fu, fv, cu, cv]
    dist_coeffs  : [k1, k2, p1, p2]

    Returns
    -------
    pts_undist : (N, 2)  coordinates on the Z=1 virtual pinhole plane
                         (focal length = 1, principal point = (0,0))
    """
    xi, fu, fv, cu, cv = intrinsics
    k1, k2, p1, p2 = dist_coeffs

    # 1. Undo pixel scaling → distorted normalised coords
    mx = (pts_2d[:, 0] - cu) / fu
    my = (pts_2d[:, 1] - cv) / fv

    # 2. Iteratively remove radtan distortion (5 iterations is plenty)
    xd, yd = mx.copy(), my.copy()
    for _ in range(5):
        r2  = xd**2 + yd**2
        rad = 1 + k1*r2 + k2*r2**2
        dx  = 2*p1*xd*yd + p2*(r2 + 2*xd**2)
        dy  = p1*(r2 + 2*yd**2) + 2*p2*xd*yd
        xd  = (mx - dx) / rad
        yd  = (my - dy) / rad

    # 3. Lift to unit sphere (Scaramuzza / MEI model)
    #    solve:  Zs = (xi + sqrt(1 + (1-xi²)*(xd²+yd²))) / (xd²+yd²+1)
    r2 = xd**2 + yd**2
    Zs = (xi + np.sqrt(np.maximum(1.0 + (1 - xi**2) * r2, 0.0))) / (r2 + 1)
    Xs = Zs * xd
    Ys = Zs * yd
    Zs_sphere = Zs - xi   # shift mirror

    # 4. Project from sphere back onto Z=1 pinhole plane
    Xu = Xs / Zs_sphere
    Yu = Ys / Zs_sphere

    return np.stack([Xu, Yu], axis=1)


def omni_virtual_K(undist_width, undist_height, fov_deg=100.0):
    """
    Build a virtual pinhole K for the undistorted image of a given output size
    and approximate field-of-view.
    """
    f = (undist_width / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    return np.array([
        [f, 0, undist_width  / 2.0],
        [0, f, undist_height / 2.0],
        [0, 0, 1.0],
    ], dtype=np.float64)


def build_omni_undistort_remap(intrinsics, dist_coeffs, src_h, src_w,
                                dst_h=None, dst_w=None, fov_deg=90.0):
    """
    Build cv2.remap tables to undistort a fisheye sub-image to a virtual
    pinhole image using the Scaramuzza / MEI omni-camera model.

    Uses iterative inversion of omni_undistort_points (15 iterations, converges
    to < 0.01 px for typical fisheye parameters).

    Returns
    -------
    map1, map2  : np.float32 arrays for cv2.remap
    virtual_K   : 3×3 intrinsic matrix for the undistorted (pinhole) image
    """
    dst_h = dst_h or src_h
    dst_w = dst_w or src_w
    virtual_K = omni_virtual_K(dst_w, dst_h, fov_deg)
    fu_v, fv_v = virtual_K[0, 0], virtual_K[1, 1]
    cu_v, cv_v = virtual_K[0, 2], virtual_K[1, 2]
    _, fu_c, fv_c, cu_c, cv_c = intrinsics

    # Target undistorted normalized coords for every output pixel
    xo, yo = np.meshgrid(np.arange(dst_w, dtype=np.float64),
                         np.arange(dst_h, dtype=np.float64))
    xu_t = (xo - cu_v) / fu_v
    yu_t = (yo - cv_v) / fv_v

    # Initial guess: ignore sphere lift + distortion
    u_in = xu_t * fu_c + cu_c
    v_in = yu_t * fv_c + cv_c

    # Iterative Gauss-Newton inversion of omni_undistort_points
    for _ in range(15):
        pts = np.stack([u_in.ravel(), v_in.ravel()], axis=1)
        undist = omni_undistort_points(pts, intrinsics, dist_coeffs)
        u_in += (xu_t - undist[:, 0].reshape(dst_h, dst_w)) * fu_c
        v_in += (yu_t - undist[:, 1].reshape(dst_h, dst_w)) * fv_c

    return u_in.astype(np.float32), v_in.astype(np.float32), virtual_K


# ===========================================================================
# Pose estimation
# ===========================================================================

_OBJ_CORNERS = None   # cached for current marker_size


def _obj_pts(marker_size):
    """Standard square object-point layout (matches IPPE_SQUARE convention)."""
    global _OBJ_CORNERS
    if _OBJ_CORNERS is None or _OBJ_CORNERS[0, 0] != -marker_size / 2:
        half = marker_size / 2.0
        _OBJ_CORNERS = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0],
        ], dtype=np.float64)
    return _OBJ_CORNERS


def estimate_marker_pose_pinhole(corners_1x4x2, marker_size, K, dist,
                                  apply_arkit_flip=False):
    """
    Standard pinhole PnP.  Returns (rvec, tvec, T_cm  4×4) in OpenCV convention
    unless apply_arkit_flip=True (iPhone / ARKit).
    """
    obj_pts = _obj_pts(marker_size)
    img_pts = corners_1x4x2.reshape(4, 2).astype(np.float64)

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                   flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None, None, None

    R, _ = cv2.Rodrigues(rvec.flatten())
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = tvec.flatten()
    if apply_arkit_flip:
        T = FLIP @ T
    return rvec, tvec, T


def estimate_marker_pose_omni(corners_1x4x2, marker_size,
                               intrinsics, dist_coeffs):
    """
    Pose estimation for omnidirectional camera (Scaramuzza model).

    Undistorts corner pixel coords onto the virtual Z=1 plane, then calls
    solvePnP with unit focal length (K = I scaled to the virtual plane).

    Returns (rvec, tvec, T_cm  4×4) in ROS/OpenCV convention (Z forward).
    """
    raw_pts = corners_1x4x2.reshape(4, 2).astype(np.float64)
    undist  = omni_undistort_points(raw_pts, intrinsics, dist_coeffs)

    # Virtual K: unit focal length, no distortion
    K_virtual = np.eye(3, dtype=np.float64)
    no_dist   = np.zeros(4, dtype=np.float64)

    obj_pts = _obj_pts(marker_size)
    img_pts = undist.astype(np.float64)

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K_virtual, no_dist,
                                   flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None, None, None, float('inf')

    R, _ = cv2.Rodrigues(rvec.flatten())
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = tvec.flatten()

    # Reprojection RMSE in unit-focal (Z=1) normalised space.
    # Good detections typically < 0.01; bad corner localisations >> 0.02.
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K_virtual, no_dist)
    reproj_err = float(np.sqrt(np.mean((proj.reshape(4, 2) - img_pts) ** 2)))
    return rvec, tvec, T, reproj_err


# ===========================================================================
# Image loading helpers (Record3D / iPhone)
# ===========================================================================

def load_jpg(rgbd_dir, idx):
    path = os.path.join(rgbd_dir, f"{idx}.jpg")
    return cv2.imread(path) if os.path.exists(path) else None


def _vio_pose_to_mat(pose_7):
    """Record3D pose [qx,qy,qz,qw, tx,ty,tz] → 4×4 camera-to-world matrix."""
    qx, qy, qz, qw, tx, ty, tz = pose_7
    R = np.array([
        [1 - 2*(qy**2+qz**2),  2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)  ],
        [2*(qx*qy+qz*qw),      1 - 2*(qx**2+qz**2), 2*(qy*qz-qx*qw) ],
        [2*(qx*qz-qy*qw),      2*(qy*qz+qx*qw),   1 - 2*(qx**2+qy**2)],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = [tx, ty, tz]
    return T


# ===========================================================================
# Quadcam image split  (D2SLAM / Arducam combined horizontal tiling)
# ===========================================================================

def split_quadcam_image(img):
    """
    Split the D2SLAM combined quadcam image into four sub-images.

    The combined image is formed by horizontally tiling the four 1280×800
    camera images → combined is 5120×800.  Returns [img0, img1, img2, img3].
    """
    h, w = img.shape[:2]
    n    = 4
    cw   = w // n
    return [img[:, i*cw:(i+1)*cw] for i in range(n)]


# ===========================================================================
# Live debug visualisation helpers
# ===========================================================================

def draw_detection_frame(img, corners, ids, rvecs, tvecs, K, dist,
                          frame_idx, seq_i, n_total, total_obs, marker_size):
    vis = img.copy()
    h, w = vis.shape[:2]
    if ids is not None and len(ids) > 0:
        aruco.drawDetectedMarkers(vis, corners, ids)
        for rvec, tvec in zip(rvecs, tvecs):
            cv2.drawFrameAxes(vis, K, dist, rvec, tvec, marker_size * 0.6)
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 52), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, vis, 0.4, 0, vis)
    n_det = 0 if ids is None else len(ids)
    cv2.putText(vis, f"frame {frame_idx:>6d}  ({seq_i+1}/{n_total})",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 255), 1)
    cv2.putText(vis, f"detected: {n_det} marker(s)   total obs: {total_obs}",
                (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)
    return vis


def draw_thresh_debug(img):
    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, 23, 7)
    return np.hstack([img, cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)])


# ===========================================================================
# Offline batch detection loop  (used by ar_mapper / Node 1)
# ===========================================================================

def detect_markers(frame_indices, meta, rgbd_dir, aruco_dict_id, marker_size,
                   show_window=False, save_dir=None, debug_thresh=False):
    """
    Detect ArUco/AprilTag markers in a Record3D recording.

    Parameters
    ----------
    frame_indices  : list of int  (from _select_frames)
    meta           : dict from metadata JSON
    rgbd_dir       : path to directory containing N.jpg files
    aruco_dict_id  : int  (value from ARUCO_DICTS)
    marker_size    : float  physical side length in metres
    show_window    : bool   show live OpenCV window
    save_dir       : str|None  directory to save annotated frames
    debug_thresh   : bool   show adaptive-threshold side-by-side

    Returns
    -------
    cam_mats     : list of N  4×4 camera-to-world matrices
    observations : list of (seq_idx, marker_id, T_mc  4×4)
    """
    detector, ar_dict, params = make_detector(aruco_dict_id)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    all_poses = meta["poses"]
    # Record3D stores per-frame intrinsics under "perFrameIntrinsicCoeffs".
    # Each entry is [fx, fy, cx, cy].
    _intrinsics_per_frame = meta.get("perFrameIntrinsicCoeffs")
    _K_global = np.array(meta.get("K", []), dtype=np.float64)
    _use_global_K = _K_global.shape == (3, 3)

    cam_mats     = []
    observations = []
    total_obs    = 0
    n_total      = len(frame_indices)

    for seq_i, frame_idx in enumerate(frame_indices):
        T_cw = _vio_pose_to_mat(all_poses[frame_idx])
        cam_mats.append(T_cw)

        img = load_jpg(rgbd_dir, frame_idx)
        if img is None:
            continue

        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)

        # Build 3×3 camera matrix for this frame
        if _intrinsics_per_frame is not None:
            fx, fy, cx, cy = _intrinsics_per_frame[frame_idx]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        elif _use_global_K:
            K = _K_global
        else:
            K = _frame_K(meta, frame_idx)
        dist = np.zeros(4)

        corners_list, ids, _ = raw_detect(gray, detector, ar_dict, params)

        rvecs, tvecs = [], []
        if ids is not None and len(ids) > 0:
            for i, (cid, c1x4) in enumerate(zip(ids.flatten(), corners_list)):
                if not is_valid_marker(c1x4, gray.shape):
                    continue
                rvec, tvec, T_mc = estimate_marker_pose_pinhole(
                    c1x4, marker_size, K, dist, apply_arkit_flip=True)
                if T_mc is None:
                    continue
                observations.append((seq_i, int(cid), T_mc))
                total_obs += 1
                rvecs.append(rvec)
                tvecs.append(tvec)

        if show_window or save_dir:
            vis = draw_detection_frame(
                img, corners_list, ids, rvecs, tvecs, K, dist,
                frame_idx, seq_i, n_total, total_obs, marker_size)
            if debug_thresh:
                vis = draw_thresh_debug(vis)
            if show_window:
                cv2.imshow("ar_mapper – detection", vis)
                if cv2.waitKey(1) == 27:
                    break
            if save_dir:
                cv2.imwrite(os.path.join(save_dir, f"{frame_idx:06d}.jpg"), vis)

        if seq_i % max(1, n_total // 20) == 0:
            print(f"  [{seq_i+1:>5}/{n_total}] frame {frame_idx:>6d}  "
                  f"obs so far: {total_obs}")

    if show_window:
        cv2.destroyAllWindows()

    return cam_mats, observations


def _frame_K(meta, frame_idx):
    """Extract per-frame K from Record3D metadata and return a 3×3 matrix.

    Record3D stores per-frame intrinsics as a flat [fx, fy, cx, cy] list.
    """
    if "intrinsics" in meta and hasattr(meta["intrinsics"], "__len__"):
        intrins = meta["intrinsics"][frame_idx]
        if len(intrins) == 4:
            fx, fy, cx, cy = intrins
            return np.array([
                [fx,  0, cx],
                [ 0, fy, cy],
                [ 0,  0,  1],
            ], dtype=np.float64)
        # Already 3×3 nested list
        return np.array(intrins, dtype=np.float64)
    return np.array(
        meta.get("K", [[500, 0, 320], [0, 500, 240], [0, 0, 1]]),
        dtype=np.float64)


# ===========================================================================
# Diagnostic: try all dictionaries  (used by ar_mapper CLI)
# ===========================================================================

def try_all_dictionaries(frame_indices, meta, rgbd_dir, top_n=5):
    """Probe every supported dictionary and report which detects most markers."""
    results = {}
    for name, dict_id in ARUCO_DICTS.items():
        _, _, params = make_detector(dict_id)
        ar_dict      = aruco.getPredefinedDictionary(dict_id)
        count        = 0
        for frame_idx in frame_indices[:min(50, len(frame_indices))]:
            img = load_jpg(rgbd_dir, frame_idx)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, ids, _ = aruco.detectMarkers(gray, ar_dict, parameters=params)
            if ids is not None:
                count += len(ids)
        results[name] = count

    print("\n  Dictionary probe results (top N):")
    for name, cnt in sorted(results.items(), key=lambda x: -x[1])[:top_n]:
        print(f"    {name:<30}  {cnt:>4} detections")
    print()
