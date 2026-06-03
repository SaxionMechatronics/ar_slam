"""
ar_mapper_node.py — Node 1: offline ArUco/AprilTag mapper.

Reads a Record3D (iPhone) recording, runs the batch pose-graph pipeline,
saves the landmark map to CSV, and publishes RViz2 visualisations.

ROS2 interface
──────────────
Publishers
  ~/marker_map   visualization_msgs/MarkerArray  (latched, static)
  ~/trajectory   visualization_msgs/MarkerArray  (latched, static)
  ~/info         std_msgs/String                  JSON summary

Parameters (loaded from config/ar_mapper.yaml)
  See ar_mapper.yaml for full documentation.
"""
import csv
import json
import os
import sys
import zipfile
from collections import defaultdict

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from ar_slam.detection import (
    ARUCO_DICTS, detect_markers, try_all_dictionaries,
)
from ar_slam.factor_graph import (
    PoseLandmarkGraph, pose3_to_mat, representative_transform,
)
from ar_slam.rviz_markers import (
    build_landmark_map_array, trajectory_marker,
)


# ---------------------------------------------------------------------------
# Helper functions  (mirror of aruco_pose_graph.py helpers)
# ---------------------------------------------------------------------------

def _load_metadata(path):
    with open(path, "r") as f:
        return json.load(f)


def _select_frames(meta, fps_video=60.0, freq_hz=1.0):
    n_total = len(meta["poses"])
    step    = max(1, round(fps_video / freq_hz))
    return list(range(0, n_total, step))


def _collect_marker_world_poses(cam_mats, observations):
    by_marker = defaultdict(list)
    for seq_i, mid, T_mc in observations:
        by_marker[mid].append(cam_mats[seq_i] @ T_mc)
    return {mid: representative_transform(Ts) for mid, Ts in by_marker.items()}


def _shift_to_origin(cam_mats, marker_mat_raw, ref_id=None):
    """Re-express everything relative to the chosen (or lowest-ID) marker pose."""
    if not marker_mat_raw:
        return cam_mats, marker_mat_raw, np.eye(4, dtype=np.float64)
    available = sorted(marker_mat_raw.keys())
    if ref_id is None or ref_id not in marker_mat_raw:
        ref_id = available[0]
    T_ref     = marker_mat_raw[ref_id].copy()
    T_ref_inv = np.linalg.inv(T_ref)
    return (
        [T_ref_inv @ T for T in cam_mats],
        {mid: T_ref_inv @ T for mid, T in marker_mat_raw.items()},
        T_ref,
    )


def _per_marker_positions(cam_mats, observations):
    """Project each observation through given camera poses to get marker world positions."""
    by_marker = defaultdict(list)
    for seq_i, mid, T_mc in observations:
        T_mw = cam_mats[seq_i] @ T_mc
        by_marker[mid].append(T_mw[:3, 3])
    return {mid: np.array(pts) for mid, pts in by_marker.items()}


def compute_sanity_stats(cam_mats_raw, cam_mats_opt, observations):
    """Compare per-marker position consistency before and after optimisation."""
    pos_raw = _per_marker_positions(cam_mats_raw, observations)
    pos_opt = _per_marker_positions(cam_mats_opt, observations)

    mids = sorted(pos_raw.keys())
    mean_raw = {mid: pos_raw[mid].mean(axis=0) for mid in mids}
    mean_opt = {mid: pos_opt[mid].mean(axis=0) for mid in mids}

    dist_var_raw, dist_var_opt = [], []
    for i, a in enumerate(mids):
        for b in mids[i+1:]:
            d_raw = np.linalg.norm(mean_raw[a] - mean_raw[b])
            d_opt = np.linalg.norm(mean_opt[a] - mean_opt[b])
            dist_var_raw.append(d_raw)
            dist_var_opt.append(d_opt)

    stats = []
    for mid in mids:
        s_raw = float(np.linalg.norm(pos_raw[mid].std(axis=0)))
        s_opt = float(np.linalg.norm(pos_opt[mid].std(axis=0)))
        impr  = 100.0 * (s_raw - s_opt) / max(s_raw, 1e-9)
        stats.append(dict(
            marker_id=mid,
            n_obs=len(pos_raw[mid]),
            std_raw=s_raw,
            std_opt=s_opt,
            improvement_pct=impr,
        ))

    print("\n" + "=" * 68)
    print("  Sanity check -- per-marker position consistency")
    print("  (lower std dev = more consistent = better trajectory)")
    print("=" * 68)
    print(f"  {'ID':>4}  {'N':>5}  {'std_raw (m)':>12}  "
          f"{'std_opt (m)':>12}  {'improvement':>12}")
    print("  " + "-" * 58)
    for s in stats:
        flag = "+" if s["improvement_pct"] > 0 else "-"
        print(f"  {s['marker_id']:>4}  {s['n_obs']:>5}  "
              f"{s['std_raw']:>12.4f}  {s['std_opt']:>12.4f}  "
              f"{s['improvement_pct']:>10.1f}%  {flag}")
    avg = np.mean([s["improvement_pct"] for s in stats])
    print(f"\n  Mean improvement: {avg:.1f}%")
    print("=" * 68 + "\n")

    return stats, pos_raw, pos_opt


def _ensure_extracted(recording: str):
    """Accept either a .r3d zip file or an already-extracted directory.

    If *recording* is a .r3d file the archive is extracted once to a sibling
    directory (``<name>_extracted/``) and that directory is reused on
    subsequent runs.  Returns ``(meta_path, rgbd_dir)``.
    """
    if os.path.isdir(recording):
        return (
            os.path.join(recording, "metadata"),
            os.path.join(recording, "rgbd"),
        )

    if not os.path.isfile(recording):
        raise FileNotFoundError(
            f"Recording not found: '{recording}'.  "
            "Set the 'recording' parameter in ar_mapper.yaml to the path of "
            "your .r3d file (place it in the data/ folder of this package).")

    base = recording[:-4] if recording.lower().endswith(".r3d") else recording
    extract_dir = base + "_extracted"

    if not os.path.isdir(extract_dir):
        print(f"  Extracting {recording} -> {extract_dir} ...")
        with zipfile.ZipFile(recording, "r") as zf:
            zf.extractall(extract_dir)
        print("  Extraction complete.")

    return (
        os.path.join(extract_dir, "metadata"),
        os.path.join(extract_dir, "rgbd"),
    )


def _save_marker_csv(marker_mat_after, csv_path):
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["marker_id", "x_m", "y_m", "z_m",
                    "qw", "qx", "qy", "qz"])
        for mid in sorted(marker_mat_after.keys()):
            T   = marker_mat_after[mid]
            pos = T[:3, 3]
            R   = T[:3, :3]
            tr  = R[0,0] + R[1,1] + R[2,2]
            import math
            qw  = 0.5 * math.sqrt(max(0.0, 1 + tr))
            qx  = 0.5 * math.sqrt(max(0.0, 1 + R[0,0]-R[1,1]-R[2,2])) * \
                  math.copysign(1.0, R[2,1]-R[1,2])
            qy  = 0.5 * math.sqrt(max(0.0, 1 - R[0,0]+R[1,1]-R[2,2])) * \
                  math.copysign(1.0, R[0,2]-R[2,0])
            qz  = 0.5 * math.sqrt(max(0.0, 1 - R[0,0]-R[1,1]+R[2,2])) * \
                  math.copysign(1.0, R[1,0]-R[0,1])
            w.writerow([mid,
                        f"{pos[0]:.4f}", f"{pos[1]:.4f}", f"{pos[2]:.4f}",
                        f"{qw:.6f}", f"{qx:.6f}", f"{qy:.6f}", f"{qz:.6f}"])
    print(f"  Saved {len(marker_mat_after)} marker poses -> {csv_path}")


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class ArMapperNode(Node):

    def __init__(self):
        super().__init__("ar_mapper")
        self._declare_params()

        # Latched QoS – new subscribers always receive the last published message
        latched = QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        self._pub_map   = self.create_publisher(
            MarkerArray, "~/marker_map", latched)
        self._pub_traj  = self.create_publisher(
            MarkerArray, "~/trajectory", latched)
        self._pub_info  = self.create_publisher(
            String, "~/info", latched)

        # Run the pipeline once after the node is spinning
        self._one_shot_timer = self.create_timer(0.1, self._run_pipeline_once)
        self._pipeline_done  = False

    # -----------------------------------------------------------------------
    # Parameter declaration
    # -----------------------------------------------------------------------

    def _declare_params(self):
        self.declare_parameter("recording",        "")
        self.declare_parameter("freq_hz",          1.0)
        self.declare_parameter("aruco_dict",       "DICT_APRILTAG_36H11")
        self.declare_parameter("marker_size",      0.15)
        self.declare_parameter("marker_viz_scale", 5.0)
        self.declare_parameter("markers_csv_out",  "markers_optimized.csv")
        self.declare_parameter("frame_id",         "map")
        self.declare_parameter("show_detection",   False)
        self.declare_parameter("save_detections",  "")
        self.declare_parameter("debug_detect",     False)
        self.declare_parameter("try_all_dicts",    False)
        self.declare_parameter("reference_marker_id", -1)
        # Noise sigmas [rot_x, rot_y, rot_z (rad), tx, ty, tz (m)]
        self.declare_parameter("noise.prior",
            [1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3])
        self.declare_parameter("noise.odom",
            [0.035, 0.035, 0.035, 0.10, 0.10, 0.10])
        self.declare_parameter("noise.marker",
            [0.01, 0.01, 0.01, 0.01, 0.01, 0.01])

    def _p(self, name):
        return self.get_parameter(name).value

    # -----------------------------------------------------------------------
    # Pipeline
    # -----------------------------------------------------------------------

    def _run_pipeline_once(self):
        if self._pipeline_done:
            return
        self._pipeline_done = True
        self._one_shot_timer.cancel()   # fire only once

        try:
            self._run()
        except Exception as e:
            self.get_logger().error(f"Pipeline failed: {e}")
            raise

    def _run(self):
        recording = self._p("recording")
        freq     = self._p("freq_hz")
        dict_key = self._p("aruco_dict")
        m_size   = self._p("marker_size")
        m_scale  = self._p("marker_viz_scale")
        csv_out  = self._p("markers_csv_out")
        if not os.path.isabs(csv_out):
            # Resolve relative to the source package's config/ dir.
            # os.path.realpath follows the --symlink-install symlink back to src.
            pkg_root = os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.realpath(__file__))))
            csv_out = os.path.join(pkg_root, "config", csv_out)
        frame_id = self._p("frame_id")

        self.get_logger().info(f"Preparing recording '{recording}' ...")
        meta_path, rgbd_dir = _ensure_extracted(recording)

        self.get_logger().info(f"Loading metadata from '{meta_path}' ...")
        meta = _load_metadata(meta_path)
        self.get_logger().info(
            f"  {len(meta['poses'])} frames @ 60 fps  "
            f"({meta['w']}x{meta['h']})")

        dict_id = ARUCO_DICTS[dict_key]

        if self._p("try_all_dicts"):
            frames = _select_frames(meta, freq_hz=freq)
            try_all_dictionaries(frames, meta, rgbd_dir)
            return

        frames = _select_frames(meta, freq_hz=freq)
        self.get_logger().info(
            f"Sampling at {freq} Hz -> {len(frames)} frames")

        # Step 1: detection
        self.get_logger().info("[1/4] Detecting markers ...")
        cam_mats, observations = detect_markers(
            frames, meta, rgbd_dir, dict_id, m_size,
            show_window  = self._p("show_detection"),
            save_dir     = self._p("save_detections") or None,
            debug_thresh = self._p("debug_detect"),
        )

        if not observations:
            self.get_logger().error(
                "No markers detected.  Check aruco_dict and marker_size.")
            return

        marker_ids = sorted({mid for _, mid, _ in observations})
        self.get_logger().info(
            f"  {len(observations)} observations of markers: {marker_ids}")

        # Step 2: initial marker poses
        self.get_logger().info("[2/4] Computing initial marker poses ...")
        marker_mat_raw  = _collect_marker_world_poses(cam_mats, observations)
        ref_marker_param = int(self._p("reference_marker_id"))
        ref_marker_id = ref_marker_param if ref_marker_param >= 0 else None
        cam_mats, marker_mat_before, T_ref = _shift_to_origin(
            cam_mats, marker_mat_raw, ref_id=ref_marker_id)

        # Step 3: factor-graph optimisation
        self.get_logger().info("[3/4] Factor-graph optimisation ...")
        noise_params = {
            "prior":  self._p("noise.prior"),
            "odom":   self._p("noise.odom"),
            "marker": self._p("noise.marker"),
        }
        graph = PoseLandmarkGraph(noise_params)
        result, n_cams = graph.build_and_optimize(cam_mats, observations)

        import gtsam
        L = gtsam.symbol_shorthand.L
        marker_mat_after = {}
        for mid in marker_ids:
            try:
                marker_mat_after[mid] = pose3_to_mat(result.atPose3(L(mid)))
            except RuntimeError:
                pass

        # Re-express all optimised poses relative to the reference marker so
        # that marker has exactly identity pose (0,0,0 / qw=1) in the CSV.
        actual_ref_id = ref_marker_id if (ref_marker_id is not None and ref_marker_id in marker_mat_after) \
            else (sorted(marker_mat_after.keys())[0] if marker_mat_after else None)
        if actual_ref_id is not None:
            T_ref_opt_inv = np.linalg.inv(marker_mat_after[actual_ref_id])
            marker_mat_after = {mid: T_ref_opt_inv @ T for mid, T in marker_mat_after.items()}
            self.get_logger().info(
                f"Reference marker: ID {actual_ref_id} → origin (0,0,0)")

        cam_pos_opt = np.array([
            pose3_to_mat(result.atPose3(
                gtsam.symbol_shorthand.X(i)))[:3, 3]
            for i in range(n_cams)
        ])
        cam_pos_raw = np.array([T[:3, 3] for T in cam_mats])

        # Sanity check: per-marker consistency before/after
        cam_mats_opt_list = [
            pose3_to_mat(result.atPose3(gtsam.symbol_shorthand.X(i)))
            for i in range(n_cams)
        ]
        compute_sanity_stats(cam_mats, cam_mats_opt_list, observations)

        # Step 4: export
        self.get_logger().info("[4/4] Exporting ...")
        _save_marker_csv(marker_mat_after, csv_out)

        now = self.get_clock().now().to_msg()

        # RViz: landmark quads
        display_size = m_size * m_scale
        ma_map = build_landmark_map_array(
            marker_mat_after, marker_ids, display_size, frame_id, now)

        # Add "before" quads in a separate namespace
        from ar_slam.rviz_markers import (
            marker_quad_markers, COLOR_BEFORE, reset_id_counter,
        )
        for mid in marker_ids:
            if mid in marker_mat_before:
                ma_map.markers.extend(
                    marker_quad_markers(
                        marker_mat_before[mid], mid, display_size,
                        frame_id, now, edge_rgb=COLOR_BEFORE,
                        ns="ar_marker_before"))

        self._pub_map.publish(ma_map)

        # RViz: trajectories
        from ar_slam.rviz_markers import reset_id_counter
        reset_id_counter()
        ma_traj = MarkerArray()
        ma_traj.markers.append(
            trajectory_marker(cam_pos_raw, frame_id, now,
                               rgb=(0.3, 0.5, 1.0), width=0.03, ns="ar_traj_raw"))
        ma_traj.markers.append(
            trajectory_marker(cam_pos_opt, frame_id, now,
                               rgb=(1.0, 0.3, 0.2), width=0.03, ns="ar_traj_opt"))
        self._pub_traj.publish(ma_traj)

        # JSON summary
        info = {
            "markers":    marker_ids,
            "n_frames":   n_cams,
            "csv_out":    csv_out,
            "frame_id":   frame_id,
            "ref_marker": marker_ids[0] if marker_ids else None,
        }
        self._pub_info.publish(String(data=json.dumps(info)))

        self.get_logger().info(
            f"Done.  Mapped {len(marker_mat_after)} markers.  "
            f"CSV -> {csv_out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = ArMapperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
