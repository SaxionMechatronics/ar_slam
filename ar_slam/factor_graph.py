"""
factor_graph.py — GTSAM factor graph definitions for both ar_slam nodes.

Sections
--------
  Shared geometry helpers:
      mat_to_pose3, pose3_to_mat, representative_transform, median_position

  pose_landmark_graph  (Node 1 – offline batch mapper)
      PoseLandmarkGraph  – builds the joint camera+landmark graph and optimises
                          with Levenberg-Marquardt (batch, not real-time).
      build_and_optimize – legacy functional wrapper kept for compatibility.

  pose_graph           (Node 2 – online sliding-window localizer)
      OnlinePoseGraph    – iSAM2-based incremental optimizer.
                          Landmarks are treated as FIXED (known from the map);
                          each detection adds a PriorFactor on the current
                          camera pose and an odometry BetweenFactor chains
                          consecutive poses.  The optimizer publishes the
                          map→odom correction transform.

      SlidingWindowGraph – simpler alternative: keeps the last W keyframe poses
                          in a batch graph, re-solves on every keyframe.
                          Useful when iSAM2 convergence is an issue.

Factor graph (Node 2 – known landmarks):
─────────────────────────────────────────
  Variables:  X(0) … X(n)  camera poses in the MAP frame

  Factors:
    Prior( X(0) )                              anchor first pose
    BetweenFactor( X(i-1), X(i), T_rel )       VIO odometry chain
    PriorFactor ( X(i), T_predicted, σ_marker ) when marker j detected:
                  T_predicted = T_landmark_j  ⊗  T_marker_cam⁻¹
                  (i.e. camera world pose inferred from known landmark)

  map→odom correction after update:
    T_map_odom = T_map_base  ⊗  T_odom_base⁻¹
"""
import logging
import time
from collections import defaultdict

import gtsam
import numpy as np

_log = logging.getLogger(__name__)


# ===========================================================================
# Shared geometry helpers
# ===========================================================================

def mat_to_pose3(T):
    """4×4 numpy array → gtsam.Pose3."""
    return gtsam.Pose3(gtsam.Rot3(T[:3, :3]), T[:3, 3])


def pose3_to_mat(p):
    """gtsam.Pose3 → 4×4 numpy array."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = p.rotation().matrix()
    T[:3,  3] = p.translation()
    return T


def median_position(T_list):
    """Median translation over a list of 4×4 transforms."""
    return np.median([T[:3, 3] for T in T_list], axis=0)


def representative_transform(T_list):
    """Return the transform whose translation is closest to the spatial median."""
    med = median_position(T_list)
    idx = int(np.argmin([np.linalg.norm(T[:3, 3] - med) for T in T_list]))
    return T_list[idx].copy()


class PoseLandmarkGraph:
    """
    Joint SLAM factor graph: camera poses + landmark poses, solved in batch.

    Typical usage::

        graph = PoseLandmarkGraph(noise_params)
        result, n_cams = graph.build_and_optimize(cam_mats, observations)
    """

    def __init__(self, noise_params=None):
        p = noise_params or {}
        self.prior_sig  = np.array(p.get("prior",  [1e-4]*3 + [1e-3]*3))
        self.odom_sig   = np.array(p.get("odom",   [0.035]*3 + [0.10]*3))
        self.marker_sig = np.array(p.get("marker", [0.01]*3  + [0.01]*3))

    def build_and_optimize(self, cam_mats, observations):
        """
        Build and solve the joint pose graph.

        Parameters
        ----------
        cam_mats     : list of N  4×4 camera-to-world matrices
        observations : list of (frame_seq_idx, marker_id, T_mc  4×4)

        Returns
        -------
        result : gtsam.Values
        n_cams : int
        """
        X = gtsam.symbol_shorthand.X
        L = gtsam.symbol_shorthand.L
        n_cams = len(cam_mats)

        prior_noise  = gtsam.noiseModel.Diagonal.Sigmas(self.prior_sig)
        odom_noise   = gtsam.noiseModel.Diagonal.Sigmas(self.odom_sig)
        marker_noise = gtsam.noiseModel.Diagonal.Sigmas(self.marker_sig)

        graph   = gtsam.NonlinearFactorGraph()
        initial = gtsam.Values()

        # Prior on X(0)
        p0 = mat_to_pose3(cam_mats[0])
        graph.add(gtsam.PriorFactorPose3(X(0), p0, prior_noise))
        initial.insert(X(0), p0)

        # Odometry chain
        for i in range(1, n_cams):
            pi    = mat_to_pose3(cam_mats[i])
            T_rel = np.linalg.inv(cam_mats[i - 1]) @ cam_mats[i]
            initial.insert(X(i), pi)
            graph.add(gtsam.BetweenFactorPose3(
                X(i - 1), X(i), mat_to_pose3(T_rel), odom_noise))

        # Marker detection factors
        n_obs = 0
        for seq_i, mid, T_mc in observations:
            lsym = L(mid)
            if not initial.exists(lsym):
                initial.insert(lsym, mat_to_pose3(cam_mats[seq_i] @ T_mc))
            graph.add(gtsam.BetweenFactorPose3(
                X(seq_i), lsym, mat_to_pose3(T_mc), marker_noise))
            n_obs += 1

        n_lm = len({mid for _, mid, _ in observations})
        print(f"  Variables : {n_cams} camera poses  +  {n_lm} landmarks")
        print(f"  Factors   : 1 prior  +  {n_cams-1} odometry  +  {n_obs} detections")

        params = gtsam.LevenbergMarquardtParams()
        params.setVerbosity("ERROR")
        result = gtsam.LevenbergMarquardtOptimizer(graph, initial, params).optimize()

        err_before = graph.error(initial)
        err_after  = graph.error(result)
        print(f"  Error: {err_before:.4f} → {err_after:.4f}  "
              f"({100*(err_before - err_after)/max(err_before, 1e-9):.1f}% reduction)")

        return result, n_cams


# Legacy functional wrapper (kept for ar_mapper backward compatibility)
def build_and_optimize(cam_mats, observations, noise_params=None):
    """Functional wrapper around PoseLandmarkGraph."""
    return PoseLandmarkGraph(noise_params).build_and_optimize(cam_mats, observations)


class OnlinePoseGraph:
    """
    iSAM2-based incremental pose graph for real-time localization.

    Landmarks are FIXED (pre-mapped). Each marker detection provides a
    PriorFactor on the current camera pose.  Odometry adds BetweenFactors.

    Usage::

        graph = OnlinePoseGraph(landmark_map, noise_params)
        graph.initialize(T_init_map)           # called once

        # in odometry callback:
        T_map_cam, T_map_odom = graph.add_odom(T_odom_new)

        # in detection callback:
        T_map_cam, T_map_odom = graph.add_detection(marker_id, T_cam_marker)
    """

    def __init__(self, landmark_map, noise_params=None, T_odom_cam=None):
        """
        Parameters
        ----------
        landmark_map  : dict  {marker_id (int): T_map_marker (4×4)}
        noise_params  : dict  optional, keys: 'prior_odom', 'odom', 'marker'
        T_odom_cam    : 4×4 or None   extrinsic: odom frame → camera frame
                        (e.g. base_link→camera).  Identity if None.
        """
        p = noise_params or {}
        self._landmark_map = {k: mat_to_pose3(v) for k, v in landmark_map.items()}
        self._T_odom_cam   = T_odom_cam if T_odom_cam is not None else np.eye(4)

        # Gauge-only prior anchor: loose enough to not constrain the trajectory.
        self._prior_noise  = gtsam.noiseModel.Diagonal.Sigmas(
            np.array(p.get("prior_odom", [3.14159]*3 + [1000.0]*3)))
        self._odom_noise   = gtsam.noiseModel.Diagonal.Sigmas(
            np.array(p.get("odom", [0.035]*3 + [0.10]*3)))
        _base_marker = gtsam.noiseModel.Diagonal.Sigmas(
            np.array(p.get("marker", [0.5]*3 + [0.04]*3)))
        self._marker_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(1.345), _base_marker)

        # iSAM2 setup
        isam_params = gtsam.ISAM2Params()
        isam_params.setRelinearizeThreshold(0.01)
        isam_params.relinearizeSkip = 10
        self._isam     = gtsam.ISAM2(isam_params)
        self._X        = gtsam.symbol_shorthand.X
        self._next_idx = 0

        # State
        self._T_odom_prev   = None   # last raw odometry 4×4
        self._T_map_current = None   # current optimised pose (4×4, map frame)
        self._T_map_odom    = np.eye(4)  # published correction
        self._estimate      = None   # cached gtsam.Values after last update()

    # -----------------------------------------------------------------------

    def initialize(self, T_init_map, T_odom_init):
        """
        Seed the graph with the initial pose.

        Parameters
        ----------
        T_init_map  : 4×4  initial camera pose in map frame
        T_odom_init : 4×4  corresponding raw odometry pose
        """
        new_factors = gtsam.NonlinearFactorGraph()
        new_values  = gtsam.Values()

        p0 = mat_to_pose3(T_init_map)
        new_factors.add(gtsam.PriorFactorPose3(
            self._X(0), p0, self._prior_noise))
        new_values.insert(self._X(0), p0)

        self._isam.update(new_factors, new_values)
        self._estimate       = self._isam.calculateEstimate()
        self._next_idx       = 1
        self._T_odom_prev    = T_odom_init.copy()
        self._T_map_current  = T_init_map.copy()
        self._T_map_odom     = T_init_map @ np.linalg.inv(T_odom_init)

    # -----------------------------------------------------------------------

    def add_odom(self, T_odom_new):
        """
        Insert an odometry step.

        Parameters
        ----------
        T_odom_new : 4×4  new raw odometry pose (odom frame → base_link)

        Returns
        -------
        T_map_cam   : 4×4  optimised camera pose in map frame
        T_map_odom  : 4×4  map → odom correction transform
        """
        if self._T_odom_prev is None:
            # Not yet initialised — use odometry as initial guess
            self.initialize(T_odom_new, T_odom_new)
            return self._T_map_current.copy(), self._T_map_odom.copy()

        # Relative motion from odometry
        T_rel_odom = np.linalg.inv(self._T_odom_prev) @ T_odom_new
        # Apply camera extrinsics: T_rel_cam = T_odom_cam⁻¹ ⊗ T_rel_odom ⊗ T_odom_cam
        Tc = self._T_odom_cam
        T_rel_cam = np.linalg.inv(Tc) @ T_rel_odom @ Tc

        idx_prev = self._next_idx - 1
        idx_curr = self._next_idx
        self._next_idx += 1

        # _T_map_current is already the optimised estimate at idx_prev —
        # no need for an extra calculateEstimate() call here.
        init_curr = self._T_map_current @ T_rel_cam

        new_factors = gtsam.NonlinearFactorGraph()
        new_values  = gtsam.Values()

        new_factors.add(gtsam.BetweenFactorPose3(
            self._X(idx_prev), self._X(idx_curr),
            mat_to_pose3(T_rel_cam), self._odom_noise))
        new_values.insert(self._X(idx_curr), mat_to_pose3(init_curr))

        _t_upd = time.perf_counter()
        self._isam.update(new_factors, new_values)
        _t_est = time.perf_counter()
        self._estimate       = self._isam.calculateEstimate()  # cache once
        _t_end = time.perf_counter()
        _log.debug(
            "ISAM2_ODOM n=%d  update=%.1fms  calc_estimate=%.1fms",
            self._next_idx,
            (_t_est - _t_upd) * 1e3,
            (_t_end - _t_est) * 1e3,
        )
        self._T_odom_prev    = T_odom_new.copy()
        self._T_map_current  = pose3_to_mat(
            self._estimate.atPose3(self._X(idx_curr)))
        self._T_map_odom     = self._T_map_current @ np.linalg.inv(
            T_odom_new @ self._T_odom_cam)
        return self._T_map_current.copy(), self._T_map_odom.copy()

    @property
    def current_idx(self):
        """Index of the most recently added graph node."""
        return max(0, self._next_idx - 1)

    # -----------------------------------------------------------------------

    def get_pose_at(self, node_idx):
        """
        Return 4×4 optimised camera pose at *node_idx* (clamped to valid
        range).  Use this to reconstruct the map-frame pose at the time an
        image was captured.
        """
        if self._T_map_current is None or self._estimate is None:
            return np.eye(4)
        idx = max(0, min(node_idx, self._next_idx - 1))
        try:
            return pose3_to_mat(self._estimate.atPose3(self._X(idx)))
        except Exception:
            return self._T_map_current.copy()

    # -----------------------------------------------------------------------

    def add_detection(self, marker_id, T_cam_marker):
        """Insert a marker detection factor for the CURRENT pose."""
        return self.add_detection_at(
            marker_id, T_cam_marker, self.current_idx)

    def add_detection_at(self, marker_id, T_cam_marker, node_idx):
        """
        Insert a marker detection factor at the graph node that was current
        when the image was *captured* (not when detection finished).

        Parameters
        ----------
        marker_id    : int
        T_cam_marker : 4×4  marker-to-camera transform
        node_idx     : int  graph node index closest to image timestamp

        Returns
        -------
        T_map_cam  : 4×4  latest optimised camera pose
        T_map_odom : 4×4  map → odom correction
        """
        if marker_id not in self._landmark_map:
            return self._T_map_current, self._T_map_odom

        T_map_marker = pose3_to_mat(self._landmark_map[marker_id])
        T_predicted  = T_map_marker @ np.linalg.inv(T_cam_marker)

        # Clamp: node_idx may be slightly stale if the graph advanced
        idx = max(0, min(node_idx, self._next_idx - 1))

        new_factors = gtsam.NonlinearFactorGraph()
        new_factors.add(gtsam.PriorFactorPose3(
            self._X(idx), mat_to_pose3(T_predicted), self._marker_noise))

        _t_upd = time.perf_counter()
        self._isam.update(new_factors, gtsam.Values())
        _t_est = time.perf_counter()
        self._estimate = self._isam.calculateEstimate()  # cache once
        _t_end = time.perf_counter()
        _log.debug(
            "ISAM2_DET  n=%d  update=%.1fms  calc_estimate=%.1fms  marker=%d",
            self._next_idx,
            (_t_est - _t_upd) * 1e3,
            (_t_end - _t_est) * 1e3,
            marker_id,
        )
        # Always report the *latest* node as the current estimate
        latest = self._next_idx - 1
        self._T_map_current = pose3_to_mat(
            self._estimate.atPose3(self._X(latest)))
        if self._T_odom_prev is not None:
            self._T_map_odom = self._T_map_current @ np.linalg.inv(
                self._T_odom_prev @ self._T_odom_cam)
        return self._T_map_current.copy(), self._T_map_odom.copy()

    # -----------------------------------------------------------------------

    def get_full_trajectory(self):
        """Return list of 4×4 optimised poses for all stored indices."""
        estimate = self._estimate  # use cached result, no new calculateEstimate() call
        if estimate is None:
            return []
        result   = []
        for i in range(self._next_idx):
            try:
                result.append(pose3_to_mat(estimate.atPose3(self._X(i))))
            except Exception:
                break
        return result


# ---------------------------------------------------------------------------

class SlidingWindowGraph:
    """
    Simpler alternative to OnlinePoseGraph:  keep the last ``window_size``
    keyframe poses in a batch factor graph and re-solve on every keyframe.

    Lower accuracy than iSAM2 but has a bounded, predictable graph size.
    """

    def __init__(self, landmark_map, noise_params=None,
                 window_size=20, T_odom_cam=None):
        p = noise_params or {}
        self._lm_map       = {k: mat_to_pose3(v) for k, v in landmark_map.items()}
        self._T_odom_cam   = T_odom_cam if T_odom_cam is not None else np.eye(4)
        self._window       = window_size

        self._prior_noise  = gtsam.noiseModel.Diagonal.Sigmas(
            np.array(p.get("prior_odom", [1e-4]*3 + [1e-3]*3)))
        self._odom_noise   = gtsam.noiseModel.Diagonal.Sigmas(
            np.array(p.get("odom", [0.035]*3 + [0.10]*3)))
        _base_marker = gtsam.noiseModel.Diagonal.Sigmas(
            np.array(p.get("marker", [0.5]*3 + [0.04]*3)))
        self._marker_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(1.345), _base_marker)

        self._X             = gtsam.symbol_shorthand.X
        self._poses         = []   # list of 4×4, raw odom-based
        self._detections    = []   # list of (win_idx, mid, T_cam_marker)
        self._T_map_current = np.eye(4)
        self._T_map_odom    = np.eye(4)
        self._T_odom_prev   = None

    def add_odom(self, T_odom_new):
        """Add a new odometry pose and trigger re-optimisation."""
        Tc = self._T_odom_cam
        if self._T_odom_prev is None:
            T_cam = np.linalg.inv(Tc) @ T_odom_new @ Tc
        else:
            T_rel_odom = np.linalg.inv(self._T_odom_prev) @ T_odom_new
            T_rel_cam  = np.linalg.inv(Tc) @ T_rel_odom @ Tc
            last_cam   = self._poses[-1] if self._poses else np.eye(4)
            T_cam      = last_cam @ T_rel_cam

        self._T_odom_prev = T_odom_new.copy()
        self._poses.append(T_cam)
        self._T_map_current, self._T_map_odom = self._solve(T_odom_new)
        return self._T_map_current.copy(), self._T_map_odom.copy()

    @property
    def current_idx(self):
        """Absolute index of the most recently added pose."""
        return max(0, len(self._poses) - 1)

    def get_pose_at(self, node_idx):
        """Return 4×4 raw-odometry pose at absolute *node_idx* (clamped)."""
        if not self._poses:
            return np.eye(4)
        idx = max(0, min(node_idx, len(self._poses) - 1))
        return self._poses[idx].copy()

    def add_detection(self, marker_id, T_cam_marker):
        """Attach a detection to the most recent pose slot, then re-solve."""
        return self.add_detection_at(
            marker_id, T_cam_marker, self.current_idx)

    def add_detection_at(self, marker_id, T_cam_marker, node_idx):
        """Attach a detection to the pose at *node_idx*, then re-solve."""
        if not self._poses:
            return self._T_map_current, self._T_map_odom
        idx = max(0, min(node_idx, len(self._poses) - 1))
        self._detections.append((idx, marker_id, T_cam_marker))
        self._T_map_current, self._T_map_odom = self._solve(self._T_odom_prev)
        return self._T_map_current.copy(), self._T_map_odom.copy()

    # -----------------------------------------------------------------------

    def _solve(self, T_odom_now):
        """Build and solve the current window graph, return corrected poses."""
        # Keep only the last window poses
        win_poses = self._poses[-self._window:]
        n = len(win_poses)
        if n == 0:
            return np.eye(4), np.eye(4)

        # Prune detections to current window
        offset = max(0, len(self._poses) - self._window)
        win_dets = [(wi - offset, mid, T_cm)
                    for (wi, mid, T_cm) in self._detections
                    if 0 <= wi - offset < n]
        # Keep only recent detections
        self._detections = [d for d in self._detections
                            if d[0] >= len(self._poses) - self._window]

        graph   = gtsam.NonlinearFactorGraph()
        initial = gtsam.Values()

        p0 = mat_to_pose3(win_poses[0])
        graph.add(gtsam.PriorFactorPose3(self._X(0), p0, self._prior_noise))
        initial.insert(self._X(0), p0)

        for i in range(1, n):
            T_rel = np.linalg.inv(win_poses[i-1]) @ win_poses[i]
            pi    = mat_to_pose3(win_poses[i])
            initial.insert(self._X(i), pi)
            graph.add(gtsam.BetweenFactorPose3(
                self._X(i-1), self._X(i), mat_to_pose3(T_rel), self._odom_noise))

        for wi, mid, T_cm in win_dets:
            if mid not in self._lm_map:
                continue
            T_map_lm   = pose3_to_mat(self._lm_map[mid])
            T_predicted = T_map_lm @ np.linalg.inv(T_cm)
            graph.add(gtsam.PriorFactorPose3(
                self._X(wi), mat_to_pose3(T_predicted), self._marker_noise))

        params = gtsam.LevenbergMarquardtParams()
        params.setVerbosity("SILENT")
        try:
            result = gtsam.LevenbergMarquardtOptimizer(
                graph, initial, params).optimize()
        except Exception:
            return self._T_map_current, self._T_map_odom

        T_map_last = pose3_to_mat(result.atPose3(self._X(n - 1)))
        Tc = self._T_odom_cam
        T_map_odom = T_map_last @ np.linalg.inv(T_odom_now @ Tc) \
                     if T_odom_now is not None else np.eye(4)
        return T_map_last, T_map_odom

    def get_full_trajectory(self):
        return list(self._poses)
