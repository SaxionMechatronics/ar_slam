#!/usr/bin/env python3
"""
measure_marker_size.py
======================
Estimate the physical side length of printed ArUco/AprilTag markers by
back-projecting their detected corners through the iPhone LiDAR depth maps
from a Record3D (.r3d) recording.

Usage
-----
    python3 measure_marker_size.py /path/to/recording.r3d
    python3 measure_marker_size.py /path/to/recording.r3d --dict DICT_APRILTAG_36H11
    python3 measure_marker_size.py /path/to/recording.r3d --freq 2.0 --ids 0 3 5
    python3 measure_marker_size.py /path/to/recording_extracted/   # already extracted dir

Outputs a per-marker and overall size estimate in metres.

Requirements: numpy, opencv-python, lzfse
    pip install lzfse
"""

import argparse
import json
import os
import sys
import zipfile
from collections import defaultdict

import cv2
import cv2.aruco as aruco
import numpy as np

try:
    import lzfse
except ImportError:
    sys.exit("ERROR: lzfse not installed.  Run:  pip install lzfse")


# ---------------------------------------------------------------------------
# Dictionary map (mirror of detection.py)
# ---------------------------------------------------------------------------
ARUCO_DICTS = {
    "DICT_APRILTAG_36H11": aruco.DICT_APRILTAG_36H11,
    "DICT_APRILTAG_25H9":  aruco.DICT_APRILTAG_25H9,
    "DICT_APRILTAG_16H5":  aruco.DICT_APRILTAG_16H5,
    "DICT_APRILTAG_36H10": aruco.DICT_APRILTAG_36H10,
    "DICT_4X4_50":         aruco.DICT_4X4_50,
    "DICT_4X4_100":        aruco.DICT_4X4_100,
    "DICT_5X5_100":        aruco.DICT_5X5_100,
    "DICT_6X6_100":        aruco.DICT_6X6_100,
    "DICT_ARUCO_ORIGINAL": aruco.DICT_ARUCO_ORIGINAL,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def ensure_extracted(recording: str):
    """Accept .r3d zip or already-extracted directory. Returns (meta_path, rgbd_dir)."""
    if os.path.isdir(recording):
        return os.path.join(recording, "metadata"), os.path.join(recording, "rgbd")
    if not os.path.isfile(recording):
        sys.exit(f"ERROR: not found: {recording}")
    base = recording[:-4] if recording.lower().endswith(".r3d") else recording
    extract_dir = base + "_extracted"
    if not os.path.isdir(extract_dir):
        print(f"Extracting {recording} ...")
        with zipfile.ZipFile(recording, "r") as zf:
            zf.extractall(extract_dir)
    return os.path.join(extract_dir, "metadata"), os.path.join(extract_dir, "rgbd")


def load_metadata(path):
    with open(path, "r") as f:
        return json.load(f)


def load_depth(rgbd_dir, idx, dh, dw):
    """Load one LZFSE-compressed float32 depth map → (dh, dw) array in metres."""
    path = os.path.join(rgbd_dir, f"{idx}.depth")
    if not os.path.exists(path):
        return None
    raw = open(path, "rb").read()
    dec = lzfse.decompress(raw)
    return np.frombuffer(dec, dtype=np.float32).reshape(dh, dw)


def load_jpg(rgbd_dir, idx):
    path = os.path.join(rgbd_dir, f"{idx}.jpg")
    return cv2.imread(path) if os.path.exists(path) else None


def frame_K(meta, frame_idx):
    """Return 3×3 intrinsics matrix for this frame."""
    per_frame = meta.get("perFrameIntrinsicCoeffs")
    if per_frame is not None:
        fx, fy, cx, cy = per_frame[frame_idx]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    # Fall back to global K stored column-major: [fx,0,0, 0,fy,0, cx,cy,1]
    k = meta["K"]
    return np.array([[k[0], k[1], k[6]],
                     [k[3], k[4], k[7]],
                     [k[2], k[5], k[8]]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Depth sampling helpers
# ---------------------------------------------------------------------------

def sample_depth_patch(depth_map, du, dv, radius=2):
    """Median depth in a small patch around (du, dv). Returns NaN if out-of-range."""
    dh, dw = depth_map.shape
    r = radius
    y0, y1 = max(0, dv - r), min(dh, dv + r + 1)
    x0, x1 = max(0, du - r), min(dw, du + r + 1)
    patch = depth_map[y0:y1, x0:x1]
    valid = patch[patch > 0.1]          # reject invalid/zero readings
    if valid.size == 0:
        return float("nan")
    return float(np.median(valid))


def corners_to_3d(corners_2d, depth_map, K, img_h, img_w):
    """
    Back-project four 2-D corner pixels to 3-D using LiDAR depth.

    corners_2d : (4, 2) float array in image pixels (x=col, y=row)
    Returns (4, 3) array, or None if any corner has invalid depth.
    """
    dh, dw = depth_map.shape
    sx = dw / img_w
    sy = dh / img_h
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    pts3d = []
    for u, v in corners_2d:
        du = int(np.clip(round(u * sx), 0, dw - 1))
        dv = int(np.clip(round(v * sy), 0, dh - 1))
        z = sample_depth_patch(depth_map, du, dv, radius=3)
        if np.isnan(z) or z < 0.05:
            return None
        pts3d.append([(u - cx) * z / fx,
                      (v - cy) * z / fy,
                      z])
    return np.array(pts3d, dtype=np.float64)


def quad_side_lengths(pts3d):
    """Return the 4 side lengths of a 3-D quadrilateral (corners in order)."""
    return [np.linalg.norm(pts3d[i] - pts3d[(i + 1) % 4]) for i in range(4)]


# ---------------------------------------------------------------------------
# Main measurement loop
# ---------------------------------------------------------------------------

def measure(recording, dict_key, freq_hz, filter_ids, min_obs, show):
    meta_path, rgbd_dir = ensure_extracted(recording)
    meta = load_metadata(meta_path)

    w, h   = meta["w"], meta["h"]
    dw, dh = meta["dw"], meta["dh"]
    n_frames = len(meta["poses"])
    fps      = meta.get("fps", 60.0)

    print(f"Recording : {recording}")
    print(f"Frames    : {n_frames}  @  {fps} fps")
    print(f"Image     : {w}×{h}   Depth: {dw}×{dh}")

    step = max(1, round(fps / freq_hz))
    frame_indices = list(range(0, n_frames, step))
    print(f"Sampling  : every {step} frames → {len(frame_indices)} frames\n")

    dict_id  = ARUCO_DICTS[dict_key]
    ar_dict  = aruco.getPredefinedDictionary(dict_id)
    if hasattr(aruco, "DetectorParameters"):
        params = aruco.DetectorParameters()
    else:
        params = aruco.DetectorParameters_create()
    params.cornerRefinementMethod        = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize       = 5
    params.minMarkerPerimeterRate        = 0.02   # tolerant for far markers
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(ar_dict, params)
    else:
        detector = None

    # per-marker list of all measured side-length estimates (metres)
    sizes_by_id = defaultdict(list)
    n_total = len(frame_indices)

    for seq_i, frame_idx in enumerate(frame_indices):
        img = load_jpg(rgbd_dir, frame_idx)
        if img is None:
            continue
        depth = load_depth(rgbd_dir, frame_idx, dh, dw)
        if depth is None:
            continue

        img_h, img_w = img.shape[:2]
        K = frame_K(meta, frame_idx)
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)

        if detector is not None:
            corners_list, ids, _ = detector.detectMarkers(gray)
        else:
            corners_list, ids, _ = aruco.detectMarkers(gray, ar_dict, parameters=params)

        if ids is None or len(ids) == 0:
            continue

        for cid, c1x4 in zip(ids.flatten(), corners_list):
            if filter_ids and int(cid) not in filter_ids:
                continue

            corners_2d = c1x4.reshape(4, 2)   # (4,2) x,y in pixels
            pts3d = corners_to_3d(corners_2d, depth, K, img_h, img_w)
            if pts3d is None:
                continue

            sides = quad_side_lengths(pts3d)

            # Sanity check: reject wildly non-square detections
            # (depth noise or bad detection at grazing angle)
            mn, mx = min(sides), max(sides)
            if mx / max(mn, 1e-6) > 2.0:
                continue
            # Reject if any side is physically unreasonable (< 1 cm or > 1 m)
            if mn < 0.01 or mx > 1.0:
                continue

            sizes_by_id[int(cid)].extend(sides)

        if seq_i % max(1, n_total // 20) == 0:
            total_meas = sum(len(v) for v in sizes_by_id.values())
            print(f"  [{seq_i+1:>5}/{n_total}] frame {frame_idx:>6d}   "
                  f"measurements so far: {total_meas}")

        if show and ids is not None and len(ids) > 0:
            vis = img.copy()
            aruco.drawDetectedMarkers(vis, corners_list, ids)
            cv2.imshow("measure_marker_size", cv2.resize(vis, (720, 960) if img_w < img_h else (960, 720)))
            if cv2.waitKey(1) == 27:
                break

    if show:
        cv2.destroyAllWindows()

    # ---------------------------------------------------------------------------
    # Report
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  MARKER SIZE ESTIMATE  (from LiDAR depth back-projection)")
    print("=" * 60)

    all_sizes = []
    for mid in sorted(sizes_by_id.keys()):
        vals = np.array(sizes_by_id[mid])
        if len(vals) < min_obs:
            print(f"  ID {mid:>3}:  only {len(vals)} measurements — skipping "
                  f"(need ≥{min_obs})")
            continue
        # Reject outliers: keep within 2 std-devs of median
        med = np.median(vals)
        std = np.std(vals)
        inliers = vals[np.abs(vals - med) < 2.0 * std]
        mean_s = float(np.mean(inliers))
        std_s  = float(np.std(inliers))
        print(f"  ID {mid:>3}:  {mean_s*100:.1f} cm  ±{std_s*100:.1f} cm"
              f"   (n_sides={len(inliers)}, n_det≈{len(inliers)//4})")
        all_sizes.extend(inliers.tolist())

    if all_sizes:
        all_arr = np.array(all_sizes)
        med_all = np.median(all_arr)
        std_all = np.std(all_arr)
        inl = all_arr[np.abs(all_arr - med_all) < 2.0 * std_all]
        print("-" * 60)
        print(f"  OVERALL:  {np.mean(inl)*100:.2f} cm  ±{np.std(inl)*100:.2f} cm"
              f"   (n_sides={len(inl)})")
        print(f"  → Set  marker_size: {np.mean(inl):.4f}  in ar_mapper.yaml")
    else:
        print("  No valid measurements collected.")
        print("  Tips: try a different --dict, lower --freq, or check --ids")

    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording",
                   help=".r3d file or already-extracted directory")
    p.add_argument("--dict", default="DICT_APRILTAG_25H9",
                   choices=list(ARUCO_DICTS.keys()),
                   help="ArUco/AprilTag dictionary (default: DICT_APRILTAG_25H9)")
    p.add_argument("--freq", type=float, default=2.0,
                   help="Sampling rate in Hz (default: 2.0 — trade-off speed vs coverage)")
    p.add_argument("--ids", type=int, nargs="*", default=[],
                   help="Only measure these marker IDs (default: all)")
    p.add_argument("--min-obs", type=int, default=8,
                   help="Minimum side-measurements per marker to report (default: 8)")
    p.add_argument("--show", action="store_true",
                   help="Show live OpenCV detection window (press Esc to stop)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dict not in ARUCO_DICTS:
        sys.exit(f"Unknown dictionary '{args.dict}'.  Choices: {list(ARUCO_DICTS.keys())}")
    measure(
        recording  = args.recording,
        dict_key   = args.dict,
        freq_hz    = args.freq,
        filter_ids = set(args.ids) if args.ids else None,
        min_obs    = args.min_obs,
        show       = args.show,
    )
