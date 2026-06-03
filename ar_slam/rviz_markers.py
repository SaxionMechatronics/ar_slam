"""
rviz_markers.py — helpers to build visualization_msgs/MarkerArray objects
for both ar_slam nodes.

Marker types used
-----------------
  TRIANGLE_LIST  – marker quad face (coloured, not textured)
  LINE_STRIP     – marker border + trajectory
  ARROW          – X/Y/Z axes
  TEXT_VIEW_FACING – marker ID labels
  LINE_LIST      – detection cone (camera centre → 4 marker corners)

All poses are given as 4×4 numpy matrices in the caller's coordinate frame.
"""
import math

import numpy as np
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _pt(xyz):
    p = Point()
    p.x, p.y, p.z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    return p


def _color(r, g, b, a=1.0):
    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


def _mat_to_pose_msg(T):
    """4×4 numpy → geometry_msgs/Pose."""
    R = T[:3, :3]
    t = T[:3, 3]

    # Rotation matrix → quaternion
    tr  = R[0, 0] + R[1, 1] + R[2, 2]
    qw  = 0.5 * math.sqrt(max(0.0, 1 + tr))
    qx  = 0.5 * math.sqrt(max(0.0, 1 + R[0,0] - R[1,1] - R[2,2])) * \
          math.copysign(1.0, R[2,1] - R[1,2])
    qy  = 0.5 * math.sqrt(max(0.0, 1 - R[0,0] + R[1,1] - R[2,2])) * \
          math.copysign(1.0, R[0,2] - R[2,0])
    qz  = 0.5 * math.sqrt(max(0.0, 1 - R[0,0] - R[1,1] + R[2,2])) * \
          math.copysign(1.0, R[1,0] - R[0,1])
    norm = math.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    if norm < 1e-9:
        qw = 1.0; qx = qy = qz = 0.0
    else:
        qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm

    pose = Pose()
    pose.position.x = float(t[0])
    pose.position.y = float(t[1])
    pose.position.z = float(t[2])
    pose.orientation = Quaternion(x=qx, y=qy, z=qz, w=qw)
    return pose


_MARKER_ID_COUNTER = 0


def _next_id():
    global _MARKER_ID_COUNTER
    _MARKER_ID_COUNTER += 1
    return _MARKER_ID_COUNTER


def reset_id_counter():
    """Call before rebuilding the full MarkerArray to reuse IDs."""
    global _MARKER_ID_COUNTER
    _MARKER_ID_COUNTER = 0


# ---------------------------------------------------------------------------
# Marker quad helpers
# ---------------------------------------------------------------------------

# Edge colours (R,G,B) for before/after optimisation and live detections
COLOR_BEFORE = (0.9, 0.8, 0.0)   # yellow  – raw trajectory markers
COLOR_AFTER  = (0.1, 0.9, 0.2)   # green   – optimised markers
COLOR_LIVE   = (0.2, 0.6, 1.0)   # blue    – live online detections


def marker_quad_markers(T_mw, marker_id, display_size, frame_id, stamp,
                         edge_rgb=COLOR_AFTER, alpha=0.85,
                         ns="ar_marker_quad"):
    """
    Build a list of Marker messages for one ArUco marker:
      – coloured quad face  (TRIANGLE_LIST)
      – border edge         (LINE_STRIP)
      – X/Y/Z axes          (ARROW × 3)
      – ID text label       (TEXT_VIEW_FACING)

    Parameters
    ----------
    T_mw         : 4×4 marker-to-world transform
    marker_id    : int
    display_size : float  visualisation side length (exaggerated)
    frame_id     : str
    stamp        : rclpy time stamp
    edge_rgb     : (r, g, b) tuple
    alpha        : float  quad opacity
    ns           : str    RViz namespace
    """
    half = display_size / 2.0
    # 4 corners in marker-local frame (Z=0 face)
    c_local = np.array([
        [-half,  half, 0],
        [ half,  half, 0],
        [ half, -half, 0],
        [-half, -half, 0],
    ], dtype=np.float64)
    c_world = (T_mw[:3, :3] @ c_local.T).T + T_mw[:3, 3]

    msgs = []
    r, g, b = edge_rgb

    # ── Quad face (two triangles) ─────────────────────────────────────────
    face = Marker()
    face.header.frame_id = frame_id
    face.header.stamp    = stamp
    face.ns              = ns
    face.id              = _next_id()
    face.type            = Marker.TRIANGLE_LIST
    face.action          = Marker.ADD
    face.scale           = Vector3(x=1.0, y=1.0, z=1.0)
    face.color           = _color(r * 0.7, g * 0.7, b * 0.7, alpha * 0.6)
    for idx in [0, 1, 2, 0, 2, 3]:
        face.points.append(_pt(c_world[idx]))
        face.colors.append(face.color)
    msgs.append(face)

    # ── Border ────────────────────────────────────────────────────────────
    border = Marker()
    border.header.frame_id = frame_id
    border.header.stamp    = stamp
    border.ns              = ns
    border.id              = _next_id()
    border.type            = Marker.LINE_STRIP
    border.action          = Marker.ADD
    border.scale.x         = display_size * 0.03
    border.color           = _color(r, g, b, 1.0)
    for i in [0, 1, 2, 3, 0]:
        border.points.append(_pt(c_world[i]))
    msgs.append(border)

    # ── X / Y / Z axes ────────────────────────────────────────────────────
    center  = T_mw[:3, 3]
    ax_len  = display_size * 0.55
    ax_cols = [(1.0, 0.1, 0.1), (0.1, 1.0, 0.1), (0.1, 0.1, 1.0)]
    for axis_i, col in enumerate(ax_cols):
        tip = center + T_mw[:3, axis_i] * ax_len
        ax  = Marker()
        ax.header.frame_id = frame_id
        ax.header.stamp    = stamp
        ax.ns              = ns
        ax.id              = _next_id()
        ax.type            = Marker.ARROW
        ax.action          = Marker.ADD
        ax.points          = [_pt(center), _pt(tip)]
        ax.scale           = Vector3(x=display_size*0.02,
                                     y=display_size*0.04,
                                     z=display_size*0.05)
        ax.color           = _color(*col, 1.0)
        msgs.append(ax)

    # ── ID label ──────────────────────────────────────────────────────────
    label_pos = center + T_mw[:3, 1] * (display_size * 0.75)
    lbl       = Marker()
    lbl.header.frame_id = frame_id
    lbl.header.stamp    = stamp
    lbl.ns              = ns
    lbl.id              = _next_id()
    lbl.type            = Marker.TEXT_VIEW_FACING
    lbl.action          = Marker.ADD
    lbl.pose.position   = _pt(label_pos)
    lbl.scale.z         = display_size * 0.20
    lbl.color           = _color(r, g, b, 1.0)
    lbl.text            = f"M{marker_id}"
    msgs.append(lbl)

    return msgs


# ---------------------------------------------------------------------------
# Detection cone  (camera centre → marker corners)
# ---------------------------------------------------------------------------

def detection_cone_marker(cam_pos, corner_world_pts, frame_id, stamp,
                            line_rgb=(0.8, 0.5, 0.0), alpha=0.5,
                            ns="ar_detection_cone"):
    """
    Wireframe pyramid connecting the camera centre to the 4 corners of a
    detected marker.  Uses LINE_LIST (pairs of points).

    Parameters
    ----------
    cam_pos           : (3,) array  camera position in world frame
    corner_world_pts  : (4,3) array marker corners in world frame
    frame_id          : str
    stamp             : rclpy stamp
    """
    cone = Marker()
    cone.header.frame_id = frame_id
    cone.header.stamp    = stamp
    cone.ns              = ns
    cone.id              = _next_id()
    cone.type            = Marker.LINE_LIST
    cone.action          = Marker.ADD
    cone.scale.x         = 0.005    # line width (m)
    cone.color           = _color(*line_rgb, alpha)

    # 4 edges from cam centre to each corner
    for c in corner_world_pts:
        cone.points.append(_pt(cam_pos))
        cone.points.append(_pt(c))

    # 4 edges of the marker border (closing the pyramid base)
    n = len(corner_world_pts)
    for i in range(n):
        cone.points.append(_pt(corner_world_pts[i]))
        cone.points.append(_pt(corner_world_pts[(i + 1) % n]))

    return cone


# ---------------------------------------------------------------------------
# Trajectory  (LINE_STRIP)
# ---------------------------------------------------------------------------

def trajectory_marker(positions, frame_id, stamp,
                       rgb=(0.2, 0.4, 1.0), alpha=0.8, width=0.01,
                       ns="ar_trajectory"):
    """
    Build a LINE_STRIP marker for a list of 3-D positions.

    Parameters
    ----------
    positions : iterable of (3,) arrays
    """
    traj = Marker()
    traj.header.frame_id = frame_id
    traj.header.stamp    = stamp
    traj.ns              = ns
    traj.id              = _next_id()
    traj.type            = Marker.LINE_STRIP
    traj.action          = Marker.ADD
    traj.scale.x         = width
    traj.color           = _color(*rgb, alpha)
    for p in positions:
        traj.points.append(_pt(p))
    return traj


# ---------------------------------------------------------------------------
# Delete-all helper
# ---------------------------------------------------------------------------

def delete_all_marker(frame_id, stamp, ns=""):
    """Return a Marker with action=DELETEALL to clear a namespace."""
    m = Marker()
    m.header.frame_id = frame_id
    m.header.stamp    = stamp
    m.ns              = ns
    m.action          = Marker.DELETEALL
    return m


# ---------------------------------------------------------------------------
# High-level helpers used by the ROS2 nodes
# ---------------------------------------------------------------------------

def build_landmark_map_array(marker_mat_after, marker_ids, display_size,
                              frame_id, stamp, edge_rgb=COLOR_AFTER):
    """
    Build a MarkerArray for all known landmarks (used by both nodes on startup).
    """
    reset_id_counter()
    ma = MarkerArray()
    for mid in marker_ids:
        if mid not in marker_mat_after:
            continue
        msgs = marker_quad_markers(
            marker_mat_after[mid], mid, display_size,
            frame_id, stamp, edge_rgb=edge_rgb)
        ma.markers.extend(msgs)
    return ma


def build_detection_event_markers(cam_pos, T_mw, corner_world_pts,
                                   marker_id, display_size,
                                   frame_id, stamp):
    """
    Build the per-detection visualisation: quad + cone.
    Returns a list of Marker messages.
    """
    msgs = marker_quad_markers(
        T_mw, marker_id, display_size, frame_id, stamp,
        edge_rgb=COLOR_LIVE, alpha=0.5, ns="ar_detection")
    msgs.append(detection_cone_marker(
        cam_pos, corner_world_pts, frame_id, stamp,
        ns="ar_detection_cone"))
    return msgs
