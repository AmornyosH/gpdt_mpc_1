"""Pipe-frame label math (DATA_COLLECTION.md §4.3). Pure numpy, no ROS.

Frames:
  `world`  - the network graph frame. In gpdt sim data the recorded "odom" pose is ground truth in this
             frame, so `world` == `odom` there.
  `pipe_t` - pipe frame frozen at time t: origin c0 (a centreline point, `world`), unit axis a along the
             pipe in the direction of travel, normal n = (-a_y, a_x) (left positive).
             For a pose p: s = (p - c0)·a - s0, d = (p - c0)·n, psi = wrap(yaw - atan2(a_y, a_x)),
             with s0 = (p_t - c0)·a so that s = 0 at the robot's position at t.
The straight frozen frame matches DATA_COLLECTION.md's reference make_label and is exactly invertible
(label_to_world), so pipe_to_base at inference only needs (c0, a) from the lidar fit.
"""
from __future__ import annotations

import numpy as np


def wrap_angle(a):
    """Wrap to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def nearest_on_segments(points: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Nearest point on a set of segments, for each query point. All in one frame (`world`).

    points (P, 2), a (S, 2), b (S, 2) segment ends.
    Returns q (P, 2) nearest points, tangent (P, 2) unit a->b direction of the chosen segment,
    seg (P,) segment index, dist (P,) distance.
    """
    ab = b - a                                                          # (S, 2)
    L2 = (ab ** 2).sum(-1)
    ok = L2 > 0
    a, ab, L2 = a[ok], ab[ok], L2[ok]
    idx = np.flatnonzero(ok)
    rel = points[:, None, :] - a[None]                                  # (P, S, 2)
    u = np.clip((rel * ab[None]).sum(-1) / L2[None], 0.0, 1.0)          # (P, S)
    q = a[None] + u[..., None] * ab[None]                               # (P, S, 2)
    dist = np.linalg.norm(points[:, None, :] - q, axis=-1)              # (P, S)
    j = dist.argmin(1)
    r = np.arange(len(points))
    tangent = ab[j] / np.sqrt(L2[j])[:, None]
    return q[r, j], tangent, idx[j], dist[r, j]


def polyline_segments(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) polyline -> segment ends a (N-1, 2), b (N-1, 2), in polyline order."""
    return poly[:-1], poly[1:]


def make_label(future: np.ndarray, pose_t: np.ndarray, c0: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Future poses -> pipe-frame label.

    future (H, 3) [x, y, yaw] in `world`; pose_t (3,) robot pose at t in `world`;
    c0 (2,), axis (2,) unit: pipe frame at t in `world`.
    Returns (H, 3) [s, d, psi] in `pipe_t`. psi_1 is wrapped to [-pi, pi); later steps are unwrapped
    along the horizon so a turn through +-pi stays continuous (no 2*pi jumps inside one label).
    """
    normal = np.array([-axis[1], axis[0]])
    axis_yaw = np.arctan2(axis[1], axis[0])
    s0 = (pose_t[:2] - c0) @ axis
    rel = future[:, :2] - c0
    psi = np.unwrap(wrap_angle(future[:, 2] - axis_yaw))
    return np.stack([rel @ axis - s0, rel @ normal, psi], axis=-1)


def label_to_world(tau: np.ndarray, pose_t: np.ndarray, c0: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Inverse of make_label: (..., 3) [s, d, psi] in `pipe_t` -> (..., 3) [x, y, yaw] in `world`."""
    normal = np.array([-axis[1], axis[0]])
    axis_yaw = np.arctan2(axis[1], axis[0])
    s0 = (pose_t[:2] - c0) @ axis
    xy = c0 + (tau[..., :1] + s0) * axis + tau[..., 1:2] * normal
    return np.concatenate([xy, wrap_angle(tau[..., 2:3] + axis_yaw)], axis=-1)


def interp_poses(t_query: np.ndarray, t: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Interpolate [x, y, yaw] poses (`world`) at t_query; NaN outside [t[0], t[-1]].

    t_query (...,), t (M,) increasing, poses (M, 3). Yaw is unwrapped before interpolation.
    """
    yaw = np.unwrap(poses[:, 2])
    out = np.stack([np.interp(t_query, t, poses[:, 0]), np.interp(t_query, t, poses[:, 1]),
                    wrap_angle(np.interp(t_query, t, yaw))], axis=-1)
    out[(t_query < t[0]) | (t_query > t[-1] + 1e-9)] = np.nan
    return out


# ---------------------------------------------------------------------------- robot-frame waypoints (model target)
def world_to_base(future: np.ndarray, pose_t: np.ndarray) -> np.ndarray:
    """Future poses `world` -> cumulative waypoints in `base_link` at t (the model target).

    future (H, 3) [x, y, yaw] in `world`; pose_t (3,) robot pose at t in `world`.
    Returns (H, 3) [x fwd, y left, yaw] in `base_link` at t. yaw_1 is wrapped to [-pi, pi); later
    steps are unwrapped along the horizon (a pivot through +-pi stays continuous).
    """
    c, s = np.cos(pose_t[2]), np.sin(pose_t[2])
    r = future[:, :2] - pose_t[:2]
    x = c * r[:, 0] + s * r[:, 1]
    y = -s * r[:, 0] + c * r[:, 1]
    yaw = np.unwrap(wrap_angle(future[:, 2] - pose_t[2]))
    return np.stack([x, y, yaw], axis=-1)


def base_to_world(wp: np.ndarray, pose_t: np.ndarray) -> np.ndarray:
    """Inverse of world_to_base: (..., 3) `base_link` at t -> (..., 3) [x, y, yaw] in `world`."""
    c, s = np.cos(pose_t[2]), np.sin(pose_t[2])
    x = pose_t[0] + c * wp[..., 0] - s * wp[..., 1]
    y = pose_t[1] + s * wp[..., 0] + c * wp[..., 1]
    return np.stack([x, y, wrap_angle(wp[..., 2] + pose_t[2])], axis=-1)
