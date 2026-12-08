"""Reference trajectory for the MPC from the policy output (MPC_CONTROLLER.md §3).

GPDT predicts cumulative waypoints (H, 3) [x, y, yaw] in `base_link` at plan time t_p (0.25 s apart). They are
mapped to `world` with the robot pose at t_p (dataprep.labels.base_to_world), then into the `route` frame
(RouteFrame.to_frame) - the "adapter for robot-frame waypoints" of §3 with the route frame in place of the lidar fit.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from dataprep.labels import base_to_world


def base_waypoints_to_route(wp: np.ndarray, pose_world: np.ndarray, frame, hint: float, window: float) -> np.ndarray:
    """wp (H, 3) `base_link` at t_p, pose_world (3,) robot pose at t_p in `world` -> (H, 3) [sigma, d, psi] `route`.

    psi is unwrapped along the horizon (a turn stays continuous)."""
    world = base_to_world(np.asarray(wp, dtype=np.float64), np.asarray(pose_world, dtype=np.float64))
    out = np.empty_like(world)
    h = hint
    for k, p in enumerate(world):                       # walk along the plan so each point stays on the route branch
        out[k] = frame.to_frame(p, hint=h, window=window)
        h = out[k, 0]
    out[:, 2] = np.unwrap(out[:, 2])
    return out


class Reference:
    """Cubic-spline reference (§3 steps 1-5) in the `route` frame."""

    def __init__(self, tau: np.ndarray, x0: np.ndarray, t_stamp: float, waypoint_dt: float, v_max: float):
        """tau (H, 3) [sigma, d, psi] `route` at t_p + k*waypoint_dt, k = 1..H; x0 (3,) [sigma, d, psi] at t_p."""
        pts = np.vstack([np.asarray(x0, dtype=np.float64)[None], np.asarray(tau, dtype=np.float64)])
        pts[:, 2] = np.unwrap(pts[:, 2])
        self.t = np.arange(len(pts)) * waypoint_dt
        self.spline = CubicSpline(self.t, pts, axis=0, bc_type="natural")
        self.t_end = float(self.t[-1])
        self.end = pts[-1]
        self.end_rate = self.spline(self.t_end, 1)
        self.t_stamp, self.v_max = t_stamp, v_max
        self.tau = pts

    def sample(self, t_now: float, dt: float, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Reference on the MPC grid t_now + j*dt, j = 0..n.

        Returns ref (n+1, 3) [sigma, d, psi] `route` and v_ref (n+1,) [m/s] = d sigma/dt clipped to [0, v_max].
        Past the last waypoint the reference continues linearly with the end rate (no cubic extrapolation)."""
        tq = (t_now - self.t_stamp) + np.arange(n + 1) * dt
        inside = tq <= self.t_end
        ref = np.empty((n + 1, 3))
        rate = np.empty((n + 1, 3))
        ref[inside] = self.spline(tq[inside])
        rate[inside] = self.spline(tq[inside], 1)
        ref[~inside] = self.end + (tq[~inside] - self.t_end)[:, None] * self.end_rate
        rate[~inside] = self.end_rate
        return ref, np.clip(rate[:, 0], 0.0, self.v_max)
