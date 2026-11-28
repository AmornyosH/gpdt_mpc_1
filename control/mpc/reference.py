"""Planned trajectory -> MPC reference on the MPC time grid (MPC_CONTROLLER.md §3)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from control.mpc.types import MPCState


class TrajectoryReference:
    """Cubic-spline reference through a planned trajectory, sampled on the MPC grid.

    tau_ref (n_waypoints, 3) = (s, d, psi) in `pipe_t` (pipe frame frozen at plan time), waypoint k at time
    k * waypoint_dt after the plan time. The robot's state at plan time is prepended as the k = 0 point.
    """

    def __init__(self, tau_ref: np.ndarray, plan_time: float, state_at_plan: MPCState,
                 waypoint_dt: float, v_max: float):
        assert tau_ref.ndim == 2 and tau_ref.shape[1] == 3, f"tau_ref must be (n_waypoints, 3), got {tau_ref.shape}"
        start_point = np.array([[0.0, state_at_plan.d, state_at_plan.psi]])    # s = 0: the plan starts at the robot
        points = np.concatenate([start_point, tau_ref], axis=0)                 # (n_waypoints + 1, 3)
        points[:, 2] = np.unwrap(points[:, 2])                                  # no 2*pi jumps in psi
        self.knot_times = waypoint_dt * np.arange(len(points))                 # (n_waypoints + 1,)
        self.spline = CubicSpline(self.knot_times, points, axis=0, bc_type="natural")
        self.plan_time = plan_time
        self.v_max = v_max

    def age(self, now: float) -> float:
        """Seconds since this reference was planned."""
        return now - self.plan_time

    def sample(self, now: float, dt: float, horizon_steps: int) -> dict[str, np.ndarray]:
        """Reference for the MPC grid t_j = (now - plan_time) + j * dt, j = 0..N.

        Returns s, d, psi, v, each (N+1,). Past the last waypoint the reference holds the end point
        with v = 0, so a robot without a fresh plan comes to rest there.
        """
        times = self.age(now) + dt * np.arange(horizon_steps + 1)
        clamped_times = np.clip(times, 0.0, self.knot_times[-1])
        positions = self.spline(clamped_times)                                 # (N+1, 3)
        speed = self.spline(clamped_times, 1)[:, 0]                            # ds/dt
        speed[times >= self.knot_times[-1]] = 0.0
        return {"s": positions[:, 0], "d": positions[:, 1], "psi": positions[:, 2],
                "v": np.clip(speed, 0.0, self.v_max)}
