"""Safety bounds and command supervision (MPC_CONTROLLER.md §4.3 and §5)."""
from __future__ import annotations

import math

import numpy as np

from control.mpc.config import MPCConfig
from control.mpc.types import MPCBounds, MPCResult


def compute_bounds(pipe_radius: float, free_half_width: float, roll: float, pitch: float,
                   cfg: MPCConfig, curvature: float = 0.0) -> MPCBounds:
    """Per-cycle bounds from pipe geometry [m] and measured tilt [rad].

    d_max     = min(R sin(phi_max), R_free - w/2 - m_wall)       tip-over and wall-clearance limits
    v_max_eff = v_max * clip(1 - max(|roll|/phi_stop, |pitch|/theta_stop), v_min_frac, 1)
    """
    safety = cfg.safety
    tip_over_offset = pipe_radius * math.sin(math.radians(safety.phi_max_deg))
    wall_offset = free_half_width - cfg.robot.width / 2 - safety.wall_margin
    d_max = max(0.0, min(tip_over_offset, wall_offset))

    tilt_fraction = max(abs(roll) / math.radians(safety.phi_stop_deg),
                        abs(pitch) / math.radians(safety.theta_stop_deg))
    speed_fraction = float(np.clip(1.0 - tilt_fraction, safety.v_min_frac, 1.0))
    return MPCBounds(d_max=d_max, v_max_eff=cfg.limits.v_max * speed_fraction, kappa=curvature)


def supervise_command(result: MPCResult, roll: float, pitch: float, reference_age_s: float,
                      cfg: MPCConfig) -> tuple[float, float, str | None]:
    """Last check before /cmd_vel. Returns (v, omega, event); event is None when nothing happened.

    Emergency stop on |roll| or |pitch| > phi_hard; stop if the reference is older than the timeout.
    """
    if max(abs(roll), abs(pitch)) > math.radians(cfg.safety.phi_hard_deg):
        return 0.0, 0.0, "tip_risk"
    if reference_age_s > cfg.timeouts.reference_s:
        return 0.0, 0.0, "reference_timeout"
    return result.v_cmd, result.omega_cmd, None
