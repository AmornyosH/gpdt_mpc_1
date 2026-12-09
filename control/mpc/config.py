"""Typed MPC config (configs/mpc.yaml, MPC_CONTROLLER.md §8). Every field is required."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from model.config import build_dataclass


@dataclass
class Weights:
    q_s: float
    q_d: float
    q_psi: float
    q_v: float
    r_a: float
    r_alpha: float
    terminal_scale: float
    slack_l1: float
    slack_l2: float


@dataclass
class Limits:
    v_max: float
    omega_max: float
    a_max: float
    alpha_max: float
    a_lat_max: float


@dataclass
class Safety:
    phi_max_deg: float
    phi_stop_deg: float
    theta_stop_deg: float
    phi_hard_deg: float
    v_min_frac: float
    wall_margin: float
    slack_tol: float


@dataclass
class Robot:
    width: float


@dataclass
class Pipe:
    radius: float | None


@dataclass
class Timeouts:
    reference_s: float
    frame_hold_s: float


@dataclass
class ReferenceConfig:
    waypoint_dt: float
    reanchor_heading: bool      # psi_ref and kappa taken at the predicted progress s_hat, not at the reference's sigma


@dataclass
class FrameConfig:
    corner_radius: float
    resample_ds: float
    search_window_m: float
    end_extension_m: float


@dataclass
class StateConfig:
    velocity_source: str        # "command": v, omega of each solve start from the last command sent (default);
                                #   "measured": from odometry (spec v0; a stalled rover then pins the command at 0)


@dataclass
class RecoveryConfig:
    enabled: bool
    stuck_iterations: int       # consecutive control cycles with |v| < stuck_v and |omega| < stuck_omega -> recover
    stuck_v: float              # m/s, measured
    stuck_omega: float          # rad/s, measured
    frame_dt: float             # s between stored pose + motion snapshots (taken only while not stalled)
    min_step_m: float           # m, a snapshot closer than this to the previous one is skipped (turning in place)
    history_frames: int         # snapshots kept
    back_frames: list[int]      # recovery target = snapshot this many frames before the stall; repeated stalls at
                                #   the same place use the next entry (the last one repeats)
    same_place_m: float         # a stall within this distance of the previous one counts as the same place
    max_attempts: int           # recoveries at one place before giving up
    speed_min: float            # m/s, reverse speed = stored |v| clipped to [speed_min, speed_max]
    speed_max: float
    omega_max: float            # rad/s
    lookahead_m: float          # reverse pure pursuit lookahead along the stored path
    reach_tol_m: float          # target reached within this distance (or once it is in front of the rover)
    timeout_factor: float       # recovery timeout = path length / speed_min * timeout_factor + timeout_extra_s
    timeout_extra_s: float


@dataclass
class MPCConfig:
    dt: float
    horizon_steps: int
    solver: str
    max_solve_ms: float
    ipopt_max_iter: int
    weights: Weights
    limits: Limits
    safety: Safety
    robot: Robot
    pipe: Pipe
    timeouts: Timeouts
    reference: ReferenceConfig
    frame: FrameConfig
    state: StateConfig
    recovery: RecoveryConfig

    def __post_init__(self):
        assert self.solver in ("casadi",), f"mpc.solver '{self.solver}' not implemented (casadi only in v0)"
        assert self.horizon_steps > 0 and self.dt > 0
        assert self.state.velocity_source in ("command", "measured"), self.state.velocity_source
        assert len(self.recovery.back_frames) > 0 and min(self.recovery.back_frames) >= 1


def load_mpc_config(path: str | Path, overrides: list[str] | None = None) -> MPCConfig:
    """configs/mpc.yaml -> MPCConfig. overrides: ["weights.q_d=30", ...] (keys below `mpc:`)."""
    from train.config import apply_overrides
    data = yaml.safe_load(Path(path).read_text())["mpc"]
    return build_dataclass(MPCConfig, apply_overrides(data, overrides or []))
