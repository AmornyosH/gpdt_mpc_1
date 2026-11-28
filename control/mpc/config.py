"""Typed MPC config. Values come only from configs/mpc.yaml (the `mpc:` section)."""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def build_dataclass(cls, data: dict[str, Any]):
    """Recursively build a dataclass from a dict; unknown or missing keys raise.

    Nested dataclass fields and list[dataclass] fields are built from their type hints.
    """
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"{cls.__name__}: unknown config keys {sorted(unknown)}")
    kwargs = {}
    for name in names:
        if name not in data:
            raise KeyError(f"{cls.__name__}: missing config key '{name}'")
        field_type, value = hints[name], data[name]
        if dataclasses.is_dataclass(field_type):
            value = build_dataclass(field_type, value)
        elif (typing.get_origin(field_type) is list and typing.get_args(field_type)
              and dataclasses.is_dataclass(typing.get_args(field_type)[0])):
            value = [build_dataclass(typing.get_args(field_type)[0], item) for item in value]
        elif (float in (field_type, *typing.get_args(field_type)) and isinstance(value, (int, str))
              and not isinstance(value, bool)):
            value = float(value)        # PyYAML reads "3e-5" (no dot) as a string
        kwargs[name] = value
    return cls(**kwargs)


@dataclass
class CostWeights:
    q_s: float              # progress error
    q_d: float              # lateral offset error (high: lateral position keeps the rover safe)
    q_psi: float            # heading error
    q_v: float              # speed error
    r_a: float              # linear acceleration effort
    r_alpha: float          # angular acceleration effort
    terminal_scale: float   # terminal weight on (s, d, psi) = terminal_scale x stage weight
    slack_l1: float         # linear slack penalty
    slack_l2: float         # quadratic slack penalty


@dataclass
class ActuatorLimits:
    v_max: float            # [m/s], forward only
    omega_max: float        # [rad/s]
    a_max: float            # [m/s^2]
    alpha_max: float        # [rad/s^2]
    a_lat_max: float        # [m/s^2], limit on |v * omega|


@dataclass
class SafetyLimits:
    phi_max_deg: float      # roll that sets the tip-over offset limit
    phi_stop_deg: float     # roll at which the speed limit reaches its floor
    theta_stop_deg: float   # pitch at which the speed limit reaches its floor
    phi_hard_deg: float     # roll/pitch that triggers an emergency stop
    v_min_frac: float       # speed floor as a fraction of v_max
    wall_margin: float      # [m]
    slack_tol: float        # slack above this counts as a violated constraint


@dataclass
class RobotGeometry:
    width: float            # [m]
    track_width: float      # [m]


@dataclass
class PipeGeometry:
    radius: float           # [m], nominal


@dataclass
class Timeouts:
    reference_s: float      # stop if no new reference for this long
    frame_hold_s: float     # hold the last valid pipe frame this long, then stop


@dataclass
class ReferenceSettings:
    n_waypoints: int        # waypoints per planned trajectory
    waypoint_dt: float      # [s] between waypoints


@dataclass
class MPCConfig:
    dt: float
    horizon_steps: int
    solver: str
    max_solve_ms: float
    weights: CostWeights
    limits: ActuatorLimits
    safety: SafetyLimits
    robot: RobotGeometry
    pipe: PipeGeometry
    timeouts: Timeouts
    reference: ReferenceSettings

    def __post_init__(self):
        assert self.solver in ("casadi",), f"solver '{self.solver}' not implemented (acados comes later)"


def load_mpc_config(path: str | Path) -> MPCConfig:
    """Load the `mpc:` section of configs/mpc.yaml."""
    data = yaml.safe_load(Path(path).read_text())
    return build_dataclass(MPCConfig, data["mpc"])
