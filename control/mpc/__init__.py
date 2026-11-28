"""Pipe-frame MPC (MPC_CONTROLLER.md v0): track a planned trajectory without tipping or hitting the wall.

All quantities are in `pipe_t` (pipe frame frozen at plan time t) and SI units:
s = progress along the pipe axis, d = lateral offset (left +), psi = heading relative to the axis.
"""
from control.mpc.config import MPCConfig, load_mpc_config
from control.mpc.safety import compute_bounds, supervise_command
from control.mpc.solver import PipeMPC
from control.mpc.types import MPCBounds, MPCResult, MPCState

__all__ = ["MPCConfig", "load_mpc_config", "compute_bounds", "supervise_command", "PipeMPC",
           "MPCBounds", "MPCResult", "MPCState"]
