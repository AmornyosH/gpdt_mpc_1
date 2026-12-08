"""Pipe-frame tracking MPC (MPC_CONTROLLER.md v0). Pure Python + CasADi, no ROS imports."""
from .config import MPCConfig, load_mpc_config
from .frame import RouteFrame
from .mpc import MPCBounds, MPCResult, MPCState, PipeMPC, compute_bounds, supervise
from .recovery import RecoveryEvent, StallRecovery
from .reference import Reference, base_waypoints_to_route

__all__ = ["MPCConfig", "load_mpc_config", "RouteFrame", "MPCBounds", "MPCResult", "MPCState", "PipeMPC",
           "compute_bounds", "supervise", "Reference", "base_waypoints_to_route",
           "StallRecovery", "RecoveryEvent"]
