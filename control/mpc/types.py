"""Data passed in and out of the MPC (MPC_CONTROLLER.md §6). All in `pipe_t`, SI units."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# State vector order used everywhere: x = [s, d, psi, v, omega]; control vector: u = [a, alpha]
S, D, PSI, V, OMEGA = range(5)
STATE_SIZE = 5
ACCEL, ANGULAR_ACCEL = range(2)
CONTROL_SIZE = 2


@dataclass
class MPCState:
    """Robot state in `pipe_t`: s, d [m], psi [rad], v [m/s], omega [rad/s]."""
    s: float
    d: float
    psi: float
    v: float
    omega: float

    def as_array(self) -> np.ndarray:
        """-> (5,) in the order [s, d, psi, v, omega]."""
        return np.array([self.s, self.d, self.psi, self.v, self.omega], dtype=float)


@dataclass
class MPCBounds:
    """Safety bounds recomputed every cycle."""
    d_max: float            # [m] max |d|: min(R sin(phi_max), R_free - w/2 - m_wall)
    v_max_eff: float        # [m/s] speed limit after the tilt slow-down
    kappa: float = 0.0      # [1/m] centreline curvature (0 in v0)


@dataclass
class MPCResult:
    v_cmd: float            # [m/s] command for the next step
    omega_cmd: float        # [rad/s]
    x_pred: np.ndarray      # (N+1, 5) predicted states
    u_pred: np.ndarray      # (N, 2) predicted controls
    slack_max: float
    status: str             # "ok" | "slack" | "fail" | "timeout"
    solve_ms: float
