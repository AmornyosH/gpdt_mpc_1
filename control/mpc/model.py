"""Kinematic model of the rover in the curvilinear `route` frame (MPC_CONTROLLER.md §2.1).

State x = [s, d, psi, v, omega], control u = [a, alpha] (one place for both back-ends):
  s'     = v cos(psi) / (1 - kappa d)
  d'     = v sin(psi)
  psi'   = omega - kappa s'
  v'     = a
  omega' = alpha
Works on numpy arrays and on CasADi symbols (pass the matching cos / sin).
"""
from __future__ import annotations

import numpy as np

NX, NU = 5, 2


def dynamics(x, u, kappa, cos=np.cos, sin=np.sin):
    """x (5,), u (2,), kappa scalar -> x' as a list of 5 expressions."""
    s_dot = x[3] * cos(x[2]) / (1 - kappa * x[1])
    return [s_dot, x[3] * sin(x[2]), x[4] - kappa * s_dot, u[0], u[1]]


def rk4(x, u, kappa, dt, cos=np.cos, sin=np.sin, stack=np.array):
    """One RK4 step of `dynamics` with control and kappa held over dt. Returns the next state (stacked)."""
    def f(xx):
        return stack(dynamics(xx, u, kappa, cos, sin))
    k1 = f(x)
    k2 = f(x + dt / 2 * k1)
    k3 = f(x + dt / 2 * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
