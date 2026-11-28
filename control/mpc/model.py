"""Rover motion model in the curvilinear pipe frame (MPC_CONTROLLER.md §2.1).

Unicycle in `pipe_t`. State x = [s, d, psi, v, omega], control u = [a, alpha]:
    s_dot     = v cos(psi) / (1 - kappa d)
    d_dot     = v sin(psi)
    psi_dot   = omega - kappa s_dot
    v_dot     = a
    omega_dot = alpha
Written with CasADi so the same model serves the CasADi solver now and acados later.
"""
from __future__ import annotations

import casadi as ca
import numpy as np

from control.mpc.types import CONTROL_SIZE, STATE_SIZE


def state_derivative(state, control, curvature):
    """x_dot for state (5,), control (2,), curvature scalar. All `pipe_t`. Works on CasADi symbols."""
    s, d, psi, v, omega = ca.vertsplit(state)
    accel, angular_accel = ca.vertsplit(control)
    s_dot = v * ca.cos(psi) / (1 - curvature * d)
    d_dot = v * ca.sin(psi)
    psi_dot = omega - curvature * s_dot
    return ca.vertcat(s_dot, d_dot, psi_dot, accel, angular_accel)


def make_rk4_step(dt: float) -> ca.Function:
    """CasADi function (state (5,), control (2,), curvature) -> next state (5,) after one RK4 step of dt."""
    state = ca.MX.sym("state", STATE_SIZE)
    control = ca.MX.sym("control", CONTROL_SIZE)
    curvature = ca.MX.sym("curvature")
    k1 = state_derivative(state, control, curvature)
    k2 = state_derivative(state + dt / 2 * k1, control, curvature)
    k3 = state_derivative(state + dt / 2 * k2, control, curvature)
    k4 = state_derivative(state + dt * k3, control, curvature)
    next_state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function("rk4_step", [state, control, curvature], [next_state])


def simulate(rk4_step: ca.Function, state: np.ndarray, controls: np.ndarray, curvature: float = 0.0) -> np.ndarray:
    """Roll the model forward with numpy inputs: state (5,), controls (K, 2) -> states (K+1, 5), `pipe_t`."""
    states = [np.asarray(state, dtype=float)]
    for control in controls:
        states.append(np.asarray(rk4_step(states[-1], control, curvature)).ravel())
    return np.stack(states)
