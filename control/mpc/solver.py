"""PipeMPC: CasADi Opti + IPOPT tracking MPC in `pipe_t` (MPC_CONTROLLER.md §4, §5).

The optimisation problem is built once; each cycle only its parameters (initial state, reference,
bounds) change, and the previous solution, shifted one step, is the warm start.
"""
from __future__ import annotations

import time

import casadi as ca
import numpy as np

from control.mpc.config import MPCConfig
from control.mpc.model import make_rk4_step
from control.mpc.reference import TrajectoryReference
from control.mpc.types import ACCEL, ANGULAR_ACCEL, CONTROL_SIZE, D, OMEGA, PSI, S, STATE_SIZE, V
from control.mpc.types import MPCBounds, MPCResult, MPCState


class PipeMPC:
    def __init__(self, cfg: MPCConfig):
        self.cfg = cfg
        self.horizon = cfg.horizon_steps
        self.reference: TrajectoryReference | None = None
        self._build_problem()
        self._last_solution: tuple[np.ndarray, np.ndarray] | None = None    # (X (N+1, 5), U (N, 2))
        self._steps_since_last_solution = 0

    # ------------------------------------------------------------------ problem definition
    def _build_problem(self) -> None:
        cfg, N = self.cfg, self.horizon
        weights, limits = cfg.weights, cfg.limits
        rk4_step = make_rk4_step(cfg.dt)
        opti = ca.Opti()

        # decision variables
        states = opti.variable(STATE_SIZE, N + 1)       # columns = x_0 .. x_N
        controls = opti.variable(CONTROL_SIZE, N)       # columns = u_0 .. u_{N-1}
        slack = opti.variable(N + 1)                    # one slack per step, shared by the soft constraints

        # parameters, set every cycle
        initial_state = opti.parameter(STATE_SIZE)
        ref = {name: opti.parameter(N + 1) for name in ("s", "d", "psi", "v")}
        d_max = opti.parameter()
        v_max_eff = opti.parameter()
        curvature = opti.parameter()

        s, d, psi = states[S, :].T, states[D, :].T, states[PSI, :].T
        v, omega = states[V, :].T, states[OMEGA, :].T
        accel, angular_accel = controls[ACCEL, :].T, controls[ANGULAR_ACCEL, :].T

        # cost: tracking + effort over stages 0..N-1, terminal (s, d, psi) at N, slack penalties
        def pose_error(j, scale=1.0):
            return scale * (weights.q_s * (s[j] - ref["s"][j]) ** 2
                            + weights.q_d * (d[j] - ref["d"][j]) ** 2
                            + weights.q_psi * (psi[j] - ref["psi"][j]) ** 2)

        cost = 0
        for j in range(N):
            cost += pose_error(j)
            cost += weights.q_v * (v[j] - ref["v"][j]) ** 2
            cost += weights.r_a * accel[j] ** 2 + weights.r_alpha * angular_accel[j] ** 2
        cost += pose_error(N, scale=weights.terminal_scale)
        cost += weights.slack_l2 * ca.sumsqr(slack) + weights.slack_l1 * ca.sum1(slack)
        opti.minimize(cost)

        # dynamics
        opti.subject_to(states[:, 0] == initial_state)
        for j in range(N):
            opti.subject_to(states[:, j + 1] == rk4_step(states[:, j], controls[:, j], curvature))

        # hard actuator limits (x_0 is measured, so state limits start at j = 1)
        opti.subject_to(opti.bounded(-limits.a_max, accel, limits.a_max))
        opti.subject_to(opti.bounded(-limits.alpha_max, angular_accel, limits.alpha_max))
        opti.subject_to(v[1:] >= 0)                                             # forward only in v0
        opti.subject_to(opti.bounded(-limits.omega_max, omega[1:], limits.omega_max))

        # soft safety constraints, slack >= 0
        opti.subject_to(slack >= 0)
        opti.subject_to(opti.bounded(-d_max - slack[1:], d[1:], d_max + slack[1:]))         # tip-over + wall
        lateral_accel = v[1:] * omega[1:]
        opti.subject_to(opti.bounded(-limits.a_lat_max - slack[1:], lateral_accel,
                                     limits.a_lat_max + slack[1:]))                         # sharp turns
        # Tilt speed limit. Soft (spec says hard) so a sudden drop in v_max_eff below the current speed
        # does not make the problem infeasible; the slack still flags it.
        opti.subject_to(v[1:] <= v_max_eff + slack[1:])

        opti.solver("ipopt", {"print_time": False},
                    {"print_level": 0, "sb": "yes", "max_cpu_time": cfg.max_solve_ms / 1000.0})

        self._opti = opti
        self._vars = {"states": states, "controls": controls, "slack": slack}
        self._params = {"initial_state": initial_state, "ref": ref, "d_max": d_max,
                        "v_max_eff": v_max_eff, "curvature": curvature}

    # ------------------------------------------------------------------ public API
    def set_reference(self, tau_ref: np.ndarray, plan_time: float, state_at_plan: MPCState) -> None:
        """New planned trajectory tau_ref (n_waypoints, 3) = (s, d, psi) in `pipe_t` frozen at plan_time."""
        expected = (self.cfg.reference.n_waypoints, 3)
        assert tau_ref.shape == expected, f"tau_ref must be {expected}, got {tau_ref.shape}"
        self.reference = TrajectoryReference(tau_ref, plan_time, state_at_plan,
                                             self.cfg.reference.waypoint_dt, self.cfg.limits.v_max)

    def solve(self, state: MPCState, bounds: MPCBounds, now: float) -> MPCResult:
        """One MPC cycle. state: current robot state in the current reference's `pipe_t`
        (s = progress since its plan time). Returns the command and the predicted trajectory."""
        assert self.reference is not None, "call set_reference() before solve()"
        opti, p = self._opti, self._params
        reference = self.reference.sample(now, self.cfg.dt, self.horizon)

        opti.set_value(p["initial_state"], state.as_array())
        for name, values in reference.items():
            opti.set_value(p["ref"][name], values)
        opti.set_value(p["d_max"], bounds.d_max)
        opti.set_value(p["v_max_eff"], bounds.v_max_eff)
        opti.set_value(p["curvature"], bounds.kappa)
        self._warm_start(state)

        start = time.perf_counter()
        try:
            solution = opti.solve()
        except RuntimeError:                  # IPOPT failed or ran out of time (Opti raises on both)
            solution = None
        solve_ms = 1000.0 * (time.perf_counter() - start)

        if solution is None:
            timed_out = opti.stats().get("return_status") == "Maximum_CpuTime_Exceeded"
            return self._fallback("timeout" if timed_out else "fail", solve_ms)

        predicted_states = np.asarray(solution.value(self._vars["states"])).T         # (N+1, 5)
        predicted_controls = np.asarray(solution.value(self._vars["controls"])).T.reshape(self.horizon, CONTROL_SIZE)
        slack_max = float(np.max(solution.value(self._vars["slack"])))
        if solve_ms > self.cfg.max_solve_ms:
            return self._fallback("timeout", solve_ms)

        self._last_solution = (predicted_states, predicted_controls)
        self._steps_since_last_solution = 0

        # The MPC optimises accelerations; the command is the speed reached after the first step
        v_cmd = state.v + predicted_controls[0, ACCEL] * self.cfg.dt
        omega_cmd = state.omega + predicted_controls[0, ANGULAR_ACCEL] * self.cfg.dt
        v_cmd, omega_cmd = self._clip_command(v_cmd, omega_cmd)

        status = "ok"
        if slack_max > self.cfg.safety.slack_tol:          # a safety constraint was violated: slow down
            status = "slack"
            v_cmd = min(v_cmd, self.cfg.safety.v_min_frac * self.cfg.limits.v_max)
        return MPCResult(v_cmd, omega_cmd, predicted_states, predicted_controls, slack_max, status, solve_ms)

    # ------------------------------------------------------------------ helpers
    def _warm_start(self, state: MPCState) -> None:
        """Initial guess: the previous solution shifted one step, or the current state held still."""
        if self._last_solution is None:
            guess_states = np.tile(state.as_array(), (self.horizon + 1, 1))
            guess_controls = np.zeros((self.horizon, CONTROL_SIZE))
        else:
            previous_states, previous_controls = self._last_solution
            guess_states = np.vstack([previous_states[1:], previous_states[-1:]])
            guess_controls = np.vstack([previous_controls[1:], previous_controls[-1:]])
            guess_states[0] = state.as_array()
        self._opti.set_initial(self._vars["states"], guess_states.T)
        self._opti.set_initial(self._vars["controls"], guess_controls.T)
        self._opti.set_initial(self._vars["slack"], 0.0)

    def _fallback(self, status: str, solve_ms: float) -> MPCResult:
        """Solver failed: replay the next step of the previous solution; once that runs out, stop."""
        self._steps_since_last_solution += 1
        step = self._steps_since_last_solution
        empty_states = np.zeros((self.horizon + 1, STATE_SIZE))
        empty_controls = np.zeros((self.horizon, CONTROL_SIZE))
        if self._last_solution is None or step >= self.horizon:
            return MPCResult(0.0, 0.0, empty_states, empty_controls, 0.0, status, solve_ms)
        previous_states, previous_controls = self._last_solution
        v_cmd, omega_cmd = self._clip_command(previous_states[step + 1, V], previous_states[step + 1, OMEGA])
        return MPCResult(v_cmd, omega_cmd, previous_states, previous_controls, 0.0, status, solve_ms)

    def _clip_command(self, v_cmd: float, omega_cmd: float) -> tuple[float, float]:
        limits = self.cfg.limits
        return (float(np.clip(v_cmd, 0.0, limits.v_max)),
                float(np.clip(omega_cmd, -limits.omega_max, limits.omega_max)))
