"""Tracking MPC with tip-over / wall / lateral-acceleration safety constraints (MPC_CONTROLLER.md §4-6), CasADi + IPOPT.

All states are in the `route` frame (control/mpc/frame.py) with SI units: x = [s, d, psi, v, omega], s measured as
arc length sigma along the route (the spec's s = sigma - sigma at plan time; an offset does not change the problem).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .config import MPCConfig
from .model import NU, NX, rk4
from .reference import Reference


@dataclass
class MPCState:
    """Current state, `route` frame / SI units."""
    s: float
    d: float
    psi: float
    v: float
    omega: float

    def array(self) -> np.ndarray:
        return np.array([self.s, self.d, self.psi, self.v, self.omega], dtype=np.float64)


@dataclass
class MPCBounds:
    """Recomputed every cycle (§4.3)."""
    d_max: float            # min(R sin(phi_max), R_free - w/2 - m_wall), >= 0
    v_max_eff: float        # v_max scaled down by the measured tilt


@dataclass
class MPCResult:
    v_cmd: float            # first step, integrated from (a, alpha): v_0 + a_0 dt
    omega_cmd: float
    x_pred: np.ndarray      # (N+1, 5) predicted states, `route`
    u_pred: np.ndarray      # (N, 2)
    ref: np.ndarray         # (N+1, 3) reference [s, d, psi] used, `route`
    v_ref: np.ndarray       # (N+1,)
    slack_max: float
    status: str             # "ok" | "slack" | "fail" | "timeout" | "no_reference"
    solve_ms: float


def compute_bounds(R: float, R_free: float, roll: float, pitch: float, cfg: MPCConfig) -> MPCBounds:
    """Pipe radius R and free half-width R_free [m], measured roll / pitch [rad] -> MPCBounds (§4.3 a, b, d)."""
    s = cfg.safety
    d_roll = R * math.sin(math.radians(s.phi_max_deg))
    d_wall = R_free - cfg.robot.width / 2 - s.wall_margin
    tilt = max(abs(roll) / math.radians(s.phi_stop_deg), abs(pitch) / math.radians(s.theta_stop_deg))
    v_eff = cfg.limits.v_max * float(np.clip(1 - tilt, s.v_min_frac, 1.0))
    return MPCBounds(d_max=max(0.0, min(d_roll, d_wall)), v_max_eff=v_eff)


class PipeMPC:
    def __init__(self, cfg: MPCConfig):
        import casadi as ca
        self.cfg, self.ca = cfg, ca
        N, dt, w, lim = cfg.horizon_steps, cfg.dt, cfg.weights, cfg.limits
        opti = ca.Opti()
        X, U, E = opti.variable(NX, N + 1), opti.variable(NU, N), opti.variable(N + 1)
        p_x0, p_ref, p_vref = opti.parameter(NX), opti.parameter(3, N + 1), opti.parameter(N + 1)
        p_kap, p_dmax, p_vmax = opti.parameter(N), opti.parameter(), opti.parameter()
        J = 0
        for j in range(N):
            e = X[:3, j] - p_ref[:, j]
            J += w.q_s * e[0] ** 2 + w.q_d * e[1] ** 2 + w.q_psi * e[2] ** 2 + w.q_v * (X[3, j] - p_vref[j]) ** 2
            J += w.r_a * U[0, j] ** 2 + w.r_alpha * U[1, j] ** 2
            opti.subject_to(X[:, j + 1] == rk4(X[:, j], U[:, j], p_kap[j], dt, ca.cos, ca.sin, lambda l: ca.vertcat(*l)))
        e = X[:3, N] - p_ref[:, N]
        J += w.terminal_scale * (w.q_s * e[0] ** 2 + w.q_d * e[1] ** 2 + w.q_psi * e[2] ** 2)
        J += w.slack_l2 * ca.sumsqr(E) + w.slack_l1 * ca.sum1(E)
        opti.minimize(J)
        opti.subject_to(X[:, 0] == p_x0)
        opti.subject_to(opti.bounded(-lim.a_max, U[0, :], lim.a_max))                   # hard actuator limits
        opti.subject_to(opti.bounded(-lim.alpha_max, U[1, :], lim.alpha_max))
        opti.subject_to(opti.bounded(0, X[3, 1:], p_vmax))                               # forward only, tilt-limited
        opti.subject_to(opti.bounded(-lim.omega_max, X[4, 1:], lim.omega_max))
        opti.subject_to(E >= 0)
        opti.subject_to(opti.bounded(-p_dmax - E[1:].T, X[1, 1:], p_dmax + E[1:].T))     # (a) + (b) |d| <= d_max
        lat = X[3, :N] * X[4, :N]
        opti.subject_to(opti.bounded(-lim.a_lat_max - E[:N].T, lat, lim.a_lat_max + E[:N].T))   # (c)
        opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes",
                              "ipopt.max_iter": cfg.ipopt_max_iter, "ipopt.max_cpu_time": cfg.max_solve_ms / 1000.0})
        self.opti, self.X, self.U, self.E = opti, X, U, E
        self.p = dict(x0=p_x0, ref=p_ref, vref=p_vref, kap=p_kap, dmax=p_dmax, vmax=p_vmax)
        self.ref: Reference | None = None
        self.prev: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None     # (X, U, E) of the last good solve
        self.fallback_k = 0
        self.u_last: tuple[float, float] | None = None    # last (v, omega) actually sent, `base_link`

    def _predicted_progress(self, s0: float, sigma_ref: np.ndarray) -> np.ndarray:
        """(N+1,) arc length the rover is predicted at: the previous solution's s, shifted one step and starting at
        the measured s0; the reference's sigma when there is no previous solution (`route` frame)."""
        if self.prev is None:
            return sigma_ref.copy()
        Xp = self.prev[0]                                                  # (NX, N+1)
        s = np.concatenate([Xp[0, 1:], Xp[0, -1:]])
        return s + (s0 - s[0])

    def reset(self, keep_reference: bool = False) -> None:
        """Forget the warm start and last command, and the reference unless keep_reference (new trial: forget all;
        after a recovery manoeuvre: keep the reference, the policy keeps planning during it)."""
        self.prev, self.fallback_k, self.u_last = None, 0, None
        if not keep_reference:
            self.ref = None

    def note_command(self, v: float, omega: float) -> None:
        """Record the (v, omega) actually sent this cycle (after the supervisor); the next solve starts from it
        when state.velocity_source == "command"."""
        self.u_last = (float(v), float(omega))

    # ------------------------------------------------------------------ reference
    def set_reference(self, tau_ref: np.ndarray, t_stamp: float, x0: MPCState) -> None:
        """tau_ref (H, 3) [s, d, psi] `route` (selected diffusion sample), produced at t_stamp; x0 = state then."""
        c = self.cfg
        self.ref = Reference(tau_ref, np.array([x0.s, x0.d, x0.psi]), t_stamp, c.reference.waypoint_dt, c.limits.v_max)

    # ------------------------------------------------------------------ solve
    def solve(self, x0: MPCState, bounds: MPCBounds, t_now: float, kappa_fn, tangent_fn=None) -> MPCResult:
        """One MPC cycle. Returns the first control and plan.

        kappa_fn(sigma array) -> route curvature [1/m]; tangent_fn(sigma array) -> route tangent yaw [rad] in `world`
        (needed for reference.reanchor_heading). Both take `route` arc length.
        """
        c, N = self.cfg, self.cfg.horizon_steps
        if self.ref is None:
            z = np.zeros
            return MPCResult(0.0, 0.0, z((N + 1, NX)), z((N, NU)), z((N + 1, 3)), z(N + 1), 0.0, "no_reference", 0.0)
        x = x0.array()
        if c.state.velocity_source == "command" and self.u_last is not None:
            x[3], x[4] = self.u_last                                      # §2: commanded, not measured, v / omega
        x[3] = float(np.clip(x[3], 0.0, c.limits.v_max))                 # velocity state into the feasible box
        x[4] = float(np.clip(x[4], -c.limits.omega_max, c.limits.omega_max))
        ref, vref = self.ref.sample(t_now, c.dt, N)
        s_hat = self._predicted_progress(x[0], ref[:, 0])
        if c.reference.reanchor_heading and tangent_fn is not None:
            # psi_ref is relative to the tangent at the waypoint's sigma; the predicted state's psi to the tangent at
            # s_hat. Same world heading, expressed at s_hat (no change while the rover keeps up with the reference).
            ref[:, 2] = ref[:, 2] + tangent_fn(ref[:, 0]) - tangent_fn(s_hat)
        ref[:, 2] = x[2] + np.angle(np.exp(1j * (ref[:, 2] - x[2])))      # psi reference on the state's branch
        o, p = self.opti, self.p
        o.set_value(p["x0"], x)
        o.set_value(p["ref"], ref.T)
        o.set_value(p["vref"], vref)
        o.set_value(p["kap"], kappa_fn(s_hat[:N] if c.reference.reanchor_heading else ref[:N, 0]))
        o.set_value(p["dmax"], bounds.d_max)
        o.set_value(p["vmax"], bounds.v_max_eff)
        if self.prev is not None:                                         # warm start: previous solution shifted
            Xp, Up, Ep = self.prev
            o.set_initial(self.X, np.hstack([Xp[:, 1:], Xp[:, -1:]]))
            o.set_initial(self.U, np.hstack([Up[:, 1:], Up[:, -1:]]))
            o.set_initial(self.E, np.concatenate([Ep[1:], Ep[-1:]]))
        else:
            o.set_initial(self.X, np.tile(x[:, None], (1, N + 1)))
            o.set_initial(self.U, 0)
            o.set_initial(self.E, 0)
        tic = time.perf_counter()
        try:
            sol = o.solve()
            Xs, Us, Es = sol.value(self.X), sol.value(self.U), np.atleast_1d(sol.value(self.E))
            ms = (time.perf_counter() - tic) * 1000
            status = "timeout" if ms > c.max_solve_ms else "ok"
        except RuntimeError:
            ms = (time.perf_counter() - tic) * 1000
            ret = o.stats().get("return_status", "")
            status = "timeout" if "Maximum_CpuTime" in ret or ms > c.max_solve_ms else "fail"
            Xs = Us = Es = None
        if status == "ok":
            self.prev, self.fallback_k = (Xs, Us, Es), 0
            slack = float(np.max(Es))
            if slack > c.safety.slack_tol:
                status = "slack"
            v_cmd = x[3] + Us[0, 0] * c.dt
            w_cmd = x[4] + Us[1, 0] * c.dt
            return MPCResult(float(v_cmd), float(w_cmd), Xs.T, Us.T, ref, vref, slack, status, ms)
        # §5: next control of the previous (shifted) solution; when exhausted, stop
        self.fallback_k += 1
        if self.prev is not None and self.fallback_k < N:
            Xp, Up, Ep = self.prev
            k = self.fallback_k
            v_cmd, w_cmd = Xp[3, k] + Up[0, k] * c.dt, Xp[4, k] + Up[1, k] * c.dt
            return MPCResult(float(v_cmd), float(w_cmd), Xp.T, Up.T, ref, vref, float(np.max(Ep)), status, ms)
        return MPCResult(0.0, 0.0, np.zeros((N + 1, NX)), np.zeros((N, NU)), ref, vref, 0.0, status, ms)


def supervise(res: MPCResult, roll: float, pitch: float, ref_age_s: float, cfg: MPCConfig) -> tuple[float, float, str]:
    """§5 basic failure handling on top of the solver result -> (v, omega, event)."""
    s = cfg.safety
    if max(abs(roll), abs(pitch)) > math.radians(s.phi_hard_deg):
        return 0.0, 0.0, "tip_risk"
    if res.status == "no_reference" or ref_age_s > cfg.timeouts.reference_s:
        return 0.0, 0.0, "no_reference"
    v, w = res.v_cmd, res.omega_cmd
    if res.status == "slack":
        return min(v, s.v_min_frac * cfg.limits.v_max), w, "constraint_violation"
    if res.status in ("fail", "timeout"):
        return v, w, f"solver_{res.status}"
    return v, w, ""
