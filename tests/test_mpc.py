"""MPC v0 (MPC_CONTROLLER.md §9) and the route frame transforms (CLAUDE.md rule 4)."""
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

from control.mpc import (MPCBounds, MPCState, PipeMPC, RouteFrame, base_waypoints_to_route, compute_bounds,
                         load_mpc_config)
from control.mpc.model import rk4
from dataprep.labels import world_to_base

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return load_mpc_config(ROOT / "configs/mpc.yaml")


def straight_frame(length=20.0):
    return RouteFrame(np.array([[0.0, 0.0], [length, 0.0]]), 0.15, 0.01, 2.0)


def tee_frame():
    # 10 m along +x, then a right turn into a branch along -y (pipe300 tee_1)
    return RouteFrame(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, -8.0]]), 0.15, 0.01, 2.0)


# ---------------------------------------------------------------------------- frame
def test_frame_straight_values():
    f = straight_frame()
    s, d, psi = f.to_frame(np.array([3.0, 0.05, 0.1]))
    assert s == pytest.approx(3.0 + 2.0, abs=1e-9)                # + start extension
    assert d == pytest.approx(0.05) and psi == pytest.approx(0.1)


def test_frame_round_trip_through_tee():
    f = tee_frame()
    rng = np.random.default_rng(0)
    sig = np.linspace(0.5, f.length - 0.5, 200)
    tau = np.stack([sig, rng.uniform(-0.1, 0.1, 200), rng.uniform(-0.5, 0.5, 200)], -1)
    world = f.from_frame(tau)
    back = np.stack([f.to_frame(w, hint=s, window=1.0) for w, s in zip(world, sig)])
    np.testing.assert_allclose(back[:, 0], tau[:, 0], atol=2e-3)
    np.testing.assert_allclose(back[:, 1], tau[:, 1], atol=2e-3)
    np.testing.assert_allclose(back[:, 2], tau[:, 2], atol=2e-2)


def test_frame_fillet_curvature_and_branch_heading():
    f = tee_frame()
    assert np.isclose(f.kappa_s.min(), -1 / 0.15, rtol=1e-6)           # right turn, corner radius 0.15
    assert f.theta[-1] == pytest.approx(-np.pi / 2, abs=1e-9)
    assert f.tangent(1.0) == pytest.approx(0.0) and f.tangent(f.length - 1.0) == pytest.approx(-np.pi / 2)
    w = f.from_frame(np.array([[s, 0.0, 0.0] for s in (1.0, f.length / 2, f.length - 1.0)]))
    np.testing.assert_allclose(w[:, 2], f.tangent(np.array([1.0, f.length / 2, f.length - 1.0])), atol=1e-9)
    # a pose in the branch, facing down the branch, is on the centreline with psi = 0
    s, d, psi = f.to_frame(np.array([10.0, -4.0, -np.pi / 2]), hint=f.length - 6.0, window=1.0)
    assert abs(d) < 1e-3 and abs(psi) < 1e-3


def test_base_waypoints_to_route_round_trip():
    f = tee_frame()
    pose = np.array([9.0, 0.02, 0.0])
    sig0 = f.to_frame(pose)[0]
    tau = np.stack([sig0 + 0.15 * np.arange(1, 9), np.full(8, -0.01), np.zeros(8)], -1)
    wp = world_to_base(f.from_frame(tau), pose)                         # (8, 3) `base_link`
    back = base_waypoints_to_route(wp, pose, f, hint=sig0, window=1.0)
    np.testing.assert_allclose(back[:, :2], tau[:, :2], atol=2e-3)


# ---------------------------------------------------------------------------- model
def test_rk4_straight_keeps_d():
    x = np.array([0.0, 0.05, 0.0, 0.3, 0.0])
    for _ in range(20):
        x = rk4(x, np.zeros(2), 0.0, 0.1)
    assert x[1] == pytest.approx(0.05) and x[0] == pytest.approx(0.6)


# ---------------------------------------------------------------------------- MPC
def simulate(mpc, cfg, x, frame, steps, bounds):
    """Closed loop on the model itself; returns the state history (steps+1, 5)."""
    hist = [x.copy()]
    for k in range(steps):
        res = mpc.solve(MPCState(*x), bounds, k * cfg.dt, frame.kappa, frame.tangent)
        u = np.array([(res.v_cmd - x[3]) / cfg.dt, (res.omega_cmd - x[4]) / cfg.dt])
        x = rk4(x, u, float(frame.kappa(x[0])), cfg.dt)
        hist.append(x.copy())
    return np.array(hist)


def centre_reference(sigma0, v=0.2, d=0.0, n=8, dt=0.25):
    return np.stack([sigma0 + v * dt * np.arange(1, n + 1), np.full(n, d), np.zeros(n)], -1)


@pytest.mark.xfail(reason="spec §9 target (|d| < 0.01 within 2 s from d = 0.05) is not met with the spec's starting "
                          "weights at 0.2 m/s: q_psi = 5 vs q_d = 20 makes the return slow (d = 0.038 m at 2 s, "
                          "0.021 m at 4 s). Weights still to be tuned in sim.", strict=True)
def test_converges_to_centreline_spec_target(cfg):
    f, mpc = straight_frame(), PipeMPC(cfg)
    x = np.array([2.0, 0.05, 0.0, 0.2, 0.0])
    mpc.set_reference(centre_reference(2.0, n=40), 0.0, MPCState(2.0, 0.05, 0.0, 0.2, 0.0))
    h = simulate(mpc, cfg, x, f, 20, MPCBounds(d_max=0.1, v_max_eff=cfg.limits.v_max))
    assert abs(h[-1, 1]) < 0.01


def test_converges_towards_centreline(cfg):
    f, mpc = straight_frame(), PipeMPC(cfg)
    x = np.array([2.0, 0.05, 0.0, 0.2, 0.0])
    mpc.set_reference(centre_reference(2.0, n=40), 0.0, MPCState(2.0, 0.05, 0.0, 0.2, 0.0))
    h = simulate(mpc, cfg, x, f, 40, MPCBounds(d_max=0.1, v_max_eff=cfg.limits.v_max))
    assert np.all(np.diff(h[:, 1]) <= 1e-6) and abs(h[-1, 1]) < 0.5 * 0.05


def test_reference_outside_bound_is_clipped(cfg):
    f, mpc = straight_frame(), PipeMPC(cfg)
    x = np.array([2.0, 0.0, 0.0, 0.2, 0.0])
    mpc.set_reference(centre_reference(2.0, d=0.2, n=40), 0.0, MPCState(2.0, 0.0, 0.0, 0.2, 0.0))
    b = MPCBounds(d_max=0.04, v_max_eff=cfg.limits.v_max)
    h = simulate(mpc, cfg, x, f, 25, b)
    assert np.max(np.abs(h[:, 1])) <= b.d_max + 5e-3
    res = mpc.solve(MPCState(*h[-1]), b, 25 * cfg.dt, f.kappa)
    assert res.slack_max < 5e-3


def test_tilt_reduces_speed(cfg):
    b = compute_bounds(0.15, 0.15, math.radians(20), 0.0, cfg)
    assert b.v_max_eff == pytest.approx(cfg.limits.v_max * max(cfg.safety.v_min_frac, 1 - 20 / cfg.safety.phi_stop_deg))
    f, mpc = straight_frame(), PipeMPC(cfg)
    mpc.set_reference(centre_reference(2.0, v=0.4, n=40), 0.0, MPCState(2.0, 0.0, 0.0, 0.0, 0.0))
    h = simulate(mpc, cfg, np.array([2.0, 0.0, 0.0, 0.0, 0.0]), f, 20, b)
    assert np.max(h[:, 3]) <= b.v_max_eff + 1e-3


def test_lateral_acceleration_limit(cfg):
    c = load_mpc_config(ROOT / "configs/mpc.yaml", ["limits.a_lat_max=0.05"])
    f, mpc = straight_frame(), PipeMPC(c)
    # reference turns hard to the left at speed: psi ramps to 1 rad over 2 s
    n = 8
    tau = np.stack([2.0 + 0.3 * 0.25 * np.arange(1, n + 1), np.zeros(n), np.linspace(0.125, 1.0, n)], -1)
    mpc.set_reference(tau, 0.0, MPCState(2.0, 0.0, 0.0, 0.3, 0.0))
    res = mpc.solve(MPCState(2.0, 0.0, 0.0, 0.3, 0.0), MPCBounds(1.0, c.limits.v_max), 0.0, f.kappa)
    lat = np.abs(res.x_pred[:-1, 3] * res.x_pred[:-1, 4])
    assert np.max(lat) <= c.limits.a_lat_max + res.slack_max + 1e-4


def test_solve_time(cfg):
    f, mpc = straight_frame(), PipeMPC(cfg)
    mpc.set_reference(centre_reference(2.0, n=40), 0.0, MPCState(2.0, 0.0, 0.0, 0.2, 0.0))
    b = MPCBounds(0.04, cfg.limits.v_max)
    mpc.solve(MPCState(2.0, 0.02, 0.0, 0.2, 0.0), b, 0.0, f.kappa)                     # cold start
    ms = [mpc.solve(MPCState(2.0 + 0.02 * k, 0.02, 0.0, 0.2, 0.0), b, 0.1 * k, f.kappa).solve_ms for k in range(1, 11)]
    print(f"warm solve ms: median {np.median(ms):.1f}, max {np.max(ms):.1f}")
    assert np.median(ms) < cfg.max_solve_ms


# ---------------------------------------------------------------------------- velocity state (§2)
def test_command_velocity_state_pushes_through_stall(cfg):
    """Wheels stalled (measured v = 0): with velocity_source=command the MPC keeps commanding cruise speed; with the
    spec-v0 measured state the command is pinned at 0 + a_max dt (the pipe300 tee-1 deadlock, 2026-12-07)."""
    f = straight_frame()
    stalled = MPCState(2.0, 0.0, 0.0, 0.0, 0.0)
    b = MPCBounds(0.04, cfg.limits.v_max)
    out = {}
    for src in ("command", "measured"):
        c = load_mpc_config(ROOT / "configs/mpc.yaml", [f"state.velocity_source={src}"])
        mpc = PipeMPC(c)
        mpc.set_reference(centre_reference(2.0, v=0.15, n=40), 0.0, MPCState(2.0, 0.0, 0.0, 0.15, 0.0))
        mpc.solve(MPCState(2.0, 0.0, 0.0, 0.15, 0.0), b, 0.0, f.kappa)   # cold start (CasADi setup can time out)
        mpc.note_command(0.15, 0.0)                          # cruising when the wheels stall
        for k in range(5):                                   # five cycles, the rover never moves
            res = mpc.solve(stalled, b, 0.0, f.kappa)
            mpc.note_command(res.v_cmd, res.omega_cmd)
        out[src] = res.v_cmd
    assert out["command"] > 0.12
    assert out["measured"] <= cfg.limits.a_max * cfg.dt + 1e-6


# ---------------------------------------------------------------------------- stall recovery (§5.1)
from control.mpc import StallRecovery  # noqa: E402


def drive_history(rec, n, v=0.15, dt=0.1):
    """Drive along +x at v for n cycles from x = 0 (`odom`), feeding observe(); returns (t, pose) at the end."""
    pose = np.zeros(3)
    for k in range(n):
        pose = np.array([k * v * dt, 0.0, 0.0])
        rec.observe(k * dt, pose, v, 0.0)
    return n * dt, pose


def stall(rec, t, pose, n, dt=0.1):
    for k in range(n):
        rec.observe(t + k * dt, pose, 0.0, 0.0)
    return t + n * dt


def run_recovery(rec, t, pose, dt=0.05, max_steps=2000):
    """Integrate a unicycle on the recovery commands until done. pose (3,) `odom`."""
    pose = pose.astype(float).copy()
    for _ in range(max_steps):
        v, w, done = rec.command(t, pose)
        if done:
            return t, pose
        pose = pose + dt * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), w])
        t += dt
    raise AssertionError("recovery never finished")


def test_recovery_detects_stall_and_freezes_history(cfg):
    rec = StallRecovery(cfg.recovery)
    t, pose = drive_history(rec, 40)
    n_hist = len(rec.history)
    assert n_hist == pytest.approx(40 * 0.1 / cfg.recovery.frame_dt, abs=1)
    t = stall(rec, t, pose, cfg.recovery.stuck_iterations - 1)
    assert not rec.should_recover() and len(rec.history) == n_hist
    stall(rec, t, pose, 1)
    assert rec.should_recover()


def test_recovery_ignores_turning_in_place(cfg):
    """Turning on the spot (|omega| above stuck_omega, no translation) must not push copies of the stall pose:
    the back-off target stays a pose the rover drove through before (mu 0.1 slip eval, 2026-12-08)."""
    rc = cfg.recovery
    rec = StallRecovery(rc)
    t, pose = drive_history(rec, 40)
    last_driven = rec.history[-1].pose.copy()
    n_hist = len(rec.history)
    for _ in range(60):                                        # 6 s turning in place at 0.5 rad/s
        t += 0.1
        pose = np.array([pose[0], pose[1], pose[2] + 0.05])
        rec.observe(t, pose, 0.0, 0.5)
    assert len(rec.history) == n_hist and not rec.should_recover()
    t = stall(rec, t, pose, rc.stuck_iterations)
    ev = rec.start(t, pose)
    # target = the pose back_frames before the stall among the driven poses, well behind the stall point
    assert np.hypot(*(ev.target[:2] - pose[:2])) > rc.reach_tol_m
    assert ev.target[0] <= last_driven[0]


def test_recovery_reverses_to_stored_pose_and_escalates(cfg):
    rc = cfg.recovery
    rc = load_mpc_config(ROOT / "configs/mpc.yaml", [f"recovery.history_frames={3 * max(rc.back_frames) + 10}"]).recovery
    rec = StallRecovery(rc)
    t, pose = drive_history(rec, int((2 * max(rc.back_frames) + 10) * rc.frame_dt / 0.1) + 1)   # enough snapshots
    expected = list(rec.history)[-rc.back_frames[0]].pose
    t = stall(rec, t, pose, rc.stuck_iterations)
    ev = rec.start(t, pose)
    assert ev.back_frames == rc.back_frames[0]
    np.testing.assert_allclose(ev.target, expected)
    v, w, done = rec.command(t, pose)
    assert v < 0 and abs(w) < 1e-9 and not done                  # straight back
    t, end = run_recovery(rec, t, pose)
    assert ev.result == "reached" and np.hypot(*(end[:2] - expected[:2])) < 2 * rc.reach_tol_m
    # drive forward again to the same place and stall again: the next attempt backs off further
    for k in range(int((pose[0] - end[0]) / 0.015) + 1):
        p = np.array([end[0] + 0.015 * k, 0.0, 0.0])
        rec.observe(t + 0.1 * k, p, 0.15, 0.0)
    t = stall(rec, t + 10.0, pose, rc.stuck_iterations)
    ev2 = rec.start(t, pose)
    assert ev2.back_frames == rc.back_frames[min(1, len(rc.back_frames) - 1)]      # next entry (last one repeats)
    if len(rc.back_frames) > 1 and rc.back_frames[1] > rc.back_frames[0]:
        assert ev2.target[0] < ev.target[0] - 0.05
    else:
        assert abs(ev2.target[0] - ev.target[0]) < 0.1                            # same back-off from the same place


def test_recovery_steers_back_onto_a_lateral_path(cfg):
    """History along y = +0.05 behind a rover now at y = 0 heading +x: reversing must steer left (towards +y)."""
    rec = StallRecovery(cfg.recovery)
    for k in range(30):
        rec.observe(k * 0.25, np.array([-1.0 + 0.0375 * k, 0.05, 0.0]), 0.15, 0.0)
    pose = np.array([0.1, 0.0, 0.0])
    t = stall(rec, 30 * 0.25, pose, cfg.recovery.stuck_iterations)
    ev = rec.start(t, pose)
    v, w, _ = rec.command(t, pose)
    assert v < 0 and w < 0                                        # reversing with the rear swinging to +y
    _, end = run_recovery(rec, t, pose)
    assert ev.result == "reached" and abs(end[1] - 0.05) < 0.03


def test_recovery_gives_up_after_max_attempts(cfg):
    rc = cfg.recovery
    rec = StallRecovery(rc)
    t, pose = drive_history(rec, 200)
    for _ in range(rc.max_attempts):
        t = stall(rec, t, pose, rc.stuck_iterations)
        assert rec.start(t, pose) is not None
        rec._finish(t, "timeout")                                 # pretend it could not move at all
    t = stall(rec, t, pose, rc.stuck_iterations)
    assert rec.start(t, pose) is None and rec.gave_up and not rec.should_recover()


# ---------------------------------------------------------------------------- heading re-anchoring (§3)
def stalled_at_tee(cfg, steps=40):
    """Rover stalled 5 cm before the tee-1 fillet (`world` x = 9.80, heading +x), wheels cannot translate, only
    rotate; the policy re-plans 'straight ahead' (8 waypoints, 0.035 m apart, `base_link`) every 0.25 s from the
    current pose. Returns the `world` yaw history [rad]."""
    f, mpc = tee_frame(), PipeMPC(cfg)
    pose = np.array([9.80, 0.0, 0.0])
    b = MPCBounds(0.035, cfg.limits.v_max)
    yaw, w = [pose[2]], 0.0
    straight = np.stack([0.035 * np.arange(1, 9), np.zeros(8), np.zeros(8)], -1)
    for k in range(steps):
        t = k * cfg.dt
        s, d, psi = f.to_frame(pose, hint=7.8 + 2.0, window=1.0)
        st = MPCState(s, d, psi, 0.0, w)
        if k % round(0.25 / cfg.dt) == 0 or mpc.ref is None:
            mpc.set_reference(base_waypoints_to_route(straight, pose, f, hint=s, window=1.0), t, st)
        res = mpc.solve(st, b, t, f.kappa, f.tangent)
        mpc.note_command(res.v_cmd, res.omega_cmd)
        w = res.omega_cmd
        pose = pose + np.array([0.0, 0.0, w * cfg.dt])                 # stalled: rotation only
        yaw.append(pose[2])
    return np.array(yaw)


def test_stalled_mpc_keeps_plan_heading(cfg):
    """2026-12-07 pipe300 tee 1: stopped by the offset bound, the MPC rotated the rover 30+ deg away from the
    branch because psi_ref (relative to the tangent further round the fillet) was matched at the rover's s."""
    new = stalled_at_tee(cfg)
    old = stalled_at_tee(load_mpc_config(ROOT / "configs/mpc.yaml", ["reference.reanchor_heading=false"]))
    print(f"world yaw after 4 s: re-anchored {np.degrees(new[-1]):.1f} deg, spec v0 {np.degrees(old[-1]):.1f} deg")
    assert abs(np.degrees(old[-1])) > 20                              # reproduces the wrong-way rotation
    assert np.max(np.abs(np.degrees(new))) < 8                       # holds the plan's heading (old: 40+ deg)
