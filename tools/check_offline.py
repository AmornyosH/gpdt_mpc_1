#!/usr/bin/env python3
"""Install / speed check without ROS: load GPDT + MPC from configs/robot.yaml, plan on dummy inputs at the start
pose, run MPC solves on the plan and print the timings (target on the Jetson: plan < 250 ms, solve < mpc.max_solve_ms).

    python3 tools/check_offline.py [--config configs/robot.yaml] [--n 20] [--set policy.amp=fp16 ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpdt_runtime as rt  # noqa: E402
from control.mpc import (MPCState, PipeMPC, RouteFrame, base_waypoints_to_route, compute_bounds,  # noqa: E402
                         load_mpc_config)
from train.route_map import RouteMap  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(rt.ROOT / "configs" / "robot.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=20, help="planning calls to time")
    a = ap.parse_args()
    cfg = rt.load_robot_config(a.config, a.set)

    t0 = time.monotonic()
    pol = rt.Policy(cfg.policy)
    print(f"GPDT epoch {pol.epoch} loaded on {pol.device} in {time.monotonic() - t0:.1f} s")
    mcfg = load_mpc_config(rt.abs_path(cfg.mpc_config), cfg.mpc_overrides)
    t0 = time.monotonic()
    mpc = PipeMPC(mcfg)
    print(f"MPC built in {time.monotonic() - t0:.1f} s")
    rm = RouteMap(str(rt.abs_path(cfg.map.graph)), pol.layout)
    start, goal, route = rt.plan_route(rm, cfg.map)
    fc = mcfg.frame
    frame = RouteFrame(route, fc.corner_radius, fc.resample_ds, fc.end_extension_m)
    R = mcfg.pipe.radius if mcfg.pipe.radius is not None else rm.graph["pipe_diameter"] / 2
    print(f"route {rt.route_ahead(route, 0, 1e9).shape[0]} pts, goal {goal.round(2).tolist()}, R {R}")

    rng = np.random.default_rng(0)
    T, (h, w) = pol.context_size, pol.image_size
    rgb = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    img = rt.camera_frame(rgb, cfg.camera, (h, w))
    scan = rt.scan_ranges(np.full(500, 0.2, np.float32), 0.0, 2 * np.pi / 500, cfg.lidar, pol.n_beams)
    imgs, scans = np.stack([img] * T), np.stack([scan] * T)
    gmap = rm.render(start[:2], float(start[2]), rt.route_ahead(route, 0, cfg.map.map_lookahead_m))
    print(f"inputs: images {imgs.shape}, scans {scans.shape}, goal map {gmap.shape}")

    plan_ms, solve_ms = [], []
    fx = frame.to_frame(start)
    state = MPCState(float(fx[0]), float(fx[1]), float(fx[2]), 0.0, 0.0)
    for i in range(a.n + 1):
        tic = time.monotonic()
        wp = pol.plan(imgs, scans, gmap)
        if i:                                               # first call includes CUDA warm-up
            plan_ms.append((time.monotonic() - tic) * 1000)
        best = rt.choose_sample(wp)
        tau = base_waypoints_to_route(wp[best], start, frame, hint=float(fx[0]), window=fc.search_window_m)
        now = time.monotonic()
        mpc.set_reference(tau, now, state)
        res = mpc.solve(state, compute_bounds(R, R, 0.0, 0.0, mcfg), now, frame.kappa, frame.tangent)
        mpc.note_command(res.v_cmd, res.omega_cmd)
        if i:
            solve_ms.append(res.solve_ms)
    print(f"plan  {np.median(plan_ms):6.1f} ms median, {np.max(plan_ms):6.1f} max  ({cfg.policy.n_samples} samples, "
          f"amp {cfg.policy.amp})")
    print(f"solve {np.median(solve_ms):6.1f} ms median, {np.max(solve_ms):6.1f} max  (budget {mcfg.max_solve_ms} ms)")
    print(f"last plan end point (base_link) {wp[best, -1].round(3).tolist()}, MPC v {res.v_cmd:.3f} w {res.omega_cmd:.3f} "
          f"status {res.status}")


if __name__ == "__main__":
    main()
