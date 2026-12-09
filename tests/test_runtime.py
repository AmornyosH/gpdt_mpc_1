"""Unit tests for the frame transforms and sensor conversion in gpdt_runtime.py (no ROS, no GPU)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpdt_runtime as rt  # noqa: E402


def test_compose_inverse_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = np.r_[rng.uniform(-5, 5, 2), rng.uniform(-math.pi, math.pi)]
        b = np.r_[rng.uniform(-5, 5, 2), rng.uniform(-math.pi, math.pi)]
        np.testing.assert_allclose(rt.compose(a, rt.inverse(a)), 0, atol=1e-12)
        back = rt.compose(rt.inverse(a), rt.compose(a, b))
        np.testing.assert_allclose(back[:2], b[:2], atol=1e-12)
        assert abs(rt.wrap(back[2] - b[2])) < 1e-12


def test_odom_to_map_anchor_and_motion():
    start = np.array([0.4, 0.0, 0.0])                     # `map`
    odom0 = np.array([2.0, -1.0, math.pi / 2])            # `odom` pose at arm time
    f = rt.OdomToMap(start, odom0)
    np.testing.assert_allclose(f(odom0), start, atol=1e-12)
    # drive 1 m forward and turn left 90 deg in `odom` -> 1 m along map +x, heading +y
    moved = rt.compose(odom0, np.array([1.0, 0.0, math.pi / 2]))
    np.testing.assert_allclose(f(moved), [1.4, 0.0, math.pi / 2], atol=1e-12)


def test_scan_resample_front_offset_and_direction():
    lc = rt.LidarConfig(scan_min=0.1, r_max=4.0, front_deg=270.0, direction=1)
    n_raw = 500
    inc = 2 * math.pi / n_raw
    r = np.full(n_raw, 3.0, np.float32)
    r[int(round(math.radians(270) / inc))] = 0.5         # obstacle straight ahead in the raw scan
    r[int(round(math.radians(0) / inc))] = 1.0           # raw 0 deg = 270 deg clockwise from ahead = robot's left
    r[10:20] = np.nan                                    # blind sector -> r_max
    out = rt.scan_ranges(r, 0.0, inc, lc, 360)
    assert out.shape == (360,) and out.dtype == np.float32
    assert math.isclose(out[0], 0.5 / 4.0, rel_tol=1e-6)            # model beam 0 = ahead
    assert math.isclose(out[90], 1.0 / 4.0, rel_tol=1e-6)           # model beam 90 = left
    assert np.all(out <= 1.0) and np.all(out >= 0.1 / 4.0)
    lc_cw = rt.LidarConfig(scan_min=0.1, r_max=4.0, front_deg=270.0, direction=-1)
    out_cw = rt.scan_ranges(r, 0.0, inc, lc_cw, 360)
    assert math.isclose(out_cw[0], 0.5 / 4.0, rel_tol=1e-6)
    assert math.isclose(out_cw[270], 1.0 / 4.0, rel_tol=1e-6)       # clockwise lidar: raw 0 deg is on the right


def test_image_to_rgb_bgr_and_padding():
    h, w = 2, 3
    bgr = np.zeros((h, w, 3), np.uint8)
    bgr[..., 0] = 10                                     # blue
    bgr[..., 2] = 200                                    # red
    step = w * 3 + 4                                     # row padding
    data = np.zeros((h, step), np.uint8)
    data[:, :w * 3] = bgr.reshape(h, -1)
    rgb = rt.image_to_rgb("bgr8", h, w, step, data.tobytes())
    assert rgb.shape == (h, w, 3)
    assert np.all(rgb[..., 0] == 200) and np.all(rgb[..., 2] == 10)


# ---------------------------------------------------------------------------- manual route / open space
import pytest  # noqa: E402

from control.mpc import RouteFrame  # noqa: E402
from train.route_map import MapLayout, RouteMap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = MapLayout(size=64, res_m=0.05, robot_col=32, robot_row=48, route_width_px=3, goal_sigma_px=2.0)
MANUAL = rt.ManualConfig(pipe_diameter=0.3, pipe_behind_m=1.0, reach_radius_m=0.15)


def test_parse_waypoints():
    np.testing.assert_allclose(rt.parse_waypoints(" 1,0  2,0.5 "), [[1.0, 0.0], [2.0, 0.5]])
    for bad in ("", "1", "1,2,3", "a,b", "0,0", "0.01,0"):
        with pytest.raises(ValueError):
            rt.parse_waypoints(bad)


def test_manual_route_starts_at_robot_and_ends_at_last_waypoint():
    start, goal, route = rt.manual_route(np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]]), 0.05)
    np.testing.assert_allclose(start, 0.0)
    np.testing.assert_allclose(goal, [1.0, 1.0])
    np.testing.assert_allclose(route[0], [0.0, 0.0])
    np.testing.assert_allclose(route[-1], [1.0, 1.0])
    assert np.hypot(*np.diff(route, axis=0).T).max() <= 0.05 + 1e-9
    assert math.isclose(rt.path_length(route), 2.0, rel_tol=1e-9)


def test_manual_graph_renders_virtual_pipe_along_the_path():
    _, _, route = rt.manual_route(np.array([[2.0, 0.0]]), LAYOUT.res_m)
    rm = RouteMap(rt.manual_graph(route, MANUAL), LAYOUT)
    m = rm.render(np.zeros(2), 0.0, rt.route_ahead(route, 0, 0.7))
    assert m.shape == (3, 64, 64)
    pipe = m[0]
    assert pipe[LAYOUT.robot_row, LAYOUT.robot_col] == 1.0                    # robot inside the pipe
    assert pipe[LAYOUT.robot_row - 20, LAYOUT.robot_col] == 1.0               # 1 m ahead: pipe
    assert pipe[LAYOUT.robot_row + 10, LAYOUT.robot_col] == 1.0               # 0.5 m behind: pipe_behind_m
    assert pipe[LAYOUT.robot_row, LAYOUT.robot_col + 10] == 0.0               # 0.5 m to the side: wall
    assert m[1].sum() > 0 and m[2].max() > 0.9                                # route and goal drawn


def test_path_reference_runs_along_the_centreline():
    tau = rt.path_reference(1.0, 0.2, 8, 0.25)
    assert tau.shape == (8, 3)
    np.testing.assert_allclose(tau[:, 0], 1.0 + 0.05 * np.arange(1, 9))
    np.testing.assert_allclose(tau[:, 1:], 0.0)


def test_odom_to_map_to_odom_round_trip():
    f = rt.OdomToMap(np.zeros(3), np.array([2.0, -1.0, 0.7]))
    p = np.array([0.3, 0.4, -0.2])
    np.testing.assert_allclose(f(f.to_odom(p)), p, atol=1e-12)


def test_manual_route_frame_follows_typed_turn():
    _, _, route = rt.manual_route(np.array([[1.0, 0.0], [1.0, 1.0]]), 0.05)
    fr = RouteFrame(route, 0.15, 0.01, 2.0)
    end = fr.to_frame(np.array([1.0, 1.0, math.pi / 2]))
    assert abs(end[1]) < 1e-2 and abs(end[2]) < 1e-2                          # on the path, along it
    assert math.isclose(end[0], fr.length - fr.extension_m, abs_tol=1e-2)


def test_robot_yaml_and_run_validation():
    cfg = rt.load_robot_config(ROOT / "configs/robot.yaml",
                               ["run.route=manual", "run.planner=path", "run.open_space=true"])
    assert cfg.run.route == "manual" and cfg.run.planner == "path" and cfg.run.open_space
    with pytest.raises(AssertionError):
        rt.load_robot_config(ROOT / "configs/robot.yaml", ["run.planner=foo"])
