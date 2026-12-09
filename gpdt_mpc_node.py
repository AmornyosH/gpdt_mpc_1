#!/usr/bin/env python3
"""GPDT + MPC on the real Waveshare UGV Rover (ROS 2 Humble). Same pipeline as nomad_pipe/sim_eval/mpc_eval.py.

  sampling (plan_hz = 4 Hz): camera frame + scan + pose -> context of T frames
  planning (as fast as the GPU allows, newest context): GPDT samples (N, 8, 3) `base_link` at t_p -> the sample
      nearest the mean end point -> `map` (pose at t_p) -> `route` frame -> PipeMPC.set_reference
  control (1 / mpc.dt = 10 Hz): state [sigma, d, psi] from odometry in the `route` frame, v / omega from the last
      command; bounds from the pipe radius and roll / pitch; solve; supervisor; stall recovery (back off to the
      pose back_frames ago); safety caps -> /cmd_vel

Route (run.route):
  graph   from a known pipe-network graph (`map` frame) to map.goal_node. The rover must stand at map.start_pose,
          facing along it, when it is armed: odometry is anchored there (gpdt_runtime.OdomToMap).
  manual  typed in the terminal as  x,y x,y ...  [m] in the robot frame when you press Enter (x forward, y left),
          as gpdt_mpc_1's manual-waypoint node. `map` = that robot frame. Typing a path arms the node; "stop"
          disarms, "q" quits. GPDT sees a virtual pipe (manual.pipe_diameter) along the typed path in its map image.
Planner (run.planner): gpdt, or path (no GPDT, camera or lidar: the MPC tracks the route at run.path_speed).
Open space (run.open_space): no pipe walls; the lateral bound is |d| <= run.open_lateral_limit_m (run_open_space.sh).
Odometry drift is not corrected.

Safety: starts DISARMED (zero velocity) unless safety.start_enabled (graph route); arm / disarm with
    ros2 topic pub --once /gpdt_mpc/enable std_msgs/msg/Bool "{data: true}"     # false to stop
Stops (and stays armed) while the camera, scan (gpdt planner) or odometry is stale; disarms at the goal, when the
stall recovery gives up, and on Ctrl-C.

    python3 gpdt_mpc_node.py [--config configs/robot.yaml] [--set map.goal_node=7 safety.v_cap=0.1 ...]
    python3 gpdt_mpc_node.py --set run.route=manual [--waypoints "1,0 2,0.3"]
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import select
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped, Twist  # noqa: E402
from nav_msgs.msg import Odometry, Path as PathMsg  # noqa: E402
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from sensor_msgs.msg import Image, Imu, JointState, LaserScan  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402

try:
    from rclpy.executors import ExternalShutdownException  # noqa: E402
except ImportError:                                         # older rclpy
    ExternalShutdownException = KeyboardInterrupt

import gpdt_runtime as rt  # noqa: E402
from control.mpc import (MPCState, PipeMPC, RouteFrame, StallRecovery, base_waypoints_to_route,  # noqa: E402
                         compute_bounds, load_mpc_config, supervise)
from dataprep.labels import base_to_world  # noqa: E402
from train.route_map import RouteMap  # noqa: E402

PAN_JOINT = "pt_base_link_to_pt_link1"      # joint names ugv_driver expects on ugv/joint_states
TILT_JOINT = "pt_link1_to_pt_link2"
_LOG_PERIOD_S = 1.0                         # status line period (logging only)
_PAN_TILT_REPEAT_S = (0.5, 5.0)             # pan-tilt lock: publish every 0.5 s for the first 5 s (start-up only)
_KEYBOARD_POLL_S = 0.2                      # keyboard thread wake-up to notice quit (UI only)


@dataclass
class RouteGeo:
    """One route and everything derived from it, all `map`. Swapped as a whole when a new manual path is typed."""
    name: str
    start: np.ndarray           # (3,) [x, y, yaw] pose of the rover when armed
    goal: np.ndarray            # (2,)
    route: np.ndarray           # (P, 2) centreline polyline, start -> goal
    frame: RouteFrame
    rm: RouteMap | None         # map-image renderer (gpdt planner only)
    R: float                    # pipe radius [m] (tilt slow-down; lateral bound unless open space)
    reach_m: float              # goal reached within this distance

    def at_goal(self, pose_map: np.ndarray, sigma: float) -> bool:
        """Within reach of the goal and near the end of the route (not passing the goal earlier on the path)."""
        near_end = sigma >= self.frame.length - self.frame.extension_m - 2 * self.reach_m
        return bool(np.hypot(*(pose_map[:2] - self.goal)) < self.reach_m and near_end)


class GpdtMpcNode(Node):
    def __init__(self, cfg: rt.RobotConfig):
        super().__init__("gpdt_mpc")
        self.cfg = cfg
        log = self.get_logger()
        run = cfg.run
        self.gpdt = run.planner == "gpdt"
        self.manual = run.route == "manual"
        if self.gpdt:
            log.info("loading GPDT ...")
            self.pol = rt.Policy(cfg.policy)
            self.layout, self.T = self.pol.layout, self.pol.context_size
        else:
            self.pol, self.T = None, 1
            self.layout = None if self.manual else rt.load_map_layout(cfg.policy.checkpoint)
        self.mcfg = load_mpc_config(rt.abs_path(cfg.mpc_config), cfg.mpc_overrides)
        self.mpc = PipeMPC(self.mcfg)
        self.n_ref = int(round(self.mcfg.horizon_steps * self.mcfg.dt / self.mcfg.reference.waypoint_dt))
        self.geo: RouteGeo | None = None if self.manual else self.graph_route()

        self.lock = threading.Lock()        # sensor state, buffers, arm state, self.geo
        self.mpc_lock = threading.Lock()    # PipeMPC (set_reference in the planner thread, solve in control)
        self.img = self.scan = self.odom = None
        self.img_t = self.scan_t = self.odom_t = -math.inf
        self.imu_rp: tuple[float, float] | None = None
        self.enabled = False
        self.epoch = 0                      # bumps on every arm: plans from an older arm are dropped
        self._reset_run()

        s = MutuallyExclusiveCallbackGroup()
        p = MutuallyExclusiveCallbackGroup()
        c = MutuallyExclusiveCallbackGroup()
        tp = cfg.topics
        self.cmd_pub = self.create_publisher(Twist, tp.cmd_vel, 1)
        self.path_pub = self.create_publisher(PathMsg, tp.plan_path, 1)
        self.joint_pub = self.create_publisher(JointState, "ugv/joint_states", 10)
        if self.gpdt:
            self.create_subscription(Image, tp.image, self.on_image, qos_profile_sensor_data, callback_group=s)
            self.create_subscription(LaserScan, tp.scan, self.on_scan, qos_profile_sensor_data, callback_group=s)
        self.create_subscription(Odometry, tp.odom, self.on_odom, 10, callback_group=s)
        if tp.imu:
            self.create_subscription(Imu, tp.imu, self.on_imu, qos_profile_sensor_data, callback_group=s)
        self.create_subscription(Bool, tp.enable, self.on_enable, 10, callback_group=s)
        self.create_timer(1.0 / cfg.plan_hz, self.sample_step, callback_group=s)
        if self.gpdt:
            self.create_timer(0.01, self.plan_step, callback_group=p)
        self.create_timer(self.mcfg.dt, self.control_step, callback_group=c)
        if cfg.pan_tilt.lock:
            self._pt_t0 = time.monotonic()
            self._pt_timer = self.create_timer(_PAN_TILT_REPEAT_S[0], self.lock_pan_tilt, callback_group=s)

        planner = f"GPDT epoch {self.pol.epoch} on {self.pol.device}" if self.gpdt else \
            f"path planner (no GPDT) at {run.path_speed} m/s"
        space = f"OPEN SPACE |d| <= {run.open_lateral_limit_m} m" if run.open_space else "pipe"
        log.info(f"{planner}; {space}; cmd_vel -> {tp.cmd_vel}")
        self.pending_arm = False
        if self.manual:
            log.info('MANUAL route: type waypoints "x,y x,y ..." [m, robot frame now: x forward, y left] and Enter '
                     'to drive; "stop" halts, "q" quits')
        else:
            g = self.geo
            log.info(f"route {len(g.route)} pts {g.name} goal {g.goal.round(2).tolist()} "
                     f"from start {g.start.round(2).tolist()} (map); pipe R {g.R:.3f} m")
            if cfg.safety.start_enabled:
                self.pending_arm = True
                log.warn("start_enabled: arming as soon as odometry arrives")
            else:
                log.info(f"DISARMED. Place the rover at the start pose, then: ros2 topic pub --once {tp.enable} "
                         "std_msgs/msg/Bool \"{data: true}\"")

    # ------------------------------------------------------------------ routes
    def _frame(self, route: np.ndarray) -> RouteFrame:
        fc = self.mcfg.frame
        return RouteFrame(route, fc.corner_radius, fc.resample_ds, fc.end_extension_m)

    def graph_route(self) -> RouteGeo:
        mc = self.cfg.map
        rm = RouteMap(str(rt.abs_path(mc.graph)), self.layout)
        start, goal, route = rt.plan_route(rm, mc)
        R = self.mcfg.pipe.radius if self.mcfg.pipe.radius is not None else rm.graph["pipe_diameter"] / 2
        name = rm.graph["nodes"][str(mc.goal_node)].get("name", str(mc.goal_node))
        return RouteGeo(name, start, goal, route, self._frame(route), rm if self.gpdt else None, R, mc.reach_radius_m)

    def manual_route(self, waypoints: np.ndarray) -> RouteGeo:
        """Typed waypoints (K, 2) in the robot frame -> RouteGeo with `map` = the robot frame when armed."""
        mc = self.cfg.manual
        step = self.layout.res_m if self.layout is not None else self.mcfg.frame.resample_ds * 5
        start, goal, route = rt.manual_route(waypoints, step)
        rm = RouteMap(rt.manual_graph(route, mc), self.layout) if self.gpdt else None
        R = self.mcfg.pipe.radius if self.mcfg.pipe.radius is not None else mc.pipe_diameter / 2
        name = f"{len(waypoints)} waypoints, {rt.path_length(route):.2f} m"
        return RouteGeo(name, start, goal, route, self._frame(route), rm, R, mc.reach_radius_m)

    def new_manual_path(self, text: str):
        """Keyboard thread: typed line -> new route, armed at the current pose."""
        try:
            wp = rt.parse_waypoints(text)
        except ValueError as e:
            self.get_logger().warn(f"could not read waypoints: {e}")
            return
        geo = self.manual_route(wp)                # outside the lock: building the map grid takes a moment
        with self.lock:
            self.geo = geo
            if self.odom is None:
                self.pending_arm = True
                self.get_logger().warn(f"new path {geo.name}: waiting for odometry on {self.cfg.topics.odom}")
                return
            self.arm()

    # ------------------------------------------------------------------ run state
    def _reset_run(self):
        self.odom2map = None
        self.imgs, self.scans = deque(maxlen=self.T), deque(maxlen=self.T)
        self.pending = None                 # newest full context waiting for the planner
        self.recov = StallRecovery(self.mcfg.recovery)
        self.sig_hint = None
        self.idx = 0                        # progress index along the route (monotone)
        self.last_ref_t = -math.inf
        self.v_cmd = self.w_cmd = 0.0
        self.stat = dict(status="", event="", solve_ms=0.0, plan_ms=0.0, n_plans=0)
        self._last_log = -math.inf

    def arm(self):
        """Anchor odometry at the route's start pose and start driving. Caller holds self.lock."""
        if self.odom is None:
            self.get_logger().error("cannot arm: no odometry yet")
            return
        if self.geo is None:
            self.get_logger().error("cannot arm: no route yet (type waypoints in the terminal)")
            return
        self._reset_run()
        self.odom2map = rt.OdomToMap(self.geo.start, self.odom[0])
        with self.mpc_lock:
            self.mpc.reset()
        self.epoch += 1
        self.enabled = True
        self.t_arm = time.monotonic()
        self.get_logger().warn(f"ARMED: driving to the goal ({self.geo.name})")

    def disarm(self, reason: str):
        if self.enabled:
            self.get_logger().warn(f"DISARMED: {reason}")
        self.enabled = False
        self.publish_cmd(0.0, 0.0)

    # ------------------------------------------------------------------ callbacks
    def on_image(self, m: Image):
        with self.lock:
            self.img, self.img_t = m, time.monotonic()

    def on_scan(self, m: LaserScan):
        with self.lock:
            self.scan, self.scan_t = m, time.monotonic()

    def on_odom(self, m: Odometry):
        """pose (3,) `odom`, roll, pitch [rad], v forward [m/s], omega [rad/s] (`base_link`)."""
        p, q = m.pose.pose.position, m.pose.pose.orientation
        roll, pitch, yaw = rt.quat_to_rpy(q.x, q.y, q.z, q.w)
        with self.lock:
            self.odom = (np.array([p.x, p.y, yaw]), roll, pitch, m.twist.twist.linear.x, m.twist.twist.angular.z)
            self.odom_t = time.monotonic()
            if self.pending_arm:
                self.pending_arm = False
                self.arm()

    def on_imu(self, m: Imu):
        q = m.orientation
        roll, pitch, _ = rt.quat_to_rpy(q.x, q.y, q.z, q.w)
        with self.lock:
            self.imu_rp = (roll, pitch)

    def on_enable(self, m: Bool):
        with self.lock:
            if not m.data:
                self.disarm("enable false")
            elif self.manual:
                self.get_logger().warn("manual route: type waypoints in the terminal to drive (enable true ignored)")
            elif not self.enabled:
                self.arm()

    def lock_pan_tilt(self):
        pt = self.cfg.pan_tilt
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [PAN_JOINT, TILT_JOINT]
        msg.position = [math.radians(pt.pan_deg), math.radians(pt.tilt_deg)]
        self.joint_pub.publish(msg)
        if time.monotonic() - self._pt_t0 > _PAN_TILT_REPEAT_S[1]:
            self._pt_timer.cancel()

    # ------------------------------------------------------------------ helpers
    def _rp(self) -> tuple[float, float]:
        return self.imu_rp if self.imu_rp is not None else (self.odom[1], self.odom[2])

    def _route_state(self, pose_map: np.ndarray, frame: RouteFrame) -> MPCState:
        """`map` pose -> MPCState in the `route` frame (v, omega filled by the MPC from the last command)."""
        fc = self.mcfg.frame
        fx = frame.to_frame(pose_map, hint=self.sig_hint, window=fc.search_window_m if self.sig_hint is not None else None)
        self.sig_hint = float(fx[0])
        return MPCState(float(fx[0]), float(fx[1]), float(fx[2]), float(self.odom[3]), float(self.odom[4]))

    def _stale(self, now: float) -> str:
        sc = self.cfg.safety
        checks = [("odometry", self.odom_t, sc.odom_timeout_s)]
        if self.gpdt:
            checks += [("camera", self.img_t, sc.image_timeout_s), ("scan", self.scan_t, sc.scan_timeout_s)]
        for name, t, lim in checks:
            if now - t > lim:
                return name
        return ""

    def publish_cmd(self, v: float, w: float):
        m = Twist()
        m.linear.x, m.angular.z = float(v) / self.cfg.safety.speed_scale, float(w)
        self.cmd_pub.publish(m)

    # ------------------------------------------------------------------ 4 Hz: context sampling / path planner
    def sample_step(self):
        with self.lock:
            if not self.enabled or self._stale(time.monotonic()):
                return
            geo = self.geo
            img, scan, odom = self.img, self.scan, self.odom
            pose_map = self.odom2map(odom[0])
            state = self._route_state(pose_map, geo.frame)
            sig, epoch = self.sig_hint, self.epoch
            pos = pose_map[:2]
            self.idx += int(np.argmin(np.hypot(*(geo.route[self.idx:self.idx + 400] - pos).T)))
            idx = self.idx
            if not self.gpdt:                   # path planner: the reference is the route centreline itself
                tau = rt.path_reference(state.s, self.cfg.run.path_speed, self.n_ref, self.mcfg.reference.waypoint_dt)
                tau[:, 0] = np.minimum(tau[:, 0], geo.frame.length - geo.frame.extension_m)   # stop at the goal
                with self.mpc_lock:
                    self.mpc.set_reference(tau, time.monotonic(), state)
                self.last_ref_t = time.monotonic()
                self.stat["n_plans"] += 1
                o2m = self.odom2map
        if not self.gpdt:
            self.publish_poses_odom([o2m.to_odom(p) for p in geo.frame.from_frame(tau)], odom[0])
            return
        rgb = rt.image_to_rgb(img.encoding, img.height, img.width, img.step, bytes(img.data))
        frame = rt.camera_frame(rgb, self.cfg.camera, self.pol.image_size)
        ranges = rt.scan_ranges(scan.ranges, scan.angle_min, scan.angle_increment, self.cfg.lidar, self.pol.n_beams)
        with self.lock:
            if epoch != self.epoch:
                return
            self.imgs.append(frame)
            self.scans.append(ranges)
            if len(self.imgs) == self.T:
                self.pending = dict(t=time.monotonic(), imgs=np.stack(self.imgs), scans=np.stack(self.scans),
                                    pose_map=pose_map, pose_odom=odom[0].copy(), state=state, sig=sig, idx=idx,
                                    epoch=epoch, geo=geo)

    # ------------------------------------------------------------------ planner (own thread)
    def plan_step(self):
        with self.lock:
            job, self.pending = self.pending, None
        if job is None:
            return
        pm, geo = job["pose_map"], job["geo"]
        gmap = geo.rm.render(pm[:2], float(pm[2]), rt.route_ahead(geo.route, job["idx"], self.cfg.map.map_lookahead_m))
        tic = time.monotonic()
        wp = self.pol.plan(job["imgs"], job["scans"], gmap)                     # (N, H, 3) `base_link` at t_p
        ms = (time.monotonic() - tic) * 1000
        best = rt.choose_sample(wp)
        tau = base_waypoints_to_route(wp[best], pm, geo.frame, hint=job["sig"], window=self.mcfg.frame.search_window_m)
        with self.lock:
            if job["epoch"] != self.epoch or not self.enabled:
                return
            with self.mpc_lock:
                self.mpc.set_reference(tau, job["t"], job["state"])
            self.last_ref_t = job["t"]
            self.stat["plan_ms"], self.stat["n_plans"] = ms, self.stat["n_plans"] + 1
        world = base_to_world(np.asarray(wp[best], dtype=np.float64), job["pose_odom"])
        self.publish_poses_odom(world, job["pose_odom"])

    def publish_poses_odom(self, poses, pose_odom: np.ndarray):
        """Plan poses (H, 3) `odom`, preceded by the robot pose -> nav_msgs/Path in `odom` (RViz)."""
        msg = PathMsg()
        msg.header.frame_id = "odom"
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y, yaw in np.vstack([np.asarray(pose_odom)[None], np.asarray(poses)]):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    # ------------------------------------------------------------------ 10 Hz: MPC + recovery + safety
    def control_step(self):
        now = time.monotonic()
        with self.lock:
            if not self.enabled:
                self.publish_cmd(0.0, 0.0)
                return
            stale = self._stale(now)
            if stale:
                self.publish_cmd(0.0, 0.0)
                self.get_logger().warn(f"stopped: {stale} stale", throttle_duration_sec=_LOG_PERIOD_S)
                return
            geo = self.geo
            t = now - self.t_arm
            pose_map = self.odom2map(self.odom[0])
            state = self._route_state(pose_map, geo.frame)
            roll, pitch = self._rp()
            v_meas, w_meas = self.odom[3], self.odom[4]
            ref_age = now - self.last_ref_t
            epoch, rc = self.epoch, self.recov
            if geo.at_goal(pose_map, state.s):
                self.disarm(f"goal reached in {t:.1f} s")
                return
        b = compute_bounds(geo.R, geo.R, roll, pitch, self.mcfg)
        if self.cfg.run.open_space:
            b = dataclasses.replace(b, d_max=self.cfg.run.open_lateral_limit_m)
        rc.observe(t, pose_map, v_meas, w_meas)
        if rc.should_recover():
            ev = rc.start(t, pose_map)
            if ev is None:
                with self.lock:
                    if epoch == self.epoch:
                        self.disarm("stuck: stall recovery gave up at this place")
                return
            self.get_logger().warn(f"stall at {ev.pose_start[:2].round(2).tolist()} (map): backing off "
                                   f"{ev.back_frames} frames to {ev.target[:2].round(2).tolist()}")
        with self.mpc_lock:
            if rc.active is not None:
                v, w, done = rc.command(t, pose_map)
                if done:
                    self.mpc.reset(keep_reference=True)
                status, event, solve_ms = "recovery", "recovery", 0.0
            else:
                res = self.mpc.solve(state, b, now, geo.frame.kappa, geo.frame.tangent)
                v, w, event = supervise(res, roll, pitch, ref_age, self.mcfg)
                status, solve_ms = res.status, res.solve_ms
            self.mpc.note_command(v, w)
        sc = self.cfg.safety
        v = float(np.clip(v, -sc.v_cap, sc.v_cap))
        w = float(np.clip(w, -sc.w_cap, sc.w_cap))
        if abs(v) < 1e-3 and abs(w) < sc.min_turn_w:
            w = 0.0
        with self.lock:
            if not self.enabled or epoch != self.epoch:
                return
            self.v_cmd, self.w_cmd = v, w
            self.stat.update(status=status, event=event, solve_ms=solve_ms)
            self.publish_cmd(v, w)
            if now - self._last_log > _LOG_PERIOD_S:
                self._last_log = now
                st = self.stat
                self.get_logger().info(
                    f"t {t:6.1f} s  s {state.s:6.2f} d {state.d:+.3f} psi {math.degrees(state.psi):+5.1f} deg  "
                    f"cmd v {v:+.3f} w {w:+.2f}  {st['status']}{' ' + st['event'] if st['event'] else ''}  "
                    f"solve {st['solve_ms']:.0f} ms plan {st['plan_ms']:.0f} ms (#{st['n_plans']})  "
                    f"to goal {np.hypot(*(pose_map[:2] - geo.goal)):.2f} m")


def read_keyboard(node: GpdtMpcNode, quit_event: threading.Event):
    """Manual route: each typed line is a new path; "stop" disarms; "q" (or Ctrl-D) quits."""
    interactive = sys.stdin.isatty()
    while not quit_event.is_set():
        ready, _, _ = select.select([sys.stdin], [], [], _KEYBOARD_POLL_S)
        if not ready:
            continue
        line = sys.stdin.readline()
        if line == "":                              # end of input
            if interactive:
                quit_event.set()
            return
        text = line.strip()
        if text in ("q", "quit", "exit"):
            quit_event.set()
            return
        if text == "stop":
            with node.lock:
                node.disarm("stopped by user")
        elif text:
            node.new_manual_path(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(rt.ROOT / "configs" / "robot.yaml"))
    ap.add_argument("--set", nargs="*", action="extend", default=[],
                    help="overrides key=value, e.g. map.goal_node=7 (may be given more than once)")
    ap.add_argument("--waypoints", help='manual route: start with this path, e.g. "1,0 2,0.3"')
    a, ros_args = ap.parse_known_args()
    cfg = rt.load_robot_config(a.config, a.set)
    if a.waypoints and cfg.run.route != "manual":
        ap.error("--waypoints needs run.route=manual")
    # Own signal handling: rclpy's handler shuts the context down first, and the zero-velocity command in `finally`
    # could then not be sent. Ctrl-C and SIGTERM both raise KeyboardInterrupt in this thread instead.
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = GpdtMpcNode(cfg)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    quit_event = threading.Event()
    if cfg.run.route == "manual":
        if a.waypoints:
            node.new_manual_path(a.waypoints)
        threading.Thread(target=read_keyboard, args=(node, quit_event), daemon=True).start()
    try:
        while rclpy.ok() and not quit_event.is_set():
            ex.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        quit_event.set()
        node.enabled = False
        for _ in range(3):
            node.publish_cmd(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
