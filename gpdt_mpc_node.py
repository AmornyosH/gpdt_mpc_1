#!/usr/bin/env python3
"""GPDT + MPC on the real Waveshare UGV Rover (ROS 2 Humble). Same pipeline as nomad_pipe/sim_eval/mpc_eval.py.

  sampling (plan_hz = 4 Hz): camera frame + scan + pose -> context of T frames
  planning (as fast as the GPU allows, newest context): GPDT samples (N, 8, 3) `base_link` at t_p -> the sample
      nearest the mean end point -> `map` (pose at t_p) -> `route` frame -> PipeMPC.set_reference
  control (1 / mpc.dt = 10 Hz): state [sigma, d, psi] from odometry in the `route` frame, v / omega from the last
      command; bounds from the pipe radius and roll / pitch; solve; supervisor; stall recovery (back off to the
      pose back_frames ago); safety caps -> /cmd_vel

The route comes from a known pipe-network graph (`map` frame). The rover must stand at map.start_pose, facing along
it, when it is armed: odometry is anchored there (gpdt_runtime.OdomToMap). Odometry drift is not corrected.

Safety: starts DISARMED (zero velocity) unless safety.start_enabled; arm / disarm with
    ros2 topic pub --once /gpdt_mpc/enable std_msgs/msg/Bool "{data: true}"     # false to stop
Stops (and stays armed) while the camera, scan or odometry is stale; disarms at the goal, when the stall recovery
gives up, and on Ctrl-C.

    python3 gpdt_mpc_node.py [--config configs/robot.yaml] [--set map.goal_node=7 safety.v_cap=0.1 ...]
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from collections import deque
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
from sensor_msgs.msg import Image, Imu, JointState, LaserScan  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402

import gpdt_runtime as rt  # noqa: E402
from control.mpc import (MPCState, PipeMPC, RouteFrame, StallRecovery, base_waypoints_to_route,  # noqa: E402
                         compute_bounds, load_mpc_config, supervise)
from dataprep.labels import base_to_world  # noqa: E402
from train.route_map import RouteMap  # noqa: E402

PAN_JOINT = "pt_base_link_to_pt_link1"      # joint names ugv_driver expects on ugv/joint_states
TILT_JOINT = "pt_link1_to_pt_link2"
_LOG_PERIOD_S = 1.0                         # status line period (logging only)
_PAN_TILT_REPEAT_S = (0.5, 5.0)             # pan-tilt lock: publish every 0.5 s for the first 5 s (start-up only)


class GpdtMpcNode(Node):
    def __init__(self, cfg: rt.RobotConfig):
        super().__init__("gpdt_mpc")
        self.cfg = cfg
        log = self.get_logger()
        log.info("loading GPDT ...")
        self.pol = rt.Policy(cfg.policy)
        self.mcfg = load_mpc_config(rt.abs_path(cfg.mpc_config), cfg.mpc_overrides)
        self.mpc = PipeMPC(self.mcfg)
        self.rm = RouteMap(str(rt.abs_path(cfg.map.graph)), self.pol.layout)
        self.start, self.goal, self.route = rt.plan_route(self.rm, cfg.map)
        fc = self.mcfg.frame
        self.frame = RouteFrame(self.route, fc.corner_radius, fc.resample_ds, fc.end_extension_m)
        self.R = self.mcfg.pipe.radius if self.mcfg.pipe.radius is not None else self.rm.graph["pipe_diameter"] / 2
        self.T = self.pol.context_size

        self.lock = threading.Lock()        # sensor state, buffers, arm state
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
        self.create_subscription(Image, tp.image, self.on_image, qos_profile_sensor_data, callback_group=s)
        self.create_subscription(LaserScan, tp.scan, self.on_scan, qos_profile_sensor_data, callback_group=s)
        self.create_subscription(Odometry, tp.odom, self.on_odom, 10, callback_group=s)
        if tp.imu:
            self.create_subscription(Imu, tp.imu, self.on_imu, qos_profile_sensor_data, callback_group=s)
        self.create_subscription(Bool, tp.enable, self.on_enable, 10, callback_group=s)
        self.create_timer(1.0 / cfg.plan_hz, self.sample_step, callback_group=s)
        self.create_timer(0.01, self.plan_step, callback_group=p)
        self.create_timer(self.mcfg.dt, self.control_step, callback_group=c)
        if cfg.pan_tilt.lock:
            self._pt_t0 = time.monotonic()
            self._pt_timer = self.create_timer(_PAN_TILT_REPEAT_S[0], self.lock_pan_tilt, callback_group=s)

        log.info(f"GPDT epoch {self.pol.epoch} on {self.pol.device}; route {len(self.route)} pts "
                 f"{self.rm.graph['nodes'][str(cfg.map.goal_node)].get('name', '')} goal {self.goal.round(2).tolist()} "
                 f"from start {self.start.round(2).tolist()} (map); pipe R {self.R:.3f} m")
        if cfg.safety.start_enabled:
            self.pending_arm = True
            log.warn("start_enabled: arming as soon as odometry arrives")
        else:
            self.pending_arm = False
            log.info(f"DISARMED. Place the rover at the start pose, then: ros2 topic pub --once {tp.enable} "
                     "std_msgs/msg/Bool \"{data: true}\"")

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
        """Anchor odometry at the start pose and start driving. Caller holds self.lock."""
        if self.odom is None:
            self.get_logger().error("cannot arm: no odometry yet")
            return
        self._reset_run()
        self.odom2map = rt.OdomToMap(self.start, self.odom[0])
        with self.mpc_lock:
            self.mpc.reset()
        self.epoch += 1
        self.enabled = True
        self.t_arm = time.monotonic()
        self.get_logger().warn("ARMED: driving to the goal")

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
            if m.data and not self.enabled:
                self.arm()
            elif not m.data:
                self.disarm("enable false")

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

    def _route_state(self, pose_map: np.ndarray) -> MPCState:
        """`map` pose -> MPCState in the `route` frame (v, omega filled by the MPC from the last command)."""
        fc = self.mcfg.frame
        fx = self.frame.to_frame(pose_map, hint=self.sig_hint,
                                 window=fc.search_window_m if self.sig_hint is not None else None)
        self.sig_hint = float(fx[0])
        return MPCState(float(fx[0]), float(fx[1]), float(fx[2]), float(self.odom[3]), float(self.odom[4]))

    def _stale(self, now: float) -> str:
        sc = self.cfg.safety
        for name, t, lim in (("camera", self.img_t, sc.image_timeout_s), ("scan", self.scan_t, sc.scan_timeout_s),
                             ("odometry", self.odom_t, sc.odom_timeout_s)):
            if now - t > lim:
                return name
        return ""

    def publish_cmd(self, v: float, w: float):
        m = Twist()
        m.linear.x, m.angular.z = float(v) / self.cfg.safety.speed_scale, float(w)
        self.cmd_pub.publish(m)

    # ------------------------------------------------------------------ 4 Hz: context sampling
    def sample_step(self):
        with self.lock:
            if not self.enabled or self._stale(time.monotonic()):
                return
            img, scan, odom = self.img, self.scan, self.odom
            pose_map = self.odom2map(odom[0])
            state = self._route_state(pose_map)
            sig, epoch = self.sig_hint, self.epoch
            pos = pose_map[:2]
            self.idx += int(np.argmin(np.hypot(*(self.route[self.idx:self.idx + 400] - pos).T)))
            idx = self.idx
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
                                    epoch=epoch)

    # ------------------------------------------------------------------ planner (own thread)
    def plan_step(self):
        with self.lock:
            job, self.pending = self.pending, None
        if job is None:
            return
        pm = job["pose_map"]
        gmap = self.rm.render(pm[:2], float(pm[2]), rt.route_ahead(self.route, job["idx"], self.cfg.map.map_lookahead_m))
        tic = time.monotonic()
        wp = self.pol.plan(job["imgs"], job["scans"], gmap)                     # (N, H, 3) `base_link` at t_p
        ms = (time.monotonic() - tic) * 1000
        best = rt.choose_sample(wp)
        tau = base_waypoints_to_route(wp[best], pm, self.frame, hint=job["sig"], window=self.mcfg.frame.search_window_m)
        with self.lock:
            if job["epoch"] != self.epoch or not self.enabled:
                return
            with self.mpc_lock:
                self.mpc.set_reference(tau, job["t"], job["state"])
            self.last_ref_t = job["t"]
            self.stat["plan_ms"], self.stat["n_plans"] = ms, self.stat["n_plans"] + 1
        self.publish_plan(wp[best], job["pose_odom"])

    def publish_plan(self, wp: np.ndarray, pose_odom: np.ndarray):
        """Chosen plan (H, 3) `base_link` at t_p -> nav_msgs/Path in `odom`."""
        world = base_to_world(np.asarray(wp, dtype=np.float64), pose_odom)
        msg = PathMsg()
        msg.header.frame_id = "odom"
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y, yaw in np.vstack([pose_odom[None], world]):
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
            t = now - self.t_arm
            pose_map = self.odom2map(self.odom[0])
            state = self._route_state(pose_map)
            roll, pitch = self._rp()
            v_meas, w_meas = self.odom[3], self.odom[4]
            ref_age = now - self.last_ref_t
            epoch, rc = self.epoch, self.recov
            if np.hypot(*(pose_map[:2] - self.goal)) < self.cfg.map.reach_radius_m:
                self.disarm(f"goal reached in {t:.1f} s")
                return
        b = compute_bounds(self.R, self.R, roll, pitch, self.mcfg)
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
                res = self.mpc.solve(state, b, now, self.frame.kappa, self.frame.tangent)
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
                    f"to goal {np.hypot(*(pose_map[:2] - self.goal)):.2f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(rt.ROOT / "configs" / "robot.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=value, e.g. map.goal_node=7")
    a, ros_args = ap.parse_known_args()
    cfg = rt.load_robot_config(a.config, a.set)
    rclpy.init(args=ros_args)
    node = GpdtMpcNode(cfg)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.enabled = False
        for _ in range(3):
            node.publish_cmd(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
