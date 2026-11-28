#!/usr/bin/env python3
"""Open-space MPC test node: type waypoints and the MPC drives the rover through them on open ground.

Same idea as manual_waypoint_mpc.py, but for testing outside a pipe (lab floor, corridor):
  - no pipe: the tip-over / wall bound |d| <= d_max is replaced by a large `lateral_limit`, so waypoints
    can go anywhere around the robot (the IMU tilt slow-down and emergency stop stay on);
  - with curvature 0 the MPC model is the plain Cartesian unicycle (s = x, d = y, psi = yaw in the
    `path` frame), so the pipe MPC is used unchanged;
  - headings are unwrapped, so paths that turn past +-180 deg do not make the robot spin;
  - `velocity_feedback: command` builds each command from the previous command instead of the measured
    speed, so the robot cannot get stuck below the motors' dead band (v_cmd = v_measured + a dt stays
    at 0.05 m/s forever if 0.05 m/s does not move the wheels).

Run on the robot (Waveshare driver running, publishing /odom and listening on /cmd_vel):
    python3 sim_eval/open_space_mpc.py [--config configs/mpc_open.yaml] [--waypoints "1,0 1,1"]
At the prompt, type waypoints as  x,y x,y ...  in metres, in the robot's frame at the moment you press
Enter (x forward, y left). "stop" halts the robot, "q" quits. Give it at least 1 m x 1 m of free space.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))                                # repo root, for control/ and sim_eval/
from control.mpc import MPCState, PipeMPC, compute_bounds, load_mpc_config, supervise_command  # noqa: E402
from control.mpc.config import build_dataclass  # noqa: E402
from sim_eval.manual_waypoint_mpc import (  # noqa: E402
    PROGRESS_AHEAD_M, PROGRESS_BACK_M, VELOCITY_FEEDBACK, Pose2D, Topics, WaypointPath, odom_to_path, parse_waypoints, path_to_odom, project_in_window,
    quaternion_to_roll_pitch_yaw, read_keyboard, wrap_angle)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "mpc_open.yaml"
WARN_EVERY_S = 2.0              # throttle for repeated "waiting for ..." warnings (UI only, not a tunable)


@dataclass
class OpenSpaceConfig:
    use_sim_time: bool
    cruise_speed: float         # [m/s] spacing of the reference waypoints along the path
    goal_tolerance: float       # [m]
    speed_scale: float          # robot drives speed_scale x the commanded v (1.0 on the real robot)
    lateral_limit: float        # [m] replaces the pipe bound |d| <= d_max: max |y| in the path frame
    velocity_feedback: str      # "command": MPC state v, omega = last command; "odom": measured
    topics: Topics
    log_every_s: float

    def __post_init__(self):
        assert self.velocity_feedback in VELOCITY_FEEDBACK, \
            f"velocity_feedback must be one of {VELOCITY_FEEDBACK}, got '{self.velocity_feedback}'"


# ---------------------------------------------------------------------------- reference (no ROS)
def unwrap_near(angle: float, anchor: float) -> float:
    """`angle` shifted by a multiple of 2 pi to lie within pi of `anchor`."""
    return anchor + wrap_angle(angle - anchor)


def build_reference(path: WaypointPath, robot_path: Pose2D, robot_arc_length: float, psi_anchor: float,
                    cruise_speed: float, n_waypoints: int, waypoint_dt: float) -> np.ndarray:
    """Next n_waypoints points along `path` after robot_arc_length -> tau_ref (n_waypoints, 3) in `pipe_t`.

    pipe_t = path frame shifted along x to the robot (s = x - robot x, d = y). Headings are unwrapped
    starting from psi_anchor (the robot's unwrapped heading), so they are continuous across +-pi.
    """
    step_length = cruise_speed * waypoint_dt
    reference_points, previous_heading = [], psi_anchor
    for k in range(1, n_waypoints + 1):
        point, heading = path.point_and_heading_at(robot_arc_length + k * step_length)
        previous_heading = unwrap_near(heading, previous_heading)
        reference_points.append((point[0] - robot_path.x, point[1], previous_heading))
    return np.array(reference_points)


# ---------------------------------------------------------------------------- ROS node
def make_node_class():
    """Build the node class after rclpy is imported, so the helpers above can be imported without ROS."""
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry, Path as PathMsg
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    class OpenSpaceMPC(Node):
        def __init__(self, mpc_config, node_config: OpenSpaceConfig):
            super().__init__("open_space_mpc", parameter_overrides=[
                Parameter("use_sim_time", Parameter.Type.BOOL, node_config.use_sim_time)])
            self.mpc_config = mpc_config
            self.node_config = node_config
            self.mpc = PipeMPC(mpc_config)

            # latest sensor data
            self.robot_pose_odom: Pose2D | None = None
            self.forward_speed = 0.0          # [m/s] measured
            self.yaw_rate = 0.0               # [rad/s] measured
            self.roll = self.pitch = 0.0      # [rad]
            self.imu_received = False
            self.odom_frame_id = "odom"

            # last command sent, in MPC units (before speed_scale); the velocity state when feedback = command
            self.v_cmd = 0.0
            self.omega_cmd = 0.0

            # active task
            self.path: WaypointPath | None = None
            self.path_origin_odom: Pose2D | None = None
            self.plan_start_x_path = 0.0      # path-frame x of the robot when the current reference was made
            self.psi_anchor = 0.0             # robot's unwrapped path-frame heading at the last plan
            self.progress = 0.0               # [m] arc length along the path reached so far
            self.last_log_time = -math.inf
            self.last_warn_time = -math.inf

            self.typed_commands: queue.Queue[str] = queue.Queue()

            topics = node_config.topics
            self.create_subscription(Odometry, topics.odom, self.on_odom, 10)
            self.create_subscription(Imu, topics.imu, self.on_imu, qos_profile_sensor_data)
            self.cmd_vel_publisher = self.create_publisher(Twist, topics.cmd_vel, 1)
            self.predicted_path_publisher = self.create_publisher(PathMsg, topics.predicted_path, 1)
            self.reference_path_publisher = self.create_publisher(PathMsg, topics.reference_path, 1)
            self.Twist, self.PathMsg, self.PoseStamped = Twist, PathMsg, PoseStamped

            self.create_timer(mpc_config.reference.waypoint_dt, self.plan_step)   # 4 Hz, like the policy
            self.create_timer(mpc_config.dt, self.control_step)                   # 10 Hz MPC

        # ------------------------------------------------------------ callbacks
        def on_odom(self, msg) -> None:
            roll, pitch, yaw = quaternion_to_roll_pitch_yaw(msg.pose.pose.orientation)
            position = msg.pose.pose.position
            self.robot_pose_odom = Pose2D(position.x, position.y, yaw)
            self.forward_speed = msg.twist.twist.linear.x
            self.yaw_rate = msg.twist.twist.angular.z
            self.odom_frame_id = msg.header.frame_id or self.odom_frame_id
            if not self.imu_received:                 # no IMU yet: take the tilt from odometry
                self.roll, self.pitch = roll, pitch

        def on_imu(self, msg) -> None:
            self.imu_received = True
            self.roll, self.pitch, _ = quaternion_to_roll_pitch_yaw(msg.orientation)

        # ------------------------------------------------------------ typed input
        def handle_typed_command(self, text: str) -> None:
            text = text.strip()
            if text == "stop":
                self.clear_path("stopped by user")
                return
            try:
                waypoints_robot = parse_waypoints(text)
            except ValueError as error:
                self.get_logger().warn(f"could not read waypoints: {error}")
                return
            outside = np.abs(waypoints_robot[:, 1]) > self.node_config.lateral_limit
            if outside.any():
                self.get_logger().warn(f"waypoints with |y| > lateral_limit ({self.node_config.lateral_limit} m) "
                                       "cannot be reached; ignored")
                return
            # the robot frame right now becomes the path frame, so the typed (x, y) are path coordinates
            self.path_origin_odom = self.robot_pose_odom
            self.path = WaypointPath(waypoints_robot)
            self.psi_anchor = 0.0                      # the robot's heading in the path frame it just defined
            self.progress = 0.0                        # [m] arc length along the path reached so far
            self.get_logger().info(f"new path: {len(waypoints_robot)} waypoints, {self.path.length:.2f} m")
            self.plan_step()

        def clear_path(self, reason: str) -> None:
            if self.path is not None:
                self.get_logger().info(reason)
            self.path = None
            self.mpc.reference = None
            self.publish_velocity(0.0, 0.0)

        # ------------------------------------------------------------ planner (replaces the diffusion head)
        def plan_step(self) -> None:
            """Every waypoint_dt: cut the next n_waypoints reference points out of the path."""
            if self.robot_pose_odom is None:
                if not self.typed_commands.empty():
                    self.warn_throttled(f"waypoints waiting: no odometry on {self.node_config.topics.odom} yet")
                return
            while not self.typed_commands.empty():
                self.handle_typed_command(self.typed_commands.get())
            if self.path is None:
                return

            robot_path = self.robot_in_path_frame()
            robot_xy = np.array([robot_path.x, robot_path.y])
            self.progress = project_in_window(self.path, robot_xy, self.progress - PROGRESS_BACK_M,
                                              self.progress + PROGRESS_AHEAD_M)
            tolerance = self.node_config.goal_tolerance
            near_goal = np.linalg.norm(self.path.points[-1] - robot_xy) < tolerance
            if near_goal and self.progress > self.path.length - 2 * tolerance:   # at the end, not passing through
                self.clear_path("arrived at the last waypoint")
                return

            self.psi_anchor = robot_path.yaw
            settings = self.mpc_config.reference
            tau_ref = build_reference(self.path, robot_path, self.progress, self.psi_anchor,
                                      self.node_config.cruise_speed, settings.n_waypoints, settings.waypoint_dt)
            self.plan_start_x_path = robot_path.x
            self.mpc.set_reference(tau_ref, self.now(), self.current_mpc_state())

        # ------------------------------------------------------------ MPC
        def robot_in_path_frame(self) -> Pose2D:
            """Robot pose in the `path` frame, heading unwrapped near the last plan's heading."""
            pose = odom_to_path(self.robot_pose_odom, self.path_origin_odom)
            return Pose2D(pose.x, pose.y, unwrap_near(pose.yaw, self.psi_anchor))

        def current_mpc_state(self) -> MPCState:
            """Robot state in `pipe_t` of the current reference."""
            robot_path = self.robot_in_path_frame()
            if self.node_config.velocity_feedback == "command":
                v, omega = self.v_cmd, self.omega_cmd
            else:
                v, omega = self.forward_speed, self.yaw_rate
            return MPCState(s=robot_path.x - self.plan_start_x_path, d=robot_path.y, psi=robot_path.yaw,
                            v=v, omega=omega)

        def control_step(self) -> None:
            """Every dt: solve the MPC and publish /cmd_vel."""
            if self.path is None or self.mpc.reference is None:
                return
            now = self.now()
            radius = self.mpc_config.pipe.radius            # only for the tilt slow-down; d_max is replaced below
            bounds = compute_bounds(radius, free_half_width=radius, roll=self.roll, pitch=self.pitch,
                                    cfg=self.mpc_config)
            bounds = dataclasses.replace(bounds, d_max=self.node_config.lateral_limit)
            state = self.current_mpc_state()
            result = self.mpc.solve(state, bounds, now)
            v_cmd, omega_cmd, event = supervise_command(result, self.roll, self.pitch,
                                                        self.mpc.reference.age(now), self.mpc_config)
            self.publish_velocity(v_cmd, omega_cmd)
            self.publish_paths(result.x_pred)

            if event is not None:
                self.get_logger().warn(f"{event}: robot stopped")
            elif result.status != "ok":
                self.get_logger().warn(f"MPC status {result.status} (slack {result.slack_max:.3f}, "
                                       f"{result.solve_ms:.0f} ms; max_solve_ms = {self.mpc_config.max_solve_ms})")
            if now - self.last_log_time >= self.node_config.log_every_s:
                self.last_log_time = now
                robot_path = self.robot_in_path_frame()
                self.get_logger().info(
                    f"x={robot_path.x:+.2f} y={robot_path.y:+.2f} yaw={math.degrees(robot_path.yaw):+.0f}deg "
                    f"v_meas={self.forward_speed:.2f} -> v_cmd={v_cmd:.2f} w_cmd={omega_cmd:+.2f} "
                    f"[{result.status}, {result.solve_ms:.0f} ms]")

        # ------------------------------------------------------------ output
        def publish_velocity(self, v: float, omega: float) -> None:
            self.v_cmd, self.omega_cmd = float(v), float(omega)
            msg = self.Twist()
            msg.linear.x = float(v) / self.node_config.speed_scale
            msg.angular.z = float(omega)
            self.cmd_vel_publisher.publish(msg)

        def publish_paths(self, predicted_states: np.ndarray) -> None:
            """Predicted MPC states and the reference, as nav_msgs/Path in `odom` for RViz."""
            def pipe_t_to_odom(s_and_d: np.ndarray) -> np.ndarray:
                return path_to_odom(s_and_d + np.array([self.plan_start_x_path, 0.0]), self.path_origin_odom)

            reference = self.mpc.reference.sample(self.now(), self.mpc_config.dt, self.mpc_config.horizon_steps)
            reference_s_and_d = np.stack([reference["s"], reference["d"]], axis=1)
            self.predicted_path_publisher.publish(self.make_path_msg(pipe_t_to_odom(predicted_states[:, :2])))
            self.reference_path_publisher.publish(self.make_path_msg(pipe_t_to_odom(reference_s_and_d)))

        def make_path_msg(self, points_odom: np.ndarray):
            msg = self.PathMsg()
            msg.header.frame_id = self.odom_frame_id
            msg.header.stamp = self.get_clock().now().to_msg()
            for x, y in points_odom:
                pose = self.PoseStamped()
                pose.header = msg.header
                pose.pose.position.x, pose.pose.position.y = float(x), float(y)
                pose.pose.orientation.w = 1.0
                msg.poses.append(pose)
            return msg

        def warn_throttled(self, text: str) -> None:
            if self.now() - self.last_warn_time >= WARN_EVERY_S:
                self.last_warn_time = self.now()
                self.get_logger().warn(text)

        def now(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

    return OpenSpaceMPC


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--waypoints", help='start with these waypoints, e.g. "1,0 1,1"')
    args = parser.parse_args()

    mpc_config = load_mpc_config(args.config)
    node_config = build_dataclass(OpenSpaceConfig, yaml.safe_load(Path(args.config).read_text())["open_space"])

    import time

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)    # so Ctrl-C still lets us send the stop below
    node = make_node_class()(mpc_config, node_config)
    if args.waypoints:
        node.typed_commands.put(args.waypoints)

    quit_event = threading.Event()
    keyboard_thread = threading.Thread(target=read_keyboard, args=(node.typed_commands, quit_event), daemon=True)
    keyboard_thread.start()
    start_wall_time, clock_warned = time.monotonic(), False
    try:
        while rclpy.ok() and not quit_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
            if (node_config.use_sim_time and not clock_warned and time.monotonic() - start_wall_time > 3.0
                    and node.get_clock().now().nanoseconds == 0):
                node.get_logger().warn("use_sim_time is true but nothing publishes /clock: the node is frozen. "
                                       "Set open_space.use_sim_time: false on the real robot.")
                clock_warned = True
    except KeyboardInterrupt:
        pass
    finally:
        quit_event.set()
        keyboard_thread.join(timeout=1.0)
        node.publish_velocity(0.0, 0.0)       # stop the robot
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
