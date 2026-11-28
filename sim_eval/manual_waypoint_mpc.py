#!/usr/bin/env python3
"""Manual-waypoint MPC node: type waypoints in the terminal and the MPC drives the rover through them.

Stands in for the diffusion planner so the MPC (MPC_CONTROLLER.md) can be tested and tuned on its own
(§9, simulation step 1). Every planner period it cuts the next n_waypoints points out of the typed path,
exactly the (n_waypoints, 3) trajectory the diffusion head will hand over later.

Run (sim first, e.g. ros2 launch ~/PhD/gpdt/nomad_nav/launch/t_junction.launch.py):
    ~/nomad_venv/bin/python sim_eval/manual_waypoint_mpc.py [--config configs/mpc.yaml] [--waypoints "1,0 2,0"]
At the prompt, type waypoints as  x,y x,y ...  in metres, in the robot's frame at the moment you press
Enter (x forward, y left). "stop" halts the robot, "q" quits.

Frames:
  odom    odometry frame (from /odom)
  path    frozen when waypoints are entered: origin = robot position, x axis = robot heading. It is treated
          as the pipe centreline frame, so the MPC safety bound |d| <= d_max limits the path-frame y.
          Enter waypoints while the robot points along the pipe.
  pipe_t  the path frame moved along its x axis to the robot at plan time t (s = 0 at the robot),
          which is the frame the MPC works in.
"""
from __future__ import annotations

import argparse
import math
import queue
import select
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # repo root, for control/
from control.mpc import MPCState, PipeMPC, compute_bounds, load_mpc_config, supervise_command  # noqa: E402
from control.mpc.config import build_dataclass  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "mpc_real.yaml"
KEYBOARD_POLL_S = 0.2           # how often the keyboard thread checks for quit (UI only, not a tunable)
PROGRESS_BACK_M = 0.1           # progress search window behind / ahead of the last progress [m]: the robot
PROGRESS_AHEAD_M = 0.5          # moves <= v_max * waypoint_dt = 0.1 m between plans, so this is generous
VELOCITY_FEEDBACK = ("command", "odom")


# ---------------------------------------------------------------------------- config
@dataclass
class Topics:
    odom: str
    imu: str
    cmd_vel: str
    predicted_path: str
    reference_path: str


@dataclass
class ManualWaypointConfig:
    use_sim_time: bool
    cruise_speed: float         # [m/s] spacing of the reference waypoints along the path
    goal_tolerance: float       # [m]
    speed_scale: float          # sim Rover drives speed_scale x the commanded v
    velocity_feedback: str      # "command": MPC state v, omega = last command (gets past the motor dead band);
                                # "odom": measured speed and yaw rate
    topics: Topics
    log_every_s: float

    def __post_init__(self):
        assert self.velocity_feedback in VELOCITY_FEEDBACK, \
            f"velocity_feedback must be one of {VELOCITY_FEEDBACK}, got '{self.velocity_feedback}'"


# ---------------------------------------------------------------------------- geometry helpers (no ROS)
def wrap_angle(angle: float) -> float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def quaternion_to_roll_pitch_yaw(q) -> tuple[float, float, float]:
    """geometry_msgs Quaternion -> (roll, pitch, yaw) [rad]."""
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def parse_waypoints(text: str) -> np.ndarray:
    """'1,0 2,0.05' -> (K, 2) array of (x, y) [m]. Raises ValueError on bad input."""
    points = [tuple(float(value) for value in pair.split(",")) for pair in text.split()]
    if not points or any(len(point) != 2 for point in points):
        raise ValueError("expected pairs like  1.0,0 2.0,0.05")
    return np.array(points)


@dataclass
class Pose2D:
    """Planar pose: x, y [m], yaw [rad]. The frame is given wherever it is used."""
    x: float
    y: float
    yaw: float


def odom_to_path(pose_odom: Pose2D, path_origin_odom: Pose2D) -> Pose2D:
    """Pose in `odom` -> pose in `path` (frame whose origin/heading is path_origin_odom)."""
    dx, dy = pose_odom.x - path_origin_odom.x, pose_odom.y - path_origin_odom.y
    cos_yaw, sin_yaw = math.cos(path_origin_odom.yaw), math.sin(path_origin_odom.yaw)
    return Pose2D(x=cos_yaw * dx + sin_yaw * dy,
                  y=-sin_yaw * dx + cos_yaw * dy,
                  yaw=wrap_angle(pose_odom.yaw - path_origin_odom.yaw))


def path_to_odom(points_path: np.ndarray, path_origin_odom: Pose2D) -> np.ndarray:
    """Points (K, 2) in `path` -> (K, 2) in `odom`."""
    cos_yaw, sin_yaw = math.cos(path_origin_odom.yaw), math.sin(path_origin_odom.yaw)
    rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
    return points_path @ rotation.T + np.array([path_origin_odom.x, path_origin_odom.y])


class WaypointPath:
    """Polyline through the typed waypoints, in the `path` frame, starting at the origin (the robot)."""

    def __init__(self, waypoints_path: np.ndarray):
        self.points = np.vstack([[0.0, 0.0], waypoints_path])                    # (K+1, 2)
        segments = np.diff(self.points, axis=0)                                  # (K, 2)
        self.segment_lengths = np.linalg.norm(segments, axis=1)
        self.segment_headings = np.arctan2(segments[:, 1], segments[:, 0])
        self.arc_length_at_point = np.concatenate([[0.0], np.cumsum(self.segment_lengths)])
        self.length = float(self.arc_length_at_point[-1])

    def project(self, point: np.ndarray) -> float:
        """Arc length of the path point nearest to `point` (2,), `path` frame."""
        best_arc_length, best_distance = 0.0, math.inf
        for index, segment_length in enumerate(self.segment_lengths):
            if segment_length == 0.0:
                continue
            start = self.points[index]
            direction = (self.points[index + 1] - start) / segment_length
            along = float(np.clip(np.dot(point - start, direction), 0.0, segment_length))
            distance = float(np.linalg.norm(start + along * direction - point))
            if distance < best_distance:
                best_distance, best_arc_length = distance, self.arc_length_at_point[index] + along
        return best_arc_length

    def point_and_heading_at(self, arc_length: float) -> tuple[np.ndarray, float]:
        """Path point (2,) and segment heading [rad] at an arc length (clipped to the path), `path` frame."""
        arc_length = float(np.clip(arc_length, 0.0, self.length))
        index = int(np.clip(np.searchsorted(self.arc_length_at_point, arc_length, side="right") - 1,
                            0, len(self.segment_lengths) - 1))
        along = arc_length - self.arc_length_at_point[index]
        heading = self.segment_headings[index]
        point = self.points[index] + along * np.array([math.cos(heading), math.sin(heading)])
        return point, float(heading)


def project_in_window(path: WaypointPath, point: np.ndarray, min_arc: float, max_arc: float) -> float:
    """Arc length of the path point nearest to `point` (2,), searching only arc lengths in [min_arc, max_arc].

    The window keeps the progress from jumping to another part of a path that crosses or revisits itself.
    """
    best_arc_length, best_distance = float(np.clip(min_arc, 0.0, path.length)), math.inf
    for index, segment_length in enumerate(path.segment_lengths):
        segment_start_arc = path.arc_length_at_point[index]
        low, high = max(0.0, min_arc - segment_start_arc), min(segment_length, max_arc - segment_start_arc)
        if segment_length == 0.0 or low > high:
            continue
        start = path.points[index]
        direction = (path.points[index + 1] - start) / segment_length
        along = float(np.clip(np.dot(point - start, direction), low, high))
        distance = float(np.linalg.norm(start + along * direction - point))
        if distance < best_distance:
            best_distance, best_arc_length = distance, segment_start_arc + along
    return best_arc_length



# ---------------------------------------------------------------------------- ROS node
def make_node_class():
    """Build the node class after rclpy is imported, so the helpers above can be imported without ROS."""
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry, Path as PathMsg
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    class ManualWaypointMPC(Node):
        def __init__(self, mpc_config, node_config: ManualWaypointConfig):
            super().__init__("manual_waypoint_mpc", parameter_overrides=[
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
            self.progress = 0.0               # [m] arc length along the path reached so far
            self.last_log_time = -math.inf

            # typed commands arrive from the keyboard thread through this queue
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
            if self.robot_pose_odom is None:
                self.get_logger().warn(f"no odometry on {self.node_config.topics.odom} yet; waypoints ignored")
                return
            try:
                waypoints_robot = parse_waypoints(text)
            except ValueError as error:
                self.get_logger().warn(f"could not read waypoints: {error}")
                return
            # the robot frame right now becomes the path frame, so the typed (x, y) are path coordinates
            self.path_origin_odom = self.robot_pose_odom
            self.path = WaypointPath(waypoints_robot)
            self.progress = 0.0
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
                return                                    # keep typed commands until odometry arrives
            while not self.typed_commands.empty():
                self.handle_typed_command(self.typed_commands.get())
            if self.path is None:
                return

            robot_path = odom_to_path(self.robot_pose_odom, self.path_origin_odom)
            robot_xy = np.array([robot_path.x, robot_path.y])
            self.progress = project_in_window(self.path, robot_xy, self.progress - PROGRESS_BACK_M,
                                              self.progress + PROGRESS_AHEAD_M)
            tolerance = self.node_config.goal_tolerance
            near_goal = np.linalg.norm(self.path.points[-1] - robot_xy) < tolerance
            if near_goal and self.progress > self.path.length - 2 * tolerance:   # at the end, not passing through
                self.clear_path("arrived at the last waypoint")
                return

            reference_settings = self.mpc_config.reference
            robot_arc_length = self.progress
            step_length = self.node_config.cruise_speed * reference_settings.waypoint_dt
            reference_points = []                                     # (s, d, psi) in pipe_t
            for k in range(1, reference_settings.n_waypoints + 1):
                point, heading = self.path.point_and_heading_at(robot_arc_length + k * step_length)
                reference_points.append((point[0] - robot_path.x, point[1], heading))

            self.plan_start_x_path = robot_path.x
            self.mpc.set_reference(np.array(reference_points), self.now(), self.current_mpc_state())

        # ------------------------------------------------------------ MPC
        def current_mpc_state(self) -> MPCState:
            """Robot state in `pipe_t` of the current reference."""
            robot_path = odom_to_path(self.robot_pose_odom, self.path_origin_odom)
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
            pipe_radius = self.mpc_config.pipe.radius
            bounds = compute_bounds(pipe_radius, free_half_width=pipe_radius,     # no lidar fit in this node
                                    roll=self.roll, pitch=self.pitch, cfg=self.mpc_config)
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
                                       f"{result.solve_ms:.0f} ms)")
            if now - self.last_log_time >= self.node_config.log_every_s:
                self.last_log_time = now
                self.get_logger().info(
                    f"s={state.s:.2f} d={state.d:+.3f} (|d|<={bounds.d_max:.3f}) psi={state.psi:+.2f} "
                    f"v={state.v:.2f} -> v_cmd={v_cmd:.2f} w_cmd={omega_cmd:+.2f} "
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
                points_path = s_and_d + np.array([self.plan_start_x_path, 0.0])
                return path_to_odom(points_path, self.path_origin_odom)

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

        def now(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

    return ManualWaypointMPC


def read_keyboard(typed_commands: queue.Queue, quit_event: threading.Event) -> None:
    """Background thread: forward each typed line to the node; 'q' or end of input quits."""
    print('Type waypoints "x,y x,y ..." [m, robot frame now], "stop", or "q" to quit.', flush=True)
    while not quit_event.is_set():
        line_ready, _, _ = select.select([sys.stdin], [], [], KEYBOARD_POLL_S)   # wake up to notice quit_event
        if not line_ready:
            continue
        line = sys.stdin.readline()
        if line == "" or line.strip() in ("q", "quit", "exit"):                # "" = end of input
            break
        if line.strip():
            typed_commands.put(line)
    quit_event.set()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--waypoints", help='start with these waypoints, e.g. "1,0 2,0"')
    args = parser.parse_args()

    mpc_config = load_mpc_config(args.config)
    node_config = build_dataclass(ManualWaypointConfig, yaml.safe_load(Path(args.config).read_text())["manual_waypoints"])

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)    # so Ctrl-C still lets us send the stop below
    node = make_node_class()(mpc_config, node_config)
    if args.waypoints:
        node.typed_commands.put(args.waypoints)

    quit_event = threading.Event()
    keyboard_thread = threading.Thread(target=read_keyboard, args=(node.typed_commands, quit_event), daemon=True)
    keyboard_thread.start()
    try:
        while rclpy.ok() and not quit_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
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
