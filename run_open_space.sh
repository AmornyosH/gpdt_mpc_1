#!/usr/bin/env bash
# Open-space test on the real rover (lab floor, no pipe): type waypoints, the rover drives through them.
# No pipe walls: the MPC may leave the typed path sideways by up to run.open_lateral_limit_m (configs/robot.yaml).
#
#   ./run_open_space.sh                       GPDT plans, MPC tracks (needs camera + lidar)
#   ./run_open_space.sh --mpc-only            no GPDT: the MPC tracks the typed path (odometry only)
#   ./run_open_space.sh --dry                 commands go to /cmd_vel_dry, the wheels don't move
#   ./run_open_space.sh --waypoints "1,0 1,1" start with this path
#   ./run_open_space.sh --set safety.v_cap=0.1 run.path_speed=0.08     any other config override
#
# At the prompt type  x,y x,y ...  [m] in the robot frame at the moment you press Enter (x forward, y left).
# "stop" halts the rover, "q" (or Ctrl-C) quits. Give it free space around the path.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"

planner=gpdt
cmd_vel=()
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mpc-only) planner=path; shift ;;
    --dry) cmd_vel=(topics.cmd_vel=/cmd_vel_dry); shift ;;
    *) args+=("$1"); shift ;;
  esac
done

if ! python3 -c "import rclpy" 2>/dev/null; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi

exec python3 gpdt_mpc_node.py --set run.route=manual run.open_space=true "run.planner=$planner" "${cmd_vel[@]}" \
  "${args[@]}"
