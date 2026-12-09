# gpdt_mpc_2: GPDT + MPC on the real UGV Rover

This is a minimal bundle for running the pipe policy on the Waveshare UGV Rover (Jetson Orin, ROS 2 Humble). It is the
same pipeline as `nomad_pipe/sim_eval/mpc_eval.py`, which reached 14 of 15 pipe300 sim trials on 2026-12-08:

- **Planning:** GPDT diffusion plans 8 waypoints (2 s) from 4 fisheye frames, 4 lidar scans and a map-goal image.
- **Tracking:** an MPC tracks the plan along the route centreline.
- **Stall recovery:** after a 1 s stall the rover reverses to its pose 10 frames earlier.

Everything here was copied from `nomad_pipe` on 2026-12-08. Only the runtime code is included; there is no
training, data or simulator code.

```
gpdt_mpc_node.py          ROS 2 node (the only file with ROS imports)
run_open_space.sh         open-space test: typed waypoints, no pipe bound (GPDT or --mpc-only)
gpdt_runtime.py           config, frames, sensor -> model input, policy loading (no ROS)
configs/robot.yaml        node settings: map + goal, topics, lidar mounting, safety caps
configs/mpc.yaml          MPC settings (heading re-anchoring on, recovery back_frames [10])
checkpoints/gpdt_ep24.pt  run 20261130_014528_diffusion, epoch 24, EMA weights (62 MB, inference only)
maps/pipe300.json         pipe-network graph (`map` frame) the route and goal come from
model/ control/ dataprep/ train/   copied nomad_pipe modules the node imports (unchanged)
tools/check_offline.py    install + timing check without ROS
tools/export_checkpoint.py  make a slim checkpoint from a new training checkpoint (run on the PC)
tests/                    unit tests (frames, scan resampling, MPC)
```

## Install on the Jetson

1. Install PyTorch and torchvision from the JetPack wheels for your JetPack version. Do not use the pip defaults.
2. Install the remaining packages:

   ```bash
   pip3 install -r requirements.txt
   ```

3. Check the install and the timing without ROS:

   ```bash
   python3 tools/check_offline.py
   python3 -m pytest -q tests/
   ```

`check_offline.py` should load GPDT on cuda and print the plan and solve times. On the RTX 3060 they are 44 ms and
12 ms. On the Orin the plan should stay under 250 ms, because a new frame arrives every 0.25 s. If it doesn't, try
`--set policy.amp=fp16` or `policy.n_samples=4`.

## Run on the robot

1. Start the robot drivers on the Jetson:

   ```bash
   ros2 launch ugv_bringup bringup_lidar.launch.py     # driver, /odom, /scan, /imu/data
   ros2 launch ugv_vision camera.launch.py             # /image_raw 640x480 rgb8
   ```

2. Place the rover at the map start pose, facing along the pipe. The node takes the pose it is in when armed as
   `map.start_pose`.
3. Start the node. It starts disarmed and publishes zero velocity:

   ```bash
   source /opt/ros/humble/setup.bash
   python3 gpdt_mpc_node.py --set map.goal_node=3
   # dry run: plans and MPC output go to /cmd_vel_dry, the wheels don't move
   python3 gpdt_mpc_node.py --set topics.cmd_vel=/cmd_vel_dry
   ```

4. Arm it. Send `false` on the same topic to stop:

   ```bash
   ros2 topic pub --once /gpdt_mpc/enable std_msgs/msg/Bool "{data: true}"
   ```

Status prints once per second: route progress s, lateral offset d, heading psi, the command, the solver status and the
plan and solve times. RViz: `/gpdt_mpc/plan` (nav_msgs/Path in `odom`) is the chosen GPDT plan. To record a run:
`ros2 bag record /image_raw /scan /odom /imu/data /cmd_vel /gpdt_mpc/plan`.

## Manual waypoints (like gpdt_mpc_1)

Instead of a route from the pipe graph, type the path in the node's terminal:

```bash
python3 gpdt_mpc_node.py --set run.route=manual                     # GPDT plans, MPC tracks
python3 gpdt_mpc_node.py --set run.route=manual run.planner=path     # MPC only: tracks the typed path, no GPDT
python3 gpdt_mpc_node.py --set run.route=manual --waypoints "1,0 2,0.3"   # start with a path
```

At the prompt, type `x,y x,y ...` in metres, in the robot frame at the moment you press Enter (x forward, y left).
Pressing Enter on a path arms the node and the rover drives right away. `stop` halts it, `q` or Ctrl-C quits, and a
new path replaces the current one. In this mode the enable topic only disarms (`false`). GPDT sees a virtual pipe
(`manual.pipe_diameter`) drawn along the typed path in its map-goal image. The goal is reached within
`manual.reach_radius_m`.

## Open space (lab floor, no pipe)

```bash
./run_open_space.sh --mpc-only --dry       # first: MPC only, commands to /cmd_vel_dry, wheels don't move
./run_open_space.sh --mpc-only             # MPC only on the floor (odometry only; no camera or lidar needed)
./run_open_space.sh                        # GPDT + MPC (camera and lidar needed)
./run_open_space.sh --waypoints "1,0 1,1" --set safety.v_cap=0.1
```

This is manual-waypoint mode with `run.open_space=true`. The pipe-wall bound |d| <= d_max is replaced by
`run.open_lateral_limit_m` (1 m), and the tilt slow-down and stop stay on. The MPC-only mode drives at
`run.path_speed` (0.08 m/s). At 0.12 m/s the MPC stalled at two 90° corners 0.5 m apart, because the in-place turn
it asked for was below `safety.min_turn_w` and was zeroed. GPDT was trained in pipes, so expect odd plans on open
ground; that run tests the pipeline, not the policy.

**When the node stops:**

| Event | What the node does |
|---|---|
| Camera, scan (GPDT planner) or odometry older than 0.5 s | Zero velocity, stays armed |
| Roll or pitch over `mpc.safety.phi_hard_deg` (30°) | Zero velocity (`tip_risk`) |
| Goal reached (within `map.reach_radius_m`) | Disarms |
| Stall recovery gives up (4 back-offs at one place) | Disarms |
| Ctrl-C or SIGTERM | Disarms and sends zero velocity |
| `stop` typed (manual route) | Disarms |

## Before the first real run: check these

1. **Lidar mounting:** set `lidar.front_deg` and `lidar.direction`. The ep0002 audit found forward at about 270° in the
   raw scan. Put a box in front of the rover and confirm that model beam 0 sees it. The rear blind sector (NaN) is
   filled with r_max. The sim data had no blind sector.
2. **Map and start pose:** `maps/pipe300.json` is the sim network. For the lab pipe, make a graph in the same format
   (`runs` centrelines, `junctions`, `nodes`, `pipe_diameter`, `start_pose`). Then set `map.graph`, `map.goal_node`
   and, if needed, `map.start_pose`. The map-goal image and the MPC route frame both come from this graph and
   odometry. A wrong start pose or odometry drift shifts the route.
3. **Pipe and robot size:** `mpc.pipe.radius` (null means the graph's diameter / 2) and `mpc.robot.width` set the
   lateral bound `d_max`. Measure both on the real rover and pipe.
4. **Wheel odometry while stuck:** in the sim, odometry is ground truth. On the robot it comes from the wheel
   encoders. If the wheels spin while the rover is stuck, odometry still reports motion. The stall detector then
   doesn't fire, and the pose drifts forward. Watch the first runs for this.
5. **Camera:** the sim fisheye only approximates the real one (`nomad_pipe/SIM2REAL_CAMERA.md`). Frames are resized
   (not cropped) to 320x240, then JPEG q90 and 96x96, as in training. Keep the pan-tilt locked forward
   (`pan_tilt.lock`).
6. **Speed:** `safety.v_cap` 0.15 m/s and `w_cap` 0.8 rad/s cap the final command. `safety.speed_scale` must be 1.0
   on the robot. It was 1.57 in Gazebo.

## Test against the Gazebo pipe300 sim (home PC)

The node also drives the nomad_pipe sim. This was checked on 2026-12-08: goal 3 was reached in 136.8 s with one
back-off at tee 1. You need a GPU display (e.g. `DISPLAY=:1`):

```bash
cd ~/PhD/Packages/nomad_pipe
FISHEYE=1 EVAL_WORLD=pipe300 EVAL_SCRIPT=../../gpdt_mpc_2/gpdt_mpc_node.py sim_eval/run_tjunction_eval.sh \
  --set topics.image=/fisheye_camera/image_raw 'topics.imu=""' safety.speed_scale=1.57 pan_tilt.lock=false \
        safety.start_enabled=true map.goal_node=3
```

## New checkpoint

```bash
python3 tools/export_checkpoint.py ~/PhD/Packages/nomad_pipe/checkpoints/GPDT/<run>/last.pt checkpoints/gpdt_epXX.pt
# then set policy.checkpoint in configs/robot.yaml
```
