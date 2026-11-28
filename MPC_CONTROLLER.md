# MPC controller specification (v0 — basic tracking with safety constraints)

Scope of v0: track the trajectory predicted by the diffusion head with a model predictive
controller that **keeps the rover from tipping over or hitting the pipe wall**.
**Out of scope for v0:** recovery loop, backtracking, tabu memory, feedback to the policy,
Q-network selection, obstacle (debris) constraints. Keep the code structured so these can be
added later without rewriting the core.

Defaults below are starting values; the real values live in `configs/mpc.yaml`.

---

## 1. Where the MPC sits

```
diffusion head ──► N samples (N, 8, 3) in pipe_t ──► select (medoid, MODEL_SPEC §6)
                                                          │  reference τ_ref (8, 3), 0.25 s spacing
                                                          ▼
lidar /scan ──► pipe-frame fit (d, ψ, R, κ) ──►  MPC (10 Hz)  ──► /cmd_vel (v, ω)
IMU /imu/data ──► roll, pitch ───────────────►  (bounds)
odometry ──► progress s since plan time ─────►
```

- Policy (planner) rate: 4 Hz (new τ_ref every 0.25 s).
- MPC rate: 10 Hz (dt = 0.1 s). Each MPC cycle uses the latest τ_ref.
- Code lives in `pipe_policy/control/mpc/` (pure Python, no ROS) and is wrapped by a node in
  `ros2_ws/src/pipe_policy_ros/` (`mpc_node.py`).

---

## 2. Coordinates and state

The MPC works directly in the **pipe frame** (same coordinates as the diffusion output), which
makes the wall and tip-over constraints simple bounds on d.

| Symbol | Meaning | Unit | Source each cycle |
|---|---|---|---|
| s | progress along the pipe axis since the current plan was made | m | odometry poses projected onto the frame frozen at plan time (`pipe_t`) |
| d | signed lateral offset of robot centre from the centreline (left +) | m | current lidar pipe-frame fit |
| ψ | robot heading minus pipe-axis heading | rad | current lidar fit (or IMU yaw − axis yaw) |
| v | forward speed (state, so acceleration can be limited) | m/s | fused odometry |
| ω | yaw rate (state, so yaw acceleration can be limited) | rad/s | IMU gyro z |

State x = [s, d, ψ, v, ω]. Controls u = [a, α] (linear and angular acceleration).
When a new τ_ref arrives, s is reset to 0 for the new plan (the reference starts at the robot).

### 2.1 Kinematic model (unicycle in a curvilinear frame)

The Waveshare UGV Rover is skid-steer; at in-pipe speeds a unicycle model is adequate.

```
ṡ = v·cos ψ / (1 − κ·d)
ḋ = v·sin ψ
ψ̇ = ω − κ·ṡ
v̇ = a
ω̇ = α
```

κ = centreline curvature from the fit (κ = 0 for a straight-line fit; start with κ = 0 in v0,
add the arc fit later). Discretise with RK4 at dt = 0.1 s.

---

## 3. Reference from the diffusion head

Input: selected sample τ_ref = [(s_k, d_k, ψ_k)], k = 1..8, at t_k = 0.25·k s (de-normalised, metres/rad).

1. Prepend the current state at t = 0: (0, d_0, ψ_0).
2. Fit a cubic spline per channel through the 9 points (use `scipy.interpolate.CubicSpline`,
   natural boundary). Wrap ψ before fitting.
3. Sample the spline at the MPC grid t = j·dt, j = 0..N, giving s_ref, d_ref, ψ_ref.
4. Reference speed: v_ref = ds_ref/dt (spline derivative), clipped to [0, v_max].
5. Between policy updates, shift the reference by the time elapsed since it was produced.

**Adapter for robot-frame waypoints** (e.g. raw NoMaD output): NoMaD's normalised (x, y)
waypoints → multiply by the metric waypoint spacing → transform into `pipe_t` with the current
pipe-frame fit (s = projection on the axis, d = projection on the normal, ψ from consecutive
waypoint headings) → then steps 1–5. Implement as `robot_waypoints_to_pipe(wp, frame, spacing)`.

---

## 4. Optimal control problem

Horizon N = 20 steps (2.0 s, matches the diffusion horizon).

### 4.1 Cost

```
J = Σ_{j=0}^{N-1} [ q_s (s_j − s_ref,j)² + q_d (d_j − d_ref,j)² + q_ψ (ψ_j − ψ_ref,j)²
                  + q_v (v_j − v_ref,j)²  + r_a a_j² + r_α α_j² ]
  + terminal: Q_N on (s, d, ψ) at j = N
  + ρ_2 Σ ε_j² + ρ_1 Σ ε_j            (slack penalties, §4.3)
```

Starting weights: q_s = 1, q_d = 20, q_ψ = 5, q_v = 1, r_a = 0.5, r_α = 0.5, Q_N = 5× stage,
ρ_1 = 1e3, ρ_2 = 1e4. q_d is high on purpose: lateral position is what keeps the rover safe in a pipe.

### 4.2 Hard constraints (actuator limits)

| Constraint | Default | Notes |
|---|---|---|
| 0 ≤ v ≤ v_max | v_max = 0.4 m/s | forward only in v0 (no reversing) |
| \|ω\| ≤ ω_max | 1.0 rad/s | TBD from rover datasheet |
| \|a\| ≤ a_max | 0.5 m/s² | |
| \|α\| ≤ α_max | 2.0 rad/s² | |

### 4.3 Safety constraints (soft, with slack ε ≥ 0)

**(a) Tip-over: lateral offset limit from pipe geometry.**
In a circular pipe of radius R, a robot whose centre sits at lateral offset d rides up the curved
wall and rolls by approximately

```
φ_roll ≈ arcsin(d / R)          (valid for track width ≪ pipe diameter)
```

so a maximum safe roll angle φ_max gives

```
|d| ≤ d_roll = R · sin(φ_max)
```

Example: R = 0.30 m, φ_max = 15° → d_roll ≈ 0.078 m. In small pipes this is usually tighter than
the wall-clearance limit, so it is the constraint that keeps the rover upright.

**(b) Wall clearance.**

```
|d| ≤ d_wall = R_free − w/2 − m_wall
```

R_free = free half-width at the robot's height from the lidar fit, w = rover width,
m_wall = 0.03 m margin.

Combined, per step j:   **|d_j| ≤ d_max + ε_j**, with d_max = min(d_roll, d_wall).

**(c) Lateral acceleration** (sharp turns while moving can also tip the rover):

```
|v_j · ω_j| ≤ a_lat_max + ε_j          a_lat_max = 0.8 m/s² (tune on the real rover)
```

**(d) Speed limit from measured tilt** (IMU feedback, recomputed every cycle and applied as the
upper bound on v):

```
v_max_eff = v_max · clip(1 − max(|roll|/φ_stop, |pitch|/θ_stop), v_min_frac, 1)
```

φ_stop = 25°, θ_stop = 25°, v_min_frac = 0.2. When roll or pitch grows (debris, rough floor,
riding up the wall), the rover slows down instead of pushing on.

Slack ε is shared by (a)–(c). A non-zero ε in the solution means a constraint was violated:
log it (§7) and treat it as unsafe (§5).

### 4.4 Solver

- Prototype: **CasADi** `Opti` with IPOPT (easy to debug on the home PC).
- Deployment: **acados** SQP-RTI with HPIPM (real-time on the Jetson Orin). Keep the model and
  constraint definitions in one place (`mpc/model.py`) so both back-ends share them.
- Warm start with the previous solution, shifted one step.
- Target solve time: < 10 ms (acados), < 50 ms (CasADi prototype).

---

## 5. Basic failure handling (v0 only — no recovery loop)

| Situation | Action |
|---|---|
| Solver fails or exceeds the time budget | apply the next control from the previous (shifted) solution; if that is also exhausted, publish v = 0, ω = 0 |
| max ε > ε_tol (0.01) | publish the solution but cap v at v_min_frac · v_max; log a `constraint_violation` event |
| \|roll\| or \|pitch\| > φ_hard (30°) | publish v = 0, ω = 0 (emergency stop), log `tip_risk` |
| No pipe-frame fit (frame_valid = False) | hold the last valid frame for ≤ 0.5 s, then stop |
| No new τ_ref for > 1.0 s | stop |

The recovery loop (resample, backtrack, tabu, escalate) is a later version.

---

## 6. Interfaces

```python
@dataclass
class MPCState:          # all in pipe_t / SI units
    s: float; d: float; psi: float; v: float; omega: float

@dataclass
class MPCBounds:         # recomputed every cycle
    d_max: float         # min(R*sin(phi_max), R_free - w/2 - m_wall)
    v_max_eff: float
    kappa: float = 0.0

class PipeMPC:
    def __init__(self, cfg: MPCConfig): ...
    def set_reference(self, tau_ref: np.ndarray, t_stamp: float, x0: MPCState) -> None:  # (8, 3)
    def solve(self, x0: MPCState, bounds: MPCBounds, t_now: float) -> MPCResult: ...

@dataclass
class MPCResult:
    v_cmd: float; omega_cmd: float          # first step, integrated from (a, α)
    x_pred: np.ndarray                      # (N+1, 5) predicted states
    u_pred: np.ndarray                      # (N, 2)
    slack_max: float
    status: str                             # "ok" | "slack" | "fail" | "timeout"
    solve_ms: float

def compute_bounds(R: float, R_free: float, roll: float, pitch: float, cfg) -> MPCBounds
def robot_waypoints_to_pipe(wp_xy: np.ndarray, frame: PipeFrame, spacing: float) -> np.ndarray  # (8, 3)
```

Command output: the MPC optimises accelerations; send `v_cmd = v_0 + a_0·dt`,
`ω_cmd = ω_0 + α_0·dt` as `geometry_msgs/Twist` on `/cmd_vel`.

### ROS2 node (`mpc_node.py`)

| Direction | Topic | Type |
|---|---|---|
| sub | `/policy/trajectory` | custom `PipeTrajectory` (8 × (s, d, ψ) + stamp + frame) |
| sub | `/scan` | `sensor_msgs/LaserScan` |
| sub | `/imu/data` | `sensor_msgs/Imu` |
| sub | `/odometry/filtered` | `nav_msgs/Odometry` |
| pub | `/cmd_vel` | `geometry_msgs/Twist` (10 Hz) |
| pub | `/mpc/predicted_path` | `nav_msgs/Path` (in `base_link`, for RViz) |
| pub | `/mpc/reference_path` | `nav_msgs/Path` (for RViz) |
| pub | `/mpc/status` | custom: status, slack_max, solve_ms, d_max, v_max_eff |

---

## 7. Logging (needed later for the Q-network and the recovery loop)

Record per MPC cycle (rosbag topic `/mpc/status` plus the reference and predicted paths):
reference τ_ref, chosen sample index, x0, bounds, predicted states, controls, slack_max, status,
solve time. These become the "feasible / infeasible" labels for learning later.

---

## 8. Config (`configs/mpc.yaml`)

```yaml
mpc:
  dt: 0.1
  horizon_steps: 20
  solver: casadi          # casadi | acados
  max_solve_ms: 50
  weights: {q_s: 1.0, q_d: 20.0, q_psi: 5.0, q_v: 1.0, r_a: 0.5, r_alpha: 0.5, terminal_scale: 5.0,
            slack_l1: 1.0e3, slack_l2: 1.0e4}
  limits: {v_max: 0.4, omega_max: 1.0, a_max: 0.5, alpha_max: 2.0, a_lat_max: 0.8}
  safety:
    phi_max_deg: 15        # roll limit used for d_roll
    phi_stop_deg: 25       # IMU-based slow-down
    theta_stop_deg: 25
    phi_hard_deg: 30       # emergency stop
    v_min_frac: 0.2
    wall_margin: 0.03
    slack_tol: 0.01
  robot: {width: TBD, track_width: TBD}   # fill from the Waveshare UGV Rover datasheet
  pipe: {radius: TBD}                       # nominal; overridden by lidar fit when valid
  timeouts: {reference_s: 1.0, frame_hold_s: 0.5}
```

---

## 9. Tests and first experiments

Unit tests (`tests/test_mpc.py`):
- [ ] RK4 model: straight-line motion with ψ = 0 keeps d constant.
- [ ] Straight pipe, start at d = +0.05, reference d = 0 → converges to |d| < 0.01 within 2 s.
- [ ] Reference pushed outside the bound (d_ref = 0.2 > d_max) → solution stays at |d| ≤ d_max,
      slack ≈ 0.
- [ ] Tilt input (roll = 20°) → v_max_eff reduced and respected.
- [ ] Lateral-acceleration constraint active in a tight turn.
- [ ] Solve-time benchmark (CasADi on the PC; acados on the Orin later).

Simulation (Gazebo, straight + one bend, no debris):
1. Reference = centreline (d = 0) to tune weights without the network.
2. Reference = recorded expert trajectories from the dataset.
3. Reference = diffusion-head samples (live).
Report: mean |d|, max |d|, max roll, % cycles with slack > 0, solve time, progress speed.

Ablation to run early: diffusion samples executed directly by pure pursuit vs through the MPC —
the expected difference is fewer wall contacts and tilt events with the MPC.
