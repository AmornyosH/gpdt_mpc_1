# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

**GPDT-MPC**: a visual navigation transformer for an in-pipe rover whose trajectory head is a
**Gaussian-Process-guided diffusion head (GPDQ)**, with a **model predictive controller (MPC)** as the
low-level controller.

**Robot**: Waveshare UGV Rover (skid-steer) with an onboard **NVIDIA Jetson Orin Nano**. All
deployed code (planner inference + MPC) must run on the Orin Nano: keep inference light (consider
TensorRT/ONNX export, few diffusion steps) and target the acados back-end for real-time MPC there.
Training and CasADi prototyping happen on the desktop PC.

```
camera images + goal ──► visual navigation transformer (encoder, NoMaD-style)
                              │ context embedding
                              ▼
                   GPDQ: diffusion head, GP-guided denoising ──► N samples (N, 8, 3) in pipe_t
                              │ select sample (e.g. medoid; later a Q-network)
                              ▼ τ_ref (8, 3) = (s, d, ψ), 0.25 s spacing, 4 Hz
lidar / IMU / odom ──► MPC (10 Hz, pipe frame, safety constraints) ──► /cmd_vel (v, ω)
```

- **Planner** (transformer + GPDQ): runs at 4 Hz, outputs 8 waypoints `(s, d, ψ)` in the pipe frame `pipe_t`.
- **MPC**: runs at 10 Hz, tracks the planner trajectory while keeping the rover from tipping over or
  hitting the pipe wall. Full spec: [MPC_CONTROLLER.md](MPC_CONTROLLER.md).
- The planner/MPC interface is the `(n_waypoints, 3)` array described in MPC_CONTROLLER.md §3 and §6.
  Keep it stable; if it must change, update the spec, `configs/mpc.yaml` (`mpc.reference`) and the tests together.

## Status

- Done: MPC v0 (`control/mpc/`, CasADi + IPOPT), unit tests, manual-waypoint ROS2 test node.
- To do: transformer encoder, GPDQ diffusion head, training pipeline, planner ROS2 node, acados back-end,
  curvature (κ ≠ 0), recovery loop, Q-network sample selection.

## Layout

| Path | Contents |
|---|---|
| `control/mpc/` | Pure-Python MPC (no ROS): `types.py` data classes, `config.py` typed config, `model.py` curvilinear unicycle + RK4, `reference.py` spline reference, `solver.py` `PipeMPC`, `safety.py` bounds + command supervisor |
| `configs/` | YAML configs. `mpc.yaml` = MPC + manual-waypoint node in Gazebo, `mpc_real.yaml` = same on the real rover, `mpc_open.yaml` = open-space test node |
| `sim_eval/` | ROS2 test nodes: `manual_waypoint_mpc.py` (typed waypoints, pipe bounds), `open_space_mpc.py` (typed waypoints on open ground, no pipe bound) |
| `tests/` | pytest unit tests |
| `MPC_CONTROLLER.md` | MPC specification (source of truth for MPC behaviour) |

Planned additions should follow the same split: learning code (model, GPDQ head, datasets, training) as
pure Python/PyTorch packages with no ROS imports; ROS2 wrappers only in thin nodes.

## Commands

The Python environment is `~/nomad_venv` (Python 3.10, has CasADi, ROS2 bindings).

```bash
# Unit tests (run from the repo root; the anyio plugin in this venv breaks pytest, so disable it)
~/nomad_venv/bin/python -m pytest -q -p no:anyio tests

# Manual-waypoint MPC in simulation (start the Gazebo world first)
~/nomad_venv/bin/python sim_eval/manual_waypoint_mpc.py --config configs/mpc.yaml
```

## Conventions

- **No hidden defaults**: every tunable lives in a YAML file under `configs/`. Config is loaded into
  dataclasses via `build_dataclass`, which raises on missing or unknown keys. Add a new parameter to the
  YAML *and* the dataclass; do not add default values in code.
- **Frames and units**: SI units throughout. The MPC and the diffusion output both use the pipe frame
  `pipe_t` (s along the axis, d lateral offset left +, ψ heading relative to the axis). State order
  `x = [s, d, psi, v, omega]`, control `u = [a, alpha]` (indices in `control/mpc/types.py`).
- Document array shapes in docstrings/comments, e.g. `(N, 8, 3)`.
- Keep core algorithms ROS-free and testable; reference the relevant spec section (e.g. `MPC_CONTROLLER.md §4.3`)
  in docstrings when implementing a spec item.
- Safety-related changes to the MPC (constraints, failure handling) need a matching unit test.

## Data, checkpoints, and repo size

Remote: https://github.com/AmornyosH/gpdt_mpc_1.git

- **Never commit datasets, rosbags, model checkpoints, or training outputs.** GitHub rejects files
  > 100 MB and warns > 50 MB; keep the repo small.
- Keep datasets and checkpoints outside the repo (or in git-ignored dirs such as `data/`, `datasets/`,
  `checkpoints/`, `runs/`, `logs/`, `wandb/`) and point to them via paths in config files.
- Check before committing: `git status` and `find . -size +10M -not -path './.git/*'`.
  If a large file must be shared, document where to download it instead of committing it.
