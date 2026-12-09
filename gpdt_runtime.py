"""GPDT + MPC runtime pieces for the real robot. Pure Python, no ROS imports (the node is gpdt_mpc_node.py).

Frames
  `odom`      the robot driver's odometry frame (/odom). Its origin is wherever the driver started.
  `map`       the pipe-network graph frame (maps/*.json, the frame the route and goal live in).
              The rover is assumed to be at `start_pose` (map) when it is armed: map = start_pose o (odom0^-1 o odom).
  `base_link` x forward, y left, z up at the robot centre. GPDT waypoints are (H, 3) [x, y, yaw] in `base_link` at the
              planning time t_p.
Poses are [x, y, yaw] (3,) float64, yaw in rad.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image as PILImage

from model.config import ModelConfig, build_dataclass
from train.route_map import MapLayout, RouteMap, path_length

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------- config (configs/robot.yaml)
@dataclass
class MapConfig:
    graph: str                  # pipe-network graph JSON (`map` frame)
    goal_node: int              # graph node id to drive to
    goal_back_m: float          # goal = route point this far before the node (end caps / walls)
    reach_radius_m: float       # goal reached within this distance -> stop and disarm
    start_pose: list[float] | None   # [x, y, yaw] `map` pose of the rover when armed; null -> graph start_pose
    map_lookahead_m: float      # route length drawn into the map goal image


@dataclass
class PolicyConfig:
    checkpoint: str             # slim checkpoint from tools/export_checkpoint.py
    n_samples: int              # diffusion samples per planning call
    amp: str                    # bf16 | fp16 | none
    device: str                 # cuda | cpu
    seed: int


@dataclass
class TopicConfig:
    image: str
    scan: str
    odom: str
    imu: str                    # "" -> roll / pitch from the odometry orientation
    cmd_vel: str
    enable: str                 # std_msgs/Bool: true arms, false disarms
    plan_path: str              # nav_msgs/Path of the chosen GPDT plan (`odom`), for RViz


@dataclass
class CameraConfig:
    record_size: list[int]      # [w, h] the training frames were saved at (JPEG) ...
    jpeg_quality: int           # ... with this quality; repeated here before the resize to the model size


@dataclass
class LidarConfig:
    scan_min: float             # m, ranges are clipped to [scan_min, r_max] and divided by r_max
    r_max: float
    front_deg: float            # raw scan angle [deg] that points forward along base_link x (CHECK ON THE ROBOT)
    direction: int              # +1: raw angles increase anticlockwise (ROS convention), -1: clockwise


@dataclass
class SafetyConfig:
    start_enabled: bool         # false: publish zero velocity until armed on topics.enable
    image_timeout_s: float      # stop if the newest sensor message is older than this
    scan_timeout_s: float
    odom_timeout_s: float
    v_cap: float                # m/s, final |v| limit on top of the MPC limits (first runs)
    w_cap: float                # rad/s
    min_turn_w: float           # in-place |w| below this is zeroed (ugv_driver raises small in-place w to 0.2)
    speed_scale: float          # the robot drives speed_scale x the commanded v (sim 1.57, real 1.0)


@dataclass
class PanTiltConfig:
    lock: bool                  # publish ugv/joint_states once at start-up to hold the camera forward
    pan_deg: float
    tilt_deg: float


ROUTE_SOURCES = ("graph", "manual")
PLANNERS = ("gpdt", "path")


@dataclass
class RunConfig:
    route: str                  # graph: map.graph -> map.goal_node | manual: waypoints typed in the terminal
    planner: str                # gpdt: GPDT plans, MPC tracks | path: no GPDT, the MPC tracks the route itself
    open_space: bool            # true: no pipe walls, the lateral bound is |d| <= open_lateral_limit_m
    open_lateral_limit_m: float
    path_speed: float           # m/s, reference speed of the `path` planner

    def __post_init__(self):
        assert self.route in ROUTE_SOURCES, f"run.route must be one of {ROUTE_SOURCES}, got '{self.route}'"
        assert self.planner in PLANNERS, f"run.planner must be one of {PLANNERS}, got '{self.planner}'"
        assert self.open_lateral_limit_m > 0 and self.path_speed > 0


@dataclass
class ManualConfig:
    pipe_diameter: float        # m, virtual pipe around the typed path (GPDT map image; R if mpc.pipe.radius is null)
    pipe_behind_m: float        # m, virtual pipe drawn behind the start pose
    reach_radius_m: float       # m, last waypoint reached within this -> disarm


@dataclass
class RobotConfig:
    mpc_config: str
    mpc_overrides: list[str]
    plan_hz: float              # frame / scan sampling and planning rate (= training data rate)
    run: RunConfig
    manual: ManualConfig
    map: MapConfig
    policy: PolicyConfig
    topics: TopicConfig
    camera: CameraConfig
    lidar: LidarConfig
    safety: SafetyConfig
    pan_tilt: PanTiltConfig


def abs_path(p: str) -> Path:
    q = Path(p).expanduser()
    return q if q.is_absolute() else ROOT / q


def _parse_value(text: str):
    return yaml.safe_load(text)


def load_robot_config(path: str | Path, overrides: list[str] | None = None) -> RobotConfig:
    """YAML (+ dotted key=value overrides) -> RobotConfig."""
    data = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        d = data
        *head, last = key.split(".")
        for k in head:
            d = d[k]
        if last not in d:
            raise KeyError(f"unknown config key {key}")
        d[last] = _parse_value(val)
    return build_dataclass(RobotConfig, data)


# ---------------------------------------------------------------------------- poses
def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a o b: pose b given in frame a -> pose in a's parent frame. a, b (3,) [x, y, yaw]."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def inverse(a: np.ndarray) -> np.ndarray:
    """a^-1 such that compose(a, inverse(a)) == identity."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2])])


class OdomToMap:
    """`odom` pose -> `map` pose, anchored when the rover is armed (it must then be at start_pose in `map`)."""

    def __init__(self, start_pose_map: np.ndarray, odom0: np.ndarray):
        self.T = compose(np.asarray(start_pose_map, dtype=np.float64), inverse(np.asarray(odom0, dtype=np.float64)))

    def __call__(self, pose_odom: np.ndarray) -> np.ndarray:
        return compose(self.T, np.asarray(pose_odom, dtype=np.float64))

    def to_odom(self, pose_map: np.ndarray) -> np.ndarray:
        """`map` pose -> `odom` pose (inverse of __call__)."""
        return compose(inverse(self.T), np.asarray(pose_map, dtype=np.float64))


def quat_to_rpy(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


# ---------------------------------------------------------------------------- sensors -> model inputs
def image_to_rgb(encoding: str, height: int, width: int, step: int, data: bytes) -> np.ndarray:
    """sensor_msgs/Image fields -> (h, w, 3) uint8 RGB."""
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(encoding)
    if ch is None:
        raise ValueError(f"unsupported image encoding '{encoding}' (rgb8, bgr8, rgba8, bgra8)")
    a = np.frombuffer(data, np.uint8).reshape(height, step)[:, :width * ch].reshape(height, width, ch)[:, :, :3]
    return a[:, :, ::-1] if encoding.startswith("bgr") else a


def camera_frame(rgb: np.ndarray, cc: CameraConfig, size: tuple[int, int]) -> np.ndarray:
    """(h, w, 3) uint8 RGB -> (3, H, W) float32 [0, 1]: resize to record_size, JPEG, resize to the model size,
    the same steps as the training data (collector 320x240 JPEG -> converter resize)."""
    buf = io.BytesIO()
    PILImage.fromarray(np.ascontiguousarray(rgb)).resize(tuple(cc.record_size), PILImage.BILINEAR).save(
        buf, format="JPEG", quality=cc.jpeg_quality)
    im = PILImage.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((size[1], size[0]), PILImage.BILINEAR)
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0


def scan_ranges(ranges, angle_min: float, angle_inc: float, lc: LidarConfig, n_beams: int) -> np.ndarray:
    """LaserScan -> (n_beams,) float32 ranges / r_max in the training layout: beam k at k * 360 / n_beams deg
    anticlockwise from base_link x (beam 0 straight ahead). Each model beam takes the nearest raw beam; non-finite
    ranges (no return, blind sector) become r_max, as in the sim recordings."""
    r = np.asarray(ranges, dtype=np.float32)
    raw = lc.direction * (angle_min + angle_inc * np.arange(len(r)) - math.radians(lc.front_deg))
    raw = np.mod(raw, 2 * np.pi)
    want = np.arange(n_beams) * (2 * np.pi / n_beams)
    diff = np.abs(np.angle(np.exp(1j * (want[:, None] - raw[None, :]))))
    pick = r[np.argmin(diff, axis=1)]
    pick = np.clip(np.where(np.isfinite(pick), pick, lc.r_max), lc.scan_min, lc.r_max)
    return (pick / lc.r_max).astype(np.float32)


# ---------------------------------------------------------------------------- route (map frame)
def point_back(route: np.ndarray, back_m: float) -> np.ndarray:
    """`map` point back_m before the end of route (P, 2), measured along the route."""
    r = route[::-1]
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
    if cum[-1] <= back_m:
        return r[-1].copy()
    i = int(np.searchsorted(cum, back_m))
    f = (back_m - cum[i - 1]) / (cum[i] - cum[i - 1])
    return r[i - 1] + f * (r[i] - r[i - 1])


def route_ahead(route: np.ndarray, idx: int, length_m: float) -> np.ndarray:
    """Route (P, 2) `map` from point idx on, cut (interpolated) at length_m along it."""
    r = route[idx:]
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
    if cum[-1] <= length_m:
        return r
    i = int(np.searchsorted(cum, length_m))
    f = (length_m - cum[i - 1]) / (cum[i] - cum[i - 1])
    return np.vstack([r[:i], r[i - 1] + f * (r[i] - r[i - 1])])


def dense_route(route: np.ndarray, step_m: float) -> np.ndarray:
    """Resample a polyline every ~step_m (vertices kept) so the nearest-index search is smooth."""
    out = [route[0]]
    for a, b in zip(route[:-1], route[1:]):
        n = max(1, int(math.ceil(np.hypot(*(b - a)) / step_m)))
        out.extend(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.asarray(out)


def plan_route(rm: RouteMap, mc: MapConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (start_pose (3,), goal (2,), route (P, 2)), all `map`."""
    G = rm.graph
    if mc.start_pose is not None:
        start = np.asarray(mc.start_pose, dtype=np.float64)
    else:
        sp = G["start_pose"]
        start = np.array([sp["x"], sp["y"], sp["yaw"]], dtype=np.float64)
    if str(mc.goal_node) not in G["nodes"]:
        raise KeyError(f"goal_node {mc.goal_node} not in the graph (nodes {sorted(G['nodes'], key=int)})")
    node_xy = np.array(G["nodes"][str(mc.goal_node)]["xy"], dtype=float)
    goal = point_back(rm.route(start[:2], node_xy), mc.goal_back_m)
    route = np.vstack([dense_route(rm.route(start[:2], goal), rm.L.res_m), goal])
    return start, goal, route


# ---------------------------------------------------------------------------- manual waypoints (map = robot frame)
MANUAL_MIN_LENGTH_M = 0.05      # shorter typed paths are rejected (the route frame needs two distinct points)
_MANUAL_CENTRELINE_DS = 0.05    # m, centreline step of the virtual pipe graph (as the sim graphs)


def parse_waypoints(text: str) -> np.ndarray:
    """'1,0 2,0.5' -> (K, 2) [x, y] m. Raises ValueError on bad input or a path shorter than MANUAL_MIN_LENGTH_M."""
    try:
        pts = [tuple(float(v) for v in pair.split(",")) for pair in text.split()]
    except ValueError:
        raise ValueError("expected pairs like  1.0,0 2.0,0.5") from None
    if not pts or any(len(p) != 2 for p in pts):
        raise ValueError("expected pairs like  1.0,0 2.0,0.5")
    wp = np.array(pts, dtype=np.float64)
    if path_length(np.vstack([[0.0, 0.0], wp])) < MANUAL_MIN_LENGTH_M:
        raise ValueError(f"path shorter than {MANUAL_MIN_LENGTH_M} m")
    return wp


def manual_route(waypoints: np.ndarray, step_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Typed waypoints (K, 2) in the robot frame at arm time -> (start_pose (3,), goal (2,), route (P, 2)) `map`.

    `map` is the robot frame when armed, so the start pose is the origin and the route starts at the robot."""
    pts = np.vstack([[0.0, 0.0], waypoints])
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-9])   # drop repeated points
    pts = pts[keep]
    return np.zeros(3), pts[-1].copy(), dense_route(pts, step_m)


def manual_graph(route: np.ndarray, mc: ManualConfig) -> dict:
    """Route (P, 2) `map` -> one-run network graph (train/route_map.py format) of a virtual pipe along the route,
    extended pipe_behind_m behind the start along -x (the robot's back at arm time)."""
    behind = np.array([[-mc.pipe_behind_m, 0.0]]) if mc.pipe_behind_m > 0 else np.zeros((0, 2))
    xy = dense_route(np.vstack([behind, route]), _MANUAL_CENTRELINE_DS)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    return {"pipe_diameter": mc.pipe_diameter, "chamber_diameter": mc.pipe_diameter,
            "runs": {"manual": {"parent": None, "centreline": np.column_stack([s, xy]).tolist()}},
            "junctions": [],
            "nodes": {"1": {"xy": [0.0, 0.0], "chamber": False, "name": "start"},
                      "2": {"xy": route[-1].tolist(), "chamber": False, "name": "last waypoint"}},
            "start_pose": {"x": 0.0, "y": 0.0, "yaw": 0.0}}


def path_reference(sigma0: float, speed: float, n: int, waypoint_dt: float) -> np.ndarray:
    """`path` planner (no GPDT): (n, 3) [sigma, d, psi] `route` on the centreline, speed m/s ahead of sigma0."""
    k = np.arange(1, n + 1)
    return np.column_stack([sigma0 + speed * waypoint_dt * k, np.zeros(n), np.zeros(n)])


def load_map_layout(checkpoint: str) -> MapLayout:
    """MapLayout of a checkpoint without building the model (`path` planner with a graph route)."""
    import torch
    ck = torch.load(abs_path(checkpoint), map_location="cpu", weights_only=False)
    return _layout(build_dataclass(ModelConfig, ck["model_config"]), ck["map_layout"])


def _layout(mcfg: ModelConfig, m: dict) -> MapLayout:
    return MapLayout(mcfg.goal_encoder.map_size, m["res_m"], m["robot_col"], m["robot_row"],
                     m["route_width_px"], m["goal_sigma_px"])


# ---------------------------------------------------------------------------- policy
class Policy:
    """GPDT from a slim checkpoint. plan(): (T, 3, h, w), (T, N), (3, S, S) -> (n_samples, H, 3) `base_link`."""

    def __init__(self, pc: PolicyConfig):
        import torch
        from model import PipePolicy, denormalise_tau

        self.torch, self.pc = torch, pc
        self.device = torch.device(pc.device if (pc.device != "cuda" or torch.cuda.is_available()) else "cpu")
        ck = torch.load(abs_path(pc.checkpoint), map_location="cpu", weights_only=False)
        self.mcfg: ModelConfig = build_dataclass(ModelConfig, ck["model_config"])
        self.stats, self.epoch = ck["stats"], ck.get("epoch")
        self.model = PipePolicy(self.mcfg)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.denorm = denormalise_tau
        self.layout = _layout(self.mcfg, ck["map_layout"])
        self.gen = torch.Generator(device=self.device).manual_seed(pc.seed)
        dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
        if pc.amp not in (*dtypes, "none"):
            raise ValueError(f"policy.amp must be bf16, fp16 or none, got {pc.amp}")
        self.amp_dtype = dtypes.get(pc.amp)

    @property
    def context_size(self) -> int:
        return self.mcfg.context_size

    @property
    def image_size(self) -> tuple[int, int]:
        return tuple(self.mcfg.image_encoder.image_size)

    @property
    def n_beams(self) -> int:
        return self.mcfg.lidar_encoder.n_beams

    def plan(self, images: np.ndarray, scans: np.ndarray, goal_map: np.ndarray) -> np.ndarray:
        torch, dev = self.torch, self.device
        amp = self.amp_dtype is not None and dev.type == "cuda"
        with torch.no_grad(), torch.autocast(dev.type, dtype=self.amp_dtype or torch.float32, enabled=amp):
            c = self.model.encode(torch.from_numpy(images)[None].to(dev), torch.from_numpy(scans)[None].to(dev),
                                  torch.from_numpy(goal_map)[None].to(dev),
                                  torch.zeros(1, dtype=torch.bool, device=dev))
            tau = self.model.sample(c.float(), self.pc.n_samples, generator=self.gen)     # (1, N, H, 3)
        return self.denorm(tau.float(), self.stats, self.mcfg.target_norm)[0].cpu().numpy()


def choose_sample(wp: np.ndarray) -> int:
    """wp (N, H, 3) -> index of the sample whose final waypoint is nearest the samples' mean (as the sim eval)."""
    end = wp[:, -1, :2]
    return int(np.argmin(np.linalg.norm(end - end.mean(0), axis=-1)))
