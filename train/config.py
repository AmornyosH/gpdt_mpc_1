"""Typed training config. Values come only from configs/train1.yaml (+ CLI overrides)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from model.config import ModelConfig, build_dataclass, merge_dicts


@dataclass
class DatasetEntry:
    name: str
    root: str
    mix: float


@dataclass
class MapConfig:
    res_m: float
    robot_col: int
    robot_row: int
    route_width_px: int
    goal_sigma_px: float


@dataclass
class GoalConfig:
    min_steps: int
    max_steps: int
    graph_attr: str
    pose_key: str
    pose_noise_m: float
    pose_noise_deg: float
    route_tolerance_m: float
    max_tries: int
    dist_cap: float
    map: MapConfig


@dataclass
class WeightRule:
    column: str
    values: list
    weight: float


@dataclass
class AugmentConfig:
    enabled: bool
    brightness: float
    contrast: float
    saturation: float
    hue: float
    blur_prob: float
    blur_sigma: list[float]
    crop_scale: list[float]
    scan_noise_std: float
    beam_dropout_max: float


@dataclass
class SyntheticConfig:
    n_train: int
    n_val: int


@dataclass
class DataConfig:
    source: str
    datasets: list[DatasetEntry]
    stats_path: str | None
    episode_kind: str
    train_split: str
    val_split: str
    num_workers: int
    pin_memory: bool
    scan_min: float
    r_max: float
    goal: GoalConfig
    weights: list[WeightRule]
    augment: AugmentConfig
    synthetic: SyntheticConfig

    def __post_init__(self):
        assert self.source in ("zarr", "synthetic"), self.source
        assert self.episode_kind in ("all", "good", "bad"), self.episode_kind


@dataclass
class OptimConfig:
    lr: float
    weight_decay: float
    betas: list[float]
    warmup_epochs: float
    min_lr_ratio: float
    grad_clip: float


@dataclass
class LoopConfig:
    epochs: int
    batch_size: int
    grad_accum: int
    amp: str
    ema_decay: float
    max_steps_per_epoch: int | None
    print_every_steps: int
    val_every_epochs: int

    def __post_init__(self):
        assert self.amp in ("bf16", "fp16", "none"), self.amp


@dataclass
class CheckpointConfig:
    dir: str
    run_name: str | None
    save_every_epochs: int


@dataclass
class TrainConfig:
    seed: int
    device: str
    init_checkpoint: str | None
    resume: str | None
    model_config: str
    model: ModelConfig
    data: DataConfig
    optim: OptimConfig
    train: LoopConfig
    checkpoint: CheckpointConfig

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _parse_value(text: str):
    return yaml.safe_load(text)          # "3e-5" -> float, "null" -> None, "[1,2]" -> list, ...


def apply_overrides(data: dict, overrides: list[str]) -> dict:
    """Apply dotted 'a.b.c=value' overrides (values parsed as YAML)."""
    for item in overrides:
        key, _, val = item.partition("=")
        if not _:
            raise ValueError(f"override must look like key=value, got '{item}'")
        node, parts = data, key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return data


def load_train_config(path: str | Path, overrides: list[str] | None = None, root: str | Path | None = None) -> TrainConfig:
    """Load train.yaml, merge the model config it points to, apply CLI overrides, build typed config.

    `model:` in train.yaml (and `model.*` overrides) are deep-merged on top of `model_config`.
    Relative `model_config` paths resolve against `root` (default: the repo root = parent of configs/).
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    data = apply_overrides(data, overrides or [])
    root = Path(root) if root else path.resolve().parent.parent
    mpath = Path(data["model_config"])
    mpath = mpath if mpath.is_absolute() else root / mpath
    data["model"] = merge_dicts(yaml.safe_load(mpath.read_text()), data.get("model") or {})
    return build_dataclass(TrainConfig, data)
