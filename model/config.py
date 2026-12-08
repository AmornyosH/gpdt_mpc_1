"""Typed model config. Values come only from configs/model1.yaml (no defaults here)."""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ImageEncoderConfig:
    backbone: str
    pretrained: bool
    image_size: list[int]
    imagenet_mean: list[float]
    imagenet_std: list[float]


@dataclass
class GoalEncoderConfig:
    in_channels: int
    map_size: int
    channels: list[int]
    kernel_size: int
    gn_groups: int


@dataclass
class LidarEncoderConfig:
    n_beams: int
    channels: list[int]
    kernel_size: int
    gn_groups: int


@dataclass
class FusionConfig:
    n_layers: int
    n_heads: int
    ffn_mult: int
    dropout: float


@dataclass
class DiffusionConfig:
    down_dims: list[int]
    kernel_size: int
    gn_groups: int
    step_embed_dim: int
    num_train_timesteps: int
    beta_schedule: str
    vp_beta_min: float
    vp_beta_max: float
    prediction_type: str
    clip_sample: bool
    clip_sample_range: float


@dataclass
class DistanceHeadConfig:
    hidden: int


@dataclass
class MSEHeadConfig:
    hidden: int


@dataclass
class DropoutConfig:
    goal_mask_prob: float
    image_drop_prob: float
    lidar_drop_prob: float


@dataclass
class LossConfig:
    lambda_dist: float


@dataclass
class ModelConfig:
    d_model: int
    context_size: int
    horizon: int
    tau_dim: int
    target_norm: str
    head: str
    debug_asserts: bool
    image_encoder: ImageEncoderConfig
    goal_encoder: GoalEncoderConfig
    lidar_encoder: LidarEncoderConfig
    fusion: FusionConfig
    diffusion: DiffusionConfig
    distance_head: DistanceHeadConfig
    mse_head: MSEHeadConfig
    dropout: DropoutConfig
    loss: LossConfig

    def __post_init__(self):
        assert self.head in ("mse", "diffusion"), self.head
        assert self.target_norm in ("mean_std", "min_max"), self.target_norm
        assert self.diffusion.prediction_type in ("epsilon", "v_prediction", "sample"), self.diffusion.prediction_type
        assert self.dropout.image_drop_prob + self.dropout.lidar_drop_prob <= 1.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def build_dataclass(cls, data: dict[str, Any]):
    """Recursively build a dataclass from a dict; unknown or missing keys raise.

    Nested dataclass fields and list[dataclass] fields are built from their type hints.
    """
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"{cls.__name__}: unknown config keys {sorted(unknown)}")
    kwargs = {}
    for name in names:
        if name not in data:
            raise KeyError(f"{cls.__name__}: missing config key '{name}'")
        tp, val = hints[name], data[name]
        if dataclasses.is_dataclass(tp):
            val = build_dataclass(tp, val)
        elif typing.get_origin(tp) is list and typing.get_args(tp) and dataclasses.is_dataclass(typing.get_args(tp)[0]):
            val = [build_dataclass(typing.get_args(tp)[0], v) for v in val]
        elif float in (tp, *typing.get_args(tp)) and isinstance(val, (int, str)) and not isinstance(val, bool):
            val = float(val)        # PyYAML reads "3e-5" (no dot) as a string
        kwargs[name] = val
    return cls(**kwargs)


def merge_dicts(base: dict, over: dict) -> dict:
    """Deep-merge over into base (returns a new dict)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge_dicts(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_model_config(path: str | Path, overrides: dict | None = None) -> ModelConfig:
    """Load configs/model1.yaml, optionally deep-merging a dict of overrides."""
    data = yaml.safe_load(Path(path).read_text())
    if overrides:
        data = merge_dicts(data, overrides)
    return build_dataclass(ModelConfig, data)
