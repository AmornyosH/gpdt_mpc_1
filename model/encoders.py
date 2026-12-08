"""Observation encoders: camera frames, map goal, 2D lidar.

Shapes: B = batch, T = context steps, D = d_model.
No coordinate frames here except the map goal, which is robot-centred, heading up
(`base_link` at time t, rendered by RouteMap.render in gpdt/train_tools/mapgoal.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import GoalEncoderConfig, ImageEncoderConfig, LidarEncoderConfig


class ImageEncoder(nn.Module):
    """Per-frame image encoder, shared across the T context frames.

    forward: (B, T, 3, H, W) float in [0, 1] -> (B, T, D)
    ImageNet mean/std normalisation is applied here, so callers pass raw [0, 1] images.
    """

    def __init__(self, cfg: ImageEncoderConfig, d_model: int):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mean", torch.tensor(cfg.imagenet_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg.imagenet_std).view(1, 3, 1, 1), persistent=False)
        if cfg.backbone == "efficientnet_b0":
            from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

            net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if cfg.pretrained else None)
            self.backbone = net.features                       # (N, 1280, h, w)
            feat_dim = net.classifier[-1].in_features           # 1280
            self.frozen = False
        elif cfg.backbone == "dinov2_vits14":
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=cfg.pretrained)
            self.backbone.requires_grad_(False)
            feat_dim = self.backbone.embed_dim                   # 384
            self.frozen = True
        else:
            raise ValueError(f"unknown image backbone {cfg.backbone}")
        self.proj = nn.Linear(feat_dim, d_model)

    def _features(self, x: Tensor) -> Tensor:
        """(N, 3, H, W) normalised -> (N, F)."""
        if self.cfg.backbone == "efficientnet_b0":
            return F.adaptive_avg_pool2d(self.backbone(x), 1).flatten(1)
        p = self.backbone.patch_size
        h, w = (math.ceil(s / p) * p for s in x.shape[-2:])     # DINOv2 needs multiples of the patch size
        if (h, w) != tuple(x.shape[-2:]):
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        with torch.no_grad():
            return self.backbone(x)                              # CLS token (N, 384)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(self, images: Tensor) -> Tensor:
        B, T, C, H, W = images.shape
        x = images.reshape(B * T, C, H, W)
        x = (x - self.mean) / self.std
        return self.proj(self._features(x)).reshape(B, T, -1)   # (B, T, D)


class MapGoalEncoder(nn.Module):
    """Map goal encoder (from gpdt mapgoal.MapGoalViNT.map_encoder).

    Input: robot-centred route map (B, 3, S, S) in [0, 1], frame `base_link` at time t, heading up.
      ch0 pipe + manholes, ch1 route, ch2 goal blob (or where the route leaves the crop).
    forward: (B, 3, S, S) -> (B, 1, D)
    Strided conv blocks, then flatten (not pool): the route's position in the crop carries the goal.
    """

    def __init__(self, cfg: GoalEncoderConfig, d_model: int):
        super().__init__()
        layers, c_in, size = [], cfg.in_channels, cfg.map_size
        pad = cfg.kernel_size // 2
        for c_out in cfg.channels:
            layers += [nn.Conv2d(c_in, c_out, cfg.kernel_size, stride=2, padding=pad),
                       nn.GroupNorm(cfg.gn_groups, c_out), nn.SiLU()]
            c_in = c_out
            size = (size + 2 * pad - cfg.kernel_size) // 2 + 1
        self.cfg = cfg
        self.net = nn.Sequential(*layers, nn.Flatten(),
                                 nn.Linear(c_in * size * size, d_model), nn.SiLU(),
                                 nn.Linear(d_model, d_model))

    def forward(self, goal_map: Tensor) -> Tensor:
        S = self.cfg.map_size
        assert goal_map.shape[1:] == (self.cfg.in_channels, S, S), goal_map.shape
        return self.net(goal_map).unsqueeze(1)                  # (B, 1, D)


class LidarEncoder(nn.Module):
    """2D scan encoder, shared across the T scans.

    forward: (B, T, N_beams) ranges normalised by r_max -> (B, T, D)
    Every conv uses circular padding (the scan wraps at 360 deg). Keep this signature so a
    3D / PointNet encoder can be swapped in.
    """

    def __init__(self, cfg: LidarEncoderConfig, d_model: int):
        super().__init__()
        layers, c_in = [], 1
        for c_out in cfg.channels:
            layers += [nn.Conv1d(c_in, c_out, cfg.kernel_size, stride=2, padding=cfg.kernel_size // 2,
                                 padding_mode="circular"),
                       nn.GroupNorm(cfg.gn_groups, c_out), nn.GELU()]
            c_in = c_out
        self.cfg = cfg
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(2 * c_in, d_model)                # avg + max pool concat

    def forward(self, scans: Tensor) -> Tensor:
        B, T, N = scans.shape
        assert N == self.cfg.n_beams, (N, self.cfg.n_beams)
        h = self.net(scans.reshape(B * T, 1, N))                # (B*T, C, N')
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)         # (B*T, 2C)
        return self.proj(h).reshape(B, T, -1)                   # (B, T, D)
