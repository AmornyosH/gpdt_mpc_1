"""Fusion transformer over image, goal and lidar tokens."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from .config import FusionConfig

IMAGE, GOAL, LIDAR = 0, 1, 2


class FusionTransformer(nn.Module):
    """Tokens: T image + 1 goal + T lidar (= 2T + 1).

    forward: img (B, T, D), goal (B, 1, D), lidar (B, T, D) -> c (B, D), tokens (B, 2T+1, D)
    Learned type embeddings on all tokens, learned time embeddings (t-T+1 .. t) on image and lidar.
    Pre-norm encoder, mean-pool over tokens.
    """

    def __init__(self, cfg: FusionConfig, d_model: int, context_size: int):
        super().__init__()
        self.T = context_size
        self.type_emb = nn.Parameter(torch.zeros(3, d_model))
        self.time_emb = nn.Parameter(torch.zeros(context_size, d_model))
        nn.init.normal_(self.type_emb, std=0.02)
        nn.init.normal_(self.time_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, cfg.n_heads, cfg.ffn_mult * d_model, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, img: Tensor, goal: Tensor, lidar: Tensor) -> tuple[Tensor, Tensor]:
        B, T, D = img.shape
        assert T == self.T and lidar.shape == (B, T, D) and goal.shape == (B, 1, D)
        img = img + self.type_emb[IMAGE] + self.time_emb
        lidar = lidar + self.type_emb[LIDAR] + self.time_emb
        goal = goal + self.type_emb[GOAL]
        tokens = self.norm(self.encoder(torch.cat([img, goal, lidar], dim=1)))   # (B, 2T+1, D)
        return tokens.mean(dim=1), tokens
