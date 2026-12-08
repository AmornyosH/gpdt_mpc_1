"""1D conditional U-Net noise-prediction network (after Diffusion Policy's ConditionalUnet1D, MIT).

forward: sample (B, H, C), timestep (B,) or scalar, global_cond (B, G) -> (B, H, C)
The time axis is H (prediction steps); channels C = tau_dim. Conditioning = concat(global_cond,
sinusoidal step embedding) applied as FiLM (scale, shift) in every residual block.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class SinusoidalPosEmb(nn.Module):
    """(B,) -> (B, dim)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / (half - 1)))
        e = x.float()[:, None] * freq[None]
        return torch.cat([e.sin(), e.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish. (B, C_in, L) -> (B, C_out, L)."""

    def __init__(self, c_in: int, c_out: int, k: int, groups: int):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.GroupNorm(groups, c_out), nn.Mish())

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class CondResBlock1D(nn.Module):
    """Residual block with FiLM conditioning. x (B, C_in, L), cond (B, G) -> (B, C_out, L)."""

    def __init__(self, c_in: int, c_out: int, cond_dim: int, k: int, groups: int):
        super().__init__()
        self.blocks = nn.ModuleList([Conv1dBlock(c_in, c_out, k, groups), Conv1dBlock(c_out, c_out, k, groups)])
        self.c_out = c_out
        self.cond = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * c_out))
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.blocks[0](x)
        scale, shift = self.cond(cond).unsqueeze(-1).chunk(2, dim=1)   # (B, C_out, 1) each
        h = scale * h + shift
        return self.blocks[1](h) + self.res(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, input_dim: int, global_cond_dim: int, down_dims: list[int],
                 kernel_size: int, n_groups: int, step_embed_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.step_encoder = nn.Sequential(SinusoidalPosEmb(step_embed_dim),
                                          nn.Linear(step_embed_dim, 4 * step_embed_dim), nn.Mish(),
                                          nn.Linear(4 * step_embed_dim, step_embed_dim))
        cond_dim = step_embed_dim + global_cond_dim
        dims = [input_dim] + list(down_dims)
        in_out = list(zip(dims[:-1], dims[1:]))
        n_res = len(in_out)
        blk = lambda a, b: CondResBlock1D(a, b, cond_dim, kernel_size, n_groups)  # noqa: E731

        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(in_out):
            last = i == n_res - 1
            self.down.append(nn.ModuleList([blk(a, b), blk(b, b),
                                            nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity()]))
        mid = dims[-1]
        self.mid = nn.ModuleList([blk(mid, mid), blk(mid, mid)])
        self.up = nn.ModuleList()
        for i, (a, b) in enumerate(reversed(in_out[1:])):
            self.up.append(nn.ModuleList([blk(2 * b, a), blk(a, a), nn.ConvTranspose1d(a, a, 4, 2, 1)]))
        self.final = nn.Sequential(Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
                                   nn.Conv1d(down_dims[0], input_dim, 1))
        self.n_down = n_res - 1   # horizon must be divisible by 2**n_down

    def forward(self, sample: Tensor, timestep: Tensor | int, global_cond: Tensor) -> Tensor:
        B, H, C = sample.shape
        assert C == self.input_dim and H % (2 ** self.n_down) == 0, sample.shape
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=sample.device)
        timestep = timestep.to(sample.device).reshape(-1).expand(B)
        cond = torch.cat([self.step_encoder(timestep).to(global_cond.dtype), global_cond], dim=-1)

        x = sample.transpose(1, 2)                              # (B, C, H)
        skips = []
        for r1, r2, down in self.down:
            x = r2(r1(x, cond), cond)
            skips.append(x)
            x = down(x)
        for r in self.mid:
            x = r(x, cond)
        for r1, r2, up in self.up:
            x = torch.cat([x, skips.pop()], dim=1)
            x = up(r2(r1(x, cond), cond))
        return self.final(x).transpose(1, 2)                    # (B, H, C)
