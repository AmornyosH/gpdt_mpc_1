"""Gaussian diffusion over waypoint trajectories (DDPM), written out like Diffusion-QL agents/diffusion.py.

Forward:  x_k = sqrt(abar_k) x_0 + sqrt(1 - abar_k) eps,  k = 0..T-1 (k = 0 is the least noisy level).
Reverse (x_0-reconstruction style), for k = T-1 .. 0:
  1. network output at (x_k, k, c)  ->  x0_hat           (predict_x0; prediction_type epsilon | v_prediction | sample)
  2. optional clip of x0_hat to +-clip_sample_range
  3. optional guidance on the clean estimate: x0_hat <- x0_hat + scale * guidance_fn(x0_hat, k, c)
  4. x_{k-1} ~ q(x_{k-1} | x_k, x0_hat) = N(coef1 x0_hat + coef2 x_k, posterior_variance)  (no noise at k = 0)
Shapes: x (B, H, C), k (B,) long, c (B, D). All values are normalised waypoints (`base_link` at t).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .config import DiffusionConfig

GuidanceFn = Callable[[Tensor, Tensor, Tensor], Tensor]


def vp_beta_schedule(T: int, b_min: float, b_max: float) -> np.ndarray:
    """Discretised VP-SDE schedule (Song et al. 2021), as Diffusion-QL vp_beta_schedule.

    alpha_i = exp(-b_min / T - (b_max - b_min) * (2i - 1) / (2 T^2)), i = 1..T; betas = 1 - alpha.
    abar_T = exp(-(b_min + b_max) / 2) > 0.
    """
    t = np.arange(1, T + 1)
    alpha = np.exp(-b_min / T - 0.5 * (b_max - b_min) * (2 * t - 1) / T ** 2)
    return 1 - alpha


def cosine_beta_schedule(T: int, s: float = 0.008) -> np.ndarray:
    """Cosine schedule (Nichol & Dhariwal 2021), as Diffusion-QL cosine_beta_schedule."""
    steps = T + 1
    x = np.linspace(0, steps, steps)
    abar = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    abar = abar / abar[0]
    return np.clip(1 - abar[1:] / abar[:-1], 0, 0.999)


def _take(a: Tensor, k: Tensor) -> Tensor:
    """a (T,), k (B,) -> (B, 1, 1) for broadcasting over (B, H, C)."""
    return a[k].view(-1, 1, 1)


class GaussianDiffusion(nn.Module):
    def __init__(self, cfg: DiffusionConfig):
        super().__init__()
        self.cfg = cfg
        self.T = cfg.num_train_timesteps
        if cfg.beta_schedule == "vp":
            betas = vp_beta_schedule(self.T, cfg.vp_beta_min, cfg.vp_beta_max)
        elif cfg.beta_schedule == "cosine":
            betas = cosine_beta_schedule(self.T)
        else:
            raise ValueError(f"unknown beta_schedule '{cfg.beta_schedule}'")
        betas = torch.as_tensor(betas, dtype=torch.float64)
        abar = torch.cumprod(1 - betas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        post_var = betas * (1 - abar_prev) / (1 - abar)
        bufs = {
            "betas": betas, "alphas_cumprod": abar,
            "sqrt_abar": abar.sqrt(), "sqrt_1m_abar": (1 - abar).sqrt(),
            "sqrt_recip_abar": (1 / abar).sqrt(), "sqrt_recipm1_abar": (1 / abar - 1).sqrt(),
            "post_mean_coef1": betas * abar_prev.sqrt() / (1 - abar),
            "post_mean_coef2": (1 - abar_prev) * (1 - betas).sqrt() / (1 - abar),
            "post_log_var": torch.log(post_var.clamp(min=1e-20)),
        }
        for name, v in bufs.items():                              # derived from config: not saved in checkpoints
            self.register_buffer(name, v.float(), persistent=False)

    # ------------------------------------------------------------------ training
    def q_sample(self, x0: Tensor, k: Tensor, noise: Tensor) -> Tensor:
        """Forward process: x0 (B, H, C), k (B,) -> x_k."""
        return _take(self.sqrt_abar, k) * x0 + _take(self.sqrt_1m_abar, k) * noise

    def target(self, x0: Tensor, k: Tensor, noise: Tensor) -> Tensor:
        """What the network is trained to output (MSE target), per prediction_type."""
        pt = self.cfg.prediction_type
        if pt == "epsilon":
            return noise
        if pt == "v_prediction":
            return _take(self.sqrt_abar, k) * noise - _take(self.sqrt_1m_abar, k) * x0
        return x0

    # ------------------------------------------------------------------ sampling
    def predict_x0(self, x_k: Tensor, k: Tensor, out: Tensor) -> Tensor:
        """Network output -> reconstructed clean trajectory x0_hat."""
        pt = self.cfg.prediction_type
        if pt == "epsilon":
            return _take(self.sqrt_recip_abar, k) * x_k - _take(self.sqrt_recipm1_abar, k) * out
        if pt == "v_prediction":
            return _take(self.sqrt_abar, k) * x_k - _take(self.sqrt_1m_abar, k) * out
        return out

    def q_posterior(self, x0_hat: Tensor, x_k: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        """Mean and log-variance of q(x_{k-1} | x_k, x0_hat)."""
        mean = _take(self.post_mean_coef1, k) * x0_hat + _take(self.post_mean_coef2, k) * x_k
        return mean, _take(self.post_log_var, k)

    def p_sample_loop(self, net: Callable[[Tensor, Tensor, Tensor], Tensor], cond: Tensor, shape: tuple,
                      generator: torch.Generator | None = None, guidance_fn: GuidanceFn | None = None,
                      guidance_scale: float = 0.0) -> Tensor:
        """Reverse process from x_T ~ N(0, I). net(x_k, k, cond) -> output; cond (B, D); shape (B, H, C).

        guidance_fn(x0_hat (B, H, C), k (B,), cond (B, D)) -> gradient of a score w.r.t. x0_hat (same shape),
        e.g. dQ/dx0 of a Q-network on the clean trajectory. It is called under no_grad, so it must enable
        grad itself. Applied as x0_hat <- x0_hat + guidance_scale * grad before the posterior step.
        """
        dev = cond.device
        x = torch.randn(shape, generator=generator, device=dev, dtype=torch.float32)
        for i in reversed(range(self.T)):
            k = torch.full((shape[0],), i, device=dev, dtype=torch.long)
            x0_hat = self.predict_x0(x, k, net(x, k, cond).float())
            if self.cfg.clip_sample:
                x0_hat = x0_hat.clamp(-self.cfg.clip_sample_range, self.cfg.clip_sample_range)
            if guidance_fn is not None and guidance_scale != 0.0:
                x0_hat = x0_hat + guidance_scale * guidance_fn(x0_hat, k, cond)
            mean, log_var = self.q_posterior(x0_hat, x, k)
            if i > 0:
                noise = torch.randn(shape, generator=generator, device=dev, dtype=torch.float32)
                x = mean + (0.5 * log_var).exp() * noise
            else:
                x = mean
        return x
