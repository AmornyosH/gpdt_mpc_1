"""PipePolicy: multimodal encoder + diffusion (or MSE) head over pipe-frame trajectories.

Output tau (B, H, 3) = cumulative waypoints (x_k, y_k, yaw_k), k = 1..H, in `base_link` at time t
(x forward, y left), normalised per channel by mean / std from stats.json (train split). See MODEL_SPEC.md.

Batch dict for loss() (all tensors on the model's device):
  obs_images    (B, T, 3, Hi, Wi) float in [0, 1]   (ImageNet normalisation is done inside)
  scans         (B, T, N_beams)   ranges / r_max
  goal_map      (B, 3, S, S)      optional; robot-centred route map, `base_link` at t (gpdt mapgoal)
  goal_mask     (B,) bool         optional; True = no goal available (e.g. no map for this sample)
  tau           (B, H, 3)         normalised waypoints, `base_link` at t
  goal_steps    (B,)              raw step count, used only where the goal is not masked
  usable_for_bc (B,) bool         optional; False samples are excluded from the trajectory loss
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig
from .diffusion import GaussianDiffusion, GuidanceFn
from .encoders import ImageEncoder, LidarEncoder, MapGoalEncoder
from .fusion import FusionTransformer
from .unet1d import ConditionalUnet1D

def _masked_mean(per_sample: Tensor, mask: Tensor) -> Tensor:
    """Mean of per_sample (B,) over mask (B,) bool; zero (with grad) if mask is empty."""
    m = mask.to(per_sample.dtype)
    return (per_sample * m).sum() / m.sum().clamp(min=1.0)


class PipePolicy(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, H, C = cfg.d_model, cfg.horizon, cfg.tau_dim
        self.image_encoder = ImageEncoder(cfg.image_encoder, D)
        self.goal_encoder = MapGoalEncoder(cfg.goal_encoder, D)
        self.lidar_encoder = LidarEncoder(cfg.lidar_encoder, D)
        self.fusion = FusionTransformer(cfg.fusion, D, cfg.context_size)
        self.goal_mask_token = nn.Parameter(torch.zeros(1, 1, D))
        self.image_missing_token = nn.Parameter(torch.zeros(1, 1, D))
        self.lidar_missing_token = nn.Parameter(torch.zeros(1, 1, D))
        for p in (self.goal_mask_token, self.image_missing_token, self.lidar_missing_token):
            nn.init.normal_(p, std=0.02)
        self.dist_head = nn.Sequential(nn.Linear(D, cfg.distance_head.hidden), nn.GELU(),
                                       nn.Linear(cfg.distance_head.hidden, 1))
        if cfg.head == "diffusion":
            dc = cfg.diffusion
            self.noise_net = ConditionalUnet1D(C, D, dc.down_dims, dc.kernel_size, dc.gn_groups, dc.step_embed_dim)
            self.diffusion = GaussianDiffusion(dc)
        else:
            self.mse_head = nn.Sequential(nn.Linear(D, cfg.mse_head.hidden), nn.GELU(),
                                          nn.Linear(cfg.mse_head.hidden, H * C))

    # ------------------------------------------------------------------ helpers
    def _check(self, cond: bool, msg) -> None:
        if self.cfg.debug_asserts:
            assert cond, msg

    def _modality_drop(self, B: int, device) -> tuple[Tensor, Tensor]:
        """Train-time modality dropout: (drop_img, drop_lidar), each (B,) bool, never both True."""
        r = torch.rand(B, device=device)
        p_img, p_lid = self.cfg.dropout.image_drop_prob, self.cfg.dropout.lidar_drop_prob
        return r < p_img, (r >= p_img) & (r < p_img + p_lid)

    # ------------------------------------------------------------------ interface (MODEL_SPEC §8)
    def encode(self, obs_images: Tensor, scans: Tensor, goal_map: Tensor | None = None,
               goal_mask: Tensor | None = None, image_missing: Tensor | None = None,
               lidar_missing: Tensor | None = None, return_tokens: bool = False):
        """Context vector.

        obs_images (B, T, 3, Hi, Wi) in [0, 1]; scans (B, T, N) normalised; goal_map (B, 3, S, S) or None
        (= goal hidden for the whole batch); goal_mask (B,) bool, True = goal hidden.
        image_missing / lidar_missing (B,) bool: force the learned "missing" token (ablations, sensor
        faults). In train mode random modality dropout is OR-ed in.
        Returns c (B, D) [, tokens (B, 2T+1, D)].
        """
        cfg = self.cfg
        B, T = obs_images.shape[:2]
        dev = obs_images.device
        self._check(obs_images.shape[1:] == (cfg.context_size, 3, *cfg.image_encoder.image_size), obs_images.shape)
        self._check(scans.shape == (B, cfg.context_size, cfg.lidar_encoder.n_beams), scans.shape)

        img = self.image_encoder(obs_images)                    # (B, T, D)
        lid = self.lidar_encoder(scans)                         # (B, T, D)

        if goal_map is None:
            goal = self.goal_mask_token.expand(B, 1, -1)
        else:
            self._check(goal_map.shape[0] == B, goal_map.shape)
            goal = self.goal_encoder(goal_map)                  # (B, 1, D)
            if goal_mask is not None:
                goal = torch.where(goal_mask.view(B, 1, 1).to(dev), self.goal_mask_token.to(goal.dtype), goal)

        drop_img = torch.zeros(B, dtype=torch.bool, device=dev) if image_missing is None else image_missing.to(dev)
        drop_lid = torch.zeros(B, dtype=torch.bool, device=dev) if lidar_missing is None else lidar_missing.to(dev)
        if self.training:
            di, dl = self._modality_drop(B, dev)
            drop_img, drop_lid = drop_img | di, drop_lid | dl
        img = torch.where(drop_img.view(B, 1, 1), self.image_missing_token.to(img.dtype), img)
        lid = torch.where(drop_lid.view(B, 1, 1), self.lidar_missing_token.to(lid.dtype), lid)

        c, tokens = self.fusion(img, goal, lid)                 # (B, D), (B, 2T+1, D)
        self._check(c.shape == (B, cfg.d_model), c.shape)
        return (c, tokens) if return_tokens else c

    def predict_distance(self, context: Tensor) -> Tensor:
        """(B, D) -> (B,) predicted steps to goal."""
        return self.dist_head(context).squeeze(-1)

    def loss(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Returns {"total", "diff", "dist"} (diff = MSE on tau for the mse head)."""
        cfg = self.cfg
        tau = batch["tau"]
        B = tau.shape[0]
        dev = tau.device
        self._check(tau.shape == (B, cfg.horizon, cfg.tau_dim), tau.shape)

        goal_map = batch.get("goal_map")
        goal_mask = batch.get("goal_mask")
        goal_mask = torch.zeros(B, dtype=torch.bool, device=dev) if goal_mask is None else goal_mask.to(dev).bool()
        if goal_map is None:
            goal_mask = torch.ones_like(goal_mask)
        if self.training:
            goal_mask = goal_mask | (torch.rand(B, device=dev) < cfg.dropout.goal_mask_prob)

        c = self.encode(batch["obs_images"], batch["scans"], goal_map, goal_mask)
        usable = batch.get("usable_for_bc")
        usable = torch.ones(B, dtype=torch.bool, device=dev) if usable is None else usable.to(dev).bool()

        if cfg.head == "diffusion":
            noise = torch.randn_like(tau)
            k = torch.randint(0, cfg.diffusion.num_train_timesteps, (B,), device=dev)
            out = self.noise_net(self.diffusion.q_sample(tau, k, noise), k, c).float()
            target = self.diffusion.target(tau, k, noise)
            per = F.mse_loss(out, target.float(), reduction="none").mean(dim=(1, 2))
        else:
            pred = self.mse_head(c).float().view(B, cfg.horizon, cfg.tau_dim)
            per = F.mse_loss(pred, tau.float(), reduction="none").mean(dim=(1, 2))
        l_diff = _masked_mean(per, usable)

        d_hat = self.predict_distance(c).float()
        l_dist = _masked_mean((d_hat - batch["goal_steps"].float()) ** 2, ~goal_mask)
        total = l_diff + cfg.loss.lambda_dist * l_dist
        return {"total": total, "diff": l_diff, "dist": l_dist}

    @torch.no_grad()
    def sample(self, context: Tensor, n_samples: int = 8, guidance_fn: GuidanceFn | None = None,
               guidance_scale: float = 0.0, generator: torch.Generator | None = None) -> Tensor:
        """Sample normalised trajectories with the x0-reconstruction reverse process (model/diffusion.py).

        context (B, D) -> (B, N, H, 3) normalised waypoints in `base_link` at t.
        guidance_fn(x0_hat (B*N, H, 3), k (B*N,), context (B*N, D)) -> gradient of a score w.r.t. the
        clean-trajectory estimate x0_hat (same shape); applied as x0_hat += guidance_scale * grad at every
        reverse step. It runs under no_grad, so it must use torch.enable_grad() itself.
        """
        cfg = self.cfg
        B, D = context.shape
        H, C = cfg.horizon, cfg.tau_dim
        if cfg.head == "mse":
            return self.mse_head(context).view(B, 1, H, C).expand(B, n_samples, H, C).clone()
        cond = context.repeat_interleave(n_samples, dim=0)       # (B*N, D)
        tau = self.diffusion.p_sample_loop(self.noise_net, cond, (B * n_samples, H, C), generator,
                                           guidance_fn, guidance_scale)
        return tau.view(B, n_samples, H, C)


# ---------------------------------------------------------------------- normalisation (frame `base_link` at t)
def _stats_tensors(stats: dict, like: Tensor, mode: str) -> tuple[Tensor, Tensor]:
    """-> (offset, scale) so that normalised = (tau - offset) / scale."""
    s = stats.get("waypoints", stats)
    as_t = lambda v: torch.as_tensor(v, dtype=like.dtype, device=like.device)  # noqa: E731
    if mode == "mean_std":
        return as_t(s["mean"]), as_t(s["std"])
    if mode == "min_max":                                       # maps [min, max] onto [-1, 1]
        lo, hi = as_t(s["min"]), as_t(s["max"])
        return (lo + hi) / 2, (hi - lo) / 2
    raise ValueError(f"unknown target normalisation '{mode}'")


def normalise_tau(tau: Tensor, stats: dict, mode: str = "mean_std") -> Tensor:
    """(..., 3) waypoints [x m, y m, yaw rad] in `base_link` at t -> normalised per channel.

    mode mean_std: (v - mean) / std. mode min_max: [min, max] -> [-1, 1] (NoMaD convention).
    stats: stats.json (uses its "waypoints" block) or a block with those keys. Train split only.
    """
    off, scale = _stats_tensors(stats, tau, mode)
    return (tau - off) / scale


def denormalise_tau(tau_norm: Tensor, stats: dict, mode: str = "mean_std") -> Tensor:
    """Inverse of normalise_tau: normalised (..., 3) -> [x m, y m, yaw rad] in `base_link` at t."""
    off, scale = _stats_tensors(stats, tau_norm, mode)
    return tau_norm * scale + off
