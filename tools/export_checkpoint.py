#!/usr/bin/env python3
"""Make a slim deployment checkpoint from a nomad_pipe training checkpoint (run on the training PC).

Keeps only what inference needs: the weights (EMA if present), the model config, the map-goal layout, the target
normalisation stats, the epoch and the git hash. Drops optimizer / scheduler / scaler state (~250 MB -> ~1/4).
The image encoder's `pretrained` flag is set to false: the weights come from the checkpoint, so the robot never
tries to download ImageNet weights.

    python tools/export_checkpoint.py ~/PhD/Packages/nomad_pipe/checkpoints/GPDT/<run>/last.pt checkpoints/gpdt.pt
"""
from __future__ import annotations

import argparse
import copy

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--no-ema", action="store_true", help="export the raw weights instead of the EMA weights")
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    if not a.no_ema and "ema" in ck:
        sd = {k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")}
        src = "ema"
    else:
        sd, src = ck["model"], "model"
    model_cfg = copy.deepcopy(ck["config"]["model"])
    model_cfg["image_encoder"]["pretrained"] = False
    model_cfg["debug_asserts"] = False
    out = dict(model=sd, model_config=model_cfg, map_layout=ck["config"]["data"]["goal"]["map"],
               stats=ck["stats"], epoch=ck.get("epoch"), git_hash=ck.get("git_hash"), source=a.src, weights=src)
    torch.save(out, a.dst)
    print(f"{a.src} (epoch {out['epoch']}, {src} weights) -> {a.dst}")


if __name__ == "__main__":
    main()
