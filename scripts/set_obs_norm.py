"""Set one observation's running normalizer to a given mean and std, rescaling the first layer so the policy and value are unchanged

  uv run python scripts/set_obs_norm.py <run>/model_N.pt <mean> <std> <out dir>/model_N.pt [--col -1]

rsl_rl's normalizer has seen ~1e8 samples by a fine-tune, so an input added with widen_obs.py keeps its mean 0 / std 1 for good and
the policy sees it badly scaled; this puts it where it would have been.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src")
ap.add_argument("mean", type=float)
ap.add_argument("std", type=float)
ap.add_argument("out")
ap.add_argument("--col", type=int, default=-1)
ap.add_argument("--eps", type=float, default=1e-2, help="rsl_rl EmpiricalNormalization eps")
args = ap.parse_args()

ck = torch.load(args.src, map_location="cpu", weights_only=False)
c = args.col
for part in ("actor", "critic"):
    sd = ck[f"{part}_state_dict"]
    mean, std, var = sd["obs_normalizer._mean"], sd["obs_normalizer._std"], sd["obs_normalizer._var"]
    m_o, d_o = mean[..., c].item(), std[..., c].item() + args.eps
    d_n = args.std + args.eps
    w = sd["mlp.0.weight"]
    # (x - m_o) / d_o = (x - m_n) / d_n * d_n / d_o + (m_n - m_o) / d_o
    sd["mlp.0.bias"] += w[:, c] * (args.mean - m_o) / d_o
    w[:, c] *= d_n / d_o
    mean[..., c], std[..., c], var[..., c] = args.mean, args.std, args.std**2
    print(f"{part}: input {c} mean {m_o:.3f} -> {args.mean:.3f}, std {d_o - args.eps:.3f} -> {args.std:.3f}")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
torch.save(ck, args.out)
print(args.out)
