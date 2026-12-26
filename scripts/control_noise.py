from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import FolderDataset
from src.metrics import psnr, ssim

GENS = ["aigc_midjourney", "aigc_adm", "aigc_biggan", "aigc_glide", "aigc_sdv4", "aigc_vqdm", "aigc_wukong"]
SIGMA = 10.0 ** (-38.91 / 20.0)


def run(path, device="cuda"):
    ds = FolderDataset(str(path), 256)
    ps, ss = [], []
    g = torch.Generator().manual_seed(0)
    for i in range(0, len(ds), 10):
        x = torch.stack([ds[j][0] for j in range(i, min(i + 10, len(ds)))]).to(device)
        y = (x + torch.randn(x.shape, generator=g).to(device) * SIGMA).clamp(0, 1)
        ps.append(psnr(x, y))
        ss.append(ssim(x, y))
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss))}


def main():
    res = {"sigma": SIGMA, "div2k": run(ROOT / "data/cache256/test_div2k")}
    for g in GENS:
        res[g] = run(ROOT / "data/cache256" / g)
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:<18} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}")
    (ROOT / "results/v2/noise_control.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

