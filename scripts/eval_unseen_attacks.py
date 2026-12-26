from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_crossgen import build_model
from src.attacks import EVAL_ATTACKS, gaussian_blur, jpeg_compress
from src.data import FolderDataset
from src.train_v2 import evaluate

EXTRA = ["clean", "median3", "bright+0.08", "bright-0.08", "contrast0.8", "sharpen", "gamma0.9", "gamma1.1", "doublejpeg70_50"]


def median3(x: torch.Tensor) -> torch.Tensor:
    outs = []
    arr = (x.clamp(0, 1).cpu() * 255 + 0.5).byte().permute(0, 2, 3, 1).numpy()
    for i in range(arr.shape[0]):
        im = Image.fromarray(arr[i]).filter(ImageFilter.MedianFilter(3))
        outs.append(torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0)
    return torch.stack(outs).to(x.device)


def sharpen(x: torch.Tensor, amount: float = 0.8) -> torch.Tensor:
    return (x + amount * (x - gaussian_blur(x, 3))).clamp(0, 1)


def contrast(x: torch.Tensor, c: float) -> torch.Tensor:
    m = x.flatten(2).mean(dim=2).view(x.size(0), x.size(1), 1, 1)
    return ((x - m) * c + m).clamp(0, 1)


def reg():
    EVAL_ATTACKS["median3"] = median3
    EVAL_ATTACKS["bright+0.08"] = lambda x: (x + 0.08).clamp(0, 1)
    EVAL_ATTACKS["bright-0.08"] = lambda x: (x - 0.08).clamp(0, 1)
    EVAL_ATTACKS["contrast0.8"] = lambda x: contrast(x, 0.8)
    EVAL_ATTACKS["sharpen"] = sharpen
    EVAL_ATTACKS["gamma0.9"] = lambda x: x.clamp_min(1e-6).pow(0.9).clamp(0, 1)
    EVAL_ATTACKS["gamma1.1"] = lambda x: x.clamp_min(1e-6).pow(1.1).clamp(0, 1)
    EVAL_ATTACKS["doublejpeg70_50"] = lambda x: jpeg_compress(jpeg_compress(x, 70), 50)
    return EVAL_ATTACKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=100)
    args = ap.parse_args()
    reg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck, device)
    ds = FolderDataset(str(ROOT / "data/cache256/test_div2k"), 256)
    res = evaluate(model, ds, EXTRA, device, ck["resolved"]["msg_bits"], max_samples=args.samples,
                   batch_size=10, seed=1234 + 7)
    print(f"{'attack':<16}{'PSNR':>8}{'SSIM':>9}{'BA':>9}{'BER':>8}")
    for a in EXTRA:
        m = res[a]
        print(f"{a:<16}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}{m['ber']:>8.4f}")
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

