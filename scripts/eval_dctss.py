from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.attacks import EVAL_ATTACKS
from src.data import FolderDataset
from src.metrics import ber, bit_accuracy, psnr, ssim

BS = 8
NB = 32
BITS = 64
NC = 2
TARGET_PSNR = 39.0
PAIRS = [(0, 1), (1, 0)]


def dct_matrix(n=BS):
    k = torch.arange(n).float()[:, None]
    x = torch.arange(n).float()[None, :]
    D = torch.cos(math.pi * (2 * x + 1) * k / (2 * n))
    D[0] *= math.sqrt(1.0 / n)
    D[1:] *= math.sqrt(2.0 / n)
    return D


D = dct_matrix()


def to_blocks(x):
    b, c, h, w = x.shape
    return x.view(b, c, h // BS, BS, w // BS, BS).permute(0, 1, 2, 4, 3, 5)


def from_blocks(x):
    b, c, n1, n2, _, _ = x.shape
    return x.permute(0, 1, 2, 4, 3, 5).reshape(b, c, n1 * BS, n2 * BS)


def dct8(x):
    return torch.matmul(torch.matmul(D, to_blocks(x)), D.t())


def idct8(F):
    return from_blocks(torch.matmul(torch.matmul(D.t(), F), D))


def make_codes():
    M = NC * 3 * NB * NB
    g = torch.Generator().manual_seed(7)
    P = torch.randint(0, 2, (BITS, M), generator=g).float() * 2 - 1
    Q, _ = torch.linalg.qr(P.t().double())
    P = Q.t().float()
    P = P / P.pow(2).mean(dim=1, keepdim=True).sqrt()
    return P


def encode(img, msg, P):
    B = img.size(0)
    s = msg * 2 - 1
    alpha = 10 ** (-TARGET_PSNR / 20.0)
    delta = (alpha * math.sqrt(64.0 / NC) / math.sqrt(BITS)) * (s @ P)
    Fx = dct8(img)
    dv = delta.view(B, NC, 3, NB, NB)
    for ci, (i, j) in enumerate(PAIRS):
        Fx[:, :, :, :, i, j] = Fx[:, :, :, :, i, j] + dv[:, ci]
    return idct8(Fx).clamp(0.0, 1.0)


def decode_sync(x, P, klist=(1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70), prior=1.1):
    B = x.size(0)
    best = None
    best_conf = None
    for k in klist:
        if abs(k - 1.0) < 1e-9:
            z, b0, b1 = x, 0, NB
        else:
            side = int(round(256 * k))
            zs = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
            z = torch.zeros_like(x)
            off = (256 - side) // 2
            z[:, :, off:off + side, off:off + side] = zs
            b0 = (off + BS - 1) // BS
            b1 = (256 - off) // BS
        Fx = dct8(z)
        vals = torch.stack([Fx[:, :, b0:b1, b0:b1, i, j] for (i, j) in PAIRS], dim=1)
        pv = P.view(BITS, NC, 3, NB, NB)[:, :, :, b0:b1, b0:b1].reshape(BITS, -1)
        vals = vals.reshape(B, -1)
        logits = vals @ pv.t()
        conf = logits.abs().mean(dim=1)
        if abs(k - 1.0) < 1e-9:
            conf = conf * prior
        if best is None:
            best, best_conf = logits, conf
        else:
            better = conf > best_conf
            best[better] = logits[better]
            best_conf = torch.where(better, conf, best_conf)
    return best


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=100)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    globals()["D"] = D.to(device)
    P = make_codes().to(device)
    ds = FolderDataset(str(ROOT / "data/cache256/test_div2k"), 256)
    n = min(len(ds), args.samples)
    attacks = ["clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10",
               "crop20", "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075", "scale15", "combined"]
    acc = {a: {"psnr": [], "ssim": [], "ba": [], "ber": []} for a in attacks}
    gen = torch.Generator().manual_seed(1234 + 7)
    for start in range(0, n, 10):
        idx = list(range(start, min(start + 10, n)))
        img = torch.stack([ds[i][0] for i in idx]).to(device)
        b = img.size(0)
        msg = torch.randint(0, 2, (b, BITS), generator=gen).float().to(device)
        iw = encode(img, msg, P)
        for a in attacks:
            xa = EVAL_ATTACKS[a](iw)
            lg = decode_sync(xa, P)
            acc[a]["psnr"].append(psnr(img, xa))
            acc[a]["ssim"].append(ssim(img, xa))
            acc[a]["ba"].append(bit_accuracy(lg, msg))
            acc[a]["ber"].append(ber(lg, msg))
    res = {a: {k: float(np.mean(v)) for k, v in m.items()} for a, m in acc.items()}
    print(f"{'attack':<10}{'PSNR':>8}{'SSIM':>9}{'BA':>9}")
    for a, m in res.items():
        print(f"{a:<10}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}")
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

