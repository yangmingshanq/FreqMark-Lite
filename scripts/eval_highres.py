from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.attacks import EVAL_ATTACKS
from src.freqmark_v2 import FreqMarkLiteV2
from src.metrics import bit_accuracy, psnr, ssim
from scripts.eval_probe import build_model

SIZES = {"512": (512, 512), "1024": (1024, 1024), "full": (1792, 1280)}
ATTACKS = ["clean", "jpeg50", "combined"]


def tiles_of(x: torch.Tensor, ts: int = 256):
    _, h, w = x.shape
    pos = [(y, xx) for y in range(0, h, ts) for xx in range(0, w, ts)]
    t = torch.stack([x[:, y:y + ts, xx:xx + ts] for y, xx in pos], 0)
    return t, pos


def paste_tiles(tiles: torch.Tensor, pos, h: int, w: int, ts: int = 256):
    out = torch.zeros(3, h, w, device=tiles.device, dtype=tiles.dtype)
    for i, (y, xx) in enumerate(pos):
        out[:, y:y + ts, xx:xx + ts] = tiles[i]
    return out


@torch.no_grad()
def eval_image(model, img01: torch.Tensor, msg: torch.Tensor, device, ts=256):
    H, W = img01.shape[1:]
    x = img01.to(device)
    t, pos = tiles_of(x, ts)
    iw_t = model.encode(t, msg.expand(t.size(0), -1))
    iw = paste_tiles(iw_t, pos, H, W, ts)
    out = {}
    for a in ATTACKS:
        att = EVAL_ATTACKS[a](iw.unsqueeze(0))
        lg = []
        tiles_att, _ = tiles_of(att[0], ts)
        for s in range(0, tiles_att.size(0), 35):
            lg.append(model.decode_sync(tiles_att[s:s + 35]))
        logits = torch.cat(lg, 0).mean(0, keepdim=True)
        ba = float(bit_accuracy(logits, msg.unsqueeze(0))) * 100
        out[a] = {"ba": ba, "psnr": float(psnr(att, x.unsqueeze(0))),
                  "ssim": float(ssim(att, x.unsqueeze(0)))}
    return out


@torch.no_grad()
def eval_image_resize(model, img01: torch.Tensor, msg: torch.Tensor, device):
    x = img01.to(device).unsqueeze(0)
    small = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    iw_small = model.encode(small, msg.unsqueeze(0))
    iw = F.interpolate(iw_small, size=x.shape[-2:], mode="bilinear", align_corners=False).clamp(0, 1)
    out = {}
    for a in ATTACKS:
        att = EVAL_ATTACKS[a](iw)
        back = F.interpolate(att, size=(256, 256), mode="bilinear", align_corners=False)
        ba = float(bit_accuracy(model.decode_sync(back), msg.unsqueeze(0))) * 100
        out[a] = {"ba": ba, "psnr": float(psnr(att, x)), "ssim": float(ssim(att, x))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--sizes", default="512,1024,full")
    ap.add_argument("--bits", type=int, default=64)
    args = ap.parse_args()
    device = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck, device)
    bits = ck["resolved"]["msg_bits"]
    gen = torch.Generator().manual_seed(1234)
    files = sorted((ROOT / "data/processed/test_div2k").glob("*.png"))[:args.n]
    res = {}
    for name in args.sizes.split(","):
        th, tw = SIZES[name]
        rows, rows_r = [], []
        t0 = time.time()
        for f in files:
            im = Image.open(f).convert("RGB")
            W, H = im.size
            top, left = (H - th) // 2, (W - tw) // 2
            im = im.crop((left, top, left + tw, top + th))
            x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
            msg = torch.randint(0, 2, (bits,), generator=gen).float().to(device)
            rows.append(eval_image(model, x, msg, device))
            rows_r.append(eval_image_resize(model, x, msg, device))
        agg = {}
        for a in ATTACKS:
            agg[a] = {k: float(np.mean([r[a][k] for r in rows])) for k in ("ba", "psnr", "ssim")}
            agg[a + "_resize"] = {k: float(np.mean([r[a][k] for r in rows_r])) for k in ("ba", "psnr", "ssim")}
        res[name] = agg
        print(f"== {name} ({th}x{tw}, {th//256}x{tw//256} tiles, n={len(rows)}, {time.time()-t0:.0f}s)")
        for a in ATTACKS:
            r, rr = agg[a], agg[a + "_resize"]
            print(f"   {a:<9} tiled: BA {r['ba']:6.2f} PSNR {r['psnr']:5.2f} SSIM {r['ssim']:.4f}   "
                  f"| resize256: BA {rr['ba']:6.2f} PSNR {rr['psnr']:5.2f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()

