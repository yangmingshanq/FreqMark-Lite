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
from src.attacks import EVAL_ATTACKS, crop_resize, jpeg_compress
from src.freqmark_v2 import FreqMarkLiteV2, _rotate_tensor
from src.metrics import bit_accuracy, psnr, ssim
from scripts.eval_probe import build_model

SIZES = {"512": (512, 512), "1024": (1024, 1024), "full": (1792, 1280)}
KS = [1.0, 0.95, 0.90, 0.85, 0.80]
ANGLES = [0.0, 5.0, 10.0, 15.0, -5.0, -10.0, -15.0]
TS = 256


def tiles_of(x: torch.Tensor, ts: int = TS):
    _, h, w = x.shape
    pos = [(y, xx) for y in range(0, h, ts) for xx in range(0, w, ts)]
    t = torch.stack([x[:, y:y + ts, xx:xx + ts] for y, xx in pos], 0)
    return t, pos


def paste_tiles(tiles: torch.Tensor, pos, h: int, w: int, ts: int = TS):
    out = torch.zeros(3, h, w, device=tiles.device, dtype=tiles.dtype)
    for i, (y, xx) in enumerate(pos):
        out[:, y:y + ts, xx:xx + ts] = tiles[i]
    return out


def undo_global(y: torch.Tensor, k: float, deg: float):
    _, H, W = y.shape
    if abs(k - 1.0) > 1e-9:
        kh, kw = int(round(H * k)), int(round(W * k))
        z = F.interpolate(y.unsqueeze(0), size=(kh, kw), mode="bilinear", align_corners=False)[0]
        offh, offw = (H - kh) // 2, (W - kw) // 2
        z = F.pad(z.unsqueeze(0), (offw, W - kw - offw, offh, H - kh - offh), mode="replicate")[0]
        margin_h, margin_w = offh, offw
    else:
        z, margin_h, margin_w = y, 0, 0
    if abs(deg) > 1e-9:
        z = _rotate_tensor(z.unsqueeze(0), deg)[0]
    mh = max(margin_h, 1 if abs(deg) > 1e-9 else 0)
    mw = max(margin_w, 1 if abs(deg) > 1e-9 else 0)
    return z, mh, mw


@torch.no_grad()
def decode_tiles(model, z: torch.Tensor, margin_h: int, margin_w: int, msg: torch.Tensor):
    _, H, W = z.shape
    tiles, pos = tiles_of(z, TS)
    keep = [i for i, (y, x) in enumerate(pos)
            if y >= margin_h and y + TS <= H - margin_h and x >= margin_w and x + TS <= W - margin_w]
    if not keep:
        return None
    parts, conf_sum, n = [], 0.0, 0
    for s in range(0, len(keep), 35):
        idx = keep[s:s + 35]
        t = torch.stack([tiles[i] for i in idx], 0)
        lg, conf, _ = model.decode_sync(t, candidate_ks=[1.0], return_conf=True)
        parts.append(lg)
        conf_sum += float(conf.sum())
        n += len(idx)
    return torch.cat(parts, 0), conf_sum / n, n


@torch.no_grad()
def baseline_tiles(model, img: torch.Tensor, msg: torch.Tensor):
    tiles, _ = tiles_of(img, TS)
    parts, conf_sum, n = [], 0.0, 0
    for s in range(0, tiles.size(0), 35):
        t = tiles[s:s + 35]
        lg, conf, _ = model.decode_sync(t, return_conf=True)
        parts.append(lg)
        conf_sum += float(conf.sum())
        n += t.size(0)
    return torch.cat(parts, 0), conf_sum / n, n


def agree_score(per_tile: torch.Tensor, conf: float):
    n = per_tile.size(0)
    bits = per_tile.gt(0).float()
    majority = per_tile.sum(0).gt(0).float()
    agree = (bits == majority.unsqueeze(0)).float().mean().item()
    if n < 2:
        return agree, conf
    return agree, conf


@torch.no_grad()
def eval_image(model, x: torch.Tensor, msg: torch.Tensor, device):
    H, W = x.shape[1:]
    xd = x.to(device)
    tiles, pos = tiles_of(xd, TS)
    iw_t = model.encode(tiles, msg.expand(tiles.size(0), -1))
    iw = paste_tiles(iw_t, pos, H, W, TS)
    atts = {
        "clean": iw,
        "jpeg50": jpeg_compress(iw.unsqueeze(0), 50)[0],
        "combined": EVAL_ATTACKS["combined"](iw.unsqueeze(0))[0],
        "rot10_crop10": crop_resize(_rotate_tensor(iw.unsqueeze(0), 10.0), 0.90)[0],
    }
    out = {}
    for name, att in atts.items():
        pt_base, conf_base, n_base = baseline_tiles(model, att, msg)
        ag_base, _ = agree_score(pt_base, conf_base)
        scores = []
        for deg in ANGLES:
            for k in KS:
                z, mh, mw = undo_global(att, k, deg)
                res = decode_tiles(model, z, mh, mw, msg)
                if res is None:
                    continue
                pt, conf, nt = res
                ag, _ = agree_score(pt, conf)
                scores.append((ag, conf, pt, deg, k, nt))
        id_cand = [s for s in scores if abs(s[3]) < 1e-9 and abs(s[4] - 1.0) < 1e-9][0]
        nonid = [s for s in scores if not (abs(s[3]) < 1e-9 and abs(s[4] - 1.0) < 1e-9)]
        chosen = None
        if nonid:
            b = max(nonid, key=lambda s: s[0])
            if b[0] > id_cand[0] + 0.06 and b[0] >= 0.80:
                chosen = b
        if chosen is None:
            pt, deg, k, nt, used_global = pt_base, 0.0, 1.0, n_base, False
            ag_used = ag_base
        else:
            pt, deg, k, nt, used_global = chosen[2], chosen[3], chosen[4], chosen[5], True
            ag_used = chosen[0]
        lg = pt.mean(0)
        ba = float(bit_accuracy(lg.unsqueeze(0), msg.unsqueeze(0))) * 100
        ba0 = float(bit_accuracy(pt_base.mean(0).unsqueeze(0), msg.unsqueeze(0))) * 100
        out[name] = {"ba_global": ba, "ba_global_used": used_global, "ba_base": ba0,
                     "deg": deg, "k": k, "agree": ag_used, "agree_base": ag_base, "tiles": nt,
                     "psnr": float(psnr(att.unsqueeze(0), xd.unsqueeze(0))),
                     "ssim": float(ssim(att.unsqueeze(0), xd.unsqueeze(0)))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--sizes", default="512,1024,full")
    args = ap.parse_args()
    device = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck, device)
    bits = ck["resolved"]["msg_bits"]
    gen = torch.Generator().manual_seed(1234)
    files = sorted((ROOT / "data/processed/test_div2k").glob("*.png"))[:args.n]
    res = {}
    for sz in args.sizes.split(","):
        th, tw = SIZES[sz]
        rows = []
        t0 = time.time()
        for f in files:
            im = Image.open(f).convert("RGB")
            W, H = im.size
            top, left = (H - th) // 2, (W - tw) // 2
            im = im.crop((left, top, left + tw, top + th))
            x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
            msg = torch.randint(0, 2, (bits,), generator=gen).float().to(device)
            rows.append(eval_image(model, x, msg, device))
        agg = {}
        for a in ["clean", "jpeg50", "combined", "rot10_crop10"]:
            agg[a] = {k: float(np.mean([r[a][k] for r in rows])) for k in ("ba_global", "ba_base", "psnr", "ssim", "agree", "agree_base")}
            agg[a]["global_used"] = int(sum(1 for r in rows if r[a]["ba_global_used"]))
            agg[a]["deg_picks"] = {str(d): int(sum(1 for r in rows if r[a]["ba_global_used"] and r[a]["deg"] == d)) for d in ANGLES}
            agg[a]["k_picks"] = {str(k): int(sum(1 for r in rows if r[a]["ba_global_used"] and r[a]["k"] == k)) for k in KS}
        res[sz] = agg
        print(f"== {sz} {th}x{tw} n={len(rows)} {time.time()-t0:.0f}s", flush=True)
        for a in ["clean", "jpeg50", "combined", "rot10_crop10"]:
            r = agg[a]
            print(f"   {a:<12} BA(hybrid) {r['ba_global']:6.2f}  BA(base) {r['ba_base']:6.2f}  PSNR {r['psnr']:5.2f}  "
                  f"SSIM {r['ssim']:.4f}  global_used {r['global_used']}/{len(rows)}  "
                  f"k {r['k_picks']}  deg {r['deg_picks']}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()

