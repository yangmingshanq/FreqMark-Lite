from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.attacks import EVAL_ATTACKS
from src.data import FolderDataset
from src.freqmark_v2 import FreqMarkLiteV2
from src.metrics import bit_accuracy, ber, psnr, ssim

BASE17 = ["clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10",
          "crop20", "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075",
          "scale15", "combined"]
NEW6 = ["rot5", "rot10", "rot15", "rotcrop20", "crop10_jpeg50", "scale05_jpeg50"]
AIGC7 = ["clean", "noise10", "blur5", "crop10", "jpeg70", "jpeg50", "combined"]


def build_model(ckpt: dict, device) -> FreqMarkLiteV2:
    r = ckpt["resolved"]
    cfg = ckpt["config"]
    m = FreqMarkLiteV2(
        image_size=r["image_size"], msg_bits=r["msg_bits"], nc=r.get("nc", 2),
        carrier=r.get("carrier", "dwt"), target_psnr=r.get("target_psnr", 39.0),
        beta=r.get("beta", 0.8), use_dwt=r.get("use_dwt", True),
        use_adaptive=r.get("use_adaptive", True), use_refiner=r.get("use_refiner", True),
        use_calibrator=r.get("use_calibrator", True),
        refiner_channels=int(cfg.get("model", {}).get("refiner_channels", 32)),
        cal_channels=int(cfg.get("model", {}).get("cal_channels", 32)),
        seed=int(cfg.get("model", {}).get("code_seed", 7)),
    ).to(device)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


@torch.no_grad()
def probe(model, ds, attacks, device, msg_bits, max_samples=100, batch_size=10, seed=1234):
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    acc = {a: {"psnr": [], "ssim": [], "ba": [], "ber": []} for a in attacks}
    gen = torch.Generator().manual_seed(seed)
    for start in range(0, n, batch_size):
        idx = list(range(start, min(start + batch_size, n)))
        img = torch.stack([ds[i][0] for i in idx]).to(device)
        b = img.size(0)
        msg = torch.randint(0, 2, (b, msg_bits), generator=gen).float().to(device)
        iw = model.encode(img, msg)
        for a in attacks:
            attacked = EVAL_ATTACKS[a](iw)
            logits = model.decode_sync(attacked)
            acc[a]["psnr"].extend([float(psnr(img[j:j + 1], attacked[j:j + 1])) for j in range(b)])
            acc[a]["ssim"].extend([float(ssim(img[j:j + 1], attacked[j:j + 1])) for j in range(b)])
            ba = bit_accuracy(logits, msg)
            acc[a]["ba"].append(float(ba))
            acc[a]["ber"].append(float(ber(logits, msg)))
    out = {}
    per_image = {}
    for a in attacks:
        out[a] = {"psnr": float(np.mean(acc[a]["psnr"])), "ssim": float(np.mean(acc[a]["ssim"])),
                  "ba": float(np.mean(acc[a]["ba"])), "ber": float(np.mean(acc[a]["ber"]))}
    return out, acc


@torch.no_grad()
def probe_per_image(model, ds, attacks, device, msg_bits, max_samples=100, seed=1234):
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    gen = torch.Generator().manual_seed(seed)
    per = {a: [] for a in attacks}
    agg = {a: {"psnr": [], "ssim": [], "ba": [], "ber": []} for a in attacks}
    for i in range(n):
        img = ds[i][0].unsqueeze(0).to(device)
        msg = torch.randint(0, 2, (1, msg_bits), generator=gen).float().to(device)
        iw = model.encode(img, msg)
        for a in attacks:
            attacked = EVAL_ATTACKS[a](iw)
            logits = model.decode_sync(attacked)
            ba = float(bit_accuracy(logits, msg))
            per[a].append(ba)
            agg[a]["psnr"].append(float(psnr(img, attacked)))
            agg[a]["ssim"].append(float(ssim(img, attacked)))
            agg[a]["ba"].append(ba)
            agg[a]["ber"].append(float(ber(logits, msg)))
    out = {a: {"psnr": float(np.mean(agg[a]["psnr"])), "ssim": float(np.mean(agg[a]["ssim"])),
               "ba": float(np.mean(agg[a]["ba"])), "ber": float(np.mean(agg[a]["ber"]))} for a in attacks}
    return out, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--attacks", default="base17", choices=["base17", "all", "aigc", "new6"])
    ap.add_argument("--per-image", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ckpt, device)
    bits = ckpt["resolved"]["msg_bits"]
    attacks = {"base17": BASE17, "all": BASE17 + NEW6, "aigc": AIGC7, "new6": NEW6}[args.attacks]
    ds = FolderDataset(str(ROOT / args.dir), 256)
    if args.per_image:
        res, per = probe_per_image(model, ds, attacks, device, bits, args.samples, args.seed)
    else:
        res, acc = probe(model, ds, attacks, device, bits, args.samples, args.seed)
        per = None
    print(f"{'attack':<15}{'PSNR':>8}{'SSIM':>9}{'BA':>9}{'BER':>8}")
    for a in attacks:
        m = res[a]
        print(f"{a:<15}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}{m['ber']:>8.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    payload = {"ckpt": args.ckpt, "data": args.dir, "n": len(ds), "attacks": res}
    if per is not None:
        payload["per_image_ba"] = per
    Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("saved:", args.out)


if __name__ == "__main__":
    main()

