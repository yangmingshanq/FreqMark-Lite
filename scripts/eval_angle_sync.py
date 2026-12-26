from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.attacks import EVAL_ATTACKS
from src.data import FolderDataset
from src.freqmark_v2 import FreqMarkLiteV2, _rotate_tensor
from src.metrics import bit_accuracy, psnr
from scripts.eval_probe import build_model


@torch.no_grad()
def run(model, ds, attacks, angles, ks, device, bits, n, seed=1234, bs=10, angle_prior=1.0):
    gen = torch.Generator().manual_seed(seed)
    out = {a: {"no_angle": [], "angle": [], "picked": [], "psnr": []} for a in attacks}
    for s in range(0, n, bs):
        idx = list(range(s, min(s + bs, n)))
        img = torch.stack([ds[i][0] for i in idx]).to(device)
        msg = torch.randint(0, 2, (len(idx), bits), generator=gen).float().to(device)
        iw = model.encode(img, msg)
        for a in attacks:
            if a.startswith("rot") and a[3:].isdigit() and a not in EVAL_ATTACKS:
                att = _rotate_tensor(iw, float(a[3:]))
            elif a == "rotcrop":
                att = EVAL_ATTACKS["rotcrop20"](iw)
            else:
                att = EVAL_ATTACKS[a](iw)
            out[a]["no_angle"].append(float(bit_accuracy(model.decode_sync(att), msg)) * 100)
            lg, conf, pick = model.decode_sync(att, candidate_angles=angles, angle_prior=angle_prior, return_conf=True)
            out[a]["angle"].append(float(bit_accuracy(lg, msg)) * 100)
            out[a]["picked"].extend([float(angles[int(p) // len(ks)]) for p in pick.cpu()])
            out[a]["psnr"].append(float(psnr(img, att)))
    res = {}
    for a in attacks:
        p = np.array(out[a]["picked"])
        vals, cnts = np.unique(p, return_counts=True)
        res[a] = {"ba_no_angle": float(np.mean(out[a]["no_angle"])),
                  "ba_angle": float(np.mean(out[a]["angle"])),
                  "psnr": float(np.mean(out[a]["psnr"])),
                  "picked_hist": {float(v): int(c) for v, c in zip(vals, cnts)}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--angles", type=int, default=5, help="angle step in degrees")
    ap.add_argument("--range", type=int, default=25, help="+- range in degrees")
    ap.add_argument("--angle-prior", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=10)
    ap.add_argument("--attacks", type=str, default="clean,rot5,rot10,rot15,rot20,rot25,rotcrop,combined,jpeg50")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck, device)
    bits = ck["resolved"]["msg_bits"]
    ds = FolderDataset(str(ROOT / "data/cache256/test_div2k"), 256)
    angles = list(range(-args.range, args.range + 1, args.angles))
    ks = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
    attacks = args.attacks.split(",")
    res = run(model, ds, attacks, angles, ks, device, bits, args.n, bs=args.bs, angle_prior=args.angle_prior)
    img = ds[0][0].unsqueeze(0).to(device)
    msg = torch.randint(0, 2, (1, bits), generator=torch.Generator().manual_seed(0)).float().to(device)
    iw = model.encode(img, msg)
    lat = {}
    for label, kw in [("plain7", {}), ("angle", {"candidate_angles": angles})]:
        for _ in range(3):
            model.decode_sync(iw, **kw)
        ts = []
        for _ in range(10):
            t = time.perf_counter(); model.decode_sync(iw, **kw); ts.append((time.perf_counter() - t) * 1000)
        lat[label] = float(np.median(ts))
    print(f"decode latency (1 img, 256x256): plain 7 scales {lat['plain7']:.1f} ms, "
          f"angle {len(angles)}x7 {lat['angle']:.1f} ms")
    print(f"{'attack':<10}{'BA no-angle':>13}{'BA angle':>10}   picked")
    for a in attacks:
        r = res[a]
        print(f"{a:<10}{r['ba_no_angle']:>13.2f}{r['ba_angle']:>10.2f}   {r['picked_hist']}")
    payload = {"ckpt": args.ckpt, "n": args.n, "angles": angles, "ks": ks, "angle_prior": args.angle_prior, "latency_ms": lat, "attacks": res}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()

