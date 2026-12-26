from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.attacks import EVAL_ATTACKS, crop_resize, jpeg_compress, scale
from scripts.eval_probe import BASE17, build_model, probe

HEAVY = ["clean", "jpeg50", "q20", "q10", "dbl70_40", "fwd08_q60", "fwd05_q50", "fwd08_q60_crop05"]


def register():
    EVAL_ATTACKS["q10"] = lambda x: jpeg_compress(x, 10)
    EVAL_ATTACKS["q20"] = lambda x: jpeg_compress(x, 20)
    EVAL_ATTACKS["dbl70_40"] = lambda x: jpeg_compress(jpeg_compress(x, 70), 40)
    EVAL_ATTACKS["fwd08_q60"] = lambda x: jpeg_compress(scale(x, 0.8), 60)
    EVAL_ATTACKS["fwd05_q50"] = lambda x: jpeg_compress(scale(x, 0.5), 50)
    EVAL_ATTACKS["fwd08_q60_crop05"] = lambda x: crop_resize(jpeg_compress(scale(x, 0.8), 60), 0.95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=100)
    args = ap.parse_args()
    register()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck, device)
    bits = ck["resolved"]["msg_bits"]
    from src.data import FolderDataset
    ds = FolderDataset(str(ROOT / "data/cache256/test_div2k"), 256)
    res, _ = probe(model, ds, HEAVY, device, bits, max_samples=args.samples, batch_size=10, seed=1234)
    print(f"{'attack':<18}{'PSNR':>8}{'SSIM':>9}{'BA':>9}{'BER':>8}")
    for a in HEAVY:
        m = res[a]
        print(f"{a:<18}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}{m['ber']:>8.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, "attacks": res}, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()

