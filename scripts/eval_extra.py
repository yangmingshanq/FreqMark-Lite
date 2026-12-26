from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import FolderDataset
from src.freqmark_v2 import FreqMarkLiteV2
from src.train_v2 import evaluate

ALL_ATTACKS = ["clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10",
               "crop20", "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075",
               "scale15", "combined"]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--attacks", default="")
    ap.add_argument("--seed", type=int, default=1234 + 7)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ckpt, device)
    bits = ckpt["resolved"]["msg_bits"]
    attacks = args.attacks.split(",") if args.attacks else ALL_ATTACKS
    ds = FolderDataset(str(ROOT / args.dir), 256)
    res = evaluate(model, ds, attacks, device, bits, max_samples=args.samples,
                   batch_size=10, seed=args.seed)
    print(f"{'attack':<10}{'PSNR':>8}{'SSIM':>9}{'BA':>9}{'BER':>8}")
    for a in attacks:
        m = res[a]
        print(f"{a:<10}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}{m['ber']:>8.4f}")
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

