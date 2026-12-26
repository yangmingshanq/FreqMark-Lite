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

GENERATORS = ["aigc_midjourney", "aigc_adm", "aigc_biggan", "aigc_glide",
              "aigc_sdv4", "aigc_vqdm", "aigc_wukong"]
ATTACKS = ["clean", "noise10", "blur5", "crop10", "jpeg70", "jpeg50", "combined"]


def build_model(ckpt: dict, device) -> FreqMarkLiteV2:
    r = ckpt["resolved"]
    cfg = ckpt["config"]
    m = FreqMarkLiteV2(
        image_size=r["image_size"], msg_bits=r["msg_bits"], nc=r.get("nc", 2),
        carrier=r.get("carrier", "dwt"), target_psnr=r.get("target_psnr", 39.0), beta=r.get("beta", 0.8),
        use_dwt=r.get("use_dwt", True), use_adaptive=r.get("use_adaptive", True),
        use_refiner=r.get("use_refiner", True), use_calibrator=r.get("use_calibrator", True),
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--generators", type=str, default="", help="comma list; default all 7")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ckpt, device)
    bits = ckpt["resolved"]["msg_bits"]

    gens = args.generators.split(",") if args.generators else GENERATORS
    results = {}
    for g in gens:
        ds = FolderDataset(str(ROOT / "data/cache256" / g), 256)
        res = evaluate(model, ds, ATTACKS, device, bits, max_samples=args.samples,
                       batch_size=10, seed=args.seed)
        results[g] = res
        print(f"== {g}: " + " ".join(
            f"{a}:{res[a]['ba']:.4f}" for a in ATTACKS) + f"  | clean_psnr {res['clean']['psnr']:.2f} "
            f"ssim {res['clean']['ssim']:.4f}", flush=True)

    avg = {a: float(sum(results[g][a]["ba"] for g in gens) / len(gens)) for a in ATTACKS}
    results["average"] = avg
    print("== average:", {k: round(v, 4) for k, v in avg.items()}, flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

