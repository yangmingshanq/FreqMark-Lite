from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_crossgen import build_model
from src.data import FolderDataset
from src.train_v2 import evaluate

ATTACKS = ["clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10",
           "crop20", "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075",
           "scale15", "combined"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/v2")
    ap.add_argument("--out-dir", default="results/v2/final_eval")
    ap.add_argument("--samples", type=int, default=100)
    args = ap.parse_args()
    root = ROOT / args.root
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = FolderDataset(str(ROOT / "data/cache256/test_div2k"), 256)

    valid = {"main", "nodwt", "noadapt", "noattack", "noperc", "bits32", "bits128"}
    ckpts = sorted(root.glob("*/last.pt"))
    ckpts = [p for p in ckpts if p.parent.name.rsplit("_s", 1)[0] in valid]
    for ckpt_path in ckpts:
        name = ckpt_path.parent.name
        out = out_dir / f"{name}.json"
        if out.exists():
            print("skip", name, flush=True)
            continue
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(ck, device)
        res = evaluate(model, ds, ATTACKS, device, ck["resolved"]["msg_bits"],
                       max_samples=args.samples, batch_size=10, seed=1234 + 7)
        payload = {"name": name, "resolved": ck["resolved"], "eval": res}
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"{name}: clean psnr {res['clean']['psnr']:.2f} ssim {res['clean']['ssim']:.4f} "
              f"ba {res['clean']['ba']:.4f} | jpeg50 {res['jpeg50']['ba']:.4f} "
              f"crop10 {res['crop10']['ba']:.4f} combined {res['combined']['ba']:.4f}", flush=True)


if __name__ == "__main__":
    main()

