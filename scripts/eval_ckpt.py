from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import FolderDataset  # noqa: E402
from src.models import FreqMarkLite  # noqa: E402
from src.train import evaluate, print_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-samples", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--attacks", type=str, default=None, help="comma separated, default from ckpt config")
    ap.add_argument("--image-size", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    res = ckpt.get("resolved", {})
    image_size = args.image_size or res.get("image_size", 256)

    model = FreqMarkLite(
        channels=int(cfg.get("model", {}).get("channels", 32)),
        msg_bits=res.get("msg_bits", 64),
        alpha_min=float(cfg.get("model", {}).get("alpha_min", 0.02)),
        alpha_max=float(cfg.get("model", {}).get("alpha_max", 0.10)),
        use_dwt=res.get("use_dwt", True),
        use_adaptive=res.get("use_adaptive", True),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = FolderDataset(args.data, image_size)
    attacks = args.attacks.split(",") if args.attacks else list(
        cfg.get("eval", {}).get("attacks", ["clean", "noise", "blur", "crop", "combined"])
    )
    out = evaluate(model, ds, attacks, device, res.get("msg_bits", 64),
                   max_samples=args.max_samples, batch_size=args.batch_size)
    print(f"data={args.data} n={min(len(ds), args.max_samples)}/{len(ds)}")
    print_eval(Path(args.ckpt).parent.name, out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, "data": args.data, "n": len(ds), "eval": out}, indent=2),
                              encoding="utf-8")
    print("saved:", args.out)


if __name__ == "__main__":
    main()

