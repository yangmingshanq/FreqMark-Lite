from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_crossgen import build_model
from src.freqmark_v2 import count_parameters


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"mean_ms": sum(ts) / len(ts), "median_ms": ts[len(ts) // 2], "p95_ms": ts[int(0.95 * len(ts)) - 1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ckpt, device)
    model.eval()
    bits = ckpt["resolved"]["msg_bits"]
    x = torch.rand(1, 3, 256, 256, device=device)
    msg = torch.randint(0, 2, (1, bits), device=device).float()

    with torch.no_grad():
        iw = model.encode(x, msg)
        res = {
            "params": count_parameters(model),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "encode": bench(lambda: model.encode(x, msg)),
            "decode_sync": bench(lambda: model.decode_sync(iw)),
            "decode_aligned_k1": bench(lambda: model.decode_aligned(iw, 1.0)),
        }
        res["encode_decode_sync_total_ms"] = res["encode"]["mean_ms"] + res["decode_sync"]["mean_ms"]
    print(json.dumps(res, indent=2))
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

