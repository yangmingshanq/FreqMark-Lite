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
from src.data import FolderDataset


def timeit(fn, warm=5, rep=20):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(rep):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"mean": sum(ts) / len(ts), "median": ts[len(ts) // 2], "p95": ts[int(0.95 * len(ts)) - 1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    bits = ck["resolved"]["msg_bits"]
    res = {}

    sd = ck["model_state"]
    nparam = sum(v.numel() for v in sd.values())
    res["params"] = nparam
    res["fp32_KB"] = nparam * 4 / 1024
    res["fp16_KB"] = nparam * 2 / 1024

    cpu_model = build_model(ck, torch.device("cpu"))
    nparam = sum(p.numel() for p in cpu_model.parameters())
    res["params"] = nparam
    res["fp32_KB"] = nparam * 4 / 1024
    res["fp16_KB"] = nparam * 2 / 1024
    res["state_dict_tensors"] = sum(v.numel() for v in ck["model_state"].values())
    img = FolderDataset(str(ROOT / "data/cache256/test_div2k"), 256)[0][0].unsqueeze(0)
    prev = torch.get_num_threads()
    for threads in (1, max(1, prev)):
        torch.set_num_threads(threads)
        msg = torch.randint(0, 2, (1, bits), generator=torch.Generator().manual_seed(0)).float()
        enc = timeit(lambda: cpu_model.encode(img, msg), warm=3, rep=10)
        with torch.no_grad():
            st = cpu_model.encode(img, msg)
            dec = timeit(lambda: cpu_model.decode_sync(st), warm=3, rep=10)
        res[f"cpu_threads{threads}"] = {"encode": enc, "decode_sync": dec,
                                        "total_ms": enc["median"] + dec["median"]}
    torch.set_num_threads(prev)

    if torch.cuda.is_available():
        gpu_model = build_model(ck, torch.device("cuda"))
        img_g = img.cuda()
        msg_g = torch.randint(0, 2, (1, bits), generator=torch.Generator().manual_seed(0)).float().cuda()
        for _ in range(5):
            st = gpu_model.encode(img_g, msg_g)
            gpu_model.decode_sync(st)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        st = gpu_model.encode(img_g, msg_g)
        out = gpu_model.decode_sync(st)
        torch.cuda.synchronize()
        res["gpu_peak_mem_MB"] = torch.cuda.max_memory_allocated() / 1024 / 1024
        res["gpu_encode"] = timeit(lambda: gpu_model.encode(img_g, msg_g), warm=10, rep=50)
        res["gpu_decode_sync"] = timeit(lambda: gpu_model.decode_sync(st), warm=10, rep=50)

    try:
        from trustmark import TrustMark
        from PIL import Image
        import numpy as np
        tm = TrustMark(use_ECC=False, model_type="C", loadRemover=False, verbose=False, device="cpu")
        im = Image.fromarray((img[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype("uint8"), mode="RGB")
        sec = "01" * 50
        for _ in range(2):
            o = tm.encode(im, sec, MODE="binary")
            tm.decode(o, MODE="binary")
        ts_e, ts_d = [], []
        for _ in range(5):
            t = time.perf_counter(); o = tm.encode(im, sec, MODE="binary"); ts_e.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); tm.decode(o, MODE="binary"); ts_d.append((time.perf_counter() - t) * 1000)
        res["trustmarkC_cpu"] = {"encode_median_ms": float(np.median(ts_e)), "decode_median_ms": float(np.median(ts_d)),
                                 "note": "CPU default threads; 5 reps"}
    except Exception as e:
        res["trustmarkC_cpu"] = {"error": repr(e)}

    print(json.dumps(res, indent=2, default=float))
    Path(args.out).write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()

