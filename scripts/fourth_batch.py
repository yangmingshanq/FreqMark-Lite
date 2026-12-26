from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
OUT = ROOT / "results/v2/fourth"
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "batch.log", "a", encoding="utf-8")


def run(cmd, tag):
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {tag} ...", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    LOG.write(f"[{time.strftime('%H:%M:%S')}] {tag} rc={rc} {time.time()-t0:.0f}s\n")
    LOG.flush()
    print(f"    rc={rc} {time.time()-t0:.0f}s", flush=True)
    return rc


def train_main(seed):
    out = ROOT / f"results/v2/main_s{seed}"
    if (out / "metrics.json").exists():
        print("skip train", out.name, flush=True)
        return
    cmd = [PY, "-u", "-m", "src.train_v2", "--config", "configs/base_v2.yaml", "--output", str(out),
           "--epochs", "10", "--seed", str(seed), "--eval-samples", "100",
           "--eval-dir", "data/cache256/test_div2k"]
    run(cmd, f"train main_s{seed}")


def probe(name, attacks="all", per_image=0, samples=100, out_name=None):
    ckpt = ROOT / f"results/v2/{name}/last.pt"
    if not ckpt.exists():
        print("missing ckpt", ckpt, flush=True)
        return
    out = OUT / (out_name or f"probe_{name}_{'pi' if per_image else 'b10'}.json")
    if out.exists():
        print("skip probe", out.name, flush=True)
        return
    cmd = [PY, "-u", "scripts/eval_probe.py", "--ckpt", str(ckpt), "--dir", "data/cache256/test_div2k",
           "--out", str(out), "--samples", str(samples), "--attacks", attacks, "--per-image", str(per_image)]
    run(cmd, f"probe {name} attacks={attacks} per_image={per_image}")


def crossgen(name):
    ckpt = ROOT / f"results/v2/{name}/last.pt"
    out = OUT / f"crossgen_{name}.json"
    if out.exists():
        print("skip crossgen", name, flush=True)
        return
    cmd = [PY, "-u", "scripts/eval_crossgen.py", "--ckpt", str(ckpt), "--out", str(out)]
    run(cmd, f"crossgen {name}")


def coco(name, samples=200):
    ckpt = ROOT / f"results/v2/{name}/last.pt"
    out = OUT / f"coco_{name}.json"
    if out.exists():
        print("skip coco", name, flush=True)
        return
    cmd = [PY, "-u", "scripts/eval_extra.py", "--ckpt", str(ckpt), "--dir", "data/cache256/test_coco",
           "--out", str(out), "--samples", str(samples)]
    run(cmd, f"coco {name}")


def main():
    for s in (45, 46):
        train_main(s)
    for name in ["main_s42", "main_s43", "main_s44", "main_s45", "main_s46",
                 "norefiner_s42", "norefiner_s43", "norefiner_s44"]:
        probe(name, "all", 0)
    for name in ["main_s42", "norefiner_s42"]:
        probe(name, "all", 1, out_name=f"tail_{name}.json")
    for name in ["norefiner_s42", "norefiner_s43", "norefiner_s44", "main_s45", "main_s46"]:
        crossgen(name)
        coco(name)
    out = OUT / "bench_edge_norefiner.json"
    if not out.exists():
        run([PY, "-u", "scripts/bench_edge.py", "--ckpt", str(ROOT / "results/v2/norefiner_s42/last.pt"),
             "--out", str(out)], "bench_edge norefiner_s42")
    print("FOURTH BATCH DONE", flush=True)


if __name__ == "__main__":
    main()

