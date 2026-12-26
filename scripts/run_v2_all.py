from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
EVAL_DIR = "data/cache256/test_div2k"

EXPERIMENTS = {
    "main": ["--msg-bits", "64"],
    "nodwt": ["--no-dwt"],
    "noadapt": ["--no-adaptive"],
    "noattack": ["--no-attack"],
    "noperc": ["--no-perceptual"],
    "bits32": ["--msg-bits", "32"],
    "bits128": ["--msg-bits", "128"],
}
SEEDS = [42, 43, 44]


def main():
    epochs = sys.argv[1] if len(sys.argv) > 1 else "10"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(EXPERIMENTS)
    logf = open(ROOT / "results/v2/batch.log", "a", encoding="utf-8")
    for name in only:
        for seed in SEEDS:
            out = ROOT / f"results/v2/{name}_s{seed}"
            if (out / "metrics.json").exists():
                print("skip", out.name, flush=True)
                continue
            cmd = [PY, "-u", "-m", "src.train_v2", "--config", "configs/base_v2.yaml",
                   "--output", str(out), "--epochs", epochs, "--seed", str(seed),
                   "--eval-samples", "100", "--eval-dir", EVAL_DIR] + EXPERIMENTS[name]
            t0 = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] start {out.name}", flush=True)
            with open(out.parent / f"{out.name}.log", "w", encoding="utf-8") as f:
                rc = subprocess.call(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            msg = f"[{time.strftime('%H:%M:%S')}] done {out.name} rc={rc} {dt:.0f}s"
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()


if __name__ == "__main__":
    main()

