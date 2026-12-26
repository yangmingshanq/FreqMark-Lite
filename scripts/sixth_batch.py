from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
SIX = ROOT / "results/v2/sixth"
SIX.mkdir(parents=True, exist_ok=True)
LOG = open(SIX / "batch23.log", "a", encoding="utf-8")


def run(cmd, tag):
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {tag} ...", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    LOG.write(f"[{time.strftime('%H:%M:%S')}] {tag} rc={rc} {time.time()-t0:.0f}s\n")
    LOG.flush()
    print(f"    rc={rc} {time.time()-t0:.0f}s", flush=True)


def main():
    for nc in (1, 3):
        for s in (42, 43, 44):
            out = ROOT / f"results/v2/nc{nc}_s{s}"
            if not (out / "metrics.json").exists():
                run([PY, "-u", "-m", "src.train_v2", "--config", f"configs/base_v2_nc{nc}.yaml",
                     "--output", str(out), "--epochs", "10", "--seed", str(s),
                     "--eval-samples", "100", "--eval-dir", "data/cache256/test_div2k"], f"train nc{nc}_s{s}")
            p = SIX / f"probe_nc{nc}_s{s}.json"
            if not p.exists():
                run([PY, "-u", "scripts/eval_probe.py", "--ckpt", str(out / "last.pt"),
                     "--dir", "data/cache256/test_div2k", "--out", str(p),
                     "--samples", "100", "--attacks", "all", "--per-image", "0"], f"probe nc{nc}_s{s}")
            p = SIX / f"crossgen_nc{nc}_s{s}.json"
            if not p.exists():
                run([PY, "-u", "scripts/eval_crossgen.py", "--ckpt", str(out / "last.pt"), "--out", str(p)],
                    f"crossgen nc{nc}_s{s}")

    for name in ["main_s42", "main_s43", "main_s44", "norefiner_s42", "norefiner_s43", "norefiner_s44"]:
        p = SIX / f"heavy_{name}.json"
        if p.exists():
            continue
        run([PY, "-u", "scripts/eval_heavy.py", "--ckpt", str(ROOT / f"results/v2/{name}/last.pt"),
             "--out", str(p), "--samples", "100"], f"heavy {name}")
    print("SIXTH ITEMS 2-3 DONE", flush=True)


if __name__ == "__main__":
    main()

