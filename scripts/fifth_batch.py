from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
FIF = ROOT / "results/v2/fifth"
FIF.mkdir(parents=True, exist_ok=True)
LOG = open(FIF / "batch.log", "a", encoding="utf-8")


def run(cmd, tag):
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {tag} ...", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    LOG.write(f"[{time.strftime('%H:%M:%S')}] {tag} rc={rc} {time.time()-t0:.0f}s\n")
    LOG.flush()
    print(f"    rc={rc} {time.time()-t0:.0f}s", flush=True)


def main():
    for name in ["main_s42", "main_s43", "main_s44", "norefiner_s42", "norefiner_s43", "norefiner_s44"]:
        out = FIF / f"angle_{name}.json"
        if out.exists():
            print("skip", out.name, flush=True)
            continue
        run([PY, "-u", "scripts/eval_angle_sync.py", "--ckpt", f"results/v2/{name}/last.pt", "--out", str(out),
             "--n", "100", "--angles", "5", "--range", "25", "--angle-prior", "1.3", "--bs", "10"],
            f"coarse-angle {name}")
    for name in ["main_s42", "norefiner_s42"]:
        out = FIF / f"fine_{name}.json"
        if out.exists():
            print("skip", out.name, flush=True)
            continue
        run([PY, "-u", "scripts/eval_angle_sync.py", "--ckpt", f"results/v2/{name}/last.pt", "--out", str(out),
             "--n", "100", "--angles", "1", "--range", "15", "--angle-prior", "1.3", "--bs", "1",
             "--attacks", "clean,rot3,rot7,rot12,rotcrop"], f"fine-angle {name}")
    for name in ["norefiner_s42", "main_s42"]:
        out = FIF / f"highres_{name}.json"
        if out.exists():
            print("skip", out.name, flush=True)
            continue
        run([PY, "-u", "scripts/eval_highres.py", "--ckpt", f"results/v2/{name}/last.pt", "--out", str(out),
             "--n", "30", "--sizes", "512,1024,full"], f"highres {name}")
    print("FIFTH BATCH DONE", flush=True)


if __name__ == "__main__":
    main()

