from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FE = ROOT / "results/v2/final_eval"
ORDER = ["main", "nodwt", "noadapt", "noattack", "noperc", "bits32", "bits128"]
LABEL = {
    "main": "FreqMark-Lite (full, 64 bit)",
    "nodwt": "w/o DWT frequency branch (spatial DC QIM)",
    "noadapt": "w/o content-adaptive strength",
    "noattack": "w/o attack training",
    "noperc": "w/o perceptual loss",
    "bits32": "payload 32 bit",
    "bits128": "payload 128 bit",
}
ATTACKS = ["clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10",
           "crop20", "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075",
           "scale15", "combined"]


def mean_std(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(v)


def main():
    data = defaultdict(list)
    for p in sorted(FE.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        name = d["name"]
        base = name.rsplit("_s", 1)[0]
        data[base].append(d)

    def cell(row, attack, metric, pct=False):
        a, b = mean_std([x["eval"][attack][metric] for x in row])
        if pct:
            return f"{a*100:.2f}±{b*100:.2f}"
        return f"{a:.4f}±{b:.4f}"

    print("== Ablation summary (mean +- std over 3 seeds; BA in %) ==")
    cols = [("clean", "ba"), ("jpeg50", "ba"), ("jpeg30", "ba"), ("crop10", "ba"),
            ("combined", "ba"), ("noise20", "ba"), ("blur5", "ba"), ("scale05", "ba")]
    print(f"{'config':<42}{'n':>2} {'PSNR':>6} {'SSIM':>7} " + " ".join(f"{a:>11}" for a, _ in cols))
    for key in ORDER:
        runs = data.get(key, [])
        if not runs:
            continue
        ps = mean_std([r["eval"]["clean"]["psnr"] for r in runs])[0]
        ss = mean_std([r["eval"]["clean"]["ssim"] for r in runs])[0]
        print(f"{LABEL[key]:<42}{len(runs):>2} {ps:>6.2f} {ss:>7.4f} " +
              " ".join(f"{cell(runs, a, m, pct=True):>11}" for a, m in cols))

    print("\n== Full attack table for main (mean +- std, 3 seeds) ==")
    runs = data["main"]
    for a in ATTACKS:
        ps = mean_std([r["eval"][a]["psnr"] for r in runs])
        ss = mean_std([r["eval"][a]["ssim"] for r in runs])
        ba = mean_std([r["eval"][a]["ba"] for r in runs])
        print(f"{a:<9} PSNR {ps[0]:6.2f}±{ps[1]:.2f}  SSIM {ss[0]:.4f}±{ss[1]:.4f}  "
              f"BA {ba[0]*100:6.2f}±{ba[1]*100:.2f}%  BER {(1-ba[0])*100:5.2f}%")

    print("\n== All attacks, all configs, BA (%) mean ==")
    header = f"{'config':<12}" + "".join(f"{a:>9}" for a in ATTACKS)
    print(header)
    for key in ORDER:
        runs = data.get(key, [])
        if not runs:
            continue
        vals = [f"{mean_std([r['eval'][a]['ba'] for r in runs])[0]*100:>9.2f}" for a in ATTACKS]
        print(f"{key:<12}" + "".join(vals))


if __name__ == "__main__":
    main()

