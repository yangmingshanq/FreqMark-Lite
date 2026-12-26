from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results/v2"
FIF = R / "fifth"


def load(p):
    return json.loads(Path(p).read_text())


def main():
    out = []
    P = out.append

    P("== A. rotation search, coarse grid (angles -25..25 step 5, 7 scales), DIV2K test 100, 3 seeds ==")
    for prefix, lab in [("angle_main_s", "209K main"), ("angle_norefiner_s", "98.5K norefiner")]:
        files = [FIF / f"{prefix}{s}.json" for s in (42, 43, 44)]
        files = [f for f in files if f.exists()]
        if not files:
            continue
        ds = [load(f) for f in files]
        P(f"  {lab}: latency plain {ds[0]['latency_ms']['plain7']:.1f} ms -> angle {ds[0]['latency_ms']['angle']:.1f} ms "
          f"({len(ds[0]['angles'])} angles x {len(ds[0]['ks'])} scales)")
        P(f"  {'attack':<10}{'BA no-angle':>14}{'BA angle':>12}   picked-angles (seed42)")
        for a in ds[0]["attacks"]:
            v0 = [d["attacks"][a]["ba_no_angle"] for d in ds]
            v1 = [d["attacks"][a]["ba_angle"] for d in ds]
            P(f"  {a:<10}{np.mean(v0):>8.2f}±{np.std(v0, ddof=1):<5.2f}{np.mean(v1):>8.2f}±{np.std(v1, ddof=1):<5.2f}"
              f"   {ds[0]['attacks'][a]['picked_hist']}")

    P("\n== B. rotation search, fine grid (angles -15..15 step 1), batch 1, seed 42 ==")
    for name in ["main_s42", "norefiner_s42"]:
        p = FIF / f"fine_{name}.json"
        if not p.exists():
            continue
        d = load(p)
        P(f"  {name}: latency plain {d['latency_ms']['plain7']:.1f} ms -> fine {d['latency_ms']['angle']:.1f} ms "
          f"({len(d['angles'])} angles)")
        for a, r in d["attacks"].items():
            P(f"    {a:<10} no-angle {r['ba_no_angle']:6.2f}  fine-angle {r['ba_angle']:6.2f}  {r['picked_hist']}")

    P("\n== C. high-resolution tiling (DIV2K originals, centre crop, n=30) ==")
    for name in ["norefiner_s42", "main_s42"]:
        p = FIF / f"highres_{name}.json"
        if not p.exists():
            continue
        d = load(p)
        P(f"  {name}")
        P(f"    {'size':<22}{'attack':<10}{'tiled BA':>10}{'PSNR':>7}{'SSIM':>8}   {'resize256 BA':>13}{'PSNR':>7}")
        for sz, agg in d.items():
            label = {"512": "512x512 (2x2)", "1024": "1024x1024 (4x4)", "full": "1792x1280 (7x5)"}[sz]
            for a in ["clean", "jpeg50", "combined"]:
                r, rr = agg[a], agg[a + "_resize"]
                P(f"    {label:<22}{a:<10}{r['ba']:>10.2f}{r['psnr']:>7.2f}{r['ssim']:>8.4f}"
                  f"   {rr['ba']:>13.2f}{rr['psnr']:>7.2f}")

    txt = "\n".join(out)
    print(txt)
    (R / "fifth_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

