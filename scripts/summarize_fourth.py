from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results/v2"
F = R / "fourth"

KEEP = ["clean", "noise20", "blur5", "crop10", "jpeg30", "jpeg50", "jpeg70", "scale05", "combined"]
NEW = ["rot5", "rot10", "rot15", "rotcrop20", "crop10_jpeg50", "scale05_jpeg50"]
ALL23 = ["clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10", "crop20",
         "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075", "scale15", "combined"] + NEW


def probe(name):
    p = F / f"probe_{name}_b10.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["attacks"]


def ms(vals, ddof=1):
    return f"{np.mean(vals):.2f}±{np.std(vals, ddof=ddof):.2f}"


def main():
    out = []
    P = out.append

    seeds5 = [42, 43, 44, 45, 46]
    mains = [probe(f"main_s{s}") for s in seeds5]
    nors = [probe(f"norefiner_s{s}") for s in seeds5]

    P("== A. full attack table, DIV2K test 100 imgs, 5 seeds each ==")
    P(f"{'attack':<15}{'main n=5 PSNR':>15}{'SSIM':>9}" + "".join(f"{k:>16}" for k in KEEP[:1]))
    for a in ALL23:
        if a in NEW:
            continue
        v = [m[a]["ba"] * 100 for m in mains if m]
        nm = [m[a]["ba"] * 100 for m in nors if m]
        P(f"{a:<15}{np.mean([m[a]['psnr'] for m in mains]):>15.2f}{np.mean([m[a]['ssim'] for m in mains]):>9.4f}"
          f"   main {ms(v):>13}   norefiner {ms(nm) if nm else 'NA':>13}")

    P("\n== B. new geometric attacks (BA %, main n=5 vs norefiner n=3) ==")
    for a in NEW:
        v = [m[a]["ba"] * 100 for m in mains]
        nm = [m[a]["ba"] * 100 for m in nors]
        P(f"  {a:<15} main {ms(v):>13}   norefiner {ms(nm):>13}")

    P("\n== C. per-image tail (batch-1 run, 100 images, BA %) ==")
    for name in ["main_s42", "norefiner_s42"]:
        p = F / f"tail_{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())["per_image_ba"]
        P(f"  {name}")
        for a in ["clean", "jpeg50", "combined", "noise20", "rot15", "rot5"]:
            arr = np.array(d[a]) * 100
            P(f"    {a:<9} mean {arr.mean():6.2f}  median {np.median(arr):6.2f}  5% {np.percentile(arr, 5):6.2f}  "
              f"min {arr.min():6.2f}  #<90% {(arr < 90).sum():3d}")

    P("\n== D. AIGC 7 generators (BA %, clean PS/SSIM), files ==")
    groups = {"main_s42..44": [R / f"crossgen_s{s}.json" for s in (42, 43, 44)],
              "main_s45,s46": [F / f"crossgen_main_s{s}.json" for s in (45, 46)],
              "norefiner_s42..46": [F / f"crossgen_norefiner_s{s}.json" for s in (42, 43, 44, 45, 46)]}
    gs = ["aigc_midjourney", "aigc_adm", "aigc_biggan", "aigc_glide", "aigc_sdv4", "aigc_vqdm", "aigc_wukong"]
    for lab, files in groups.items():
        files = [f for f in files if f.exists()]
        if not files:
            continue
        ds = [json.loads(f.read_text()) for f in files]
        ps = np.mean([d[g]["clean"]["psnr"] for d in ds for g in gs])
        ss = np.mean([d[g]["clean"]["ssim"] for d in ds for g in gs])
        P(f"  {lab:<18} n_files={len(files)}  PSNR {ps:.2f}  SSIM {ss:.4f}")
        for a in ["clean", "jpeg50", "combined"]:
            v = [d[g][a]["ba"] * 100 for d in ds for g in gs]
            per_gen = [np.mean([d[g][a]["ba"] * 100 for d in ds]) for g in gs]
            P(f"    {a:<8} mean {ms(v):>13}   per-gen " + " ".join(f"{x:.1f}" for x in per_gen))

    P("\n== E. COCO 200 external carriers ==")
    cg = {"main_s42..44": [R / f"coco_s{s}.json" for s in (42, 43, 44)],
          "main_s45,s46": [F / f"coco_main_s{s}.json" for s in (45, 46)],
          "norefiner_s42..46": [F / f"coco_norefiner_s{s}.json" for s in (42, 43, 44, 45, 46)]}
    for lab, files in cg.items():
        files = [f for f in files if f.exists()]
        if not files:
            continue
        ds = []
        for f in files:
            d = json.loads(f.read_text())
            ds.append(d.get("eval", d))
        P(f"  {lab:<18} n={len(ds)} PSNR {np.mean([d['clean']['psnr'] for d in ds]):.2f} "
          f"SSIM {np.mean([d['clean']['ssim'] for d in ds]):.3f}")
        for a in ["clean", "jpeg50", "combined"]:
            P(f"    {a:<8} {ms([d[a]['ba']*100 for d in ds])}")

    P("\n== F. efficiency, 98K variant (norefiner_s42) ==")
    p = F / "bench_edge_norefiner.json"
    if p.exists():
        b = json.loads(p.read_text())
        P(f"  params {b['params']} fp32 {b['fp32_KB']:.1f} KB fp16 {b['fp16_KB']:.1f} KB")
        for k in ["cpu_threads1", "cpu_threads8"]:
            if k in b:
                x = b[k]
                P(f"  {k}: encode {x['encode']['median']:.1f} decode {x['decode_sync']['median']:.1f} total {x['total_ms']:.1f} ms")
        if "gpu_encode" in b:
            P(f"  gpu encode {b['gpu_encode']['median']:.2f} decode {b['gpu_decode_sync']['median']:.2f} "
              f"total {b['gpu_encode']['median']+b['gpu_decode_sync']['median']:.2f} ms  peak {b['gpu_peak_mem_MB']:.0f} MB")

    txt = "\n".join(out)
    print(txt)
    (R / "fourth_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

