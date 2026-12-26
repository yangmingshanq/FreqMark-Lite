from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results/v2"
SIX = R / "sixth"

HR_ATT = ["clean", "jpeg50", "combined", "rot10_crop10"]
HR_SIZES = {"512": "512x512 (2x2)", "1024": "1024x1024 (4x4)", "full": "1792x1280 (7x5)"}


def ms(v, ddof=1):
    return f"{np.mean(v):.2f}±{np.std(v, ddof=ddof):.2f}"


def main():
    out = []
    P = out.append

    P("== A. high-resolution tiling + GLOBAL geometry estimation (n=30 imgs, 2 seeds each) ==")
    for prefix, lab in [("norefiner_s", "98.5K norefiner"), ("main_s", "209K main")]:
        files = [SIX / f"highres_global_{prefix}{s}.json" for s in (42, 43)]
        files = [f for f in files if f.exists()]
        if not files:
            continue
        ds = [json.loads(f.read_text()) for f in files]
        P(f"  {lab}")
        for sz in ["512", "1024", "full"]:
            for a in HR_ATT:
                v = [d[sz][a] for d in ds]
                P(f"    {HR_SIZES[sz]:<18}{a:<13} hybrid BA {ms([x['ba_global'] for x in v]):>12}  "
                  f"base BA {ms([x['ba_base'] for x in v]):>12}  PSNR {np.mean([x['psnr'] for x in v]):5.2f}  "
                  f"SSIM {np.mean([x['ssim'] for x in v]):.4f}  global_used {np.mean([x['global_used'] for x in v]):4.1f}/30")

    P("\n== B. nc ablation (redundancy pairs), DIV2K test 100, 3 seeds ==")
    K = ["clean", "jpeg30", "jpeg50", "noise20", "blur5", "crop10", "scale05", "combined"]
    P(f"  {'nc':<4}{'PSNR':>7}{'SSIM':>8}" + "".join(f"{k:>16}" for k in K))
    gs = ["aigc_midjourney", "aigc_adm", "aigc_biggan", "aigc_glide", "aigc_sdv4", "aigc_vqdm", "aigc_wukong"]
    for nc in (1, 2, 3):
        if nc == 2:
            files = [R / "fourth" / f"probe_main_s{s}_b10.json" for s in (42, 43, 44)]
            cg = [R / f"crossgen_s{s}.json" for s in (42, 43, 44)]
        else:
            files = [SIX / f"probe_nc{nc}_s{s}.json" for s in (42, 43, 44)]
            cg = [SIX / f"crossgen_nc{nc}_s{s}.json" for s in (42, 43, 44)]
        if not all(f.exists() for f in files):
            P(f"  nc={nc}: missing")
            continue
        ds = [json.loads(f.read_text())["attacks"] for f in files]
        psnr = np.mean([d["clean"]["psnr"] for d in ds])
        ssim = np.mean([d["clean"]["ssim"] for d in ds])
        row = f"  {nc:<4}{psnr:>7.2f}{ssim:>8.4f}"
        for k in K:
            if k in ds[0]:
                row += f"{ms([d[k]['ba']*100 for d in ds]):>16}"
            else:
                row += f"{'--':>16}"
        P(row)
        if all(f.exists() for f in cg):
            cds = [json.loads(f.read_text()) for f in cg]
            j50 = [d[g]["jpeg50"]["ba"]*100 for d in cds for g in gs]
            comb = [d[g]["combined"]["ba"]*100 for d in cds for g in gs]
            a_ss = np.mean([d[g]["clean"]["ssim"] for d in cds for g in gs])
            P(f"       AIGC: SSIM {a_ss:.4f}  JPEG50 {np.mean(j50):.2f}  combined {np.mean(comb):.2f}")

    P("\n== C. heavy compression / platform re-encode chains (DIV2K test 100, 3 seeds) ==")
    HA = ["clean", "jpeg50", "q20", "q10", "dbl70_40", "fwd08_q60", "fwd05_q50", "fwd08_q60_crop05"]
    P(f"  {'attack':<18}" + "".join(f"{'209K ' + a:>14}" for a in ["PSNR", "SSIM", "BA"]) +
      "".join(f"{'98.5K ' + a:>14}" for a in ["PSNR", "SSIM", "BA"]))
    for a in HA:
        row = f"  {a:<18}"
        for pre in ("main_s", "norefiner_s"):
            ds = []
            for s in (42, 43, 44):
                p = SIX / f"heavy_{pre}{s}.json"
                if p.exists():
                    ds.append(json.loads(p.read_text())["attacks"])
            if not ds:
                row += f"{'--':>14}" * 3
                continue
            row += (f"{np.mean([d[a]['psnr'] for d in ds]):>14.2f}"
                    f"{np.mean([d[a]['ssim'] for d in ds]):>14.4f}"
                    f"{ms([d[a]['ba']*100 for d in ds]):>14}")
        P(row)

    txt = "\n".join(out)
    print(txt)
    (R / "sixth_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

