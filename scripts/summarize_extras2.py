from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results/v2"


def load_extra(n):
    p = R / "final_eval_extra" / f"{n}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return d["eval"] if "eval" in d and "clean" not in d else d
    d = json.loads((R / "final_eval" / f"{n}.json").read_text())
    return d["eval"] if "eval" in d and "clean" not in d else d


def main():
    out = []
    p = out.append

    p("== Component ablations (DIV2K test, 3 seeds mean±std, BA %) ==")
    ks = ["clean", "jpeg50", "jpeg30", "crop10", "combined", "noise20", "blur5", "scale05"]
    p(f"{'config':<18}{'params':>9}{'PSNR':>7}{'SSIM':>8}" + "".join(f"{k:>14}" for k in ks))
    for name, lab, par in [("main", "full", 209508), ("norefiner", "w/o refiner", 98496), ("nocalibrator", "w/o calibrator", 111012)]:
        ds = [load_extra(f"{name}_s{s}") for s in (42, 43, 44)]
        ms = lambda k: f"{np.mean([d[k]['ba']*100 for d in ds]):.2f}±{np.std([d[k]['ba']*100 for d in ds]):.2f}"
        p(f"{lab:<18}{par:>9}{np.mean([d['clean']['psnr'] for d in ds]):>7.2f}{np.mean([d['clean']['ssim'] for d in ds]):>8.4f}" +
          "".join(f"{ms(k):>14}" for k in ks))

    p("\n== Unseen attack types (DIV2K test, 3 seeds mean±std, BA %) ==")
    K = ["median3", "bright+0.08", "bright-0.08", "contrast0.8", "sharpen", "gamma0.9", "gamma1.1", "doublejpeg70_50"]
    ds = [json.loads((R / f"unseen_s{s}.json").read_text()) for s in (42, 43, 44)]
    for k in K:
        v = [d[k]["ba"] * 100 for d in ds]
        ps = [d[k]["psnr"] for d in ds]
        p(f"  {k:<18} BA {np.mean(v):6.2f}±{np.std(v):.2f}%   PSNR {np.mean(ps):5.2f} dB")

    p("\n== Edge deployment benchmark (main_s42) ==")
    b = json.loads((R / "bench_edge.json").read_text())
    p(f"  params {b['params']}  fp32 {b['fp32_KB']:.1f} KB  fp16 {b['fp16_KB']:.1f} KB")
    for key in ["cpu_threads1", "cpu_threads8"]:
        x = b[key]
        p(f"  {key}: encode {x['encode']['median']:.1f} ms, decode_sync {x['decode_sync']['median']:.1f} ms, total {x['total_ms']:.1f} ms")
    p(f"  gpu encode {b['gpu_encode']['median']:.2f} ms, decode_sync {b['gpu_decode_sync']['median']:.2f} ms, "
      f"total {b['gpu_encode']['median']+b['gpu_decode_sync']['median']:.2f} ms, peak alloc {b['gpu_peak_mem_MB']:.0f} MB (incl. CUDA ctx)")
    if "encode_median_ms" in b.get("trustmarkC_cpu", {}):
        t = b["trustmarkC_cpu"]
        p(f"  TrustMark-C on same CPU: encode {t['encode_median_ms']:.1f} ms, decode {t['decode_median_ms']:.1f} ms, total {t['encode_median_ms']+t['decode_median_ms']:.1f} ms")

    p("\n== AIGC-carrier adaptation attempt (train = DIV2K 700 + SDv4 100, evaluated zero-shot on the other 6 generators) ==")
    gs6 = ["aigc_adm", "aigc_biggan", "aigc_glide", "aigc_midjourney", "aigc_vqdm", "aigc_wukong"]
    for lab, files in [("baseline 3 seeds", [R / f"crossgen_s{s}.json" for s in (42, 43, 44)]),
                       ("mix s42", [R / "crossgen_aigc_mix_s42.json"])]:
        dsl = [json.loads(f.read_text()) for f in files]
        agg = {a: np.mean([d[g][a]["ba"] * 100 for d in dsl for g in gs6]) for a in ["clean", "jpeg50", "jpeg70", "crop10", "combined"]}
        p(f"  {lab:<18} AIGC PSNR {np.mean([d[g]['clean']['psnr'] for d in dsl for g in gs6]):.2f}  "
          f"SSIM {np.mean([d[g]['clean']['ssim'] for d in dsl for g in gs6]):.4f}  " +
          " ".join(f"{k}={agg[k]:.2f}" for k in agg))

    p("\n== 32-bit payload on unseen AIGC generators (3 seeds mean, 7 generators x 100 imgs) ==")
    dsl = [json.loads((R / f"crossgen_bits32_s{s}.json").read_text()) for s in (42, 43, 44)]
    gs7 = ["aigc_midjourney", "aigc_adm", "aigc_biggan", "aigc_glide", "aigc_sdv4", "aigc_vqdm", "aigc_wukong"]
    for att in ["clean", "jpeg50", "jpeg70", "noise10", "blur5", "crop10", "combined"]:
        v = [d[g][att]["ba"] * 100 for d in dsl for g in gs7]
        p(f"  {att:<9} {np.mean(v):.2f}")
    p(f"  clean PSNR {np.mean([d[g]['clean']['psnr'] for d in dsl for g in gs7]):.2f}  SSIM {np.mean([d[g]['clean']['ssim'] for d in dsl for g in gs7]):.4f}")

    p("\n== Control: i.i.d. Gaussian noise at equal PSNR (38.91 dB) -> SSIM ==")
    nc = json.loads((R / "noise_control.json").read_text())
    for k, v in nc.items():
        if isinstance(v, dict):
            p(f"  {k:<18} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}")

    p("\n== Official TrustMark (raw 100 bit) on the 7 unseen AIGC generators (100 imgs each) ==")
    gs7 = ["aigc_midjourney", "aigc_adm", "aigc_biggan", "aigc_glide", "aigc_sdv4", "aigc_vqdm", "aigc_wukong"]
    for m in ["C", "Q"]:
        dsl = [json.loads((R / "trustmark_aigc" / f"{m}_{g}.json").read_text()) for g in gs7]
        av = lambda a, k: float(np.mean([d[a][k] for d in dsl]))
        p(f"  TrustMark-{m}: PSNR {av('clean','psnr'):.2f} SSIM {av('clean','ssim'):.4f} clean {av('clean','ba')*100:.2f} "
          f"jpeg70 {av('jpeg70','ba')*100:.2f} jpeg50 {av('jpeg50','ba')*100:.2f} crop10 {av('crop10','ba')*100:.2f} "
          f"combined {av('combined','ba')*100:.2f}")

    txt = "\n".join(out)
    (R / "extra_summary2.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

