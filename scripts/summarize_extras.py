from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results/v2"

ATT = ["clean", "noise10", "noise20", "blur5", "crop10", "jpeg70", "jpeg50", "jpeg30", "scale05", "combined"]
TM_ATT = ["clean", "noise10", "noise20", "blur5", "crop10", "jpeg70", "jpeg50", "jpeg30", "scale05", "combined"]


def load_eval(name: str):
    p = R / "final_eval_extra" / f"{name}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return d["eval"] if "eval" in d and "clean" not in d else d
    p = R / "final_eval" / f"{name}.json"
    d = json.loads(p.read_text())
    return d["eval"] if "eval" in d and "clean" not in d else d


def row_metrics(d, keys=ATT):
    return " ".join(f"{d[k]['ba']*100:6.2f}" for k in keys)


def main():
    out = []
    p = out.append

    p("== TrustMark official baselines (DIV2K test, 100 imgs, same attacks; failed detection counted as 0% BA) ==")
    p(f"{'config':<26}{'bits':>5}{'PSNR':>7}{'SSIM':>8}" + "".join(f"{k:>9}" for k in TM_ATT))
    tm_rows = [("c_68", "TrustMark-C ECC(BCH4)"), ("c_raw100", "TrustMark-C raw"), ("q_68", "TrustMark-Q ECC(BCH4)"), ("q_raw100", "TrustMark-Q raw")]
    for f, label in tm_rows:
        d = json.loads((R / f"baseline_trustmark_{f}.json").read_text())
        p(f"{label:<26}{d['_meta']['bits']:>5}{d['clean']['psnr']:>7.2f}{d['clean']['ssim']:>8.4f}" +
          "".join(f"{d[k]['ba']*100:>9.1f}" for k in TM_ATT))
    for f, label in tm_rows:
        d = json.loads((R / f"baseline_trustmark_{f}.json").read_text())
        det = " ".join(f"{k}:{d[k]['detect']*100:.0f}" for k in ["clean", "jpeg50", "jpeg30", "noise20"])
        p(f"  detect% {label:<26} enc {d['_meta']['encode_ms_per_img']:.1f}ms dec {d['_meta']['decode_ms_per_img']:.1f}ms | {det}")

    p("\n== Payload vs robustness (DIV2K test, 3 seeds mean +- std, BA %) ==")
    p(f"{'bits':<8}{'PSNR':>6}{'SSIM':>8}" + "".join(f"{k:>14}" for k in ["clean", "jpeg50", "jpeg30", "crop10", "combined", "noise20"]))
    for name, label in [("bits32", "32"), ("main", "64"), ("bits128", "128"), ("bits256", "256")]:
        ds = [load_eval(f"{name}_s{s}") for s in (42, 43, 44)]
        def ms(k):
            v = [x[k]["ba"] * 100 for x in ds]
            return f"{np.mean(v):.2f}±{np.std(v):.2f}"
        p(f"{label:<8}{np.mean([x['clean']['psnr'] for x in ds]):>6.2f}{np.mean([x['clean']['ssim'] for x in ds]):>8.4f}" +
          "".join(f"{ms(k):>14}" for k in ["clean", "jpeg50", "jpeg30", "crop10", "combined", "noise20"]))

    p("\n== External natural carriers: COCO val2017 subset (200 imgs, 3 seeds mean +- std) ==")
    ds = [json.loads((R / f"coco_s{s}.json").read_text()) for s in (42, 43, 44)]
    p(f"PSNR {np.mean([x['clean']['psnr'] for x in ds]):.2f}±{np.std([x['clean']['psnr'] for x in ds]):.2f}  "
      f"SSIM {np.mean([x['clean']['ssim'] for x in ds]):.4f}±{np.std([x['clean']['ssim'] for x in ds]):.4f}")
    for k in ATT:
        v = [x[k]["ba"] * 100 for x in ds]
        p(f"  {k:<10} BA {np.mean(v):6.2f}±{np.std(v):.2f}%")

    p("\n== Embedding-strength / quality-robustness operating curve (DIV2K test, 3 seeds mean +- std) ==")
    p(f"{'target':<8}{'meas.PSNR':>10}{'SSIM':>8}" + "".join(f"{k:>14}" for k in ["jpeg50", "jpeg30", "crop10", "combined", "noise20", "blur5"]))
    for t in (37, 39, 41, 43, 45):
        if t == 39:
            ds = [load_eval(f"main_s{s}") for s in (42, 43, 44)]
        else:
            ds = [load_eval(f"psnr{t}_s{s}") for s in (42, 43, 44)]
        def ms(k):
            v = [x[k]["ba"] * 100 for x in ds]
            return f"{np.mean(v):.2f}±{np.std(v):.2f}"
        p(f"{t:<8}{np.mean([x['clean']['psnr'] for x in ds]):>10.2f}{np.mean([x['clean']['ssim'] for x in ds]):>8.4f}" +
          "".join(f"{ms(k):>14}" for k in ["jpeg50", "jpeg30", "crop10", "combined", "noise20", "blur5"]))

    p("\n== Same operating points on unseen AIGC generators (7 generators x 100 imgs, 3 seeds mean) ==")
    p(f"{'target':<8}{'AIGC PSNR':>10}{'AIGC SSIM':>10}{'clean':>7}{'jpeg50':>8}{'jpeg70':>8}{'crop10':>8}{'combined':>9}")
    for t in (37, 39, 41, 43, 45):
        recs = []
        for s in (42, 43, 44):
            if t == 39:
                fp = R / f"crossgen_s{s}.json"
            else:
                fp = R / f"crossgen_psnr{t}_s{s}.json"
            if not fp.exists():
                continue
            recs.append(json.loads(fp.read_text()))
        if not recs:
            continue
        def agg(att, key):
            vals = [[v[att][key] for g, v in rec.items() if g.startswith("aigc_")] for rec in recs]
            return float(np.mean(vals))
        p(f"{t:<8}{agg('clean','psnr'):>10.2f}{agg('clean','ssim'):>10.4f}{agg('clean','ba')*100:>7.2f}"
          f"{agg('jpeg50','ba')*100:>8.2f}{agg('jpeg70','ba')*100:>8.2f}{agg('crop10','ba')*100:>8.2f}{agg('combined','ba')*100:>9.2f}")

    txt = "\n".join(out)
    (R / "extra_summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

