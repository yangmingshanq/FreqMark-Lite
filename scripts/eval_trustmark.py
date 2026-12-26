from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image

from src.attacks import EVAL_ATTACKS
from src.data import FolderDataset
from src.metrics import ber, bit_accuracy, psnr, ssim
from trustmark import TrustMark

ATTACKS = ["clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10",
           "crop20", "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075",
           "scale15", "combined"]


def t2pil(x: torch.Tensor) -> Image.Image:
    arr = (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def pil2t(im: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(im.convert("RGB")).astype(np.float32) / 255.0).permute(2, 0, 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="C", choices=["C", "Q", "B", "P"])
    ap.add_argument("--ecc", type=int, default=1)
    ap.add_argument("--encoding", type=int, default=2, help="0=BCH_SUPER,1=BCH_5,2=BCH_4,3=BCH_3")
    ap.add_argument("--secret-len", type=int, default=100)
    ap.add_argument("--bits", type=int, default=0, help="payload bits; 0 = auto (capacity or secret_len)")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--dir", default=str(ROOT / "data/cache256/test_div2k"))
    ap.add_argument("--attacks", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tm = TrustMark(use_ECC=bool(args.ecc), model_type=args.model, loadRemover=False,
                   verbose=False, secret_len=args.secret_len,
                   encoding_type=args.encoding)
    bits = args.bits or (tm.schemaCapacity() if args.ecc else args.secret_len)
    print(f"TrustMark-{args.model} ecc={args.ecc} payload={bits} bit")

    attacks = args.attacks.split(",") if args.attacks else ATTACKS
    ds = FolderDataset(args.dir, 256)
    n = min(len(ds), args.samples)
    acc = {a: {"psnr": [], "ssim": [], "ba": [], "ber": [], "detect": []} for a in attacks}
    gen = torch.Generator().manual_seed(1234 + 7)
    t0 = time.time()
    n_enc = n_dec = 0
    for i in range(n):
        img = ds[i][0]
        msg = torch.randint(0, 2, (bits,), generator=gen)
        secret = "".join(str(int(b)) for b in msg.tolist())
        pil = t2pil(img)
        te = time.time()
        stego_pil = tm.encode(pil, secret, MODE="binary")
        n_enc += time.time() - te
        iw = pil2t(stego_pil)
        for a in attacks:
            xa = EVAL_ATTACKS[a](iw.unsqueeze(0))[0]
            td = time.time()
            rec, det, _ = tm.decode(t2pil(xa), MODE="binary")
            n_dec += time.time() - td
            if det and len(rec) == bits:
                pred = torch.tensor([int(c) for c in rec], dtype=torch.float32) * 2 - 1
                lg = pred.unsqueeze(0)
                ba = bit_accuracy(lg, msg.float().unsqueeze(0) * 2 - 1)
                acc[a]["ber"].append(1.0 - ba)
                acc[a]["ba"].append(ba)
            else:
                acc[a]["ba"].append(0.0)
                acc[a]["ber"].append(1.0)
            acc[a]["detect"].append(1.0 if det else 0.0)
            mse = ((img - xa) ** 2).mean().clamp_min(1e-12)
            acc[a]["psnr"].append(float(10 * torch.log10(1.0 / mse)))
            acc[a]["ssim"].append(ssim(img.unsqueeze(0), xa.unsqueeze(0)))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{n}  ({time.time()-t0:.0f}s)", flush=True)

    res = {a: {k: float(np.mean(v)) for k, v in m.items()} for a, m in acc.items()}
    res["_meta"] = {"model": f"TrustMark-{args.model}", "ecc": args.ecc, "bits": bits, "dir": args.dir,
                    "encode_ms_per_img": 1000 * n_enc / n, "decode_ms_per_img": 1000 * n_dec / (n * len(attacks))}
    print(f"{'attack':<10}{'PSNR':>8}{'SSIM':>9}{'BA':>9}{'DET':>7}")
    for a in attacks:
        m = res[a]
        print(f"{a:<10}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}{m['detect']:>7.3f}")
    print(f"encode {res['_meta']['encode_ms_per_img']:.1f} ms/img, decode {res['_meta']['decode_ms_per_img']:.1f} ms/img")
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

