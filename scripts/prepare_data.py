from __future__ import annotations

import argparse
import os
import random
import shutil

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.source) if f.lower().endswith(IMG_EXTS))
    if not files:
        raise SystemExit(f"No images found in {args.source}")
    random.Random(args.seed).shuffle(files)
    n = len(files)
    n_train = int(n * args.ratios[0])
    n_val = int(n * args.ratios[1])
    splits = {
        "train": files[:n_train],
        "val": files[n_train:n_train + n_val],
        "test": files[n_train + n_val:],
    }
    for split, names in splits.items():
        dst = os.path.join(args.out, split)
        os.makedirs(dst, exist_ok=True)
        for name in names:
            shutil.copy2(os.path.join(args.source, name), os.path.join(dst, name))
        print(f"{split:<6}{len(names):>6}  -> {dst}")
    print(f"total {n}")


if __name__ == "__main__":
    main()

