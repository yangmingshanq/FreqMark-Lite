from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ROOT / "data/raw/coco/val2017.zip"))
    ap.add_argument("--out", default=str(ROOT / "data/cache256/test_coco"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
        g = __import__("random").Random(args.seed)
        g.shuffle(names)
        names = names[: args.n]
        for n in names:
            with z.open(n) as f:
                im = Image.open(io.BytesIO(f.read())).convert("RGB")
            w, h = im.size
            s = min(w, h)
            left, top = (w - s) // 2, (h - s) // 2
            im = im.crop((left, top, left + s, top + s)).resize((256, 256), Image.BICUBIC)
            im.save(out / (Path(n).stem + ".png"))
    print(f"saved {len(names)} images to {out}")


if __name__ == "__main__":
    main()

