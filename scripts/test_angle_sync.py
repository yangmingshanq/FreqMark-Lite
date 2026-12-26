import sys, time, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import FolderDataset
from src.freqmark_v2 import FreqMarkLiteV2
from src.attacks import EVAL_ATTACKS
from src.metrics import bit_accuracy, psnr, ssim
from scripts.eval_probe import build_model

device = torch.device("cuda")
ck = torch.load(ROOT / "results/v2/norefiner_s42/last.pt", map_location="cpu", weights_only=False)
model = build_model(ck, device)
bits = ck["resolved"]["msg_bits"]
ds = FolderDataset(str(ROOT / "data/cache256/test_div2k"), 256)
N = 20
gen = torch.Generator().manual_seed(1234)
img = torch.stack([ds[i][0] for i in range(N)]).to(device)
msg = torch.randint(0, 2, (N, bits), generator=gen).float().to(device)
iw = model.encode(img, msg)

angles = [-15, -10, -5, 0, 5, 10, 15]
ks = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]

print("attack        no-angle BA   angle-search BA   picked-angle histogram")
for atk in ["clean", "rot5", "rot10", "rot15", "blur3", "scale05"]:
    att = EVAL_ATTACKS[atk](iw)
    lg0 = model.decode_sync(att)
    ba0 = float(bit_accuracy(lg0, msg)) * 100
    lg1, conf, pick = model.decode_sync(att, candidate_angles=angles, return_conf=True)
    ba1 = float(bit_accuracy(lg1, msg)) * 100
    hist = {angles[int(p)//len(ks)]: int((pick == p).sum()) for p in torch.unique(pick)}
    print(f"{atk:<12}{ba0:8.1f}{ba1:14.1f}   {hist}   logit-scale/conf {float(conf.mean()):.1f}")

x1 = iw[:1]
for label, kw in [("plain(7k)", {}), ("angles(7x7)", {"candidate_angles": angles})]:
    for _ in range(3):
        model.decode_sync(x1, **kw)
    ts = []
    for _ in range(10):
        t = time.perf_counter(); model.decode_sync(x1, **kw); ts.append((time.perf_counter() - t) * 1000)
    print(f"decode_sync {label}: median {np.median(ts):.1f} ms")

