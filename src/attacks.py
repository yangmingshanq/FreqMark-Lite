from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gaussian_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    return (x + torch.randn_like(x) * sigma).clamp(0.0, 1.0)


def gaussian_blur(x: torch.Tensor, k: int) -> torch.Tensor:
    if k % 2 == 0:
        k += 1
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    coords = torch.arange(k, dtype=x.dtype, device=x.device) - (k - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).view(1, 1, k, k).repeat(x.size(1), 1, 1, 1)
    return F.conv2d(x, w, padding=k // 2, groups=x.size(1)).clamp(0.0, 1.0)


def crop_resize(x: torch.Tensor, keep: float, center: bool = True) -> torch.Tensor:
    b, _, h, w = x.shape
    keep = float(min(max(keep, 0.05), 1.0))
    if keep >= 0.999:
        return x
    ch, cw = max(1, int(round(h * keep))), max(1, int(round(w * keep)))
    if center:
        top, left = (h - ch) // 2, (w - cw) // 2
        y = x[:, :, top:top + ch, left:left + cw]
    else:
        y = []
        for i in range(b):
            top = int(torch.randint(0, h - ch + 1, (1,)).item())
            left = int(torch.randint(0, w - cw + 1, (1,)).item())
            y.append(x[i:i + 1, :, top:top + ch, left:left + cw])
        y = torch.cat(y, 0)
    return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)


def scale(x: torch.Tensor, factor: float) -> torch.Tensor:
    b, _, h, w = x.shape
    nh, nw = max(1, int(round(h * factor))), max(1, int(round(w * factor)))
    y = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)


def jpeg_compress(x: torch.Tensor, quality: int) -> torch.Tensor:
    device = x.device
    outs = []
    arr = (x.detach().clamp(0, 1).cpu() * 255.0 + 0.5).byte().permute(0, 2, 3, 1).numpy()
    for i in range(arr.shape[0]):
        im = Image.fromarray(arr[i], mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        rec = Image.open(buf).convert("RGB")
        outs.append(torch.from_numpy(np.array(rec)).permute(2, 0, 1).float() / 255.0)
    return torch.stack(outs, 0).to(device)


def jpeg_ste(x: torch.Tensor, quality: int) -> torch.Tensor:
    with torch.no_grad():
        y = jpeg_compress(x.detach(), quality)
    return x + (y - x).detach()


def combined_attack(x: torch.Tensor, center: bool = True) -> torch.Tensor:
    y = gaussian_noise(x, 0.02)
    y = crop_resize(y, 0.90, center=center)
    return gaussian_blur(y, 5)


def rotate(x: torch.Tensor, deg: float) -> torch.Tensor:
    b, _, h, w = x.shape
    th = math.radians(deg)
    cos, sin = math.cos(th), math.sin(th)
    theta = torch.tensor([[cos, sin, 0.0], [-sin, cos, 0.0]], dtype=x.dtype, device=x.device)
    theta = theta.unsqueeze(0).repeat(b, 1, 1)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="reflection").clamp(0.0, 1.0)


def crop_then(x: torch.Tensor, fn, keep: float = 0.90) -> torch.Tensor:
    return fn(crop_resize(x, keep, center=True))


def _make_registry():
    reg = {"clean": lambda x: x}
    for s in (5, 10, 20):
        reg[f"noise{s}"] = (lambda sig: lambda x: gaussian_noise(x, sig / 255.0))(s)
    for k in (3, 5):
        reg[f"blur{k}"] = (lambda kk: lambda x: gaussian_blur(x, kk))(k)
    for pct in (5, 10, 20):
        reg[f"crop{pct}"] = (lambda kp: lambda x: crop_resize(x, kp, center=True))(1.0 - pct / 100.0)
    reg["scale05"] = lambda x: scale(x, 0.5)
    reg["scale075"] = lambda x: scale(x, 0.75)
    reg["scale15"] = lambda x: scale(x, 1.5)
    for q in (30, 50, 70, 90):
        reg[f"jpeg{q}"] = (lambda qq: lambda x: jpeg_compress(x, qq))(q)
    reg["combined"] = lambda x: combined_attack(x, center=True)
    for d in (5, 10, 15):
        reg[f"rot{d}"] = (lambda dd: lambda x: rotate(x, dd))(float(d))
    reg["rotcrop20"] = lambda x: crop_resize(rotate(x, 15.0), 0.80, center=True)
    reg["crop10_jpeg50"] = lambda x: jpeg_compress(crop_resize(x, 0.90, center=True), 50)
    reg["scale05_jpeg50"] = lambda x: jpeg_compress(scale(x, 0.5), 50)
    return reg


EVAL_ATTACKS = _make_registry()

EVAL_ATTACKS["noise"] = EVAL_ATTACKS["noise5"]
EVAL_ATTACKS["blur"] = EVAL_ATTACKS["blur5"]
EVAL_ATTACKS["crop"] = EVAL_ATTACKS["crop10"]


def apply_train_attack(x: torch.Tensor, attack_type: str, cfg: dict) -> torch.Tensor:
    if attack_type == "noise":
        lo, hi = cfg.get("noise_sigma", [0.01, 0.05])
        return gaussian_noise(x, float(torch.empty(1).uniform_(lo, hi).item()))
    if attack_type == "blur":
        ks = cfg.get("blur_kernel", [3, 5])
        k = int(ks[int(torch.randint(0, len(ks), (1,)).item())])
        return gaussian_blur(x, k)
    if attack_type == "crop":
        lo, hi = cfg.get("crop_keep", [0.8, 0.95])
        return crop_resize(x, float(torch.empty(1).uniform_(lo, hi).item()), center=False)
    if attack_type == "jpeg":
        lo, hi = cfg.get("jpeg_quality", [30, 90])
        q = int(round(float(torch.empty(1).uniform_(lo, hi).item())))
        return jpeg_ste(x, q)
    return x

