from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(x: torch.Tensor, y: torch.Tensor) -> float:
    mse = ((x - y) ** 2).flatten(1).mean(dim=1).clamp_min(1e-12)
    return float((10.0 * torch.log10(1.0 / mse)).mean().item())


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, dtype=dtype, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w.expand(channels, 1, size, size).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, size: int = 11, sigma: float = 1.5) -> float:
    c = x.size(1)
    w = _gaussian_window(size, sigma, c, x.device, x.dtype)
    pad = size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sx = (F.conv2d(x * x, w, padding=pad, groups=c) - mu_x2).clamp_min(0.0)
    sy = (F.conv2d(y * y, w, padding=pad, groups=c) - mu_y2).clamp_min(0.0)
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    smap = ((2 * mu_xy + c1) * (2 * sxy + c2)) / ((mu_x2 + mu_y2 + c1) * (sx + sy + c2))
    return float(smap.mean().item())


def bit_accuracy(logits: torch.Tensor, msg: torch.Tensor) -> float:
    pred = (logits > 0).float()
    return float((pred == (msg > 0.5).float()).float().mean().item())


def ber(logits: torch.Tensor, msg: torch.Tensor) -> float:
    return 1.0 - bit_accuracy(logits, msg)

