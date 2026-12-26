from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def haar_matrix(size: int = 8) -> torch.Tensor:
    rows = [torch.ones(size) / math.sqrt(size)]
    block = size
    while block >= 2:
        for s in range(0, size, block):
            r = torch.zeros(size)
            r[s:s + block // 2] = -1.0 / math.sqrt(block)
            r[s + block // 2:s + block] = 1.0 / math.sqrt(block)
            rows.append(r)
        block //= 2
    return torch.stack(rows)


def haar_pairs(size: int = 8) -> list[tuple[int, int]]:
    pairs = [(i, j) for i in range(size) for j in range(size) if (i, j) != (0, 0)]
    pairs.sort(key=lambda ij: (2 * max(ij), ij[0] + ij[1]))
    return pairs


def to_blocks(x: torch.Tensor, bs: int) -> torch.Tensor:
    b, c, h, w = x.shape
    return x.view(b, c, h // bs, bs, w // bs, bs).permute(0, 1, 2, 4, 3, 5)


def from_blocks(x: torch.Tensor, bs: int) -> torch.Tensor:
    b, c, n1, n2, _, _ = x.shape
    return x.permute(0, 1, 2, 4, 3, 5).reshape(b, c, n1 * bs, n2 * bs)


class Helpers:
    pass


def _haar(x: torch.Tensor, Hm: torch.Tensor, bs: int) -> torch.Tensor:
    return torch.matmul(torch.matmul(Hm, to_blocks(x, bs)), Hm.t())


def _ihaar(F: torch.Tensor, Hm: torch.Tensor, bs: int) -> torch.Tensor:
    return from_blocks(torch.matmul(torch.matmul(Hm.t(), F), Hm), bs)


def _rotate_tensor(x: torch.Tensor, deg: float) -> torch.Tensor:
    b, _, h, w = x.shape
    th = math.radians(deg)
    cos, sin = math.cos(th), math.sin(th)
    theta = torch.tensor([[cos, sin, 0.0], [-sin, cos, 0.0]], dtype=x.dtype, device=x.device)
    theta = theta.unsqueeze(0).repeat(b, 1, 1)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="reflection").clamp(0.0, 1.0)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, stride, k // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class RefinerNet(nn.Module):

    def __init__(self, channels: int = 32, msg_bits: int = 64, use_dwt: bool = True):
        super().__init__()
        self.channels = channels
        self.msg_bits = msg_bits
        self.use_dwt = use_dwt

        self.stem = nn.Sequential(
            ConvBNReLU(3, channels, 3),
            ConvBNReLU(channels, channels, 3),
        )
        self.ll_branch = nn.Sequential(
            ConvBNReLU(channels, channels, 3),
            ConvBNReLU(channels, channels, 3),
        )
        self.hf_branch = nn.Sequential(
            ConvBNReLU(channels * 3, channels, 3),
            ConvBNReLU(channels, channels, 3),
        )
        self.plain_branch = nn.Sequential(
            ConvBNReLU(channels, channels, 3),
            ConvBNReLU(channels, channels, 3),
        )
        self.fuse = ConvBNReLU(channels * 2, channels, 1)
        self.msg_mlp = nn.Sequential(
            nn.Linear(msg_bits, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
        )
        self.msg_film = nn.Linear(channels, channels * 2)
        self.head = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        self.gain = nn.Parameter(torch.tensor(0.02))
        self.register_buffer("Hm", torch.zeros(1))

    def forward(self, img: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        b, _, h, w = img.shape
        f = self.stem(img)
        if self.use_dwt and h % 2 == 0 and w % 2 == 0:
            ll = F.avg_pool2d(f, 2, 2)
            hf = f - F.interpolate(ll, size=(h, w), mode="bilinear", align_corners=False)
            fl = F.interpolate(self.ll_branch(ll), size=(h, w), mode="bilinear", align_corners=False)
            fh = self.hf_branch(torch.cat([hf, hf.abs(), F.avg_pool2d(hf, 3, 1, 1)], dim=1))
            fused = self.fuse(torch.cat([fl, fh], dim=1))
        else:
            fused = self.plain_branch(f)
        mfeat = self.msg_mlp(msg.float())
        gamma, beta = self.msg_film(mfeat).chunk(2, dim=1)
        fused = fused * (1.0 + 0.1 * torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)) \
            + 0.1 * beta.unsqueeze(-1).unsqueeze(-1)
        mfeat = mfeat.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        out = self.head(torch.cat([fused, mfeat], dim=1))
        return self.gain * out


class CellCalibrator(nn.Module):

    def __init__(self, msg_bits: int = 64, in_ch: int = 6, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(in_ch, channels, 3, 1),
            ConvBNReLU(channels, channels * 2, 3, 2),
            ConvBNReLU(channels * 2, channels * 2, 3, 2),
            nn.AdaptiveAvgPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(channels * 2 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, msg_bits),
        )
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, cells: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(cells).flatten(1))


class FreqMarkLiteV2(nn.Module):
    def __init__(
        self,
        image_size: int = 256,
        block: int = 8,
        carrier: str = "dwt",
        channels_out: int = 3,
        msg_bits: int = 64,
        nc: int = 2,
        target_psnr: float = 39.0,
        beta: float = 0.8,
        use_dwt: bool = True,
        use_adaptive: bool = True,
        use_refiner: bool = True,
        use_calibrator: bool = True,
        refiner_channels: int = 32,
        cal_channels: int = 32,
        soft_scale: float = 8.0,
        seed: int = 7,
    ):
        super().__init__()
        assert image_size % block == 0, "image_size must be divisible by block size"
        assert channels_out == 3
        self.image_size = image_size
        self.block = block
        self.nb = image_size // block
        self.msg_bits = int(msg_bits)
        self.carrier = str(carrier)
        self.nc = int(nc) if self.carrier == "dwt" else 1
        self.target_psnr = float(target_psnr)
        self.beta = float(beta)
        self.use_dwt = bool(use_dwt)
        self.use_adaptive = bool(use_adaptive)
        self.use_refiner = bool(use_refiner)
        self.use_calibrator = bool(use_calibrator)

        pairs = haar_pairs(block)[: self.nc] if self.carrier == "dwt" else [(0, 0)]
        self.register_buffer("Hm", haar_matrix(block))
        pair_mat = torch.zeros(self.nc, block, block, dtype=torch.long)
        for ci, (i, j) in enumerate(pairs):
            pair_mat[ci, i, j] = 1
        self.register_buffer("pair_mat", pair_mat)

        mse_target = 10.0 ** (-self.target_psnr / 10.0)
        self.delta0 = math.sqrt(mse_target * 12.0 * (block * block) / self.nc)
        M = self.nc * channels_out * self.nb * self.nb
        assert M % self.msg_bits == 0, "number of cells must be divisible by msg_bits"
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(M, generator=gen)
        bit_of_cell = torch.empty(M, dtype=torch.long)
        bit_of_cell[perm] = torch.arange(M) % self.msg_bits
        self.register_buffer("bit_map", bit_of_cell.view(self.nc, channels_out, self.nb, self.nb))

        self.refiner = RefinerNet(refiner_channels, msg_bits, use_dwt=use_dwt) if use_refiner else None
        self.soft_scale = float(soft_scale)
        self.calibrator = CellCalibrator(msg_bits, self.nc * 3, cal_channels) if use_calibrator else None

    def _step_map(self, img: torch.Tensor) -> torch.Tensor:
        B = img.size(0)
        if not self.use_adaptive or self.beta <= 0:
            return torch.full((B, 1, self.nb, self.nb), self.delta0, device=img.device, dtype=img.dtype)
        lum = img.mean(dim=1, keepdim=True)
        mu = F.avg_pool2d(lum, 7, 1, 3)
        var = (F.avg_pool2d(lum * lum, 7, 1, 3) - mu * mu).clamp_min(0.0)
        vb = F.avg_pool2d(var, self.block, self.block)
        mean = vb.mean(dim=(2, 3), keepdim=True)
        std = vb.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        mask = torch.sigmoid((vb - mean) / std)
        factor = 1.0 + self.beta * (2.0 * mask - 1.0)
        factor = factor / factor.pow(2).mean(dim=(2, 3), keepdim=True).sqrt()
        return self.delta0 * factor

    def _coeffs(self, Fx: torch.Tensor, b0: int = 0, b1: int | None = None) -> torch.Tensor:
        b1 = self.nb if b1 is None else b1
        return torch.stack([Fx[:, :, b0:b1, b0:b1, i, j] for (i, j) in self._pairs], dim=1)

    @property
    def _pairs(self):
        if not hasattr(self, "_pairs_cache"):
            if self.carrier == "dwt":
                self._pairs_cache = haar_pairs(self.block)[: self.nc]
            else:
                self._pairs_cache = [(0, 0)]
        return self._pairs_cache

    def _qim_round(self, vals: torch.Tensor, msg_signed: torch.Tensor, step: torch.Tensor):
        off = torch.where(msg_signed[:, self.bit_map.reshape(-1)] > 0,
                          torch.full((1, vals.size(1)), 0.5, device=vals.device),
                          torch.zeros(1, vals.size(1), device=vals.device))
        return (torch.round(vals / step - off) + off) * step

    def encode(self, img: torch.Tensor, msg: torch.Tensor, return_aux: bool = False):
        B, C, H, W = img.shape
        msg = (msg > 0.5).float() if msg.dtype != torch.float32 else (msg > 0.5).float()
        s = msg * 2.0 - 1.0
        step = self._step_map(img)
        step_cells = step.unsqueeze(1).expand(B, self.nc, C, self.nb, self.nb).reshape(B, -1)

        Fx = _haar(img, self.Hm, self.block)
        vals = self._coeffs(Fx).reshape(B, -1)
        new = self._qim_round(vals, s, step_cells)
        newv = new.view(B, self.nc, C, self.nb, self.nb)
        for ci, (i, j) in enumerate(self._pairs):
            Fx[:, :, :, :, i, j] = newv[:, ci]
        iw_base = _ihaar(Fx, self.Hm, self.block).clamp(0.0, 1.0)

        res = None
        if self.refiner is not None:
            res = self.refiner(img, msg)
            iw = torch.clamp(iw_base + res, 0.0, 1.0)
        else:
            iw = iw_base
        if return_aux:
            return iw, {"base": iw_base, "refine": res, "step": step}
        return iw

    def _soft_cells_from_aligned(self, z: torch.Tensor, b0: int = 0, b1: int | None = None):
        b1 = self.nb if b1 is None else b1
        B = z.size(0)
        step = self._step_map(z)
        step_sub = step[:, :, b0:b1, b0:b1]
        step_cells = step_sub.unsqueeze(1).expand(B, self.nc, 3, b1 - b0, b1 - b0)
        Fx = _haar(z, self.Hm, self.block)
        vals = torch.stack([Fx[:, :, b0:b1, b0:b1, i, j] for (i, j) in self._pairs], dim=1)
        r = vals / step_cells
        r0 = torch.round(r)
        r1 = torch.round(r - 0.5) + 0.5
        soft_sub = (r0 - r).abs() - (r1 - r).abs()
        soft = torch.zeros(B, self.nc, 3, self.nb, self.nb, device=z.device, dtype=z.dtype)
        soft[:, :, :, b0:b1, b0:b1] = soft_sub
        cells = soft.reshape(B, self.nc * 3, self.nb, self.nb)
        flat = soft.reshape(B, -1)
        bm = self.bit_map.reshape(-1)
        logits = torch.zeros(B, self.msg_bits, device=z.device, dtype=z.dtype)
        logits.scatter_add_(1, bm.unsqueeze(0).expand(B, -1), flat)
        return cells, logits

    def _align(self, x: torch.Tensor, k: float):
        if abs(k - 1.0) < 1e-9:
            return x, 0, self.nb
        H = self.image_size
        side = int(round(H * k))
        zs = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
        off = (H - side) // 2
        lo = off
        hi = H - side - off
        z = F.pad(zs, (lo, hi, lo, hi), mode="replicate")
        b0 = (off + self.block - 1) // self.block
        b1 = (H - off) // self.block
        if b1 <= b0:
            b0, b1 = 0, self.nb
        return z, b0, b1

    def decode_aligned(self, x: torch.Tensor, k: float = 1.0) -> torch.Tensor:
        z, b0, b1 = self._align(x, k)
        cells, raw = self._soft_cells_from_aligned(z, b0, b1)
        logits = raw / self.soft_scale
        if self.calibrator is not None:
            logits = logits + self.calibrator(cells)
        return logits

    @torch.no_grad()
    def decode_sync(self, x: torch.Tensor, candidate_ks: list[float] | None = None,
                    prior: float = 1.1, candidate_angles: list[float] | None = None,
                    angle_prior: float = 1.0, return_conf: bool = False):
        B = x.size(0)
        if candidate_ks is None:
            candidate_ks = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
        if candidate_angles is None:
            candidate_angles = [0.0]
        K = len(candidate_ks)
        A = len(candidate_angles)
        C = K * A
        zs_list, valid = [], []
        for a in candidate_angles:
            xa = x if abs(a) < 1e-9 else _rotate_tensor(x, a)
            for k in candidate_ks:
                z, b0, b1 = self._align(xa, k)
                zs_list.append(z)
                valid.append((b0, b1))
        Z = torch.cat(zs_list, dim=0)
        N = Z.size(0)

        step = self._step_map(Z)
        Fx = _haar(Z, self.Hm, self.block)
        vals = torch.stack([Fx[:, :, :, :, i, j] for (i, j) in self._pairs], dim=1)
        step_cells = step.unsqueeze(1).expand(N, self.nc, 3, self.nb, self.nb)
        r = vals / step_cells
        r0 = torch.round(r)
        r1 = torch.round(r - 0.5) + 0.5
        soft = (r0 - r).abs() - (r1 - r).abs()

        mask = torch.zeros(C, 1, 1, self.nb, self.nb, device=Z.device, dtype=soft.dtype)
        for ci, (b0, b1) in enumerate(valid):
            mask[ci, :, :, b0:b1, b0:b1] = 1.0
        soft = soft * mask.unsqueeze(1).expand(C, B, self.nc, 1, self.nb, self.nb).reshape(
            N, self.nc, 1, self.nb, self.nb)

        cells = soft.reshape(N, self.nc * 3, self.nb, self.nb)
        flat = soft.reshape(N, -1)
        bm = self.bit_map.reshape(-1)
        raw = torch.zeros(N, self.msg_bits, device=Z.device, dtype=Z.dtype)
        raw.scatter_add_(1, bm.unsqueeze(0).expand(N, -1), flat)

        raw = raw.view(C, B, self.msg_bits)
        conf = raw.abs().mean(dim=2)
        if A > 1:
            a_vals = torch.tensor(candidate_angles, device=x.device, dtype=torch.float32)
            zero_ai = int((a_vals.abs() < 1e-9).nonzero(as_tuple=True)[0][0].item())
        else:
            a_vals = None
            zero_ai = 0
        if prior != 1.0:
            conf[zero_ai * K] = conf[zero_ai * K] * prior
        if A > 1 and angle_prior != 1.0:
            a_idx = torch.arange(C, device=x.device) // K
            a_vals = torch.tensor(candidate_angles, device=x.device, dtype=torch.float32)
            boost = torch.where(a_vals[a_idx].abs() < 1e-9, angle_prior, 1.0).to(conf.dtype)
            conf = conf * boost.unsqueeze(1)
        pick = conf.argmax(dim=0)
        self.last_conf_matrix = conf.detach()
        ar = torch.arange(B, device=x.device)
        best_raw = raw[pick, ar]
        best_cells = cells.view(C, B, self.nc * 3, self.nb, self.nb)[pick, ar]

        logits = best_raw / self.soft_scale
        if self.calibrator is not None:
            logits = logits + self.calibrator(best_cells)
        if return_conf:
            return logits, conf.max(dim=0).values, pick
        return logits

    def forward(self, img, msg):
        iw = self.encode(img, msg)
        return iw, self.decode_sync(iw)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

