from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, stride, k // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class HaarDWT(nn.Module):

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[1.0, 1.0], [1.0, 1.0]]) / 2
        lh = torch.tensor([[1.0, 1.0], [-1.0, -1.0]]) / 2
        hl = torch.tensor([[1.0, -1.0], [1.0, -1.0]]) / 2
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) / 2
        self.register_buffer("weight", torch.stack([ll, lh, hl, hh]).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        k = self.weight[0].reshape(4, 1, 2, 2).repeat(c, 1, 1, 1)
        y = F.conv2d(x, k, stride=2, groups=c)
        return y.view(b, c, 4, h // 2, w // 2)


class Encoder(nn.Module):
    def __init__(
        self,
        channels: int = 32,
        msg_bits: int = 64,
        alpha_min: float = 0.02,
        alpha_max: float = 0.10,
        use_dwt: bool = True,
        use_adaptive: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.msg_bits = msg_bits
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.use_dwt = use_dwt
        self.use_adaptive = use_adaptive

        self.stem = nn.Sequential(
            ConvBNReLU(3, channels, 3),
            ConvBNReLU(channels, channels, 3),
        )
        self.dwt = HaarDWT()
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

    def _alpha_map(self, img: torch.Tensor) -> torch.Tensor:
        if not self.use_adaptive:
            a = 0.5 * (self.alpha_min + self.alpha_max)
            return torch.full(
                (img.size(0), 1, img.size(2), img.size(3)),
                a,
                device=img.device,
                dtype=img.dtype,
            )
        lum = img.mean(dim=1, keepdim=True)
        mu = F.avg_pool2d(lum, 7, 1, 3)
        var = (F.avg_pool2d(lum * lum, 7, 1, 3) - mu * mu).clamp_min(0.0)
        mean = var.mean(dim=(2, 3), keepdim=True)
        std = var.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        mask = torch.sigmoid((var - mean) / std)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * mask

    def forward(self, img: torch.Tensor, msg: torch.Tensor):
        b, _, h, w = img.shape
        f = self.stem(img)
        if self.use_dwt and h % 2 == 0 and w % 2 == 0:
            sub = self.dwt(f)
            fl = self.ll_branch(sub[:, :, 0])
            hf = torch.cat([sub[:, :, 1], sub[:, :, 2], sub[:, :, 3]], dim=1)
            fh = self.hf_branch(hf)
            fused = self.fuse(torch.cat([fl, fh], dim=1))
            fused = F.interpolate(fused, size=(h, w), mode="bilinear", align_corners=False)
        else:
            fused = self.plain_branch(f)
        mfeat = self.msg_mlp(msg.float())
        gamma, beta = self.msg_film(mfeat).chunk(2, dim=1)
        fused = fused * (1.0 + 0.1 * torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)) \
            + 0.1 * beta.unsqueeze(-1).unsqueeze(-1)
        mfeat = mfeat.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        delta = self.head(torch.cat([fused, mfeat], dim=1))
        alpha = self._alpha_map(img)
        wm = alpha * delta
        img_w = torch.clamp(img + wm, 0.0, 1.0)
        return img_w, wm


class Decoder(nn.Module):
    def __init__(self, msg_bits: int = 64, channels: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNReLU(3, channels, 3, 2),
            ConvBNReLU(channels, channels * 2, 3, 2),
            ConvBNReLU(channels * 2, channels * 4, 3, 2),
            ConvBNReLU(channels * 4, channels * 8, 3, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Sequential(
            nn.Linear(channels * 8 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, msg_bits),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.features(img)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class FreqMarkLite(nn.Module):
    def __init__(
        self,
        channels: int = 32,
        msg_bits: int = 64,
        alpha_min: float = 0.02,
        alpha_max: float = 0.10,
        use_dwt: bool = True,
        use_adaptive: bool = True,
    ):
        super().__init__()
        self.msg_bits = msg_bits
        self.encoder = Encoder(
            channels=channels,
            msg_bits=msg_bits,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            use_dwt=use_dwt,
            use_adaptive=use_adaptive,
        )
        self.decoder = Decoder(msg_bits=msg_bits, channels=channels)

    def encode(self, img, msg):
        return self.encoder(img, msg)

    def decode(self, img):
        return self.decoder(img)

    def forward(self, img, msg):
        img_w, wm = self.encode(img, msg)
        return img_w, wm, self.decode(img_w), self.decode(img)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

