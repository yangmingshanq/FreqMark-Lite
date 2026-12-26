from __future__ import annotations

import os

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(root: str) -> list[str]:
    if not os.path.isdir(root):
        return []
    return sorted(
        os.path.join(root, f)
        for f in os.listdir(root)
        if f.lower().endswith(IMG_EXTS) and os.path.isfile(os.path.join(root, f))
    )


def load_image(path: str, image_size: int) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        im = im.crop((left, top, left + s, top + s)).resize((image_size, image_size), Image.BICUBIC)
        return TF.to_tensor(im)


class FolderDataset(Dataset):
    def __init__(self, root: str, image_size: int = 256, cache: bool = True):
        self.paths = list_images(root)
        if not self.paths:
            raise FileNotFoundError(
                f"No images found in {root} (expected jpg/jpeg/png/bmp/webp)"
            )
        self.image_size = image_size
        self._cache = [load_image(p, image_size) for p in self.paths] if cache else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self._cache[i] if self._cache is not None else load_image(self.paths[i], self.image_size)
        return img, i


class SyntheticDataset(Dataset):

    def __init__(self, n: int = 16, image_size: int = 64, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        gx = torch.linspace(0.0, 1.0, image_size)
        yy, xx = torch.meshgrid(gx, gx, indexing="ij")
        imgs = []
        for _ in range(n):
            img = torch.zeros(3, image_size, image_size)
            for _ in range(6):
                cx, cy = torch.rand(2, generator=g)
                r = 0.08 + 0.35 * torch.rand(1, generator=g).item()
                col = torch.rand(3, generator=g)
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                img = img + torch.exp(-d2 / (2 * r * r)).unsqueeze(0) * col[:, None, None]
            img = img + 0.03 * torch.randn(3, image_size, image_size, generator=g)
            img = (img - img.min()) / (img.max() - img.min() + 1e-6)
            imgs.append(img)
        self.imgs = imgs

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.imgs[i], i


def fixed_message(idx: int, bits: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 + int(idx))
    return torch.randint(0, 2, (bits,), generator=g).float()

