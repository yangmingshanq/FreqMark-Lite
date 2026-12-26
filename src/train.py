from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.attacks import EVAL_ATTACKS, apply_train_attack
from src.data import FolderDataset, SyntheticDataset, fixed_message
from src.metrics import ber, bit_accuracy, psnr, ssim
from src.models import FreqMarkLite, count_parameters

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def perceptual_loss(img_w: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    loss = img.new_tensor(0.0)
    for s in (1, 2, 4):
        a = F.avg_pool2d(img_w, s, s) if s > 1 else img_w
        b = F.avg_pool2d(img, s, s) if s > 1 else img
        if a.shape[-1] < 2 or a.shape[-2] < 2:
            continue
        gx = (a[:, :, :, 1:] - a[:, :, :, :-1]) - (b[:, :, :, 1:] - b[:, :, :, :-1])
        gy = (a[:, :, 1:, :] - a[:, :, :-1, :]) - (b[:, :, 1:, :] - b[:, :, :-1, :])
        loss = loss + gx.abs().mean() + gy.abs().mean()
    return loss / 3.0


def build_loaders(cfg: dict, batch_size: int, image_size: int):
    if cfg.get("smoke", False):
        train_ds = SyntheticDataset(cfg.get("smoke_samples", 16), image_size, cfg.get("seed", 0))
        val_ds = train_ds
    else:
        train_ds = FolderDataset(str(resolve(cfg["data"]["train_dir"])), image_size)
        val_ds = FolderDataset(str(resolve(cfg["data"]["val_dir"])), image_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    return train_loader, val_ds


@torch.no_grad()
def evaluate(model: FreqMarkLite, val_ds, attacks: list[str], device, msg_bits: int,
             max_samples: int | None = 256, batch_size: int = 8, seed: int = 1234,
             fixed: bool = False) -> dict:
    model.eval()
    n = len(val_ds) if max_samples is None else min(len(val_ds), max_samples)
    attacks = [a for a in attacks if a in EVAL_ATTACKS]
    acc = {a: {"psnr": [], "ssim": [], "ba": [], "ber": []} for a in attacks}
    gen = torch.Generator().manual_seed(seed)
    for start in range(0, n, batch_size):
        idx = list(range(start, min(start + batch_size, n)))
        img = torch.stack([val_ds[i][0] if isinstance(val_ds[i], tuple) else val_ds[i] for i in idx]).to(device)
        b = img.size(0)
        if fixed:
            msg = torch.stack([fixed_message(i, msg_bits) for i in idx]).to(device)
        else:
            msg = torch.randint(0, 2, (b, msg_bits), generator=gen).float().to(device)
        img_w, _ = model.encode(img, msg)
        for a in attacks:
            attacked = EVAL_ATTACKS[a](img_w)
            logits = model.decode(attacked)
            acc[a]["psnr"].append(psnr(img, attacked))
            acc[a]["ssim"].append(ssim(img, attacked))
            acc[a]["ba"].append(bit_accuracy(logits, msg))
            acc[a]["ber"].append(ber(logits, msg))
    return {
        a: {
            "psnr": float(np.mean(v["psnr"])),
            "ssim": float(np.mean(v["ssim"])),
            "ba": float(np.mean(v["ba"])),
            "ber": float(np.mean(v["ber"])),
        }
        for a, v in acc.items()
    }


def print_eval(tag: str, res: dict):
    print(f"--- eval {tag} ---")
    print(f"{'attack':<10}{'PSNR':>8}{'SSIM':>9}{'BA':>9}{'BER':>9}")
    for a, m in res.items():
        print(f"{a:<10}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}{m['ber']:>9.4f}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lambda-mse", type=float, default=None)
    ap.add_argument("--lambda-attack", type=float, default=None)
    ap.add_argument("--attack-prob", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-samples", type=int, default=None)
    ap.add_argument("--no-dwt", action="store_true")
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument("--no-attack", action="store_true")
    ap.add_argument("--msg-bits", type=int, default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    image_size = args.image_size or int(cfg.get("image_size", 256))
    batch_size = args.batch_size or int(cfg.get("batch_size", 8))
    epochs = args.epochs or int(cfg.get("epochs", 10))
    lr = args.lr or float(cfg.get("lr", 1e-4))
    mcfg = cfg.get("model", {})
    lcfg = cfg.get("loss", {})
    acfg = cfg.get("attack_train", {})
    ecfg = cfg.get("eval", {})
    eval_every = args.eval_every or int(ecfg.get("every", 10))
    eval_samples = args.eval_samples if args.eval_samples is not None else ecfg.get("max_samples", 256)

    lambda_mse = args.lambda_mse if args.lambda_mse is not None else float(lcfg.get("lambda_mse", 30.0))
    lambda_bce = float(lcfg.get("lambda_bce", 1.0))
    lambda_attack = args.lambda_attack if args.lambda_attack is not None else float(lcfg.get("lambda_attack", 0.5))
    lambda_perc = float(lcfg.get("lambda_perceptual", 0.0))

    use_dwt = bool(mcfg.get("use_dwt", True)) and not args.no_dwt
    use_adaptive = bool(mcfg.get("use_adaptive", True)) and not args.no_adaptive
    use_attack = bool(mcfg.get("use_attack", True)) and not args.no_attack
    use_perceptual = bool(mcfg.get("use_perceptual", False))
    msg_bits = args.msg_bits or int(mcfg.get("msg_bits", 64))
    fixed_msgs = bool(cfg.get("fixed_messages", False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FreqMarkLite(
        channels=int(mcfg.get("channels", 32)),
        msg_bits=msg_bits,
        alpha_min=float(mcfg.get("alpha_min", 0.02)),
        alpha_max=float(mcfg.get("alpha_max", 0.10)),
        use_dwt=use_dwt,
        use_adaptive=use_adaptive,
    ).to(device)

    train_loader, val_ds = build_loaders(cfg, batch_size, image_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(cfg.get("weight_decay", 0.0)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    bce = nn.BCEWithLogitsLoss()

    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} params={count_parameters(model):,} "
          f"train={len(train_loader.dataset)} val={len(val_ds)} batch={batch_size} img={image_size} "
          f"epochs={epochs} dwt={use_dwt} adaptive={use_adaptive} attack={use_attack} bits={msg_bits}")

    attack_types = list(acfg.get("types", ["noise", "blur", "crop"]))
    attack_prob = args.attack_prob if args.attack_prob is not None else float(acfg.get("prob", 0.5))

    eval_attacks = list(ecfg.get("attacks", ["clean", "noise", "blur", "crop", "combined"]))
    history = []
    t0 = time.time()
    best_clean_ba = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        agg = {"loss": [], "mse": [], "bce": [], "bce_a": [], "ba": []}
        for img, idx in train_loader:
            img = img.to(device)
            b = img.size(0)
            if fixed_msgs:
                msg = torch.stack([fixed_message(int(i), msg_bits) for i in idx]).to(device)
            else:
                msg = torch.randint(0, 2, (b, msg_bits), device=device).float()

            optimizer.zero_grad()
            img_w, _ = model.encode(img, msg)
            logits = model.decode(img_w)
            loss_mse = F.mse_loss(img_w, img)
            loss_bce = bce(logits, msg)

            if use_attack and attack_prob > 0 and torch.rand(1).item() < attack_prob:
                at = attack_types[int(torch.randint(0, len(attack_types), (1,)).item())]
                img_a = apply_train_attack(img_w, at, acfg)
                loss_a = bce(model.decode(img_a), msg)
            else:
                loss_a = torch.zeros((), device=device)

            loss = lambda_mse * loss_mse + lambda_attack * loss_a
            if lambda_bce != 1.0:
                loss = loss + lambda_bce * loss_bce
            else:
                loss = loss + loss_bce
            if use_perceptual and lambda_perc > 0:
                loss = loss + lambda_perc * perceptual_loss(img_w, img)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            agg["loss"].append(float(loss.item()))
            agg["mse"].append(float(loss_mse.item()))
            agg["bce"].append(float(loss_bce.item()))
            agg["bce_a"].append(float(loss_a.item()) if use_attack else 0.0)
            agg["ba"].append(bit_accuracy(logits.detach(), msg))
        scheduler.step()

        line = (f"epoch {epoch:4d}/{epochs}  loss {np.mean(agg['loss']):.4f} "
                f"mse {np.mean(agg['mse']):.2e} bce {np.mean(agg['bce']):.3f} "
                f"bce_a {np.mean(agg['bce_a']):.3f} ba {np.mean(agg['ba']):.4f}")
        print(line)
        history.append({"epoch": epoch, **{k: float(np.mean(v)) for k, v in agg.items()}})

        if epoch % eval_every == 0 or epoch == epochs:
            res = evaluate(model, val_ds, eval_attacks, device, msg_bits,
                           max_samples=eval_samples, batch_size=min(batch_size, 8), seed=seed + 7,
                   fixed=fixed_msgs)
            print_eval(f"epoch {epoch}", res)
            if res.get("clean", {}).get("ba", -1) >= best_clean_ba and res.get("clean", {}).get("psnr", 0) >= 38:
                best_clean_ba = res["clean"]["ba"]

    res = evaluate(model, val_ds, eval_attacks, device, msg_bits,
                   max_samples=eval_samples, batch_size=min(batch_size, 8), seed=seed + 7,
                   fixed=fixed_msgs)
    print_eval("final", res)

    torch.save({
        "model_state": model.state_dict(),
        "config": cfg,
        "resolved": {
            "image_size": image_size, "batch_size": batch_size, "epochs": epochs, "lr": lr,
            "lambda_mse": lambda_mse, "lambda_attack": lambda_attack,
            "use_dwt": use_dwt, "use_adaptive": use_adaptive, "use_attack": use_attack,
            "use_perceptual": use_perceptual, "msg_bits": msg_bits,
        },
        "epoch": epochs,
    }, str(out_dir / "last.pt"))

    metrics = {
        "config": cfg,
        "resolved": {
            "image_size": image_size, "batch_size": batch_size, "epochs": epochs, "lr": lr,
            "lambda_mse": lambda_mse, "lambda_attack": lambda_attack,
            "use_dwt": use_dwt, "use_adaptive": use_adaptive, "use_attack": use_attack,
            "use_perceptual": use_perceptual, "msg_bits": msg_bits,
            "device": str(device), "params": count_parameters(model),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "eval": res,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved: {out_dir / 'last.pt'}  {out_dir / 'metrics.json'}  ({metrics['resolved']['elapsed_sec']}s)")


if __name__ == "__main__":
    main()

