from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.attacks import (EVAL_ATTACKS, apply_train_attack, crop_resize,
                         gaussian_blur, gaussian_noise, jpeg_ste, scale)
from src.data import FolderDataset
from src.freqmark_v2 import FreqMarkLiteV2, count_parameters
from src.metrics import ber, bit_accuracy, psnr, ssim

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
    return loss / 6.0


@torch.no_grad()
def evaluate(model: FreqMarkLiteV2, ds, attacks: list[str], device, msg_bits: int,
             max_samples: int = 100, batch_size: int = 10, seed: int = 1234) -> dict:
    model.eval()
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    attacks = [a for a in attacks if a in EVAL_ATTACKS]
    acc = {a: {"psnr": [], "ssim": [], "ba": [], "ber": []} for a in attacks}
    gen = torch.Generator().manual_seed(seed)
    for start in range(0, n, batch_size):
        idx = list(range(start, min(start + batch_size, n)))
        img, _ = torch.stack([ds[i][0] for i in idx]).to(device), None
        b = img.size(0)
        msg = torch.randint(0, 2, (b, msg_bits), generator=gen).float().to(device)
        iw = model.encode(img, msg)
        for a in attacks:
            attacked = EVAL_ATTACKS[a](iw)
            logits = model.decode_sync(attacked)
            acc[a]["psnr"].append(psnr(img, attacked))
            acc[a]["ssim"].append(ssim(img, attacked))
            acc[a]["ba"].append(bit_accuracy(logits, msg))
            acc[a]["ber"].append(ber(logits, msg))
    return {
        a: {k: float(np.mean(v)) for k, v in m.items()} for a, m in acc.items()
    }


def print_eval(tag: str, res: dict):
    print(f"--- eval {tag} ---")
    print(f"{'attack':<10}{'PSNR':>8}{'SSIM':>9}{'BA':>9}{'BER':>9}")
    for a, m in res.items():
        print(f"{a:<10}{m['psnr']:>8.2f}{m['ssim']:>9.4f}{m['ba']:>9.4f}{m['ber']:>9.4f}")


def sample_train_attack(iw: torch.Tensor, acfg: dict, gen: torch.Generator):
    types = list(acfg.get("types", ["noise", "blur", "jpeg", "crop", "scale"]))
    at = types[int(torch.randint(0, len(types), (1,)).item())]
    if at == "noise":
        lo, hi = acfg.get("noise_sigma", [0.01, 0.05])
        sig = float(torch.empty(1).uniform_(lo, hi).item())
        return gaussian_noise(iw, sig), 1.0
    if at == "blur":
        ks = acfg.get("blur_kernel", [3, 5])
        k = int(ks[int(torch.randint(0, len(ks), (1,)).item())])
        return gaussian_blur(iw, k), 1.0
    if at == "jpeg":
        lo, hi = acfg.get("jpeg_quality", [30, 90])
        q = int(round(float(torch.empty(1).uniform_(lo, hi).item())))
        return jpeg_ste(iw, q), 1.0
    if at == "crop":
        lo, hi = acfg.get("crop_keep", [0.80, 0.95])
        keep = round(float(torch.empty(1).uniform_(lo, hi).item()) / 0.05) * 0.05
        keep = float(min(max(keep, lo), hi))
        return crop_resize(iw, keep, center=True), keep
    if at == "scale":
        lo, hi = acfg.get("scale_factor", [0.5, 1.5])
        f = float(torch.empty(1).uniform_(lo, hi).item())
        return scale(iw, f), 1.0
    return iw, 1.0


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--lambda-mse", type=float, default=None)
    ap.add_argument("--lambda-attack", type=float, default=None)
    ap.add_argument("--lambda-perceptual", type=float, default=None)
    ap.add_argument("--attack-prob", type=float, default=None)
    ap.add_argument("--msg-bits", type=int, default=None)
    ap.add_argument("--target-psnr", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--eval-samples", type=int, default=None)
    ap.add_argument("--eval-dir", type=str, default=None)
    ap.add_argument("--no-dwt", action="store_true", help="ablation: spatial DC carrier + plain refiner")
    ap.add_argument("--no-adaptive", action="store_true", help="ablation: fixed QIM step")
    ap.add_argument("--no-refiner", action="store_true", help="ablation: pure QIM carrier, no learned refiner")
    ap.add_argument("--no-calibrator", action="store_true", help="ablation: no learned calibrator")
    ap.add_argument("--no-attack", action="store_true", help="ablation: train without attack augmentation")
    ap.add_argument("--no-perceptual", action="store_true", help="ablation: lambda_perceptual = 0")
    ap.add_argument("--warmup-frozen", type=int, default=1, help="epochs with encoder frozen (calibrator warmup)")
    ap.add_argument("--train-dir", type=str, default=None, help="override data.train_dir")
    ap.add_argument("--init-from", type=str, default=None, help="load model_state from a checkpoint before training")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    mcfg = cfg.get("model", {})
    lcfg = cfg.get("loss", {})
    tcfg = cfg.get("train", {})
    acfg = cfg.get("attack_train", {})
    ecfg = cfg.get("eval", {})
    dcfg = cfg.get("data", {})

    image_size = int(cfg.get("image_size", 256))
    batch_size = args.batch_size or int(cfg.get("batch_size", 8))
    epochs = args.epochs or int(cfg.get("epochs", 6))
    lr = args.lr if args.lr is not None else float(cfg.get("lr", 1e-4))
    lambda_mse = args.lambda_mse if args.lambda_mse is not None else float(lcfg.get("lambda_mse", 30.0))
    lambda_attack = args.lambda_attack if args.lambda_attack is not None else float(lcfg.get("lambda_attack", 0.5))
    lambda_perceptual = args.lambda_perceptual if args.lambda_perceptual is not None else float(lcfg.get("lambda_perceptual", 0.5))
    attack_prob = args.attack_prob if args.attack_prob is not None else float(acfg.get("prob", 0.6))
    msg_bits = args.msg_bits or int(mcfg.get("msg_bits", 64))
    target_psnr = args.target_psnr if args.target_psnr is not None else float(mcfg.get("target_psnr", 39.0))
    beta = args.beta if args.beta is not None else float(mcfg.get("beta", 0.8))

    use_adaptive = bool(mcfg.get("use_adaptive", True)) and not args.no_adaptive
    use_refiner = bool(mcfg.get("use_refiner", True)) and not args.no_refiner
    use_calibrator = bool(mcfg.get("use_calibrator", True)) and not args.no_calibrator
    use_attack = bool(mcfg.get("use_attack", True)) and not args.no_attack
    use_perceptual = bool(mcfg.get("use_perceptual", True)) and not args.no_perceptual
    carrier = "spatial" if args.no_dwt else str(mcfg.get("carrier", "dwt"))
    refiner_dwt = bool(mcfg.get("use_dwt", True)) and not args.no_dwt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FreqMarkLiteV2(
        image_size=image_size,
        msg_bits=msg_bits,
        nc=int(mcfg.get("nc", 2)),
        carrier=carrier,
        target_psnr=target_psnr,
        beta=beta,
        use_dwt=refiner_dwt,
        use_adaptive=use_adaptive,
        use_refiner=use_refiner,
        use_calibrator=use_calibrator,
        refiner_channels=int(mcfg.get("refiner_channels", 32)),
        cal_channels=int(mcfg.get("cal_channels", 32)),
        seed=int(mcfg.get("code_seed", 7)),
    ).to(device)

    if args.init_from:
        _ck = torch.load(resolve(args.init_from), map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(_ck["model_state"], strict=True)
        print(f"initialised from {args.init_from} (missing={list(missing)}, unexpected={list(unexpected)})", flush=True)
    train_dir = resolve(args.train_dir) if args.train_dir else resolve(dcfg["train_dir"])
    train_ds = FolderDataset(str(train_dir), image_size)
    val_dir = args.eval_dir or str(resolve(dcfg["val_dir"]))
    val_ds = FolderDataset(val_dir, image_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(cfg.get("weight_decay", 1e-6)))
    bce = nn.BCEWithLogitsLoss()

    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} params={count_parameters(model):,} train={len(train_ds)} eval_dir={val_dir} "
          f"batch={batch_size} epochs={epochs} bits={msg_bits} carrier={carrier} dwt_refiner={refiner_dwt} "
          f"adaptive={use_adaptive} beta={beta} target_psnr={target_psnr} refiner={use_refiner} "
          f"calibrator={use_calibrator} attack={use_attack} perceptual={use_perceptual}", flush=True)

    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        agg = {"loss": [], "bce": [], "bce_a": [], "mse": [], "perc": [], "ba": [], "ba_a": []}
        for img, _ in train_loader:
            img = img.to(device)
            b = img.size(0)
            msg = torch.randint(0, 2, (b, msg_bits), device=device).float()
            optimizer.zero_grad()
            iw = model.encode(img, msg)
            logits = model.decode_aligned(iw, 1.0)
            loss_bce = bce(logits, msg)
            loss = loss_bce
            loss_a_val = torch.zeros((), device=device)
            ba_a = torch.zeros((), device=device)
            if use_attack and attack_prob > 0 and torch.rand(1).item() < attack_prob:
                xa, keep = sample_train_attack(iw, acfg, None)
                logits_a = model.decode_aligned(xa, keep)
                loss_a = bce(logits_a, msg)
                loss = loss + lambda_attack * loss_a
                loss_a_val = loss_a.detach()
                ba_a = torch.tensor(bit_accuracy(logits_a.detach(), msg), device=device)
            loss_mse = F.mse_loss(iw, img)
            loss = loss + lambda_mse * loss_mse
            perc_val = torch.zeros((), device=device)
            if use_perceptual and lambda_perceptual > 0:
                perc = perceptual_loss(iw, img)
                loss = loss + lambda_perceptual * perc
                perc_val = perc.detach()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            agg["loss"].append(float(loss.item()))
            agg["bce"].append(float(loss_bce.item()))
            agg["bce_a"].append(float(loss_a_val.item()))
            agg["mse"].append(float(loss_mse.item()))
            agg["perc"].append(float(perc_val.item()))
            agg["ba"].append(float(bit_accuracy(logits.detach(), msg)))
            agg["ba_a"].append(float(ba_a.item()))

        line = (f"epoch {epoch:3d}/{epochs} loss {np.mean(agg['loss']):.4f} bce {np.mean(agg['bce']):.4f} "
                f"bce_a {np.mean(agg['bce_a']):.4f} mse {np.mean(agg['mse']):.2e} perc {np.mean(agg['perc']):.2e} "
                f"ba {np.mean(agg['ba']):.4f} ba_a {np.mean(agg['ba_a']):.4f}")
        print(line, flush=True)
        history.append({"epoch": epoch, **{k: float(np.mean(v)) for k, v in agg.items()}})

    eval_attacks = list(ecfg.get("attacks", [
        "clean", "noise5", "noise10", "noise20", "blur3", "blur5", "crop5", "crop10", "crop20",
        "jpeg30", "jpeg50", "jpeg70", "jpeg90", "scale05", "scale075", "scale15", "combined",
    ]))
    eval_samples = args.eval_samples if args.eval_samples is not None else int(ecfg.get("max_samples", 100))
    res = evaluate(model, val_ds, eval_attacks, device, msg_bits, max_samples=eval_samples, batch_size=10, seed=seed + 7)
    print_eval("final", res)

    torch.save({
        "model_state": model.state_dict(),
        "config": cfg,
        "resolved": {
            "image_size": image_size, "batch_size": batch_size, "epochs": epochs, "lr": lr,
            "seed": seed, "msg_bits": msg_bits, "carrier": carrier, "nc": model.nc,
            "target_psnr": target_psnr, "beta": beta, "use_dwt": refiner_dwt,
            "use_adaptive": use_adaptive, "use_refiner": use_refiner, "use_calibrator": use_calibrator,
            "use_attack": use_attack, "use_perceptual": use_perceptual,
            "lambda_mse": lambda_mse, "lambda_attack": lambda_attack, "lambda_perceptual": lambda_perceptual,
            "attack_prob": attack_prob,
        },
        "epoch": epochs,
    }, str(out_dir / "last.pt"))

    metrics = {
        "config": cfg,
        "resolved": {
            "image_size": image_size, "batch_size": batch_size, "epochs": epochs, "lr": lr, "seed": seed,
            "msg_bits": msg_bits, "carrier": carrier, "nc": model.nc, "target_psnr": target_psnr,
            "beta": beta, "use_dwt": refiner_dwt, "use_adaptive": use_adaptive, "use_refiner": use_refiner,
            "use_calibrator": use_calibrator, "use_attack": use_attack, "use_perceptual": use_perceptual,
            "lambda_mse": lambda_mse, "lambda_attack": lambda_attack, "lambda_perceptual": lambda_perceptual,
            "attack_prob": attack_prob, "device": str(device), "params": count_parameters(model),
            "elapsed_sec": round(time.time() - t0, 2), "eval_dir": val_dir, "eval_samples": eval_samples,
        },
        "eval": res,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved: {out_dir / 'last.pt'}  {out_dir / 'metrics.json'}  "
          f"({metrics['resolved']['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

