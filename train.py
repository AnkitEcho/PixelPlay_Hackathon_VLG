"""Training loop: AdamW + warmup/cosine, AMP, EMA, metric-based checkpointing, resumable.

Usage (Colab):
    !python train.py --smoke                                  # 2-epoch sanity check first
    !python train.py --run_name nafnet_v1 --epochs 200
    !python train.py --run_name nafnet_v1 --resume            # continue after a disconnect
    !python train.py --run_name unet_v1 --set model=unet lr=0.001 batch_size=32
"""
from __future__ import annotations

import argparse
import ast
import csv
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
import data
from config import Config, run_dir
from infer import predict_float
from losses import RestorationLoss
from metric import quantize, score_per_image
from models import build_model
from utils.ema import EMA
from utils.misc import count_params, get_device, seed_everything


@torch.no_grad()
def evaluate(models, loader, device, tta="none"):
    """Mean competition-style score on 8-bit-rounded predictions."""
    acc = {"fsimc": [], "msssim": [], "score": []}
    for xb, yb in loader:
        xb = xb.to(device).float().div_(255.0)
        yb = yb.to(device).float().div_(255.0)
        pred = quantize(predict_float(models, xb, tta))
        for k, v in score_per_image(pred, yb).items():
            acc[k].append(v.cpu())
    return {k: torch.cat(v).mean().item() for k, v in acc.items()}


@torch.no_grad()
def identity_baseline(loader, device):
    """Score unchanged validation inputs as a reference."""
    acc = {"fsimc": [], "msssim": [], "score": []}
    for xb, yb in loader:
        xb = xb.to(device).float().div_(255.0)
        yb = yb.to(device).float().div_(255.0)
        for k, v in score_per_image(xb, yb).items():
            acc[k].append(v.cpu())
    return {k: torch.cat(v).mean().item() for k, v in acc.items()}


def make_lr_lambda(total_steps, warmup_steps, min_ratio):
    """Build a linear-warmup and cosine-decay learning-rate schedule."""
    def f(step):
        """Return the learning-rate multiplier for the current step."""
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


def train(cfg: Config, resume=False, smoke=False, require_cache=False):
    """Train, validate and checkpoint the model, optionally resuming a run."""
    seed_everything(cfg.seed)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    rd = run_dir(cfg)
    cfg.save(rd / "config.json")

    # Load paired tiles and persist the split used for evaluation.
    st = data.cache_status()["train"]
    if not st["exists"]:
        msg = "data cache missing: run notebooks/01_cache_data_cpu.ipynb on a CPU runtime first"
        if require_cache:
            raise SystemExit(msg)
        print("WARNING:", msg, "(reading PNGs now, which wastes GPU time)")
    t_load = time.time()
    ids, x, y = data.load_train()
    print(f"loaded {len(ids)} pairs from cache in {time.time() - t_load:.0f}s ({st['path']})")
    tr_idx, va_idx = data.make_split(len(ids), cfg.val_frac, cfg.seed)
    data.save_val_ids(rd / "val_ids.txt", ids, va_idx)
    if smoke:
        tr_idx, va_idx = tr_idx[:64], va_idx[:32]
        cfg.epochs, cfg.batch_size, cfg.num_workers, cfg.eval_every, cfg.warmup_epochs = 2, 8, 0, 1, 1
    print(f"train={len(tr_idx)} val={len(va_idx)} device={device}")

    tr_ds = data.PairDataset(x[tr_idx], y[tr_idx], train=True, aug_d4=cfg.aug_d4, synth_p=cfg.synth_p)
    va_ds = data.PairDataset(x[va_idx], y[va_idx], train=False)
    tr_dl = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                       num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                       persistent_workers=cfg.num_workers > 0)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=0)

    # The EMA copy is used for validation and inference checkpoints.
    model = build_model(cfg).to(device)
    # T4 Tensor Cores work best with channels-last convolution inputs under AMP.
    if device.type == "cuda" and cfg.amp:
        model = model.to(memory_format=torch.channels_last)
    ema = EMA(model, cfg.ema_decay)
    print(f"model={cfg.model} params={count_params(model):.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay)
    steps_per_epoch = len(tr_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, make_lr_lambda(cfg.epochs * steps_per_epoch, cfg.warmup_epochs * steps_per_epoch, cfg.min_lr_ratio))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = RestorationLoss(cfg.w_charb, cfg.w_msssim, cfg.w_edge, cfg.w_fft, cfg.w_fsim, cfg.fsim_start).to(device)

    # Restore optimizer and scheduler state along with the model when resuming.
    start_epoch, best = 0, -1.0
    last_path = rd / "last.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start_epoch}, best={best:.4f}")
    elif not smoke:
        base = identity_baseline(va_dl, device)
        print("unchanged-input baseline on val:", {k: round(v, 4) for k, v in base.items()})

    log_path = rd / "metrics.csv"
    new_log = not log_path.exists() or not resume
    log_f = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["epoch", "loss", "val_score", "val_fsimc", "val_msssim", "lr", "seconds"])

    # Train on augmented pairs and periodically evaluate the EMA model.
    skipped = 0
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0, run_loss, nb = time.time(), torch.zeros((), device=device), 0
        progress = epoch / cfg.epochs
        for xb, yb in tr_dl:
            xb = xb.to(device, non_blocking=True).to(dtype=torch.float32).div_(255.0)
            yb = yb.to(device, non_blocking=True).to(dtype=torch.float32).div_(255.0)
            if device.type == "cuda" and cfg.amp:
                xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(xb)
            loss, parts = criterion(pred, yb, progress)
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            run_loss += loss.detach(); nb += 1

        val = {"score": float("nan"), "fsimc": float("nan"), "msssim": float("nan")}
        if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
            val = evaluate(ema.module, va_dl, device, cfg.eval_tta)
            if val["score"] > best:
                best = val["score"]
                torch.save({"model": ema.module.state_dict(), "cfg": cfg.to_dict(), "epoch": epoch, "val": val},
                           rd / "best.pt")
        lr = opt.param_groups[0]["lr"]
        dt = time.time() - t0
        mean_loss = (run_loss / max(1, nb)).item()
        print(f"ep {epoch + 1:3d}/{cfg.epochs} loss {mean_loss:.4f} "
              f"val {val['score']:.4f} (fsimc {val['fsimc']:.4f} msssim {val['msssim']:.4f}) "
              f"best {best:.4f} lr {lr:.2e} {dt:.0f}s" + (f" skipped={skipped}" if skipped else ""))
        log.writerow([epoch + 1, mean_loss, val["score"], val["fsimc"], val["msssim"], lr, dt])
        log_f.flush()

        # Save the full state separately from the best inference checkpoint.
        if (epoch + 1) % cfg.save_every == 0 or epoch + 1 == cfg.epochs:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "best": best, "cfg": cfg.to_dict()}, last_path)
    log_f.close()
    # final, lightweight EMA-only weights for inference
    torch.save({"model": ema.module.state_dict(), "cfg": cfg.to_dict()}, rd / "final_ema.pt")
    print(f"done. best val score {best:.4f}  ->  {rd / 'best.pt'}")
    return best


def _parse_overrides(pairs):
    """Parse command-line setting values into Python types when possible."""
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny 2-epoch run to check everything works")
    ap.add_argument("--require_cache", action="store_true", help="fail fast if the Drive data cache is missing")
    ap.add_argument("--set", nargs="*", help="config overrides, e.g. --set model=unet lr=0.001")
    a = ap.parse_args()

    cfg = Config()
    ov = _parse_overrides(a.set)
    if a.run_name: ov["run_name"] = a.run_name
    if a.epochs: ov["epochs"] = a.epochs
    if a.smoke: ov["run_name"] = ov.get("run_name", "smoke")
    cfg = Config.from_dict({**cfg.to_dict(), **ov})
    train(cfg, resume=a.resume, smoke=a.smoke, require_cache=a.require_cache)
