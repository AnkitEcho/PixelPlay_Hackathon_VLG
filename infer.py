"""Inference: checkpoint loading, test-time augmentation, ensembling, PNG export, val scoring."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config as C
from config import Config
from models import build_model


# ----------------------------------------------------------------------------- models
def load_checkpoint(path, device):
    """Rebuild the configured model and load its saved weights."""
    ck = torch.load(path, map_location=device)
    cfg = Config.from_dict(ck["cfg"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), cfg


# ----------------------------------------------------------------------------- TTA
def _tta_list(mode):
    """Expand a test-time augmentation mode into rotations and flips."""
    if mode == "none":
        return [(0, False)]
    if mode == "flip":
        return [(0, False), (0, True), (2, False), (2, True)]   # id, hflip, rot180, rot180+hflip
    if mode == "d4":
        return [(k, f) for k in range(4) for f in (False, True)]
    raise ValueError(mode)


@torch.no_grad()
def predict_float(models, x, tta="none"):
    """x: (B,3,H,W) in [0,1]. Averages over models and test-time transforms. Returns float (B,3,H,W)."""
    models = models if isinstance(models, (list, tuple)) else [models]
    outs, n = 0.0, 0
    for k, flip in _tta_list(tta):
        t = torch.rot90(x, k, (2, 3))
        if flip:
            t = t.flip(3)
        for m in models:
            y = m(t)
            if flip:
                y = y.flip(3)
            outs = outs + torch.rot90(y, -k, (2, 3))
            n += 1
    return outs / n


@torch.no_grad()
def predict_uint8(models, x_u8, tta="none", batch_size=64, device=None):
    """x_u8: uint8 (N,H,W,3) -> uint8 predictions (N,H,W,3)."""
    device = device or next((models[0] if isinstance(models, (list, tuple)) else models).parameters()).device
    out = []
    for i in range(0, len(x_u8), batch_size):
        xb = torch.from_numpy(x_u8[i:i + batch_size]).to(device).permute(0, 3, 1, 2).float() / 255.0
        p = predict_float(models, xb, tta).clamp(0, 1)
        out.append((p * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- CLI
def _val_data(ckpt_path):
    """Load the validation tiles recorded for a checkpoint."""
    import data
    ids, x, y = data.load_train()
    split = Path(ckpt_path).parent / "val_ids.txt"
    vi = data.load_val_indices(split, ids)
    return [ids[i] for i in vi], x[vi], y[vi]


def main():
    """Run validation scoring or export predicted test images."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], default="val")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--tta", default="none", choices=["none", "flip", "d4"])
    ap.add_argument("--out_dir", default=str(C.OUT_DIR / "preds"))
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_checkpoint(p, dev)[0] for p in a.ckpt]

    if a.mode == "val":
        from metric import score_per_image
        ids, x, y = _val_data(a.ckpt[0])
        pred = predict_uint8(models, x, a.tta, device=dev)
        t = lambda arr: torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255).to(dev)
        s = score_per_image(t(pred), t(y))
        print({k: round(v.mean().item(), 5) for k, v in s.items()}, f"(tta={a.tta}, models={len(models)})")
    else:
        import data
        ids, x = data.load_test()
        pred = predict_uint8(models, x, a.tta, device=dev)
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, p in zip(ids, pred):
            Image.fromarray(p).save(out / f"{i}.png")
        print(f"wrote {len(ids)} PNGs to {out}")


if __name__ == "__main__":
    main()
