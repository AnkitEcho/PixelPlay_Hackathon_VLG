"""Local re-implementation of the competition score:

    score = 0.60 * FSIMc + 0.40 * MS-SSIM (4 scales, RGB)

built on the `piq` package (pip install piq). The organizers' exact implementation (window,
scale weights, FSIM settings) is not published, so treat this as a close proxy: use it to rank
your own runs, and compare it against the public leaderboard once to see how well they track.
"""
import torch
import piq

# Standard 5-scale MS-SSIM weights, truncated to 4 scales and renormalised.
_W = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363])
MSSSIM_WEIGHTS = _W / _W.sum()


def quantize(x: torch.Tensor) -> torch.Tensor:
    """Round to 8-bit levels, exactly like saving a PNG (returns floats in [0, 1])."""
    return (x.clamp(0, 1) * 255.0).round() / 255.0


def fsimc(pred, target, reduction="none"):
    """Compute the chromatic feature similarity score."""
    return piq.fsim(pred.clamp(0, 1), target.clamp(0, 1), data_range=1.0,
                    chromatic=True, reduction=reduction)


def msssim4(pred, target, reduction="none"):
    """Compute four-scale structural similarity with normalized weights."""
    w = MSSSIM_WEIGHTS.to(device=pred.device, dtype=pred.dtype)
    return piq.multi_scale_ssim(pred.clamp(0, 1), target.clamp(0, 1), data_range=1.0,
                                kernel_size=11, kernel_sigma=1.5, scale_weights=w,
                                reduction=reduction)


@torch.no_grad()
def score_per_image(pred, target):
    """pred/target: (B, 3, H, W) floats in [0, 1]. Returns dict of (B,) tensors."""
    pred, target = pred.float(), target.float()
    f = fsimc(pred, target)
    m = msssim4(pred, target)
    return {"fsimc": f, "msssim": m, "score": 0.6 * f + 0.4 * m}


def self_test(device="cpu"):
    """Compare identical and noisy images to illustrate metric behavior."""
    x = torch.rand(2, 3, 128, 128, device=device)
    s = score_per_image(x, x)
    print("identical images ->", {k: v.tolist() for k, v in s.items()}, "(expect ~1.0)")
    n = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    print("noisy images     ->", {k: [round(a, 4) for a in v.tolist()] for k, v in score_per_image(n, x).items()})


@torch.no_grad()
def score_uint8(pred_u8, target_u8, device=None, batch_size=64):
    """uint8 (N,H,W,3) numpy arrays -> dict of per-image numpy arrays {fsimc, msssim, score}."""
    import numpy as np
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device).permute(0, 3, 1, 2).float() / 255.0
    out = {"fsimc": [], "msssim": [], "score": []}
    for i in range(0, len(pred_u8), batch_size):
        s = score_per_image(t(pred_u8[i:i + batch_size]), t(target_u8[i:i + batch_size]))
        for k in out:
            out[k].append(s[k].cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}
