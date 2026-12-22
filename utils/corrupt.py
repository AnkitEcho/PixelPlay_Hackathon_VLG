"""Synthetic corruptions (numpy only), derived from the supplied training images.

The brief says test images have *different* corruption patterns from training, so these are
applied ON TOP of the real Stage 2 inputs during training to make the model robust to
variations of dots, lines, stripes, banding, blur and colour shifts.

All functions take / return uint8 (H, W, 3) arrays and a numpy Generator.
"""
import numpy as np


def _clip(a):
    """Clamp image values to the uint8 range."""
    return np.clip(a, 0, 255).astype(np.uint8)


def salt_pepper(img, rng, density=(0.0005, 0.004)):
    """Add randomly placed black and white pixels."""
    h, w, _ = img.shape
    out = img.copy()
    n = int(h * w * rng.uniform(*density))
    ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
    vals = rng.integers(0, 2, n) * 255
    out[ys, xs] = vals[:, None]
    return out


def line_defects(img, rng, max_lines=3):
    """Add horizontal or vertical black and white lines."""
    h, w, _ = img.shape
    out = img.copy()
    for _ in range(int(rng.integers(1, max_lines + 1))):
        v = 0 if rng.random() < 0.5 else 255
        if rng.random() < 0.5:
            out[int(rng.integers(0, h)), :] = v
        else:
            out[:, int(rng.integers(0, w))] = v
    return out


def row_banding(img, rng, amp=(2.0, 10.0)):
    """Add random brightness offsets along rows or columns."""
    h, w, _ = img.shape
    a = rng.uniform(*amp)
    off = rng.normal(0, a, size=(h, 1, 1))
    if rng.random() < 0.5:  # column banding instead of row banding
        off = rng.normal(0, a, size=(1, w, 1))
    return _clip(img.astype(np.float32) + off)


def sine_stripes(img, rng, amp=(2.0, 10.0), freq=(0.05, 0.4)):
    """Add oriented sinusoidal stripes with channel-dependent phases."""
    h, w, _ = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = rng.uniform(0, np.pi)
    f = rng.uniform(*freq)
    a = rng.uniform(*amp)
    base_phase = rng.uniform(0, 2 * np.pi)
    out = img.astype(np.float32)
    for c in range(3):  # small per-channel phase shift gives rainbow-like fringes
        phase = base_phase + rng.uniform(0, 1.0) * c
        wave = np.sin(2 * np.pi * f * (xx * np.cos(theta) + yy * np.sin(theta)) + phase)
        out[..., c] += a * wave
    return _clip(out)


def blur(img, rng, sigma=(0.5, 1.6)):
    """Apply a separable Gaussian blur with reflected boundaries."""
    s = rng.uniform(*sigma)
    r = max(1, int(np.ceil(3 * s)))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * s * s))
    k /= k.sum()
    a = img.astype(np.float32)
    a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="reflect"), k, mode="valid"), 0, a)
    a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="reflect"), k, mode="valid"), 1, a)
    return _clip(a)


def color_shift(img, rng):
    """Perturb channel gains, offsets and contrast."""
    a = img.astype(np.float32)
    gain = rng.uniform(0.92, 1.08, size=(1, 1, 3))
    off = rng.uniform(-8, 8, size=(1, 1, 3))
    mean = a.mean(axis=(0, 1), keepdims=True)
    contrast = rng.uniform(0.9, 1.0)
    return _clip((a - mean) * contrast * gain + mean + off)


_OPS = [
    (salt_pepper, 0.35),
    (line_defects, 0.25),
    (row_banding, 0.25),
    (sine_stripes, 0.30),
    (blur, 0.10),
    (color_shift, 0.20),
]


def apply_random(img, rng):
    """Apply a random subset of corruptions (at least one)."""
    chosen = [op for op, p in _OPS if rng.random() < p]
    if not chosen:
        chosen = [_OPS[int(rng.integers(0, len(_OPS)))][0]]
    for op in chosen:
        img = op(img, rng)
    return img
