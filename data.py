"""Data loading, caching, validation split and the training Dataset."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import config as C
from utils import corrupt

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # lets the numpy-only helpers be imported without torch
    torch = None
    Dataset = object


# ----------------------------------------------------------------------------- loading
def list_ids(folder) -> list[str]:
    """Sorted filename stems of the PNGs in a folder (ignores .md/.csv/etc.)."""
    ids = sorted(p.stem for p in Path(folder).glob("*.png"))
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate ids in {folder}")
    return ids


def _read(path) -> np.ndarray:
    """Decode one RGB tile and check its dimensions."""
    a = np.asarray(Image.open(path).convert("RGB"))
    if a.shape != (C.IMG_SIZE, C.IMG_SIZE, 3):
        raise ValueError(f"{path}: unexpected shape {a.shape}")
    return a


def read_stack(folder, ids, workers=32) -> np.ndarray:
    """Read PNGs with a thread pool (Drive reads are I/O bound, so many threads help)."""
    paths = [Path(folder) / f"{i}.png" for i in ids]
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(_read, paths)))


# ---- cache: PNGs -> two .npz files on Drive, built once on a CPU runtime, read by the GPU runtime
def cache_files() -> dict:
    """Return the paths of the training and test caches."""
    return {"train": C.CACHE_DIR / "train_pairs.npz", "test": C.CACHE_DIR / "test_inputs.npz"}


def cache_status() -> dict:
    """Report cache locations, existence and sizes."""
    out = {}
    for k, p in cache_files().items():
        out[k] = {"path": str(p), "exists": p.exists(), "size_mb": round(p.stat().st_size / 1e6, 1) if p.exists() else 0.0}
    return out


def _atomic_savez(path: Path, **arrays):
    """Write to a temp file, then rename, so a disconnect never leaves a half-written cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def build_cache(force=False, workers=32) -> dict:
    """CPU only (no torch needed): decode every PNG once and store uint8 arrays on Drive."""
    files = cache_files()
    if force or not files["train"].exists():
        ids1, ids2 = list_ids(C.TRAIN_STAGE1), list_ids(C.TRAIN_STAGE2)
        missing = set(ids1) ^ set(ids2)
        if missing:
            raise ValueError(f"{len(missing)} ids lack a pair, e.g. {sorted(missing)[:3]}")
        x = read_stack(C.TRAIN_STAGE2, ids1, workers)
        y = read_stack(C.TRAIN_STAGE1, ids1, workers)
        _atomic_savez(files["train"], ids=np.array(ids1), x=x, y=y)
    if force or not files["test"].exists():
        ids = list_ids(C.TEST_DIR)
        _atomic_savez(files["test"], ids=np.array(ids), x=read_stack(C.TEST_DIR, ids, workers))
    return cache_status()


def load_train(use_cache=True):
    """Returns ids, x (stage2 = corrupted inputs), y (stage1 = clean targets); uint8 (N,128,128,3)."""
    if use_cache:
        if not cache_files()["train"].exists():
            print("[data] cache not found: reading PNGs and building it (run the CPU caching notebook to avoid this)")
            build_cache()
        d = np.load(cache_files()["train"])
        return [str(i) for i in d["ids"]], d["x"], d["y"]
    ids = list_ids(C.TRAIN_STAGE1)
    return ids, read_stack(C.TRAIN_STAGE2, ids), read_stack(C.TRAIN_STAGE1, ids)


def load_test(use_cache=True):
    """Returns ids, x for all PNGs in the test folder (sorted by id)."""
    if use_cache:
        if not cache_files()["test"].exists():
            print("[data] test cache not found: building it")
            build_cache()
        d = np.load(cache_files()["test"])
        return [str(i) for i in d["ids"]], d["x"]
    ids = list_ids(C.TEST_DIR)
    return ids, read_stack(C.TEST_DIR, ids)


# ----------------------------------------------------------------------------- split
def make_split(n: int, val_frac=0.10, seed=42):
    """Create a deterministic train/validation index split."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_frac))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def save_val_ids(path, ids, val_idx):
    """Save validation IDs for later checkpoint evaluation."""
    Path(path).write_text("\n".join(ids[i] for i in val_idx))


def load_val_indices(path, ids):
    """Resolve saved validation IDs against the current dataset."""
    wanted = set(Path(path).read_text().split())
    return np.array([i for i, k in enumerate(ids) if k in wanted])


# ----------------------------------------------------------------------------- dataset
def _d4(a, k, flip):
    """Rotate and optionally mirror a tile for paired augmentation."""
    a = np.rot90(a, k, axes=(0, 1))
    if flip:
        a = a[:, ::-1]
    return np.ascontiguousarray(a)


def to_tensor(a: np.ndarray):
    """uint8 (H,W,3) -> float32 (3,H,W) in [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float().div_(255.0)


def to_uint8_tensor(a: np.ndarray):
    """uint8 HWC -> contiguous uint8 CHW; normalize after transfer to the GPU."""
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


class PairDataset(Dataset):
    """Paired (corrupted, clean) tiles. Augmentations are applied identically to both."""

    def __init__(self, x, y, train=False, aug_d4=True, synth_p=0.0):
        """Store paired arrays and augmentation settings."""
        self.x, self.y = x, y
        self.train, self.aug_d4, self.synth_p = train, aug_d4, synth_p

    def __len__(self):
        """Return the number of paired tiles."""
        return len(self.x)

    def __getitem__(self, i):
        """Return a paired tile, applying training augmentation when enabled."""
        x, y = self.x[i], self.y[i]
        if self.train:
            rng = np.random.default_rng()
            if self.synth_p > 0 and rng.random() < self.synth_p:
                x = corrupt.apply_random(x, rng)
            if self.aug_d4:
                k, flip = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
                x, y = _d4(x, k, flip), _d4(y, k, flip)
        # Keeping samples uint8 until they reach the GPU cuts host conversion work and
        # halves pinned-memory traffic. The trainer normalizes the batch on device.
        return to_uint8_tensor(x), to_uint8_tensor(y)
