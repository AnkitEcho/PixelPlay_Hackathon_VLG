"""Central configuration for PixelPlay (local-first, Colab-compatible).

Override paths with PP_PROJECT_DIR, PP_DATA_DIR and PP_CACHE_DIR.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("PP_PROJECT_DIR", Path(__file__).resolve().parent)).expanduser()
_DEFAULT_DATA = PROJECT_DIR.parent / "dataset_PixelPlay27"
DATA_DIR = Path(os.environ.get("PP_DATA_DIR", str(_DEFAULT_DATA))).expanduser()
CACHE_DIR = Path(os.environ.get("PP_CACHE_DIR", str(PROJECT_DIR / "cache"))).expanduser()

CKPT_DIR = PROJECT_DIR / "checkpoints"
OUT_DIR = PROJECT_DIR / "outputs"

TRAIN_STAGE1 = DATA_DIR / "train" / "stage1"   # clean targets
TRAIN_STAGE2 = DATA_DIR / "train" / "stage2"   # corrupted inputs
TEST_DIR = DATA_DIR / "test"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"

IMG_SIZE = 128


@dataclass
class Config:
    # run
    """Settings shared by training, evaluation and checkpoint loading."""
    run_name: str = "nafnet_v1"
    seed: int = 42
    val_frac: float = 0.10

    # Supported models: "nafnet" and "unet"
    model: str = "nafnet"
    width: int = 32
    enc_blocks: tuple = (2, 2, 4, 8)
    mid_blocks: int = 8
    dec_blocks: tuple = (2, 2, 2, 2)
    unet_base: int = 48
    unet_depth: int = 4

    # optimisation
    epochs: int = 200
    batch_size: int = 16
    lr: float = 6e-4
    min_lr_ratio: float = 0.01
    warmup_epochs: int = 5
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.9)
    grad_clip: float = 1.0
    amp: bool = True
    ema_decay: float = 0.999
    num_workers: int = 2

    # data augmentation
    aug_d4: bool = True        # identical flips / 90-degree rotations on input and target
    synth_p: float = 0.30      # probability of adding extra synthetic corruption on top of Stage 2

    # loss weights (see losses.py)
    w_charb: float = 1.0
    w_msssim: float = 0.5
    w_edge: float = 0.2
    w_fft: float = 0.05
    w_fsim: float = 0.5        # FSIMc term, only active after fsim_start of training
    fsim_start: float = 0.7    # fraction of epochs after which the FSIMc loss turns on

    # evaluation / checkpointing
    eval_every: int = 2
    save_every: int = 5
    eval_tta: str = "none"     # none | flip | d4

    # ---- helpers -------------------------------------------------------
    def to_dict(self) -> dict:
        """Return settings as a serializable dictionary."""
        return asdict(self)

    def save(self, path) -> None:
        """Write the current settings to a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Restore known settings, converting JSON lists back to tuples."""
        names = {f.name: f for f in fields(cls)}
        kw = {}
        for k, v in d.items():
            if k not in names:
                continue
            if isinstance(v, list):
                v = tuple(v)
            kw[k] = v
        return cls(**kw)


def run_dir(cfg: Config) -> Path:
    """Create and return the checkpoint directory for this run."""
    p = CKPT_DIR / cfg.run_name
    p.mkdir(parents=True, exist_ok=True)
    return p
