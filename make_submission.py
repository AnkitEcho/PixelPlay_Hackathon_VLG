"""Build and validate submission.csv (format exactly as in the competition brief).

    python make_submission.py --ckpt checkpoints/nafnet_v1/best.pt --tta d4
    python make_submission.py --identity            # pipeline check: submit the inputs unchanged
    python make_submission.py --validate outputs/submission.csv
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

import config as C


def to_uint8_rgb(out):
    """float (128,128,3) in [0,1] -> uint8, as in the brief."""
    return (np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def encode_png_b64(pred):
    """Encode an RGB tile as a lossless PNG and Base64 text."""
    assert pred.dtype == np.uint8 and pred.shape == (128, 128, 3)
    buf = io.BytesIO()
    Image.fromarray(pred).save(buf, format="PNG")  # lossless RGB PNG
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_submission(ids, preds_u8, out_csv):
    """Write one encoded prediction per image ID."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "image_b64"])
        for i, p in zip(ids, preds_u8):
            w.writerow([i, encode_png_b64(p)])
    return out_csv


def validate_submission(csv_path, test_dir=None, expected_rows=None):
    """Repeats the evaluator's checks from the brief (without hard-coding the row count)."""
    import pandas as pd
    test_dir = Path(test_dir or C.TEST_DIR)
    test_ids = {p.stem for p in test_dir.glob("*.png")}
    sub = pd.read_csv(csv_path, dtype=str)
    assert list(sub.columns) == ["image_id", "image_b64"], f"bad header {list(sub.columns)}"
    if expected_rows is not None:
        assert len(sub) == expected_rows, f"expected {expected_rows} rows, found {len(sub)}"
    assert sub["image_id"].is_unique, "duplicate image_id"
    assert set(sub["image_id"]) == test_ids, "ids do not match the test folder"
    if C.SAMPLE_SUB.exists():
        s = pd.read_csv(C.SAMPLE_SUB, dtype=str)
        assert set(sub["image_id"]) == set(s["image_id"]), "ids differ from sample_submission.csv"
    for b64 in sub["image_b64"]:
        img = Image.open(io.BytesIO(base64.b64decode(b64, validate=True))).convert("RGB")
        assert img.size == (128, 128)
    print(f"{len(sub)} rows OK" + ("" if len(sub) == 3000 else "  (note: the full submission needs 3,000 rows)"))
    return sub


def main():
    """Generate or validate a competition submission."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+")
    ap.add_argument("--tta", default="none", choices=["none", "flip", "d4"])
    ap.add_argument("--out", default=str(C.OUT_DIR / "submission.csv"))
    ap.add_argument("--identity", action="store_true", help="submit unchanged inputs (pipeline check)")
    ap.add_argument("--validate", default=None, help="only validate an existing CSV")
    a = ap.parse_args()

    if a.validate:
        validate_submission(a.validate)
        return

    import data
    ids, x = data.load_test()
    if a.identity:
        preds = x
    else:
        import torch
        from infer import load_checkpoint, predict_uint8
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = [load_checkpoint(p, dev)[0] for p in a.ckpt]
        preds = predict_uint8(models, x, a.tta, device=dev)
    write_submission(ids, preds, a.out)
    validate_submission(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
