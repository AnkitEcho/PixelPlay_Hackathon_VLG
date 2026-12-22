# PixelPlay local run (Windows)

## Paths

The project defaults to this folder for checkpoints, outputs, and cache. `config.py` points at:

`C:\Users\zx10R\Desktop\dataset_PixelPlay27`

You can override the data path in PowerShell before running Python:

```powershell
$env:PP_DATA_DIR = 'C:\path\to\dataset_PixelPlay27'
```

The expected data layout is `train\stage1`, `train\stage2`, and `test`.

## Install and train

From the PixelPlay project folder, create/activate a virtual environment, install `requirements.txt`, then run:

```powershell
python -m pip install -r requirements.txt
python train.py --smoke
python train.py --run_name nafnet_v1 --epochs 200 --require_cache
```

The cache can be built from the PNGs automatically by running `python -c "import data; print(data.build_cache())"` once. For continuation after interruption, add `--resume` to the training command. CUDA is optional; PyTorch uses CPU when CUDA is unavailable, with slower training.

Inference and submission commands remain the same locally, for example:

```powershell
python infer.py --mode val --ckpt checkpoints/nafnet_v1/best.pt
python make_submission.py --ckpt checkpoints/nafnet_v1/best.pt --tta none
```

Notebook setup cells now use the local project folder by default and keep Drive mounting optional for Colab.
