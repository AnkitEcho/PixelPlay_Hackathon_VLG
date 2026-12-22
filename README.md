# PixelPlay Image Restoration

PixelPlay restores corrupted 128 × 128 RGB satellite tiles using paired training images. The project includes data preparation, NAFNet and residual U-Net models, training and validation, inference, and competition submission export.

## Project layout

| Path | Purpose |
| --- | --- |
| `config.py` | Paths, model settings, and training defaults |
| `data.py` | PNG loading, caching, validation splits, and paired augmentation |
| `models/` | NAFNet, residual U-Net, and model construction |
| `utils/` | Synthetic corruption, weight averaging, reproducibility, and visualization helpers |
| `losses.py` and `metric.py` | Training losses and local validation metrics |
| `train.py` | Training, validation, checkpointing, and resume |
| `infer.py` | Checkpoint inference and test-time augmentation |
| `make_submission.py` | Submission generation and validation |
| `notebooks/` | Setup, caching, exploration, training, and submission workflows |
| `cache/`, `checkpoints/`, `outputs/` | Generated data, model artifacts, and results |

## Setup

Use Python with the packages in `requirements.txt`. CUDA is optional, and a GPU is recommended for training. Install a PyTorch build appropriate for your hardware.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The baseline notebook also imports OpenCV. Install `opencv-python` if using that notebook or the edge overlay visualization.

```powershell
python -m pip install opencv-python
```

## Data

Provide a dataset directory with this layout

```text
dataset_PixelPlay27/
  train/
    stage1/              # clean target PNGs
    stage2/              # corrupted input PNGs
  test/                  # corrupted test PNGs
  sample_submission.csv  # optional reference for submission IDs
```

Training pairs share filename stems. Images must be 128 × 128 RGB tiles. By default, configuration looks for the dataset beside the project. Set environment variables to override locations when needed.

```powershell
$env:PP_DATA_DIR = 'C:\path\to\dataset_PixelPlay27'
# Optional overrides
$env:PP_PROJECT_DIR = 'C:\path\to\project'
$env:PP_CACHE_DIR = 'C:\path\to\cache'
```

Build the NumPy caches once before training. Rebuild with `force=True` if the source images change.

```powershell
python -c "import data; print(data.build_cache())"
```

## Training

Run commands from the project directory. A short smoke run checks the training pipeline and writes a separate run directory.

```powershell
python train.py --smoke
python train.py --run_name nafnet_v1 --epochs 200 --require_cache
```

The default model is NAFNet. The following commands run the residual U-Net comparison and the NAFNet synth60 experiment.

```powershell
python train.py --run_name unet_v1 --epochs 200 --set model=unet lr=0.001 batch_size=32
python train.py --run_name nafnet_synth60 --epochs 100 --set synth_p=0.6
```

The synth60 setting applies an additional random corruption to 60% of training samples. Training uses paired rotations and flips by default, AdamW, warmup and cosine learning-rate scheduling, and an exponential moving average of model weights. Validation uses a seeded split and saves the best EMA weights to `best.pt`. The latest resumable state is written to `last.pt`.

Resume a run using the same settings and run name, with `--resume` added.

```powershell
python train.py --run_name nafnet_v1 --epochs 200 --require_cache --resume
```

Use `--set` to override configuration values. Defaults and supported fields are defined in `Config` in `config.py`. Each run stores its configuration, validation IDs, and metrics under `checkpoints/<run_name>/`.

## Evaluation and submission

The local score combines chromatic FSIM and four-scale MS-SSIM with weights of 0.6 and 0.4. The local implementation is a proxy for the competition metric. Compare candidates on the same validation split before selecting a checkpoint or test-time augmentation.

```powershell
python infer.py --mode val --ckpt checkpoints/nafnet_v1/best.pt
python infer.py --mode val --ckpt checkpoints/nafnet_synth/best.pt --tta d4
python make_submission.py --ckpt checkpoints/nafnet_v1/best.pt --tta none --out outputs/submission.csv
python make_submission.py --validate outputs/submission.csv
```

TTA modes are `none`, `flip`, and `d4`. Multiple checkpoint paths can be supplied after `--ckpt` to average predictions. Submission CSVs contain `image_id` and `image_b64`, with each prediction encoded as a lossless PNG. The validator checks IDs, uniqueness, image dimensions, and decoding.

## Notebooks

1. Use `00_environment_setup.ipynb` or `00_setup_check.ipynb` to check the environment.
2. Run `01_cache_data_cpu.ipynb` to prepare the cache.
3. Explore the images and reference methods in `02_eda.ipynb` and `03_baselines.ipynb`.
4. Use `04_train.ipynb` for training and comparing runs.
5. Use `05_eval_submit.ipynb` for validation, visual inspection, and submission export.
6. `06_scratch.ipynb` is available for exploratory work.

The notebooks support local execution and Google Colab. In Colab, set `PP_PROJECT_DIR` if the project is outside the default location and make the dataset available through `PP_DATA_DIR`. Keep checkpoints on persistent storage when using a temporary runtime.
