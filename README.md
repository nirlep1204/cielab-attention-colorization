# Research-Grade Deep Image Colorization (COCO CIELAB)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg?logo=pytorch)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://python.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/nirlep1204/cielab-attention-colorization/actions/workflows/ci.yml/badge.svg)](https://github.com/nirlep1204/cielab-attention-colorization/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-21%20Passing-brightgreen.svg)](tests/test_all_modules.py)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nirlep1204/cielab-attention-colorization/blob/main/Image_Colorization_Research_Final.ipynb)

A scientifically rigorous, modular, and reproducible PyTorch research framework for automatic grayscale-to-color image synthesis in CIE $L^*a^*b^*$ (CIELAB) color space on the Microsoft COCO 2017 dataset (`118,287` train + `5,000` val images).

---

## 📌 Executive Summary & Engineering Highlights

This repository transforms an experimental baseline colorization notebook into a production-modular, GitHub-ready research framework built around **causal hypothesis testing**:
- **Forensic V1 Audit & Root-Cause Diagnosis**: Diagnosed historical V1 PatchGAN training collapse ($L_D \to 0.0000$) driven by BatchNorm train/eval mode mismatch across separate real/fake forwards, coupled `GradScaler` updates, scheduler learning-rate ratio drift, and encoder self-perceptual entrapment.
- **Version 2 (V2) Architectural Upgrades**: Built an **Attention-Gated ResNet50 U-Net** (`Oktay et al., 2018`) with selective Layer 3 & Layer 4 unfreezing ($0.1\times$ differential learning rate preserved via multiplicative `LambdaLR`), a **BatchNorm-free Spectral-Normalized PatchGAN** (`Miyato et al., 2018`) trained under Geometric Hinge Loss, and **Charbonnier / Saturation-Reweighted** reconstruction objectives.
- **SOTA GitHub Method Synthesis (`Exp F`)**: Integrated proven techniques from [`jantic/DeOldify`](https://github.com/jantic/DeOldify) (**Two-Stage NoGAN Warmup** + **PixelShuffle with ICNR initialization**) and [`piddnad/DDColor`](https://github.com/piddnad/DDColor) (**Differentiable Hasler–Süsstrunk Colorfulness Loss** in opponent color space) into a single controlled ablation framework.
- **Zero-Leakage Research Engineering**: Enforced deterministic disjoint COCO `train2017` splits (`108,287 / 5,000 / 5,000`) with strict historical `val2017` isolation guards, atomic checkpointing with full optimizer/scheduler/scaler/RNG restoration, $N \ge 2048$-guarded Clean-FID evaluation, and **21 automated unit & integration tests** running under GitHub Actions CI.

---

## 🔬 Benchmark Results (COCO `val2017`, 5,000 Images)

![Verified Historical Benchmarks](reports/figures/verified_v1_benchmarks.png)

| Model Configuration | Chrominance MAE $\downarrow$ | CIE $\Delta E_{2000} \downarrow$ | RGB PSNR (dB) $\uparrow$ | RGB SSIM $\uparrow$ | LPIPS $\downarrow$ | Clean-FID $\downarrow$ | Colorfulness Ratio | Experimental Status |
|---|---|---|---|---|---|---|---|---|
| **Grayscale Baseline ($a=0, b=0$)** | 0.07899 | 10.620 | 23.236 | 0.91637 | 0.2270 | 29.75 | 0.0000 | **Fully Evaluated** |
| **V1 Epoch 8** (`best_generator.pth`) | 0.06137 | 8.665 | 24.535 | **0.92564** | 0.1539 | 11.77 | 0.6210 | **Fully Evaluated** |
| **V1 Epoch 10** (`latest.pth`) | **0.06105** | **8.652** | **24.554** | 0.92513 | **0.1505** | **10.90** | 0.6345 | **Fully Evaluated** |
| **Exp B: L1 Only Regression** | — | — | — | — | — | — | — | Implemented & Tested |
| **Exp C0: L1 + ResNet50 Perceptual** | — | — | — | — | — | — | — | Implemented & Tested |
| **Exp C: L1 + VGG19 Perceptual** | — | — | — | — | — | — | — | Implemented & Tested |
| **Exp D: Spectral-Normalized GAN** | — | — | — | — | — | — | — | Implemented & Tested |
| **Exp E: V2 Full (Attention + L3/L4)** | — | — | — | — | — | — | — | Implemented & Smoke-Tested |
| **Exp E_L4: Layer 4 Only** | — | — | — | — | — | — | — | Implemented & Tested |
| **Exp E_Chroma: Saturation Reweighted** | — | — | — | — | — | — | — | Implemented & Tested |
| **Exp F: V2 + PixelShuffle/ICNR + NoGAN + DDColor Loss** | — | — | — | — | — | — | — | Implemented & Tested |
| **DDColor Pretrained (ICCV 2023)** | — | — | — | — | — | — | — | Benchmark Ready |

*(Note: In strict compliance with research ethics, multi-epoch GPU ablation runs not yet executed on Colab remain marked as `Implemented & Tested` rather than fabricated.)*

---

## 🌐 Context & Techniques Referenced from Leading GitHub Repositories

| Reference Repository / Paper | Core Technique Borrowed / Contrasted | Causal Mechanism & Why Adopted (or Scoped Out) |
|---|---|---|
| [`richzhang/colorization`](https://github.com/richzhang/colorization) *(ECCV 2016)* | Rare-color class rebalancing in CIELAB | Prevents gray mode-averaging caused by multimodal $ab$ distributions; adapted in continuous form via `ChromaReweightedL1Loss`. |
| [`jantic/DeOldify`](https://github.com/jantic/DeOldify) *(NoGAN, 2019)* | **Two-Stage NoGAN Warmup** + **PixelShuffle & ICNR** + **Spectral Norm** | Pretraining the generator before turning on adversarial updates stabilizes U-Net semantics; `PixelShuffle + ICNR` avoids `ConvTranspose2d` checkerboard grids; Spectral Norm bounds critic gradients without BatchNorm leakage. |
| [`piddnad/DDColor`](https://github.com/piddnad/DDColor) *(ICCV 2023)* | **Differentiable Hasler–Süsstrunk Colorfulness Loss** + **SOTA Benchmark** | Opponent-space variance/mean term (`rg`, `yb`) explicitly rewards vivid color richness without anchoring pixels to a single ground-truth mode; DDColor weights also serve as the external SOTA benchmark target. |
| [`phillipi/pytorch-CycleGAN-and-pix2pix`](https://github.com/phillipi/pytorch-CycleGAN-and-pix2pix) *(CVPR 2017)* | Conditional $70\times 70$ PatchGAN in CIELAB | Enforces local high-frequency color realism over patches rather than global averages, upgraded by stripping BatchNorm and switching BCE to Hinge loss. |
| Diffusion Colorizers (*Palette, SIGGRAPH 2022*) | Exploratory qualitative baseline *(Excluded from distortion metrics)* | Stochastic reverse diffusion alters high-frequency luminance textures and geometry, invalidating pixelwise PSNR / SSIM / $\Delta E_{2000}$ comparisons against dense $L \to ab$ colorizers. |

---

## 🏛️ Architecture & Ablation Design

![V2 Architecture Diagram](reports/figures/architecture_v2.png)

![Controlled Ablation Ladder](reports/figures/ablation_ladder.png)

---

## 📁 Repository Structure

```text
cielab-attention-colorization/
│
├── configs/
│   └── default_config.py        # Centralized configurations & experiment registry
│
├── src/
│   ├── datasets/
│   │   ├── coco_dataset.py      # PyTorch Dataset for CIELAB transformations
│   │   └── splits.py            # Disjoint split creation and manifest persistence
│   ├── models/
│   │   ├── attention.py         # Additive Attention Gates & CBAM modules
│   │   ├── v1_generator.py      # Historical V1 Generator architecture
│   │   ├── v1_discriminator.py  # Historical PatchGAN (BatchNorm)
│   │   ├── v2_generator.py      # Attention U-Net V2 with Layer Unfreezing
│   │   ├── v2_discriminator.py  # Spectral-Normalized PatchGAN (No BatchNorm)
│   │   └── ddcolor_wrapper.py   # ICCV 2023 benchmark wrapper & metadata
│   ├── losses/
│   │   ├── chrominance_losses.py# Charbonnier and Chroma-Reweighted losses
│   │   ├── perceptual_losses.py # VGG19 and ResNet50 perceptual loss modules
│   │   └── adversarial_losses.py# Geometric Hinge and BCEWithLogits losses
│   ├── training/
│   │   ├── trainer.py           # Single-pass training step and orchestration
│   │   ├── optimizers.py        # Differential LR and LambdaLR schedulers
│   │   └── checkpoints.py       # Checkpoint persistence & V1 write protection
│   ├── evaluation/
│   │   ├── metrics.py           # Chrominance MAE, RMSE, Delta E 2000, PSNR, SSIM
│   │   ├── clean_fid_wrapper.py # Clean-FID wrapper with N >= 2048 guard
│   │   ├── discriminator_diagnostics.py # Read-only discriminator audit
│   │   └── visualizer.py        # 4-panel diagnostic comparison plotting
│   └── utils/
│       ├── color_conversions.py # Differentiable CIELAB <-> sRGB conversions
│       ├── hardware.py          # VRAM monitoring and device detection
│       └── seed.py              # Reproducible random seeding
│
├── scripts/
│   ├── run_v1_evaluation.py     # Evaluates V1 checkpoints across all metrics
│   ├── run_v1_discriminator_diagnostics.py # Read-only discriminator audit
│   ├── train_experiment.py      # CLI runner for any ablation experiment
│   ├── run_ddcolor_benchmark.py # SOTA comparative benchmark runner
│   └── infer.py                 # Production standalone inference script
│
├── main.py                      # Master all-in-one executable runner
├── Image_Colorization_Research_Final.ipynb # Clean, verified research notebook
├── tests/
│   └── test_all_modules.py      # Automated unit and integration test suite
├── reports/
│   ├── figures/                 # Architecture, ablation ladder, and benchmark charts
│   ├── RESEARCH_REPORT.md       # Comprehensive 16-section research paper
│   ├── EXPERIMENT_REGISTRY.json # Machine-readable experiment definitions (12 configs)
│   └── v1_discriminator_diagnostic.json # Empirical diagnostic findings
├── Image_Colorization_Research_Comprehensive_Guide.docx # Full architecture & technique Word guide
├── .github/workflows/ci.yml     # Automated GitHub Actions unit/integration CI
├── .gitignore                   # Excludes datasets, weights (>100MB), zips, and cache
├── LICENSE                      # Apache 2.0 License
├── requirements.txt             # Pinned dependencies
└── README.md                    # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Installation

```bash
git clone https://github.com/nirlep1204/cielab-attention-colorization.git
cd cielab-attention-colorization
pip install -r requirements.txt
```

### 2. Verify System with Unit Tests

Run the complete automated unit and integration test suite (21 tests covering all models, losses, SOTA techniques, manifest validation, lifecycle save/resume, eval CLI, and regression cases):

```bash
python -m unittest discover tests -v
```

> [!NOTE]
> **GitHub File Size Hygiene**: Checkpoints (`*.pth`, including the 178 MB smoke-test weights) and release archives (`*.zip`) are listed in `.gitignore` so cloning/pushing to GitHub stays fast and well below GitHub's 100 MB file limit. Store trained weights in Google Drive or Hugging Face Hub.

### 3. Dataset Splits & Manifest Architecture

The repository distinguishes between **sample test fixtures**, **V2 research manifests (from `train2017` only)**, and the **historical V1 evaluation set (`val2017`)**:

| Dataset Split | Image Count | Source Directory | Role |
|---|---|---|---|
| **V2 Train** | 108,287 | COCO `train2017` | Training all V2 ablation experiments (Exp B through Exp E) |
| **V2 Validation** | 5,000 | COCO `train2017` | Validation monitoring and best checkpoint selection |
| **V2 Held-Out Test** | 5,000 | COCO `train2017` | Untouched internal test set for final benchmarking (FID, PSNR, SSIM) |
| **Historical V1 Evaluation** | 5,000 | COCO `val2017` | Untouched historical benchmark for V1 evaluations and diagnostics |

- **Bundled Sample Fixtures** (`checkpoints/exp_E_v2_full/manifests/`):
  Contain miniature JSON lists (3 train images, 1 validation image, 0 test images) pointing to `tests/samples/`. These are lightweight fixtures used exclusively for offline unit testing, CI checks, and `--dry_run` smoke testing without downloading the full COCO dataset.
- **Full COCO Research Manifests** (`configs/splits/`):
  Must be generated once when COCO 2017 is mounted on Google Colab or a local workstation. V2 manifests are partitioned **strictly from `train2017` (118,287 images)**. `val2017` (5,000 images) is preserved as an untouched external benchmark.

> [!WARNING]
> **Strict Prohibition on Sample Fixtures**: The bundled sample manifests in `checkpoints/exp_E_v2_full/manifests/` (3 train, 1 validation, 0 test) are miniature fixtures strictly reserved for offline unit testing and `--dry_run` smoke tests. They must **never** be used for actual research training, hyperparameter tuning, or evaluation benchmarking.

#### Generating the Full Research Splits (Mandatory for Full Training)

Run the canonical turnkey split generator to partition `train2017` (118,287 images) into strictly disjoint splits with count and historical `val2017` isolation enforcement:

```bash
python -c "
from src.datasets.splits import (
    create_v2_coco_research_splits,
    save_split_manifests,
    verify_splits_disjoint,
)

# 1. Generate canonical V2 research splits exclusively from train2017 (118,287 images),
# requiring val2017 (5,000 images) and unconditionally enforcing 100% isolation
splits = create_v2_coco_research_splits(
    train2017_dir='data/coco/train2017',
    val2017_dir='data/coco/val2017',
    val_size=5000,
    test_size=5000,
    seed=42,
    verify_full_coco=True,
)

# 2. Persist line-delimited TXT and structured JSON manifests to configs/splits/
manifests = save_split_manifests(splits, output_dir='configs/splits')

# 3. Verify mutual disjointness across all generated manifests
verify_splits_disjoint(manifests)
print('Verified research split manifests saved to configs/splits/')
"
```

This creates the canonical manifest files in `configs/splits/`:
- `configs/splits/v2_train_split.txt` (and `train_manifest.json`) — 108,287 training images
- `configs/splits/v2_val_split.txt` (and `val_manifest.json`) — 5,000 validation images
- `configs/splits/v2_test_split.txt` (and `test_manifest.json`) — 5,000 held-out test images

### 4. Run Standalone Inference

Colorize any input image or folder of images using your trained checkpoint:

```bash
python scripts/infer.py \
  --input tests/samples/000000039769.jpg \
  --ckpt checkpoints/exp_E_v2_full/best_generator.pth \
  --model_type v2 \
  --output_dir inference_outputs \
  --save_comparison
```

This generates:
- `000000039769_colorized.png`: Full-resolution colorized image.
- `000000039769_comparison.png`: 4-panel diagnostic showing Grayscale Input, Predicted Color, Ground Truth, and RGB Error Heatmap.

---

## ⚡ Master CLI (`main.py`)

The unified `main.py` entrypoint supports all core research workflows:

### A. Run V1 Discriminator Diagnostics
Audit historical discriminator stability against empirical score distributions:
```bash
python main.py --mode diag_v1 \
  --data_dir /content/coco/val2017 \
  --ckpt_g /content/drive/MyDrive/Image_Colorization_Project/checkpoints/best_generator.pth \
  --ckpt_d /content/drive/MyDrive/Image_Colorization_Project/checkpoints/latest.pth
```
*Note: If `--ckpt_d` is requested, the file must exist and contain discriminator weights (`discriminator_state_dict` or `model_D_state_dict`); otherwise, a strict error is raised rather than falling back to random weights.*

### B. Evaluate Historical V1 or Grayscale Baseline
```bash
python main.py --mode eval_v1 --data_dir /content/coco/val2017 --model_label "Grayscale_Baseline"
```

### C. Execute Smoke-Test Dry Run for Upgraded V2
```bash
python main.py --mode smoke_test \
  --exp_id exp_E_v2_full \
  --train_manifest configs/splits/v2_train_split.txt \
  --val_manifest configs/splits/v2_val_split.txt \
  --test_manifest configs/splits/v2_test_split.txt
```

### D. Launch Full Manifest-Based Training
Train any controlled ablation experiment (e.g. `exp_B_l1_only`, `exp_E_v2_full`, or SOTA-inspired `exp_F_nogan_ddcolor`) using explicit split manifests (`batch_size 8` calibrated for Tesla T4 14.56 GB VRAM):

Using Master Runner:
```bash
python main.py --mode train \
  --exp_id exp_F_nogan_ddcolor \
  --train_manifest configs/splits/v2_train_split.txt \
  --val_manifest configs/splits/v2_val_split.txt \
  --test_manifest configs/splits/v2_test_split.txt \
  --epochs 10 \
  --batch_size 8
```

Using Standalone Experiment Runner:
```bash
python scripts/train_experiment.py \
  --exp_id exp_F_nogan_ddcolor \
  --train_manifest configs/splits/v2_train_split.txt \
  --val_manifest configs/splits/v2_val_split.txt \
  --test_manifest configs/splits/v2_test_split.txt \
  --epochs 10 \
  --batch_size 8
```

### E. Resume Interrupted Training
Seamlessly resume interrupted training with complete weights, optimizers, schedulers, scalers, and RNG restoration (guaranteed experiment ID match):
```bash
python main.py --mode train \
  --exp_id exp_B_l1_only \
  --train_manifest configs/splits/v2_train_split.txt \
  --val_manifest configs/splits/v2_val_split.txt \
  --resume_ckpt checkpoints/exp_B_l1_only/latest.pth \
  --epochs 10
```

### F. Final Evaluation on Held-Out Test Split
Evaluate the trained generator on the untouched 5,000 held-out test images with Clean-FID:
```bash
python main.py --mode eval \
  --exp_id exp_E_v2_full \
  --ckpt_g checkpoints/exp_E_v2_full/best_generator.pth \
  --test_manifest configs/splits/v2_test_split.txt \
  --compute_fid
```

### G. Audit DDColor Pretrained Benchmark
```bash
python main.py --mode benchmark_ddcolor
```

---

## 🧪 Google Colab GPU Pre-Flight Verification Procedure

Before initiating any full-scale training run on Google Colab (Tesla T4 GPU, ~14.56 GB VRAM), execute this exact 12-step verification protocol using batch size 8:

```python
# ==============================================================================
# STEP 1: Mount Google Drive
# ==============================================================================
from google.colab import drive
drive.mount('/content/drive')

# ==============================================================================
# STEP 2: Verify COCO Datasets (train2017 & val2017)
# ==============================================================================
import os
from src.datasets.splits import list_jpg_paths

train_dir = "/content/coco/train2017"
val_dir = "/content/coco/val2017"

assert os.path.exists(train_dir), f"COCO train2017 not found at {train_dir}"
assert os.path.exists(val_dir), f"COCO val2017 not found at {val_dir}"

train_imgs = list_jpg_paths(train_dir)
val_imgs = list_jpg_paths(val_dir)
assert len(train_imgs) == 118287, f"Expected 118,287 in train2017, found {len(train_imgs):,}"
assert len(val_imgs) == 5000, f"Expected 5,000 in val2017, found {len(val_imgs):,}"
print(f"[OK] COCO datasets verified: {len(train_imgs):,} train, {len(val_imgs):,} val.")

# ==============================================================================
# ==============================================================================
# STEP 3: Verify Historical V1 Checkpoints & Record Baseline Cryptographic Hashes
# ==============================================================================
import torch
from src.datasets.splits import compute_file_sha256

v1_best_path = "/content/drive/MyDrive/Image_Colorization_Project/checkpoints/best_generator.pth"
v1_latest_path = "/content/drive/MyDrive/Image_Colorization_Project/checkpoints/latest.pth"

assert os.path.exists(v1_best_path), f"Historical best_generator.pth not found at {v1_best_path}"
assert os.path.exists(v1_latest_path), f"Historical latest.pth not found at {v1_latest_path}"
v1_best_meta = torch.load(v1_best_path, map_location="cpu")
v1_latest_meta = torch.load(v1_latest_path, map_location="cpu")

# Compute baseline SHA-256 hashes prior to executing preflight steps
v1_best_sha256_pre = compute_file_sha256(v1_best_path)
v1_latest_sha256_pre = compute_file_sha256(v1_latest_path)
print("[OK] Historical V1 checkpoints verified, readable, and baseline hashes recorded.")

# ==============================================================================
# STEP 4: Generate Canonical V2 Manifests from train2017 Only
# ==============================================================================
from src.datasets.splits import create_v2_coco_research_splits, save_split_manifests, verify_splits_disjoint

v2_splits = create_v2_coco_research_splits(
    train2017_dir=train_dir,
    val2017_dir=val_dir,
    val_size=5000,
    test_size=5000,
    seed=42,
    verify_full_coco=True,
)
manifest_paths = save_split_manifests(v2_splits, output_dir="configs/splits")

# ==============================================================================
# STEP 5: Verify Exact Counts & Disjointness
# ==============================================================================
assert len(v2_splits["train"]) == 108287, "V2 train split count mismatch!"
assert len(v2_splits["val"]) == 5000, "V2 val split count mismatch!"
assert len(v2_splits["test"]) == 5000, "V2 test split count mismatch!"
verify_splits_disjoint(manifest_paths)
print("[OK] V2 manifests generated and verified: 108,287 train, 5,000 val, 5,000 test.")

# ==============================================================================
# STEP 6: Dataset Loading & Preprocessing Test
# ==============================================================================
from torch.utils.data import DataLoader
from src.datasets.coco_dataset import ColorizationDataset

test_ds = ColorizationDataset(v2_splits["train"][:16], training=True, image_size=256)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)
sample_batch = next(iter(test_loader))
assert sample_batch["L"].shape == (8, 1, 256, 256)
assert sample_batch["ab"].shape == (8, 2, 256, 256)
print("[OK] Dataset preprocessing verified: tensors correctly formatted.")

# ==============================================================================
# STEP 7: Real Forward & Backward Training Step on CUDA (Batch Size 8)
# ==============================================================================
import torch.nn as nn
from src.models.v2_generator import build_v2_generator
from src.models.v2_discriminator import build_v2_discriminator
from src.losses.chrominance_losses import CharbonnierLoss
from src.losses.adversarial_losses import HingeAdversarialLoss
from src.training.trainer import train_step

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gen = build_v2_generator(unfreeze_from="layer3", use_attention=True, pretrained=True).to(device)
disc = build_v2_discriminator().to(device)
opt_g = torch.optim.Adam(gen.parameters(), lr=2e-4)
opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4)
scaler_g = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
scaler_d = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

exp_cfg = {
    "exp_id": "exp_E_v2_full",
    "lambda_l1": 10.0,
    "lambda_perceptual": 0.0,
    "lambda_gan": 0.5,
    "grad_clip_norm": 1.0,
    "use_amp": True,
}

step_metrics = train_step(
    L=sample_batch["L"],
    ab=sample_batch["ab"],
    generator=gen,
    discriminator=disc,
    optimizer_g=opt_g,
    optimizer_d=opt_d,
    scaler_g=scaler_g,
    scaler_d=scaler_d,
    criterion_chrom=CharbonnierLoss(),
    perceptual_fn=None,
    adversarial_loss=HingeAdversarialLoss(),
    exp_cfg=exp_cfg,
    device=device,
    step_idx=0,
)

# ==============================================================================
# STEP 8: Check Losses for Finite Values
# ==============================================================================
import math
for k, v in step_metrics.items():
    assert math.isfinite(v), f"Loss/metric {k} is non-finite: {v}"
print(f"[OK] Training step completed with finite losses: Loss_G={step_metrics['loss_g']:.4f}, Loss_D={step_metrics['loss_d']:.4f}")

# ==============================================================================
# STEP 9: Check GPU Memory Usage
# ==============================================================================
from src.utils.hardware import memory_summary
print(f"[Hardware] GPU Memory Status: {memory_summary()}")

# ==============================================================================
# STEP 10: Save Temporary Smoke-Test Checkpoint
# ==============================================================================
from src.training.trainer import ColorizationTrainer
from pathlib import Path

tmp_ckpt_dir = Path("checkpoints/temp_preflight_smoke")
tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
tmp_ckpt = tmp_ckpt_dir / "preflight_smoke.pth"

trainer = ColorizationTrainer(
    generator=gen,
    discriminator=disc,
    optimizer_g=opt_g,
    optimizer_d=opt_d,
    scheduler_g=None,
    scheduler_d=None,
    criterion_chrom=CharbonnierLoss(),
    perceptual_fn=None,
    adversarial_loss=HingeAdversarialLoss(),
    config=exp_cfg,
    device=device,
    save_dir=str(tmp_ckpt_dir),
)
trainer.save_state(epoch=1, path=tmp_ckpt, val_metrics={"mae": 0.045})
assert tmp_ckpt.exists(), "Smoke checkpoint failed to save!"
print(f"[OK] Temporary smoke checkpoint saved to {tmp_ckpt}")

# ==============================================================================
# STEP 11: Reload and Verify Restoration with Fresh Models and Bound Optimizers
# ==============================================================================
fresh_gen = build_v2_generator(unfreeze_from="layer3", use_attention=True, pretrained=False).to(device)
fresh_disc = build_v2_discriminator().to(device)
fresh_opt_g = torch.optim.Adam(fresh_gen.parameters(), lr=1e-4)
fresh_opt_d = torch.optim.Adam(fresh_disc.parameters(), lr=1e-4)

fresh_trainer = ColorizationTrainer(
    generator=fresh_gen,
    discriminator=fresh_disc,
    optimizer_g=fresh_opt_g,
    optimizer_d=fresh_opt_d,
    scheduler_g=None,
    scheduler_d=None,
    criterion_chrom=CharbonnierLoss(),
    perceptual_fn=None,
    adversarial_loss=HingeAdversarialLoss(),
    config=exp_cfg,
    device=device,
    save_dir=str(tmp_ckpt_dir),
)
loaded_meta = fresh_trainer.load_state(tmp_ckpt, restore_rng=True, expected_exp_id="exp_E_v2_full")
assert fresh_trainer.start_epoch == 2
assert fresh_trainer.exp_id == "exp_E_v2_full"

# Verify that fresh model parameters exactly match saved weights
for p_orig, p_restored in zip(gen.parameters(), fresh_gen.parameters()):
    assert torch.allclose(p_orig, p_restored), "Generator weights were not restored correctly!"
for p_orig, p_restored in zip(disc.parameters(), fresh_disc.parameters()):
    assert torch.allclose(p_orig, p_restored), "Discriminator weights were not restored correctly!"

# Verify optimizer states were populated and bound to fresh models
assert len(fresh_opt_g.state) > 0, "fresh_opt_g state was not restored!"
for param in fresh_opt_g.state.keys():
    assert param in set(fresh_gen.parameters()), "Optimizer state not bound to fresh generator!"

print("[OK] Checkpoint restoration verified: fresh models and optimizers successfully restored.")

# Cleanup temporary smoke checkpoint directory
import shutil
shutil.rmtree(tmp_ckpt_dir)

# ==============================================================================
# STEP 12: Verify Historical V1 Checkpoints Remain Cryptographically Unchanged
# ==============================================================================
v1_best_sha256_post = compute_file_sha256(v1_best_path)
v1_latest_sha256_post = compute_file_sha256(v1_latest_path)

assert v1_best_sha256_pre == v1_best_sha256_post, "Historical best_generator.pth was modified during preflight!"
assert v1_latest_sha256_pre == v1_latest_sha256_post, "Historical latest.pth was modified during preflight!"
print("[OK] Historical V1 checkpoints cryptographically verified intact and unmodified:")
print(f"     best_generator.pth SHA-256: {v1_best_sha256_post[:16]}...")
print(f"     latest.pth         SHA-256: {v1_latest_sha256_post[:16]}...")
print("\n" + "=" * 60)
print(" PREFLIGHT VERIFICATION COMPLETE — SYSTEM READY FOR TRAINING")
print("=" * 60)
```

---

## 🛡️ Experimental Integrity Guarantees

1. **V1 Checkpoint Protection**: Hard write guards (`assert_not_v1_path`) prevent accidental overwriting or deletion of original V1 checkpoints (`latest.pth`, `best_generator.pth`).
2. **Disjoint Split Manifests**: V2 experiments enforce strictly non-overlapping train (108,287), validation (5,000), and internal test (5,000) splits persisted with SHA-256 checksums.
3. **Clean-FID Guard**: Clean-FID is calculated only when sample size $N \ge 2048$, avoiding statistically corrupted values.
4. **No Fabricated Data**: Registry clearly distinguishes `fully_evaluated`, `implemented_not_run`, and `smoke_tested`.

---

## 📄 Documentation, License & Citation

- **Full Project Word Guide**: See [Image_Colorization_Research_Comprehensive_Guide.docx](Image_Colorization_Research_Comprehensive_Guide.docx) for an exhaustive architectural walkthrough ("Why ResNet50 + Attention U-Net + SN-PatchGAN instead of alternatives?"), loss derivations, causal technique analyses, GitHub literature comparisons, and resume/interview explanations.
- **Formal Research Paper**: See [reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md).

Distributed under the [Apache 2.0 License](LICENSE). If you use this codebase or research findings in your work, please cite:

```bibtex
@misc{makwana2026colorization,
  author = {Makwana, Nirlep},
  title = {Towards Structurally Consistent and Perceptually Vivid Deep Image Colorization: A Rigorous Empirical Study on COCO},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/nirlep1204/cielab-attention-colorization}}
}
```
