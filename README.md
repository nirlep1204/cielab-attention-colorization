# CIELAB Attention U-Net Colorization (COCO 2017)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg?logo=pytorch)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://python.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![CI](https://github.com/nirlep1204/cielab-attention-colorization/actions/workflows/ci.yml/badge.svg)](https://github.com/nirlep1204/cielab-attention-colorization/actions/workflows/ci.yml)

Deep grayscale image colorization in CIE $L^*a^*b^*$ space trained on COCO 2017 (`118,287` train images, `5,000` isolated `val2017` images).

## Overview

Automatic colorization is multimodal: given luminance $L$, a model must synthesize chrominance $(a, b)$ without averaging plausible colors into gray or bleeding color across object edges.

This codebase documents a structured progression from a broken **Version 1 (V1)** baseline to an upgraded **Version 2 (V2)** pipeline and an SOTA-inspired **Exp F** variant:

- **V1 Root-Cause Fixes**: V1 suffered PatchGAN collapse ($L_D \to 0.0000$ from Epoch 6 onward) due to BatchNorm `train()`/`eval()` mode mismatches across separate real/fake forwards, coupled `GradScaler` updates, scheduler LR-ratio drift, and perceptual self-supervision through the generator's own frozen ResNet50 encoder.
- **V2 Architecture**: Adds **Additive Attention Gates** (Oktay et al., 2018) on U-Net skip connections, selective fine-tuning of **ResNet50 Layers 3 & 4** ($0.1\times$ differential LR via `LambdaLR`), **Spectral-Normalized PatchGAN** without BatchNorm (Miyato et al., 2018) trained with Hinge loss, decoupled **VGG19** perceptual supervision, and **Charbonnier / Chroma-Reweighted** losses.
- **Online Repo Synthesis (`Exp F`)**: Integrates **Two-Stage NoGAN Warmup** and **PixelShuffle + ICNR** upsampling from [`jantic/DeOldify`](https://github.com/jantic/DeOldify) together with **Differentiable Hasler–Süsstrunk Colorfulness Loss** from [`piddnad/DDColor`](https://github.com/piddnad/DDColor) (ICCV 2023).

---

## Experiment Matrix & Held-Out Test Results (COCO `train2017` Test Split, 5,000 Images)

All experiments run under the unified disjoint COCO `train2017` split (`108,287` train / `5,000` val / `5,000` held-out test; `val2017` isolated). JSON exports are stored in [reports/results/](reports/results/).

![Stage 1 Empirical Results](reports/figures/empirical_results_stage1.png)

| Configuration | Chroma MAE ↓ | CIE $\Delta E_{2000}$ ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Clean-FID ↓ | Colorfulness Ratio | Status |
|---|---|---|---|---|---|---|---|---|
| **Exp A**: Grayscale Baseline ($a=0, b=0$) | 0.07984 | 10.676 | 24.497 | 0.91490 | 0.2294 | 29.94 | 0.0001 | Evaluated |
| **Exp B0**: V1 Baseline (Frozen ResNet50 + BN-GAN + BCE) | 0.06352 | 8.819 | 24.310 | 0.92039 | 0.1719 | 12.63 | 0.4579 | Evaluated |
| **Exp B**: L1 Regression Only | 0.05956 | 8.374 | 24.624 | 0.92682 | 0.1535 | 14.19 | **0.5821** | Evaluated |
| **Exp C0**: L1 + ResNet50 Perceptual | **0.05921** | **8.324** | **24.749** | **0.92699** | **0.1444** | **9.70** | 0.5597 | Evaluated |
| **Exp C**: L1 + VGG19 Perceptual | — | — | — | — | — | — | — | Pending training |
| **Exp D**: Spectral-Norm Hinge PatchGAN | — | — | — | — | — | — | — | Pending training |
| **Exp E**: V2 Full (Attention + L3/L4 + Charbonnier) | — | — | — | — | — | — | — | Pending training |
| **Exp E_L4**: Layer 4 Only Fine-Tuning | — | — | — | — | — | — | — | Pending training |
| **Exp E_Chroma**: Chroma-Reweighted L1 | — | — | — | — | — | — | — | Pending training |
| **Exp F**: V2 + PixelShuffle/ICNR + NoGAN + Colorfulness | — | — | — | — | — | — | — | Pending training |
| **DDColor** (ICCV 2023) | — | — | — | — | — | — | — | Benchmark wrapper ready |

- **Stage 1 Key Finding**: Pure $L_1$ regression (`Exp B`) outperformed the V1 BN-PatchGAN + BCE baseline (`Exp B0`) on Chrominance MAE (`0.05956` vs `0.06352`), $\Delta E_{2000}$ (`8.374` vs `8.819`), LPIPS (`0.1535` vs `0.1719`), PSNR (`24.62` vs `24.31`), and Colorfulness (`0.5821` vs `0.4579`). Critic diagnostics on `Exp B0` confirmed unbounded critic dominance (`95.17%` accuracy, logits `+20.46 / -7.76`, probe gradient norm `4,171.8`), directly explaining V1's instability while `Exp B0` retained a global FID edge (`12.63` vs `14.19`).
- **Exp C0 Key Finding**: Adding frozen ResNet50 perceptual supervision cleanly without the unstable BN PatchGAN (`Exp C0`) achieved the strongest score across every distortion and perceptual metric so far, dropping Clean-FID from `14.19` (`Exp B`) / `12.63` (`Exp B0`) to **`9.70`**, improving LPIPS (`0.1444` vs `0.1535`), Chroma MAE (`0.05921` vs `0.05956`), $\Delta E_{2000}$ (`8.324` vs `8.374`), PSNR (`24.75` vs `24.62`), and SSIM (`0.92699`), with slightly lower colorfulness (`0.5597` vs `0.5821`).

![Exp B0 Critic Diagnostic](reports/figures/v1_discriminator_diagnostic.png)

---

## Literature & Reference Implementations

| Reference | Technique Adopted / Contrasted | Why Used |
|---|---|---|
| [`richzhang/colorization`](https://github.com/richzhang/colorization) | Rare-color rebalancing in CIELAB | Counteracts neutral gray dominance; adapted continuously via `ChromaReweightedL1Loss`. |
| [`jantic/DeOldify`](https://github.com/jantic/DeOldify) | Two-stage NoGAN warmup + `PixelShuffle` (ICNR) + Spectral Norm | Pre-converges decoder semantics before adversarial updates; avoids `ConvTranspose2d` checkerboards. |
| [`piddnad/DDColor`](https://github.com/piddnad/DDColor) | Differentiable Hasler–Süsstrunk Colorfulness Loss | Encourages vividness in opponent space (`rg`, `yb`) without single-mode pixel locking. |
| [`phillipi/pytorch-CycleGAN-and-pix2pix`](https://github.com/phillipi/pytorch-CycleGAN-and-pix2pix) | Conditional $70\times 70$ PatchGAN | Enforces local patch realism; updated by removing BatchNorm and using Hinge loss. |
| Diffusion (*Palette*) | Scoped out of distortion rankings | Stochastic denoising alters geometry/textures, invalidating PSNR/SSIM/$\Delta E_{2000}$ comparisons. |

---

## Architecture & Ablation Tree

![V2 Architecture Diagram](reports/figures/architecture_v2.png)

![Controlled Ablation Ladder](reports/figures/ablation_ladder.png)

---

## Repository Layout

```text
cielab-attention-colorization/
├── configs/
│   └── default_config.py        # 12 experiment configs (Exp A - Exp F + DDColor)
├── src/
│   ├── datasets/                # CIELAB dataset and deterministic split/manifest guards
│   ├── models/                  # V1, V2 (Attention + PixelShuffle/ICNR), SN-PatchGAN, DDColor wrapper
│   ├── losses/                  # Charbonnier, ChromaReweightedL1, ColorfulnessLoss, VGG19, Hinge
│   ├── training/                # Single-pass trainer, LambdaLR differential LR, atomic checkpoints
│   ├── evaluation/              # MAE/RMSE, Delta E 2000, PSNR/SSIM, LPIPS, Clean-FID, diagnostics
│   └── utils/                   # Differentiable Lab<->RGB, CUDA helpers, seeding
├── scripts/                     # Standalone train, eval, diagnostics, DDColor audit, inference CLIs
├── tests/                       # 21 unit & integration tests + 4 COCO sample images
├── reports/                     # Research paper, registry JSON, figures, V1 diagnostic JSON
├── main.py                      # Unified CLI entrypoint
├── Image_Colorization_Research_Comprehensive_Guide.docx
├── .github/workflows/ci.yml
├── requirements.txt
└── LICENSE
```

---

## Setup & Tests

```bash
git clone https://github.com/nirlep1204/cielab-attention-colorization.git
cd cielab-attention-colorization
pip install -r requirements.txt
python -m unittest discover tests -v
```

*(Large weights `*.pth`, datasets, and release archives are excluded via `.gitignore`.)*

---

## Dataset Splits (`train2017` Only)

Bundled fixture manifests under `checkpoints/exp_E_v2_full/manifests/` contain 3 train / 1 val / 0 test paths from `tests/samples/` strictly for unit tests and `--dry_run` checks. Never use them for real training or evaluation.

For full training, generate disjoint manifests exclusively from COCO `train2017` (keeping `val2017` isolated):

| Split | Images | Source | Role |
|---|---|---|---|
| V2 Train | 108,287 | `train2017` | Model training |
| V2 Val | 5,000 | `train2017` | Validation & checkpoint selection |
| V2 Test | 5,000 | `train2017` | Held-out final evaluation |
| V1 Historical Val | 5,000 | `val2017` | Isolated historical V1 benchmark |

```bash
python -c "
from src.datasets.splits import create_v2_coco_research_splits, save_split_manifests, verify_splits_disjoint
splits = create_v2_coco_research_splits(
    train2017_dir='data/coco/train2017',
    val2017_dir='data/coco/val2017',
    val_size=5000,
    test_size=5000,
    seed=42,
    verify_full_coco=True,
)
manifests = save_split_manifests(splits, output_dir='configs/splits')
verify_splits_disjoint(manifests)
"
```

---

## CLI Usage

```bash
# Dry-run smoke check (1 batch)
python main.py --mode smoke_test --exp_id exp_F_nogan_ddcolor

# Train any registered ablation (batch_size=8 fits Tesla T4 14.5 GB VRAM)
python main.py --mode train \
  --exp_id exp_F_nogan_ddcolor \
  --train_manifest configs/splits/v2_train_split.txt \
  --val_manifest configs/splits/v2_val_split.txt \
  --test_manifest configs/splits/v2_test_split.txt \
  --epochs 10 --batch_size 8

# Resume from checkpoint (verifies exp_id and restores optimizers/schedulers/scalers/RNG)
python main.py --mode train \
  --exp_id exp_F_nogan_ddcolor \
  --train_manifest configs/splits/v2_train_split.txt \
  --val_manifest configs/splits/v2_val_split.txt \
  --resume_ckpt checkpoints/exp_F_nogan_ddcolor/latest.pth \
  --epochs 10

# Evaluate held-out test split with LPIPS and Clean-FID
python main.py --mode eval \
  --exp_id exp_F_nogan_ddcolor \
  --ckpt_g checkpoints/exp_F_nogan_ddcolor/best_generator.pth \
  --test_manifest configs/splits/v2_test_split.txt \
  --compute_lpips --compute_fid

# Colorize an image or folder (--upsample_mode pixelshuffle for Exp F, bilinear for Exp E)
python scripts/infer.py \
  --input tests/samples/000000039769.jpg \
  --ckpt checkpoints/exp_F_nogan_ddcolor/best_generator.pth \
  --model_type v2 --upsample_mode pixelshuffle \
  --output_dir inference_outputs --save_comparison
```

---

## Running on Google Colab (T4 GPU)

1. Switch runtime to **T4 GPU** and clone the repo (if private, use a GitHub Personal Access Token):
   ```python
   !git clone https://nirlep1204:<YOUR_GITHUB_PAT>@github.com/nirlep1204/cielab-attention-colorization.git
   %cd cielab-attention-colorization
   !pip install -r requirements.txt
   ```
2. Mount Google Drive to persist checkpoints across Colab disconnects:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Download COCO 2017 (`train2017` + `val2017`) and generate verified V2 manifests:
   ```bash
   !mkdir -p data/coco
   !wget -q http://images.cocodataset.org/zips/train2017.zip -P data/coco/ && unzip -q data/coco/train2017.zip -d data/coco/
   !wget -q http://images.cocodataset.org/zips/val2017.zip -P data/coco/ && unzip -q data/coco/val2017.zip -d data/coco/
   ```
4. Run the split command above, verify with `--mode smoke_test`, then start full training saving `--output_dir /content/drive/MyDrive/Colorization_Runs`.

---

## Documentation & License

- Detailed project guide: [Image_Colorization_Research_Comprehensive_Guide.docx](Image_Colorization_Research_Comprehensive_Guide.docx)
- Research paper: [reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md)
- License: [Apache 2.0](LICENSE)
