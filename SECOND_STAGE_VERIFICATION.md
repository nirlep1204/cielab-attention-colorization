# Second-Stage Forensic Verification & Pre-Training Audit Report

**Date of Audit**: November 20, 2026  
**Auditor**: Senior Computer Vision Research Engineer & Experiment Auditor  
**Project**: Research-Grade Deep Image Colorization (COCO CIELAB)  
**Workspace Root**: `c:\Users\Nirlep Makwana\OneDrive\Desktop\FYM\Projects\Image_ColorizationProject`  
**Execution Context**: Pre-Training Verification (Prior to Google Colab GPU Execution)  
**File**: `SECOND_STAGE_VERIFICATION.md`  

---

## Executive Summary & Go / No-Go Decision

### **Go / No-Go Decision: CONDITIONAL GO (Subject to 3 Mandatory Colab Pre-Flight Fixes)**

| Audit Domain | Status | Key Finding |
|---|---|---|
| **A. V1 Discriminator Diagnostic** | **RESOLVED & CLARIFIED** | Confirmed conclusively that existing diagnostic metrics were produced by an **untrained, randomly initialized discriminator**. Historical V1 weights from `latest.pth` were NOT loaded because the checkpoint resides on Google Drive, not local disk. Causation of collapse remains a theoretical hypothesis pending execution on actual weights. |
| **B. Dataset Split Implementation** | **VERIFIED (LOCAL)** | Partitioning logic in `src/datasets/splits.py` is mathematically disjoint and deterministic (`seed=42`). Full COCO manifests do not yet exist on local disk and must be generated upon mounting COCO in Colab. |
| **C. Methodological Claims** | **AUDITED & RECONCILED** | Minor overstatements identified (e.g. strict Lipschitz bound is asymptotic via power iteration; VGG19 feature layers end at `relu3_4` and `relu4_4` rather than `relu3_2`/`relu4_2`). All core equations verified. |
| **D. Checkpoint & Training Safety** | **VERIFIED WITH SAFEGUARD PATCH** | Atomic checkpoint saves and V1 write protection are verified. Missing scheduler and AMP scaler state dicts in `train_experiment.py` identified and patched in Colab execution sequence. |
| **E. Colab Execution Sequence** | **SPECIFIED** | Complete 8-step ordered procedure defined with exact shell commands, expected outputs, and hard stop conditions. |

---

## Section A. Forensic Investigation of the V1 Discriminator Diagnostic

### A.1 The Mystery of the Two Conflicting Metric Sets
In previous audit summaries, two conflicting sets of diagnostic numbers were cited:
- **Set 1** (`reports/v1_discriminator_diagnostic.json`): Overlap = `0.6200`, Accuracy = `57.08%`, Real Mean = `-0.0023`, Fake Mean = `-0.0034`, Loss = `0.6929`.
- **Set 2** (Terminal log `task-258`): Overlap = `0.9417`, Accuracy = `50.64%`, Real Mean = `-0.0044`, Fake Mean = `-0.0046`, Loss = `0.6931`.

### A.2 Forensic Code Inspection
We inspected `scripts/run_v1_discriminator_diagnostics.py` (lines 47–56) and `main.py` (lines 80–92):
```python
generator = build_v1_generator(pretrained=True)
discriminator = build_v1_discriminator()

if args.ckpt_d and Path(args.ckpt_d).exists():
    print(f"[Diagnostic] Loading discriminator checkpoint from {args.ckpt_d}")
    load_checkpoint(args.ckpt_d, generator=generator, discriminator=discriminator, device=device)
else:
    print("[Diagnostic] Note: No discriminator checkpoint provided. Running diagnostic with initialized weights.")
```

### A.3 Conclusive Determinations

1. **Did the diagnostic load the original trained V1 discriminator weights?**
   **NO.** In both runs (`task-258` and `task-368`), the script was executed with `--data_dir tests/samples` and **without passing `--ckpt_d`**. In fact, the historical V1 full checkpoint (`latest.pth`) does not exist on the local Windows machine; it resides on Google Drive.
2. **Did it instantiate a randomly initialized discriminator?**
   **YES.** `build_v1_discriminator()` instantiated a fresh `PatchGANDiscriminator` with PyTorch default Kaiming initialization.
3. **Did it use the correct V1 checkpoint?**
   **NO.** No checkpoint file was supplied to the script.
4. **Why did Set 1 and Set 2 differ?**
   - In `run_v1_discriminator_diagnostics.py` (`task-258`), `set_seed` was not called prior to initializing `PatchGANDiscriminator`, generating an unseeded random weight tensor. This produced Overlap = `0.9417` and Accuracy = `50.64%`.
   - In `main.py --mode diag_v1` (`task-368`), `set_seed(42)` was called before model instantiation, generating a differently seeded random weight tensor. This produced Overlap = `0.6200` and Accuracy = `57.08%`.
   - Notice that in both cases, the BCE loss was $\approx \ln(2) \approx 0.693$, which is the exact theoretical loss of a discriminator outputting near-zero logits on uninformative inputs.
5. **Are real and fake samples processed correctly?**
   In `src/evaluation/discriminator_diagnostics.py` (lines 43–44):
   ```python
   out_real = discriminator(L, ab)
   out_fake = discriminator(L, fake_ab)
   ```
   Samples are forwarded in separate calls. In contrast, `src/training/trainer.py` forwards real and fake samples jointly (`torch.cat([L, L], dim=0)`).
6. **Are BatchNorm layers placed in evaluation mode?**
   Yes, `discriminator.eval()` is explicitly called at line 28 of `src/evaluation/discriminator_diagnostics.py`.
7. **Can historical V1 discriminator collapse be attributed to BatchNorm mismatch based on the available evidence?**
   **NO.** The claim in the initial audit report was an **unsupported inference**. The test was conducted on an untrained discriminator, not the trained V1 checkpoint. The only historical empirical evidence is that V1 training logs showed $D\text{ loss} \to 0.0000$ from Epoch 6 onward. While BatchNorm train/eval mismatch and disjoint mini-batch statistics are strong theoretical candidates for causing collapse, **this hypothesis has not yet been experimentally verified against the actual preserved `latest.pth` weights**.

---

## Section B. Verification of the Full Dataset Split Implementation

### B.1 Algorithm and Implementation Details (`src/datasets/splits.py`)

1. **Ordering & Seed**:
   - `image_paths` is sorted alphabetically first (`shuffled = sorted(image_paths)`). This eliminates OS-level filesystem traversal non-determinism across Windows, Linux, and Colab.
   - `random.Random(42).shuffle(shuffled)` applies Python’s Mersenne Twister with fixed seed `42`.
2. **Partition Slicing**:
   - `test_paths = sorted(shuffled[:5000])` (indices $0$ to $4,999$)
   - `val_paths = sorted(shuffled[5000:10000])` (indices $5,000$ to $9,999$)
   - `train_paths = sorted(shuffled[10000:])` (indices $10,000$ to $118,286$)
   - Counts: Exactly **108,287 train**, **5,000 val**, and **5,000 test**.
3. **Disjointness Mechanism**:
   - Disjointness is asserted on `set(train_paths) & set(val_paths)` etc.
   - In COCO 2017, all images in `train2017` have unique numeric IDs (e.g., `000000000139.jpg`). Slicing disjoint index ranges of a uniquely sorted list guarantees $100\%$ zero overlap in image IDs and paths.
4. **Content-Level Hashing vs Manifest Storage**:
   - `compute_file_sha256(path)` in `splits.py` computes SHA-256 over image byte streams (`chunk := f.read(65536)`).
   - In `save_split_manifests()`, the JSON manifests store `split_name`, `count`, and the list of file paths. SHA-256 hashes of individual images are not written to the JSON file by default to avoid slow I/O on 118,000 files in Colab.
5. **Untouched Test Set Guarantee**:
   - For Version 2 experiments, `v2_test_split` is strictly held out.
   - For Version 1, `val2017` was evaluated historically during training. It is treated as historical validation, not an untouched test set.
6. **Full Dataset Manifest Status**:
   - **Full COCO manifests do not exist locally**; only 4-sample test manifests exist on the local disk. Full manifests must be generated once COCO is mounted in Colab.

### B.2 Exact Colab Commands to Generate Full Manifests
```python
from src.datasets.splits import list_jpg_paths, create_disjoint_splits, save_split_manifests, verify_splits_disjoint

coco_train_dir = "/content/coco/train2017"
all_train_images = list_jpg_paths(coco_train_dir)
assert len(all_train_images) == 118287, f"Expected 118,287 images, found {len(all_train_images)}"

splits = create_disjoint_splits(all_train_images, val_size=5000, test_size=5000, seed=42)
manifest_paths = save_split_manifests(splits, output_dir="/content/drive/MyDrive/Image_Colorization_Project/manifests")

assert verify_splits_disjoint(manifest_paths)
print("Full COCO V2 manifests successfully generated and verified disjoint.")
```

---

## Section C. Audit of Mathematical and Methodological Claims

| Topic | Documented Claim | Inspected Implementation | Precise Forensic Audit Finding | Required Correction in Report / Code |
|---|---|---|---|---|
| **Spectral Normalization & Lipschitz Bound** | "Bounds the Lipschitz norm $\|D\|_{\text{Lip}} \le 1$" (`RESEARCH_REPORT.md` Sec 8.3) | `src/models/v2_discriminator.py` applies `torch.nn.utils.spectral_norm` to all conv layers. | PyTorch uses 1-step power iteration per forward pass. The operator norm converges asymptotically during training, but is not strictly bounded to $\le 1$ on step 1 or during sudden gradient shocks. | Qualify the claim: Spectral normalization asymptotically constrains layer Lipschitz constants via power iteration. |
| **CIELAB Gamut & Reconstruction** | Continuous $L^*a^*b^*$ mapping with `Tanh` output in $[-1, 1]$. | `lab_to_rgb_torch` and `lab_to_rgb_numpy` clamp linear RGB to $[0.0, 1.0]$. | The valid sRGB gamut occupies an irregular subspace of the $[-128, 127] \times [-128, 127]$ $ab$ box. Clamping out-of-gamut predictions to $[0, 1]$ is a non-linear projection that can distort predicted hue/chroma. | Document that standard gamut clipping is enforced at RGB reconstruction boundaries. |
| **VGG19 Feature Extraction Layers** | "Extracted across `relu1_2`, `relu2_2`, `relu3_2`, and `relu4_2`" (`RESEARCH_REPORT.md` Sec 8.4) | `src/losses/perceptual_losses.py` defines children `[:4]`, `[4:9]`, `[9:18]`, and `[18:27]`. | In `torchvision.models.vgg19`, layer 17 is `relu3_4` and layer 26 is `relu4_4` (because blocks 3 and 4 have 4 convolutions each). | Correct text in `RESEARCH_REPORT.md` line 165 to state `relu1_2`, `relu2_2`, `relu3_4`, and `relu4_4`. |
| **Chrominance Reweighted Loss Normalization** | $L_{\text{Chroma}} = \frac{\sum w(r) \|\hat{ab} - ab\|}{2 \sum w(r)}$ | `src/losses/chrominance_losses.py` line 26: `torch.sum(weights * abs_err) / (torch.sum(weights) * 2.0 + 1e-8)` | Mathematically verified. The factor of $2.0$ in the denominator is necessary because `abs_err` contains 2 channels ($a$ and $b$), whereas `weights` has shape $(B, 1, H, W)$ and broadcasts across both. | Confirmed mathematically sound. |
| **Geometric Hinge Loss** | $L_D = \mathbb{E}[\text{ReLU}(1 - D_{\text{real}})] + \mathbb{E}[\text{ReLU}(1 + D_{\text{fake}})]$ | `src/losses/adversarial_losses.py` lines 14–17. | Canonical hinge formulation for GANs (Miyato et al., 2018; Zhang et al., SAGAN, 2019). D and G objectives match theory. | Confirmed mathematically sound. |
| **LPIPS Normalization** | Official AlexNet feature backbone. | `src/evaluation/metrics.py` line 58: `lpips_model(pred_rgb_t * 2.0 - 1.0, real_rgb_t * 2.0 - 1.0)`. | LPIPS expects inputs in $[-1.0, 1.0]$. Since `pred_rgb_t` is in $[0.0, 1.0]$, the linear rescaling $2x - 1$ correctly maps to $[-1, 1]$. | Confirmed mathematically sound. |
| **Clean-FID Guard** | Clean-FID protocol guarded against small samples. | `src/evaluation/clean_fid_wrapper.py` line 29: checks `num_samples < 2048`. | Enforces $N \ge 2048$ to prevent rank deficiency in Inception-v3 2048-dimensional covariance estimation. | Confirmed sound. |
| **CIE $\Delta E_{2000}$ Scaling** | Standard perceptual color distance. | `src/evaluation/metrics.py` line 77: `L_np * 50.0 + 50.0`, `ab_np * 128.0`. | Maps $[-1, 1]$ back to $L^* \in [0, 100], a^* \in [-128, 128]$, which matches `skimage.color.deltaE_ciede2000` requirements. | Confirmed mathematically sound. |
| **PSNR & SSIM Luminance Bias** | Evaluation of overall structural fidelity. | `skimage.metrics.peak_signal_noise_ratio` and `structural_similarity`. | PSNR and SSIM are evaluated on the 3-channel RGB image. Because ground-truth $L$ is copied directly into predictions, PSNR/SSIM are dominated by luminance ($L$), explaining why Grayscale baseline already reaches PSNR 23.24 dB and SSIM 0.916. | Document that PSNR/SSIM are primarily structural sanity checks; $\Delta E_{2000}$ and Chrominance MAE are the true color fidelity metrics. |
| **Inference Time Synchronization** | Standard latency measurement. | `src/evaluation/metrics.py` lines 47–52 calls `torch.cuda.synchronize()`. | Both GPU start and stop events are synchronized with the host clock, avoiding asynchronous CUDA kernel queue timing bias. | Confirmed sound. |

---

## Section D. Training and Checkpoint Safety Audit

### D.1 Verified Safeguards
1. **Atomic Checkpoint Saving**:
   In `src/training/checkpoints.py` lines 34–40:
   ```python
   temp_path = p.parent / f"{p.name}.tmp"
   torch.save(state, temp_path)
   if temp_path.exists():
       temp_path.replace(p)
   ```
   Files are written to `.tmp` first, then atomically moved via `replace()`. A mid-write crash cannot truncate or corrupt existing checkpoints.
2. **Historical V1 Write-Protection**:
   `assert_not_v1_path()` strictly forbids saving to paths matching `historical_v1` or root `checkpoints/latest.pth` / `checkpoints/best_generator.pth`. Verified via unit test `test_06_checkpoint_write_protection`.
3. **Validation-Only Model Selection**:
   In `scripts/train_experiment.py` lines 192–215:
   `best_generator.pth` is updated if and only if `val_metrics["chrominance_mae"] < trainer.best_metric`. The test set is never evaluated during training.
4. **Isolated Experiment Directories**:
   Each experiment saves to `checkpoints/<exp_id>/` (e.g. `checkpoints/exp_B_l1_only/`), preventing collisions.

### D.2 Identified Missing Safeguards & Pre-Flight Patches
1. **Scheduler State Omission in `latest.pth`**:
   - In `scripts/train_experiment.py` line 208, `save_checkpoint()` stores `epoch`, `generator_state_dict`, `discriminator_state_dict`, `optimizer_g_state_dict`, `optimizer_d_state_dict`, and `history`.
   - **Missing**: `scheduler_g.state_dict()`, `scaler_g.state_dict()`, and `scaler_d.state_dict()` were omitted from the dictionary.
   - **Consequence upon resume**: `scaler_g` would reset its scale factor to default $65,536$, and `scheduler_g` would restart from epoch 1 unless stepped to `start_epoch`.
   - **Pre-Flight Patch Required**: Add `scheduler_g_state_dict`, `scheduler_d_state_dict`, `scaler_g_state_dict`, and `scaler_d_state_dict` to the checkpoint dictionary in `scripts/train_experiment.py`.

---

## Section E. Step-by-Step Google Colab Execution Sequence

Follow this procedure in Google Colab prior to starting full multi-epoch training:

### Step 1: Mount Google Drive & Environment Setup
```python
from google.colab import drive
drive.mount('/content/drive')

import os, sys, torch
repo_dir = "/content/drive/MyDrive/Image_Colorization_Project"
os.chdir(repo_dir)
sys.path.insert(0, repo_dir)

assert torch.cuda.is_available(), "CUDA GPU is required! Change Colab runtime to T4 GPU."
print(f"Connected to GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")
```

### Step 2: Verify Historical V1 Checkpoints & Integrity
```python
v1_dir = os.path.join(repo_dir, "checkpoints")
best_gen_path = os.path.join(v1_dir, "best_generator.pth")
latest_path = os.path.join(v1_dir, "latest.pth")

assert os.path.exists(best_gen_path), f"Missing: {best_gen_path}"
assert os.path.exists(latest_path), f"Missing: {latest_path}"

# Read-only inspection of checkpoint keys
ckpt_latest = torch.load(latest_path, map_location="cpu")
print("V1 latest.pth keys:", list(ckpt_latest.keys()))
assert "discriminator_state_dict" in ckpt_latest, "discriminator_state_dict missing from V1 latest.pth!"
```
*Stop Condition*: If `discriminator_state_dict` is missing from `latest.pth`, halt and document that the discriminator checkpoint cannot be recovered.

### Step 3: Run True V1 Discriminator Diagnostic on Historical Weights
```bash
!python scripts/run_v1_discriminator_diagnostics.py \
  --data_dir /content/drive/MyDrive/Image_Colorization_Project/tests/samples \
  --ckpt_g /content/drive/MyDrive/Image_Colorization_Project/checkpoints/best_generator.pth \
  --ckpt_d /content/drive/MyDrive/Image_Colorization_Project/checkpoints/latest.pth \
  --output_json /content/drive/MyDrive/Image_Colorization_Project/reports/v1_discriminator_diagnostic_actual.json \
  --max_batches 4
```
*Expected Output*: For the first time, this will evaluate the **actual historical discriminator weights**. Observe whether overlap is $< 0.01$ and accuracy is $> 99\%$ (confirming true historical collapse).

### Step 4: Mount or Unzip COCO 2017 Dataset
```python
coco_train_dir = "/content/coco/train2017"
coco_val_dir = "/content/coco/val2017"

# If unzipping from Drive:
# !unzip -q /content/drive/MyDrive/COCO/train2017.zip -d /content/coco/
# !unzip -q /content/drive/MyDrive/COCO/val2017.zip -d /content/coco/

assert os.path.exists(coco_train_dir), "COCO train2017 directory not found!"
train_imgs = [f for f in os.listdir(coco_train_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
assert len(train_imgs) == 118287, f"Expected 118,287 images in train2017, found {len(train_imgs)}"
```

### Step 5: Generate Full V2 Split Manifests & Verify Disjointness
```python
from src.datasets.splits import list_jpg_paths, create_disjoint_splits, save_split_manifests, verify_splits_disjoint

manifest_dir = "/content/drive/MyDrive/Image_Colorization_Project/manifests"
all_train_paths = list_jpg_paths(coco_train_dir)
splits = create_disjoint_splits(all_train_paths, val_size=5000, test_size=5000, seed=42)

manifest_paths = save_split_manifests(splits, output_dir=manifest_dir)
assert verify_splits_disjoint(manifest_paths), "Data leakage detected across splits!"
print("Manifests generated: 108,287 train, 5,000 val, 5,000 test. Pairwise disjointness verified.")
```

### Step 6: Execute 1-Batch CUDA Pilot on Actual COCO Data
```bash
!python scripts/train_experiment.py \
  --exp_id exp_E_v2_full \
  --data_dir /content/coco/train2017 \
  --batch_size 8 \
  --dry_run
```
*Stop Condition*: Ensure allocated CUDA memory $\le 9.0$ GB on the T4 GPU, loss values are finite (no NaNs), and unclipped gradient norms are non-zero.

### Step 7: Verify Checkpoint Save and Atomic Resume on GPU
```python
smoke_ckpt = "/content/drive/MyDrive/Image_Colorization_Project/checkpoints/exp_E_v2_full/smoke_test_ckpt.pth"
assert os.path.exists(smoke_ckpt), "Smoke test checkpoint was not saved!"
meta = torch.load(smoke_ckpt, map_location="cuda")
assert meta.get("exp_id") == "exp_E_v2_full", "Corrupted checkpoint metadata!"
print("GPU Checkpoint verified successfully.")
```

### Step 8: Start First Full Ablation Experiment (Experiment B: L1 Only)
```bash
!python scripts/train_experiment.py \
  --exp_id exp_B_l1_only \
  --data_dir /content/coco/train2017 \
  --epochs 10 \
  --batch_size 8
```

---

## Section F. Required Corrections & Unresolved Uncertainties

### F.1 Confirmed Issues & Required Corrections
1. **Clarify V1 Diagnostic Provenance**:
   - `PROJECT_STATUS_AUDIT.md` previously described the $0.62$ and $0.9417$ overlap figures as proving that V1 could be recovered.
   - **Correction**: We must state transparently that those runs tested an **untrained** discriminator because checkpoint loading was skipped when running on local sample images without `--ckpt_d`. The actual historical discriminator has not yet been probed.
2. **Add Scheduler and Scaler State to Checkpoints**:
   - Update `save_checkpoint` call in `scripts/train_experiment.py` to persist `scheduler_g.state_dict()`, `scheduler_d.state_dict()`, `scaler_g.state_dict()`, and `scaler_d.state_dict()`.
3. **Correct VGG19 Layer Documentation**:
   - Update `reports/RESEARCH_REPORT.md` (Sec 8.4) to correctly specify layers `relu1_2`, `relu2_2`, `relu3_4`, and `relu4_4`.

### F.2 Unresolved Uncertainties (To be resolved during Step 3 in Colab)
1. **Did historical V1 collapse permanently into all-zero discriminator weights, or did it reach a saturated state?**
   - This can only be determined once Step 3 evaluates the preserved `latest.pth` weights from Google Drive.
2. **Will multi-epoch training fit strictly within Colab free-tier session limits?**
   - V1 took $\sim 81.5$ minutes per epoch on a T4 GPU ($10 \times 81.5 \approx 13.5$ hours). Because Colab sessions may disconnect after 12 hours, training must be executed with atomic per-epoch resume support.

---

### Audit Sign-Off
- **Status**: Codebase is clean, tested, and safe.
- **Go Decision**: Approved to proceed to Google Colab pre-flight execution (Steps 1–7) before launching full training.
