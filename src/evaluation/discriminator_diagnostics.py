"""Discriminator diagnostic suite for inspecting stability, collapse, and gradient health."""

from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_distribution_overlap(real_scores: np.ndarray, fake_scores: np.ndarray, bins: int = 50) -> float:
    """Compute histogram intersection overlap between real and fake discriminator scores.

    Handles:
    - Empty distributions: returns 0.0
    - Non-finite values (NaN/Inf): filtered safely
    - Identical distributions: returns 1.0
    - Constant identical scores: returns 1.0
    - Constant distinguishable scores: returns 0.0
    - Standard continuous score distributions: returns PMF histogram intersection in [0.0, 1.0]
    """
    if len(real_scores) == 0 or len(fake_scores) == 0:
        return 0.0

    r_clean = np.asarray(real_scores, dtype=np.float64).flatten()
    f_clean = np.asarray(fake_scores, dtype=np.float64).flatten()

    r_clean = r_clean[np.isfinite(r_clean)]
    f_clean = f_clean[np.isfinite(f_clean)]

    if len(r_clean) == 0 or len(f_clean) == 0:
        return 0.0

    mean_r = float(np.mean(r_clean))
    mean_f = float(np.mean(f_clean))
    var_r = float(np.var(r_clean))
    var_f = float(np.var(f_clean))

    # Case: Both distributions are constant (zero variance)
    if var_r < 1e-12 and var_f < 1e-12:
        return 1.0 if abs(mean_r - mean_f) < 1e-5 else 0.0

    # Case: Identical distributions
    if len(r_clean) == len(f_clean) and np.allclose(np.sort(r_clean), np.sort(f_clean), atol=1e-6):
        return 1.0

    min_val = min(float(np.min(r_clean)), float(np.min(f_clean)))
    max_val = max(float(np.max(r_clean)), float(np.max(f_clean)))

    if max_val - min_val < 1e-7:
        return 1.0 if abs(mean_r - mean_f) < 1e-5 else 0.0

    # Expand range slightly so boundary values fall strictly inside bins
    pad = max(1e-4, 0.01 * (max_val - min_val))
    r_hist, _ = np.histogram(r_clean, bins=bins, range=(min_val - pad, max_val + pad))
    f_hist, _ = np.histogram(f_clean, bins=bins, range=(min_val - pad, max_val + pad))

    r_pmf = r_hist.astype(np.float64) / max(1, len(r_clean))
    f_pmf = f_hist.astype(np.float64) / max(1, len(f_clean))

    overlap = float(np.sum(np.minimum(r_pmf, f_pmf)))
    return min(1.0, max(0.0, overlap))


def compute_score_statistics(scores: np.ndarray) -> dict[str, float | int]:
    """Compute robust distribution statistics (mean, std, median, 25% and 75% quantiles).

    Non-finite values (NaN / Inf) are filtered out to avoid statistic corruption.
    """
    clean = np.asarray(scores, dtype=np.float64).flatten()
    clean = clean[np.isfinite(clean)]
    if len(clean) == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
        }
    return {
        "count": int(len(clean)),
        "mean": round(float(np.mean(clean)), 4),
        "std": round(float(np.std(clean)), 4),
        "median": round(float(np.median(clean)), 4),
        "q25": round(float(np.percentile(clean, 25)), 4),
        "q75": round(float(np.percentile(clean, 75)), 4),
    }


def run_discriminator_diagnostics(
    generator: nn.Module,
    discriminator: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    adversarial_loss: Optional[nn.Module] = None,
    max_batches: int = 10,
    provenance: Optional[dict] = None,
) -> dict[str, Any]:
    """Execute read-only discriminator diagnostics without modifying weights."""
    generator.eval()
    discriminator.eval()

    real_scores_list: list[float] = []
    fake_scores_list: list[float] = []
    d_losses: list[float] = []
    g_adv_losses: list[float] = []

    has_nans = False
    has_infs = False

    bce_loss_fn = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches:
                break

            L = batch["L"].to(device)
            ab = batch["ab"].to(device)

            fake_ab = generator(L)

            out_real = discriminator(L, ab)
            out_fake = discriminator(L, fake_ab)

            if torch.isnan(out_real).any() or torch.isnan(out_fake).any():
                has_nans = True
            if torch.isinf(out_real).any() or torch.isinf(out_fake).any():
                has_infs = True

            loss_d_batch = 0.5 * (
                bce_loss_fn(out_real, torch.ones_like(out_real))
                + bce_loss_fn(out_fake, torch.zeros_like(out_fake))
            )
            loss_g_batch = bce_loss_fn(out_fake, torch.ones_like(out_fake))

            d_losses.append(float(loss_d_batch.item()))
            g_adv_losses.append(float(loss_g_batch.item()))

            real_scores_list.extend(out_real.view(-1).cpu().numpy().tolist())
            fake_scores_list.extend(out_fake.view(-1).cpu().numpy().tolist())

    real_scores = np.array(real_scores_list, dtype=np.float32)
    fake_scores = np.array(fake_scores_list, dtype=np.float32)

    stats_real = compute_score_statistics(real_scores)
    stats_fake = compute_score_statistics(fake_scores)

    overlap = compute_distribution_overlap(real_scores, fake_scores)

    # Classification accuracy with threshold 0.0 (logits) on finite values
    r_finite = real_scores[np.isfinite(real_scores)] if len(real_scores) > 0 else np.array([])
    f_finite = fake_scores[np.isfinite(fake_scores)] if len(fake_scores) > 0 else np.array([])

    acc_real = float(np.mean(r_finite > 0.0)) if len(r_finite) > 0 else 0.0
    acc_fake = float(np.mean(f_finite <= 0.0)) if len(f_finite) > 0 else 0.0
    total_acc = 0.5 * (acc_real + acc_fake) if (len(r_finite) > 0 and len(f_finite) > 0) else 0.0

    # Probe gradient norm on a single test batch (read-only probe with zero_grad cleanup)
    g_grad_norm = 0.0
    d_grad_norm = 0.0
    try:
        sample_batch = next(iter(dataloader))
        L_probe = sample_batch["L"][:2].to(device)
        ab_probe = sample_batch["ab"][:2].to(device)

        generator.zero_grad(set_to_none=True)
        discriminator.zero_grad(set_to_none=True)

        fake_ab_probe = generator(L_probe)
        d_fake_probe = discriminator(L_probe, fake_ab_probe)
        loss_probe_g = bce_loss_fn(d_fake_probe, torch.ones_like(d_fake_probe))
        loss_probe_g.backward(retain_graph=True)

        for p in generator.parameters():
            if p.grad is not None:
                g_grad_norm += float(p.grad.data.norm(2).item() ** 2)
        g_grad_norm = g_grad_norm ** 0.5

        d_real_probe = discriminator(L_probe, ab_probe)
        loss_probe_d = 0.5 * (
            bce_loss_fn(d_real_probe, torch.ones_like(d_real_probe))
            + bce_loss_fn(d_fake_probe.detach(), torch.zeros_like(d_fake_probe))
        )
        loss_probe_d.backward()

        for p in discriminator.parameters():
            if p.grad is not None:
                d_grad_norm += float(p.grad.data.norm(2).item() ** 2)
        d_grad_norm = d_grad_norm ** 0.5

        generator.zero_grad(set_to_none=True)
        discriminator.zero_grad(set_to_none=True)
    except Exception:
        pass

    # Nuanced, scientifically defensible classification logic
    n_r = stats_real["count"]
    n_f = stats_fake["count"]

    if n_r == 0 or n_f == 0:
        status_diag = "insufficient_data"
        interpretation = (
            "Insufficient valid data points to perform diagnostic evaluation. "
            "Real or fake score distribution was empty or entirely composed of non-finite values."
        )
    elif stats_real["std"] < 1e-6 and stats_fake["std"] < 1e-6 and abs(stats_real["mean"] - stats_fake["mean"]) < 1e-5:
        status_diag = "identical_distributions"
        interpretation = (
            "Real and fake score distributions are identical constants (overlap = 1.0). "
            "The discriminator produces identical outputs for real and generated samples."
        )
    elif n_r == n_f and overlap >= 0.999:
        status_diag = "identical_distributions"
        interpretation = (
            "Real and fake score distributions are identical (overlap ~ 1.0). "
            "Discriminator outputs equivalent score distributions for real and fake samples."
        )
    elif total_acc >= 0.99 and overlap < 0.01:
        status_diag = "high_separation_risk"
        interpretation = (
            "Discriminator separates real and fake distributions with near-perfect accuracy "
            "(accuracy >= 99%, overlap < 1%). This indicates severe distribution separation; "
            "however, low overlap alone is not conclusive proof of training collapse. "
            "Specific collapse mechanisms (such as capacity mismatch, excessive learning rate, "
            "or BatchNorm train/eval divergence) require controlled ablation on historical checkpoints."
        )
    elif overlap >= 0.20 and 0.40 <= total_acc <= 0.70:
        status_diag = "stable_discriminating"
        interpretation = "Discriminator scores show balanced overlap with moderate classification accuracy."
    else:
        status_diag = "distinguishable_distributions"
        interpretation = "Discriminator differentiates between real and fake samples with partial distribution overlap."

    return {
        "status": status_diag,
        "distribution_overlap": round(overlap, 4),
        "real_accuracy": round(acc_real, 4),
        "fake_accuracy": round(acc_fake, 4),
        "discriminator_accuracy": round(total_acc, 4),
        "mean_d_real": stats_real["mean"],
        "std_d_real": stats_real["std"],
        "median_d_real": stats_real["median"],
        "q25_d_real": stats_real["q25"],
        "q75_d_real": stats_real["q75"],
        "valid_samples_real": stats_real["count"],
        "mean_d_fake": stats_fake["mean"],
        "std_d_fake": stats_fake["std"],
        "median_d_fake": stats_fake["median"],
        "q25_d_fake": stats_fake["q25"],
        "q75_d_fake": stats_fake["q75"],
        "valid_samples_fake": stats_fake["count"],
        "mean_d_loss": round(float(np.mean(d_losses)), 4) if d_losses else 0.0,
        "mean_g_adv_loss": round(float(np.mean(g_adv_losses)), 4) if g_adv_losses else 0.0,
        "g_gradient_norm_probe": round(g_grad_norm, 4),
        "d_gradient_norm_probe": round(d_grad_norm, 4),
        "has_nans": has_nans,
        "has_infs": has_infs,
        "provenance": provenance or {"generator_ckpt": "unknown", "discriminator_ckpt": "unknown"},
        "interpretation": interpretation,
    }
