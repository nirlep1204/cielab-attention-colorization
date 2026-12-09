"""Visual diagnostics, error heatmaps, and publication-ready comparison plots."""

import os
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import lab2rgb, deltaE_ciede2000


def plot_image_colorization_comparison(
    gray_img: np.ndarray,
    pred_rgb: np.ndarray,
    real_rgb: np.ndarray,
    save_path: Optional[str | os.PathLike] = None,
    title: str = "Colorization Comparison",
) -> None:
    """Plot 4-panel diagnostic: Grayscale, Predicted, Ground Truth, and RGB Error Map."""
    if gray_img.ndim == 3 and gray_img.shape[-1] == 1:
        gray_img = gray_img.squeeze(-1)

    diff_rgb = np.linalg.norm(pred_rgb - real_rgb, axis=-1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    axes[0].imshow(gray_img, cmap="gray")
    axes[0].set_title("Input (Grayscale L)")
    axes[0].axis("off")

    axes[1].imshow(np.clip(pred_rgb, 0.0, 1.0))
    axes[1].set_title("Predicted Color")
    axes[1].axis("off")

    axes[2].imshow(np.clip(real_rgb, 0.0, 1.0))
    axes[2].set_title("Ground Truth")
    axes[2].axis("off")

    im_diff = axes[3].imshow(diff_rgb, cmap="inferno", vmin=0.0, vmax=0.6)
    axes[3].set_title("RGB Error Map")
    axes[3].axis("off")
    fig.colorbar(im_diff, ax=axes[3], fraction=0.046, pad=0.04)

    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_training_curves(
    history: list[dict],
    save_path: Optional[str | os.PathLike] = None,
) -> None:
    """Plot multi-panel training and validation metric trajectories across epochs."""
    epochs = [h.get("epoch", i + 1) for i, h in enumerate(history)]
    loss_g = [h.get("loss_g", 0.0) for h in history]
    loss_d = [h.get("loss_d", 0.0) for h in history]
    val_psnr = [h.get("val_psnr", 0.0) for h in history]
    val_ssim = [h.get("val_ssim", 0.0) for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs, loss_g, "b-o", label="Generator Loss")
    axes[0].plot(epochs, loss_d, "r-s", label="Discriminator Loss")
    axes[0].set_title("Loss History")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, val_psnr, "g-^", label="Validation PSNR (dB)")
    axes[1].set_title("Reconstruction Fidelity")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, val_ssim, "m-d", label="Validation SSIM")
    axes[2].set_title("Structural Similarity")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("SSIM")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
