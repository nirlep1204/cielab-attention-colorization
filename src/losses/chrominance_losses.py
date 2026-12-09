"""Chrominance reconstruction loss functions."""

import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    """Differentiable smooth approximation to L1: sqrt(||x - y||^2 + eps^2)."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


class ChromaReweightedL1Loss(nn.Module):
    """L1 loss reweighted by saturation to penalize desaturation collapse."""

    def __init__(self, alpha: float = 2.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        chroma = torch.sqrt(target[:, 0:1] ** 2 + target[:, 1:2] ** 2 + 1e-8)
        weights = 1.0 + self.alpha * torch.clamp(chroma, max=1.0)
        abs_err = torch.abs(pred - target)
        return torch.sum(weights * abs_err) / (torch.sum(weights) * 2.0 + 1e-8)


class ColorfulnessLoss(nn.Module):
    """Differentiable Hasler-Susstrunk Colorfulness Loss (inspired by DDColor, ICCV 2023).

    Directly penalizes low chromatic variance and neutral gray collapse in opponent
    color channels (rg = R - G, yb = 0.5*(R + G) - B) over reconstructed sRGB tensors
    without anchoring predictions to a single modal ground-truth coordinate.
    """

    def __init__(self):
        super().__init__()

    def forward(self, pred_rgb: torch.Tensor) -> torch.Tensor:
        rgb_255 = pred_rgb.clamp(0.0, 1.0) * 255.0
        r = rgb_255[:, 0, :, :]
        g = rgb_255[:, 1, :, :]
        b = rgb_255[:, 2, :, :]

        rg = r - g
        yb = 0.5 * (r + g) - b

        rg_flat = rg.reshape(rg.size(0), -1)
        yb_flat = yb.reshape(yb.size(0), -1)

        std_rg = torch.std(rg_flat, dim=1, unbiased=False)
        std_yb = torch.std(yb_flat, dim=1, unbiased=False)
        mean_rg = torch.mean(rg_flat, dim=1)
        mean_yb = torch.mean(yb_flat, dim=1)

        std_root = torch.sqrt(std_rg * std_rg + std_yb * std_yb + 1e-6)
        mean_root = torch.sqrt(mean_rg * mean_rg + mean_yb * mean_yb + 1e-6)
        colorfulness = std_root + 0.3 * mean_root
        # Normalize to [0, ~1] scale matching chrominance/perceptual loss ranges
        return -torch.mean(colorfulness) / 100.0


def build_chrominance_loss(
    loss_type: str = "l1", chroma_alpha: float = 2.0
) -> nn.Module:
    if loss_type == "l1":
        return nn.L1Loss()
    if loss_type == "smooth_l1":
        return nn.SmoothL1Loss(beta=0.05)
    if loss_type == "charbonnier":
        return CharbonnierLoss(eps=1e-3)
    if loss_type == "chroma_reweighted_l1":
        return ChromaReweightedL1Loss(alpha=chroma_alpha)
    raise ValueError(f"Unknown chrominance loss_type: {loss_type}")
