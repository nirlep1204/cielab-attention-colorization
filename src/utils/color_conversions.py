"""Color space conversions between CIELAB and sRGB for tensors and arrays."""

import numpy as np
import torch
from skimage.color import lab2rgb, rgb2lab


def lab_to_rgb_torch(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Differentiable CIELAB to linear sRGB conversion for PyTorch tensors.

    Args:
        L: [B, 1, H, W] normalized in [-1.0, 1.0]
        ab: [B, 2, H, W] normalized in [-1.0, 1.0]

    Returns:
        rgb: [B, 3, H, W] in [0.0, 1.0]
    """
    L_denorm = (L + 1.0) * 50.0
    a = ab[:, 0:1] * 128.0
    b = ab[:, 1:2] * 128.0

    fy = (L_denorm + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    delta = 6.0 / 29.0

    def inverse_f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(
            t > delta,
            t ** 3,
            3.0 * (delta ** 2) * (t - 4.0 / 29.0),
        )

    X = inverse_f(fx) * 0.95047
    Y = inverse_f(fy)
    Z = inverse_f(fz) * 1.08883

    xyz = torch.cat([X, Y, Z], dim=1)

    matrix = torch.tensor(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        device=L.device,
        dtype=L.dtype,
    )

    rgb_linear = torch.einsum("ij,bjhw->bihw", matrix, xyz)
    rgb_linear_safe = torch.clamp(rgb_linear, min=0.0)

    rgb = torch.where(
        rgb_linear_safe <= 0.0031308,
        12.92 * rgb_linear_safe,
        1.055 * torch.pow(torch.clamp(rgb_linear_safe, min=1e-8), 1.0 / 2.4) - 0.055,
    )
    return torch.clamp(rgb, 0.0, 1.0)


def lab_to_rgb_numpy(L_norm: np.ndarray, ab_norm: np.ndarray) -> np.ndarray:
    """Convert normalized Lab numpy arrays to sRGB [0.0, 1.0].

    Args:
        L_norm: [H, W] or [H, W, 1] in [-1.0, 1.0]
        ab_norm: [H, W, 2] in [-1.0, 1.0]

    Returns:
        rgb: [H, W, 3] in [0.0, 1.0]
    """
    if L_norm.ndim == 2:
        L_norm = L_norm[..., None]
    L = L_norm * 50.0 + 50.0
    ab = ab_norm * 128.0
    lab = np.dstack([L.squeeze(-1), ab])
    return np.clip(lab2rgb(lab.astype(np.float64)), 0.0, 1.0)


def rgb_to_lab_numpy(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert RGB numpy array [0.0, 1.0] to normalized L and ab arrays.

    Returns:
        L_norm: [H, W, 1] in [-1.0, 1.0]
        ab_norm: [H, W, 2] in [-1.0, 1.0]
    """
    lab = rgb2lab(rgb).astype(np.float32)
    L_norm = lab[:, :, 0:1] / 50.0 - 1.0
    ab_norm = lab[:, :, 1:3] / 128.0
    return L_norm, ab_norm


def tensor_to_rgb_numpy(L: torch.Tensor, ab: torch.Tensor) -> np.ndarray:
    """Convert single image tensors (1, H, W) and (2, H, W) to numpy RGB (H, W, 3)."""
    L_np = L.squeeze(0).detach().cpu().numpy()
    ab_np = ab.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return lab_to_rgb_numpy(L_np, ab_np)
