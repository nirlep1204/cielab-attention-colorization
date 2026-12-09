"""Image colorization evaluation metrics."""

import time
from typing import Callable, Optional
import numpy as np
from skimage.color import lab2rgb, deltaE_ciede2000
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from torch.utils.data import DataLoader

from src.utils.color_conversions import lab_to_rgb_torch


def compute_colorfulness_hs(rgb_01: np.ndarray) -> float:
    """Hasler-Süsstrunk Colorfulness Metric (2003).

    Note: Diagnostic saturation measurement, NOT a measure of color fidelity.
    """
    rgb_255 = rgb_01.astype(np.float64) * 255.0
    R = rgb_255[..., 0]
    G = rgb_255[..., 1]
    B = rgb_255[..., 2]
    rg = R - G
    yb = 0.5 * (R + G) - B
    std_root = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
    mean_root = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    return float(std_root + 0.3 * mean_root)


def evaluate_model_comprehensive(
    predict_ab_fn: Callable[[torch.Tensor], torch.Tensor],
    dataloader: DataLoader,
    device: torch.device,
    label: str = "Model",
    split_name: str = "val",
    compute_lpips: bool = True,
    lpips_model: Optional[torch.nn.Module] = None,
    max_batches: Optional[int] = None,
) -> dict[str, float]:
    """Compute complete suite of colorization and image-quality metrics."""
    mae_a_vals: list[float] = []
    mae_b_vals: list[float] = []
    rmse_vals: list[float] = []
    delta_e_vals: list[float] = []
    psnr_vals: list[float] = []
    ssim_vals: list[float] = []
    color_pred_vals: list[float] = []
    color_gt_vals: list[float] = []
    lpips_vals: list[float] = []

    total_infer_sec = 0.0
    total_images = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            L = batch["L"].to(device, non_blocking=True)
            ab = batch["ab"].to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_ab = predict_ab_fn(L)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_infer_sec += time.perf_counter() - t0

            pred_ab = pred_ab.float()
            L_float = L.float()
            ab_float = ab.float()

            if compute_lpips and lpips_model is not None:
                pred_rgb_t = lab_to_rgb_torch(L_float, pred_ab)
                real_rgb_t = lab_to_rgb_torch(L_float, ab_float)
                lp = lpips_model(pred_rgb_t * 2.0 - 1.0, real_rgb_t * 2.0 - 1.0)
                lpips_vals.extend(lp.view(-1).cpu().numpy().tolist())

            L_np = L_float.cpu().numpy()
            ab_np = ab_float.cpu().numpy()
            pred_np = pred_ab.cpu().numpy()

            bs = L.size(0)
            for i in range(bs):
                lightness_norm = L_np[i, 0]
                real_ab_hw = np.transpose(ab_np[i], (1, 2, 0))
                pred_ab_hw = np.transpose(pred_np[i], (1, 2, 0))

                mae_a = float(np.mean(np.abs(pred_ab_hw[..., 0] - real_ab_hw[..., 0])))
                mae_b = float(np.mean(np.abs(pred_ab_hw[..., 1] - real_ab_hw[..., 1])))
                rmse = float(np.sqrt(np.mean((pred_ab_hw - real_ab_hw) ** 2)))

                mae_a_vals.append(mae_a)
                mae_b_vals.append(mae_b)
                rmse_vals.append(rmse)

                real_lab = np.dstack([lightness_norm * 50.0 + 50.0, real_ab_hw * 128.0])
                pred_lab = np.dstack([lightness_norm * 50.0 + 50.0, pred_ab_hw * 128.0])
                delta_e_vals.append(float(np.mean(deltaE_ciede2000(real_lab, pred_lab))))

                real_rgb = np.clip(lab2rgb(real_lab.astype(np.float64)), 0.0, 1.0)
                pred_rgb = np.clip(lab2rgb(pred_lab.astype(np.float64)), 0.0, 1.0)

                psnr_vals.append(float(peak_signal_noise_ratio(real_rgb, pred_rgb, data_range=1.0)))
                ssim_vals.append(float(structural_similarity(real_rgb, pred_rgb, channel_axis=2, data_range=1.0)))

                color_pred_vals.append(compute_colorfulness_hs(pred_rgb))
                color_gt_vals.append(compute_colorfulness_hs(real_rgb))

            total_images += bs

    mean_mae_a = float(np.mean(mae_a_vals)) if mae_a_vals else float("nan")
    mean_mae_b = float(np.mean(mae_b_vals)) if mae_b_vals else float("nan")
    mean_chrom_mae = float(0.5 * (mean_mae_a + mean_mae_b))
    mean_rmse = float(np.mean(rmse_vals)) if rmse_vals else float("nan")
    mean_delta_e = float(np.mean(delta_e_vals)) if delta_e_vals else float("nan")
    mean_psnr = float(np.mean(psnr_vals)) if psnr_vals else float("nan")
    mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else float("nan")
    mean_c_pred = float(np.mean(color_pred_vals)) if color_pred_vals else float("nan")
    mean_c_gt = float(np.mean(color_gt_vals)) if color_gt_vals else float("nan")
    c_ratio = float(mean_c_pred / max(1e-8, mean_c_gt)) if (mean_c_gt > 0) else float("nan")
    mean_lpips = float(np.mean(lpips_vals)) if lpips_vals else float("nan")
    fps = float(total_images / max(1e-6, total_infer_sec))

    return {
        "model_label": label,
        "split_name": split_name,
        "images_evaluated": total_images,
        "chrominance_mae": mean_chrom_mae,
        "mae_a": mean_mae_a,
        "mae_b": mean_mae_b,
        "chrominance_rmse": mean_rmse,
        "delta_e_2000": mean_delta_e,
        "psnr_rgb": mean_psnr,
        "ssim_rgb": mean_ssim,
        "lpips": mean_lpips,
        "colorfulness_pred": mean_c_pred,
        "colorfulness_gt": mean_c_gt,
        "colorfulness_ratio": c_ratio,
        "inference_fps": fps,
    }
