"""Clean-FID wrapper with strict sample-size validation."""

import os
import shutil
import tempfile
from typing import Optional
import numpy as np
from PIL import Image

try:
    from cleanfid import fid as cleanfid_mod
    CLEANFID_AVAILABLE = True
except ImportError:
    cleanfid_mod = None
    CLEANFID_AVAILABLE = False


def compute_verified_clean_fid(
    real_images: list[np.ndarray] | str,
    pred_images: list[np.ndarray] | str,
    num_samples: int,
    min_samples: int = 2048,
    device: Optional[str] = None,
) -> tuple[float, str]:
    """Calculate Clean-FID score following the official protocol.

    Args:
        real_images: directory path or list of RGB images in [0, 1] or uint8
        pred_images: directory path or list of RGB images in [0, 1] or uint8
        num_samples: number of images evaluated
        min_samples: threshold for statistical validity (default 2048)
        device: device name or None
    """
    if num_samples < min_samples:
        return float("nan"), f"skipped_insufficient_samples (N={num_samples} < {min_samples})"

    if not CLEANFID_AVAILABLE:
        return float("nan"), "skipped_cleanfid_not_installed"

    cleanup_needed = False
    if isinstance(real_images, str) and isinstance(pred_images, str):
        real_dir = real_images
        pred_dir = pred_images
    else:
        tmp_dir = tempfile.mkdtemp(prefix="cleanfid_eval_")
        real_dir = os.path.join(tmp_dir, "real")
        pred_dir = os.path.join(tmp_dir, "pred")
        os.makedirs(real_dir, exist_ok=True)
        os.makedirs(pred_dir, exist_ok=True)
        cleanup_needed = True

        for idx, (r_img, p_img) in enumerate(zip(real_images, pred_images)):
            if r_img.dtype != np.uint8:
                r_img = np.clip(r_img * 255.0, 0, 255).astype(np.uint8)
            if p_img.dtype != np.uint8:
                p_img = np.clip(p_img * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(r_img).save(os.path.join(real_dir, f"{idx:06d}.png"))
            Image.fromarray(p_img).save(os.path.join(pred_dir, f"{idx:06d}.png"))

    try:
        score = cleanfid_mod.compute_fid(
            fdir1=pred_dir,
            fdir2=real_dir,
            mode="clean",
            device=device or "cpu",
            batch_size=32,
            num_workers=0,
        )
        return float(score), "verified_cleanfid_mode_clean"
    except Exception as e:
        return float("nan"), f"cleanfid_runtime_error: {str(e)}"
    finally:
        if cleanup_needed and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
