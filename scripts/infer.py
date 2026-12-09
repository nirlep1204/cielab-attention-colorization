"""Standalone inference script for colorizing arbitrary images with V1 or V2 models."""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
import torch
import torch.nn.functional as F

from src.models.v1_generator import build_v1_generator
from src.models.v2_generator import build_v2_generator
from src.training.checkpoints import load_checkpoint
from src.utils.color_conversions import lab_to_rgb_numpy
from src.evaluation.visualizer import plot_image_colorization_comparison
from src.utils.hardware import get_device


def colorize_single_image(
    image_path: str,
    generator: torch.nn.Module,
    device: torch.device,
    image_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Colorize a single image preserving its original resolution and aspect ratio."""
    orig_img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = orig_img.size
    orig_np = np.asarray(orig_img).astype(np.float32) / 255.0

    # Convert to CIELAB
    lab_orig = rgb2lab(orig_np).astype(np.float32)
    L_orig = lab_orig[:, :, 0]  # [0, 100]

    # Preprocess L for model input (resize to model resolution)
    L_norm = (L_orig / 50.0) - 1.0  # [-1, 1]
    L_tensor = torch.from_numpy(L_norm).unsqueeze(0).unsqueeze(0).float()
    L_resized = F.interpolate(L_tensor, size=(image_size, image_size), mode="bilinear", align_corners=False)
    L_resized = L_resized.to(device)

    # Inference
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_ab_resized = generator(L_resized)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0

    # Upsample predicted ab back to original image dimensions
    pred_ab_orig = F.interpolate(pred_ab_resized, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    pred_ab_np = pred_ab_orig.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # Reconstruct RGB at original resolution
    recon_rgb = lab_to_rgb_numpy(L_norm, pred_ab_np)
    gray_input = L_orig / 100.0

    return recon_rgb, gray_input, infer_sec


def main():
    parser = argparse.ArgumentParser(description="Standalone Colorization Inference Tool")
    parser.add_argument("--input", type=str, required=True, help="Path to input image or image folder")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--model_type", type=str, default="v2", choices=["v1", "v2"], help="Model architecture")
    parser.add_argument("--upsample_mode", type=str, default="bilinear", choices=["bilinear", "pixelshuffle"], help="V2 decoder upsampling mode")
    parser.add_argument("--output_dir", type=str, default="inference_outputs", help="Directory to save outputs")
    parser.add_argument("--save_comparison", action="store_true", help="Save side-by-side diagnostic comparison")
    parser.add_argument("--image_size", type=int, default=256, help="Inference resolution")
    args = parser.parse_args()

    device = get_device()
    print(f"[Inference] Initializing on device: {device}")

    # Build model
    if args.model_type == "v2":
        generator = build_v2_generator(
            unfreeze_from="layer3",
            use_attention=True,
            pretrained=False,
            upsample_mode=args.upsample_mode,
        )
    else:
        generator = build_v1_generator(pretrained=False)

    print(f"[Inference] Loading weights from: {args.ckpt}")
    load_checkpoint(args.ckpt, generator=generator, device=device)
    generator.to(device)
    generator.eval()

    # Find images
    in_path = Path(args.input)
    if in_path.is_file():
        image_paths = [in_path]
    elif in_path.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_paths = sorted([p for p in in_path.iterdir() if p.suffix.lower() in exts])
    else:
        raise FileNotFoundError(f"Input path not found: {args.input}")

    if len(image_paths) == 0:
        print("[Inference] No images found to process.")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Inference] Processing {len(image_paths)} images -> saving to {out_dir.resolve()}\n")

    for idx, img_p in enumerate(image_paths):
        color_rgb, gray_img, infer_sec = colorize_single_image(
            str(img_p), generator, device, image_size=args.image_size
        )

        out_rgb_path = out_dir / f"{img_p.stem}_colorized.png"
        color_uint8 = np.clip(color_rgb * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(color_uint8).save(out_rgb_path)

        if args.save_comparison:
            orig_rgb = np.asarray(Image.open(img_p).convert("RGB")).astype(np.float32) / 255.0
            comp_path = out_dir / f"{img_p.stem}_comparison.png"
            plot_image_colorization_comparison(
                gray_img=gray_img,
                pred_rgb=color_rgb,
                real_rgb=orig_rgb,
                save_path=comp_path,
                title=f"Colorization: {img_p.name} ({infer_sec*1000:.1f}ms)",
            )

        print(f"  [{idx+1}/{len(image_paths)}] {img_p.name} -> {out_rgb_path.name} ({infer_sec*1000:.1f}ms)")

    print(f"\n[Completed] Inference finished successfully!")


if __name__ == "__main__":
    main()
