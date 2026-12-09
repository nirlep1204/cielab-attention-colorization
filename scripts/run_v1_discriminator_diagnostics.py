"""Script to execute read-only V1 Discriminator Diagnostics."""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.datasets.coco_dataset import ColorizationDataset
from src.datasets.splits import list_jpg_paths
from src.models.v1_generator import build_v1_generator
from src.models.v1_discriminator import build_v1_discriminator
from src.training.checkpoints import load_checkpoint
from src.evaluation.discriminator_diagnostics import run_discriminator_diagnostics
from src.utils.hardware import get_device


def main():
    parser = argparse.ArgumentParser(description="Run V1 Discriminator Diagnostic Report")
    parser.add_argument("--data_dir", type=str, default="tests/samples", help="Path to image directory")
    parser.add_argument("--ckpt_g", type=str, default=None, help="Path to V1 generator checkpoint")
    parser.add_argument("--ckpt_d", type=str, default=None, help="Path to V1 discriminator/full checkpoint")
    parser.add_argument("--output_json", type=str, default="reports/v1_discriminator_diagnostic.json")
    parser.add_argument("--max_batches", type=int, default=10)
    args = parser.parse_args()

    device = get_device()
    print(f"[Diagnostic] Initializing on device: {device}")

    image_paths = list_jpg_paths(args.data_dir)
    if len(image_paths) == 0:
        print(f"[Error] No images found in {args.data_dir}")
        return

    dataset = ColorizationDataset(image_paths, training=False)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)

    generator = build_v1_generator(pretrained=True)
    discriminator = build_v1_discriminator()

    provenance = {
        "generator_checkpoint": str(args.ckpt_g) if args.ckpt_g else "none (initialized weights)",
        "discriminator_checkpoint": str(args.ckpt_d) if args.ckpt_d else "none (initialized weights)",
        "generator_loaded": False,
        "discriminator_loaded": False,
    }

    if args.ckpt_g:
        p_g = Path(args.ckpt_g)
        if not p_g.exists():
            raise FileNotFoundError(f"Requested generator checkpoint not found: {args.ckpt_g}")
        print(f"[Diagnostic] Loading generator checkpoint from {args.ckpt_g}")
        meta_g = load_checkpoint(args.ckpt_g, generator=generator, device=device)
        provenance["generator_loaded"] = True

    if args.ckpt_d:
        p_d = Path(args.ckpt_d)
        if not p_d.exists():
            raise FileNotFoundError(f"Requested discriminator checkpoint not found: {args.ckpt_d}")
        print(f"[Diagnostic] Loading discriminator checkpoint from {args.ckpt_d}")
        # Strictly isolate discriminator loading: generator=None prevents overwriting generator weights
        meta_d = load_checkpoint(args.ckpt_d, generator=None, discriminator=discriminator, device=device)
        d_keys = {"discriminator_state_dict", "model_D_state_dict"}
        if not any(k in meta_d for k in d_keys) and not any("discriminator" in k for k in meta_d.keys()):
            raise KeyError(
                f"Requested discriminator checkpoint '{args.ckpt_d}' does NOT contain discriminator weights!\n"
                f"Found keys: {list(meta_d.keys())}.\n"
                "Refusing silent fallback to random initialization."
            )
        provenance["discriminator_loaded"] = True
    else:
        print("[Diagnostic] Note: No discriminator checkpoint requested (--ckpt_d). Running diagnostic with initialized weights.")

    generator.to(device)
    discriminator.to(device)

    results = run_discriminator_diagnostics(
        generator=generator,
        discriminator=discriminator,
        dataloader=dataloader,
        device=device,
        max_batches=args.max_batches,
        provenance=provenance,
    )

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 50)
    print(" V1 DISCRIMINATOR DIAGNOSTIC REPORT")
    print("=" * 50)
    for k, v in results.items():
        print(f"  {k:28s}: {v}")
    print("=" * 50)
    print(f"Report saved to: {out_p.resolve()}")


if __name__ == "__main__":
    main()
