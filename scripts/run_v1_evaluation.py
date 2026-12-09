"""Script to run comprehensive evaluation for V1 or Grayscale Baseline."""

import argparse
import json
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
from src.training.checkpoints import load_checkpoint
from src.evaluation.metrics import evaluate_model_comprehensive
from src.utils.hardware import get_device


def main():
    parser = argparse.ArgumentParser(description="Evaluate V1 or Grayscale Baseline")
    parser.add_argument("--data_dir", type=str, default="tests/samples", help="Path to evaluation images")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Path to generator checkpoint (None for Grayscale)")
    parser.add_argument("--model_label", type=str, default="Model_Eval", help="Label for evaluation output")
    parser.add_argument("--split_name", type=str, default="historical_v1_val", help="Split name")
    parser.add_argument("--output_json", type=str, default="reports/evaluation_results.json")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--no_lpips", action="store_true", help="Disable LPIPS calculation")
    args = parser.parse_args()

    device = get_device()
    print(f"[Eval] Evaluating '{args.model_label}' on split '{args.split_name}' using device {device}")

    image_paths = list_jpg_paths(args.data_dir)
    if len(image_paths) == 0:
        print(f"[Error] No images found in {args.data_dir}")
        return

    dataset = ColorizationDataset(image_paths, training=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    if args.ckpt_path:
        generator = build_v1_generator(pretrained=True)
        load_checkpoint(args.ckpt_path, generator=generator, device=device)
        generator.to(device)
        generator.eval()

        def predict_fn(L):
            return generator(L)
    else:
        print("[Eval] Running Grayscale baseline (a=0, b=0)")
        def predict_fn(L):
            return torch.zeros(L.size(0), 2, L.size(2), L.size(3), device=L.device)

    lpips_model = None
    if not args.no_lpips:
        try:
            import lpips
            lpips_model = lpips.LPIPS(net="alex").to(device)
            lpips_model.eval()
            for p in lpips_model.parameters():
                p.requires_grad = False
        except Exception as e:
            print(f"[Warning] LPIPS unavailable: {e}")

    results = evaluate_model_comprehensive(
        predict_ab_fn=predict_fn,
        dataloader=dataloader,
        device=device,
        label=args.model_label,
        split_name=args.split_name,
        compute_lpips=lpips_model is not None,
        lpips_model=lpips_model,
        max_batches=args.max_batches,
    )

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 50)
    print(f" EVALUATION REPORT: {args.model_label}")
    print("=" * 50)
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:25s}: {v:.4f}")
        else:
            print(f"  {k:25s}: {v}")
    print("=" * 50)
    print(f"Results saved to: {out_p.resolve()}")


if __name__ == "__main__":
    main()
