"""Unified Master Script for Deep Learning Image Colorization Research.

COCO 2017 CIELAB Colorization System:
- Historical V1 Evaluation & Discriminator Diagnostics
- Controlled Ablation Studies (Exp B, C0, C, D, E, E_L4, E_Chroma)
- SOTA DDColor (ICCV 2023) Pretrained Benchmarking
- Production-Grade Standalone Image Colorization Inference
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from configs.default_config import EXPERIMENT_REGISTRY, DEFAULT_CONFIG
from src.datasets.coco_dataset import ColorizationDataset
from src.datasets.splits import (
    list_jpg_paths,
    create_disjoint_splits,
    save_split_manifests,
    load_manifest_paths,
    assert_no_test_leakage,
    resolve_research_manifests,
)
from src.models.v1_generator import build_v1_generator
from src.models.v2_generator import build_v2_generator
from src.models.v1_discriminator import build_v1_discriminator
from src.models.v2_discriminator import build_v2_discriminator
from src.models.ddcolor_wrapper import DDCOLOR_METADATA, DIFFUSION_EXPLORATORY_METADATA
from src.losses.chrominance_losses import build_chrominance_loss, ColorfulnessLoss
from src.losses.perceptual_losses import build_perceptual_loss
from src.losses.adversarial_losses import build_adversarial_loss
from src.training.optimizers import build_optimizers_and_schedulers
from src.training.trainer import ColorizationTrainer, train_step
from src.training.checkpoints import save_checkpoint, load_checkpoint, assert_not_v1_path
from src.evaluation.metrics import evaluate_model_comprehensive
from src.evaluation.clean_fid_wrapper import compute_verified_clean_fid
from src.evaluation.discriminator_diagnostics import run_discriminator_diagnostics
from src.evaluation.visualizer import plot_image_colorization_comparison
from src.utils.seed import set_seed, worker_init_fn
from src.utils.hardware import get_device, memory_summary
from src.utils.color_conversions import lab_to_rgb_numpy, lab_to_rgb_torch


def mode_eval_v1(args, device):
    print(f"\n[Mode: Eval V1] Evaluating '{args.model_label}' on {args.data_dir}")
    image_paths = list_jpg_paths(args.data_dir)
    if len(image_paths) == 0:
        print(f"[Error] No images found in {args.data_dir}")
        return

    dataset = ColorizationDataset(image_paths, training=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size or 4, shuffle=False)

    if args.ckpt:
        print(f"Loading checkpoint: {args.ckpt}")
        generator = build_v1_generator(pretrained=False)
        load_checkpoint(args.ckpt, generator=generator, device=device)
        generator.to(device).eval()
        predict_fn = lambda L: generator(L)
    else:
        print("Evaluating Grayscale baseline (a=0, b=0)")
        predict_fn = lambda L: torch.zeros(L.size(0), 2, L.size(2), L.size(3), device=L.device)

    results = evaluate_model_comprehensive(
        predict_ab_fn=predict_fn,
        dataloader=dataloader,
        device=device,
        label=args.model_label,
        split_name=args.split_name,
        compute_lpips=False,
        max_batches=args.max_batches,
    )

    out_p = Path(args.output_json or "reports/v1_eval_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Evaluation Report: {args.model_label}]")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:26s}: {v:.4f}")
        else:
            print(f"  {k:26s}: {v}")
    print(f"Saved: {out_p.resolve()}\n")


def mode_diag_v1(args, device):
    print(f"\n[Mode: Diag V1] Running Discriminator Diagnostics on {args.data_dir}")
    image_paths = list_jpg_paths(args.data_dir)
    if len(image_paths) == 0:
        print(f"[Error] No images found in {args.data_dir}")
        return

    dataset = ColorizationDataset(image_paths, training=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size or 4, shuffle=False)

    generator = build_v1_generator(pretrained=True)
    discriminator = build_v1_discriminator()

    ckpt_g = args.ckpt_g or args.ckpt
    ckpt_d = args.ckpt_d

    provenance = {
        "generator_checkpoint": str(ckpt_g) if ckpt_g else "none (initialized weights)",
        "discriminator_checkpoint": str(ckpt_d) if ckpt_d else "none (initialized weights)",
        "generator_loaded": False,
        "discriminator_loaded": False,
    }

    if ckpt_g:
        p_g = Path(ckpt_g)
        if not p_g.exists():
            raise FileNotFoundError(f"Requested generator checkpoint not found: {ckpt_g}")
        print(f"[Diagnostic] Loading generator checkpoint from {ckpt_g}")
        load_checkpoint(ckpt_g, generator=generator, device=device)
        provenance["generator_loaded"] = True

    if ckpt_d:
        p_d = Path(ckpt_d)
        if not p_d.exists():
            raise FileNotFoundError(f"Requested discriminator checkpoint not found: {ckpt_d}")
        print(f"[Diagnostic] Loading discriminator checkpoint from {ckpt_d}")
        # Keep generator=None so D checkpoint never overwrites generator weights.
        meta_d = load_checkpoint(ckpt_d, generator=None, discriminator=discriminator, device=device)
        d_keys = {"discriminator_state_dict", "model_D_state_dict"}
        if not any(k in meta_d for k in d_keys) and not any("discriminator" in k for k in meta_d.keys()):
            raise KeyError(
                f"Requested discriminator checkpoint '{ckpt_d}' does NOT contain discriminator weights!\n"
                f"Found keys: {list(meta_d.keys())}.\n"
                "Refusing silent fallback to random initialization."
            )
        provenance["discriminator_loaded"] = True
    else:
        print("[Diagnostic] Note: No discriminator checkpoint provided. Running with initialized discriminator weights.")

    generator.to(device)
    discriminator.to(device)

    results = run_discriminator_diagnostics(
        generator=generator,
        discriminator=discriminator,
        dataloader=dataloader,
        device=device,
        max_batches=args.max_batches or 10,
        provenance=provenance,
    )

    out_p = Path(args.output_json or "reports/v1_discriminator_diagnostic.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n[V1 Discriminator Diagnostic Results]")
    for k, v in results.items():
        print(f"  {k:26s}: {v}")
    print(f"Saved: {out_p.resolve()}\n")


def mode_train(args, device):
    cfg = EXPERIMENT_REGISTRY.get(args.exp_id)
    if cfg is None:
        raise ValueError(f"Unknown exp_id: {args.exp_id}. Choose from: {list(EXPERIMENT_REGISTRY.keys())}")

    print(f"\n[Mode: Train] Experiment: {cfg.exp_id} ({cfg.name})")
    exp_out_dir = Path(args.output_dir or "checkpoints") / cfg.exp_id
    assert_not_v1_path(exp_out_dir)
    exp_out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run and not args.train_manifest and not Path("configs/splits/v2_train_split.txt").exists():
        print(f"[Smoke Test] Running dry-run smoke test on verification samples: {args.data_dir}")
        image_paths = list_jpg_paths(args.data_dir)
        if len(image_paths) == 0:
            raise FileNotFoundError(f"No sample images found in {args.data_dir}")
        train_paths = image_paths[:2]
        val_paths = image_paths[2:4] if len(image_paths) >= 4 else image_paths[:2]
    else:
        train_paths, val_paths, test_paths = resolve_research_manifests(
            train_manifest_arg=args.train_manifest,
            val_manifest_arg=args.val_manifest,
            test_manifest_arg=args.test_manifest,
        )
        print(f"[Manifest] Training set:   {len(train_paths):,} images")
        print(f"[Manifest] Validation set: {len(val_paths):,} images")
        if test_paths:
            print(f"[Manifest] Test set (untouched): {len(test_paths):,} images")

    train_dataset = ColorizationDataset(train_paths, training=True, image_size=cfg.image_size)
    val_dataset = ColorizationDataset(val_paths, training=False, image_size=cfg.image_size)

    nw = args.num_workers if getattr(args, "num_workers", None) is not None else (2 if device.type == "cuda" else 0)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size or cfg.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        worker_init_fn=worker_init_fn if nw > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size or cfg.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )

    if "v2" in cfg.architecture.lower() or cfg.use_attention or cfg.unfreeze_from != "none":
        generator = build_v2_generator(
            unfreeze_from=cfg.unfreeze_from,
            use_attention=cfg.use_attention,
            pretrained=True,
            upsample_mode=cfg.upsample_mode,
        )
    else:
        generator = build_v1_generator(pretrained=True)

    discriminator = None
    if cfg.discriminator_type == "SpectralPatchGAN_NoBN":
        discriminator = build_v2_discriminator()
    elif cfg.discriminator_type == "PatchGAN_BatchNorm":
        discriminator = build_v1_discriminator()

    criterion_chrom = build_chrominance_loss(loss_type=cfg.loss_chrom, chroma_alpha=cfg.chroma_alpha)
    perceptual_fn = build_perceptual_loss(perceptual_type=cfg.perceptual_type, pretrained=True)
    adversarial_loss = build_adversarial_loss(loss_type=cfg.adversarial_loss_type) if cfg.adversarial_loss_type else None
    colorfulness_fn = ColorfulnessLoss() if cfg.lambda_colorfulness > 0.0 else None

    exp_dict = {
        "lr_g": args.lr_g or cfg.lr_g,
        "lr_d": cfg.lr_d,
        "encoder_lr_mult": cfg.encoder_lr_mult,
        "epochs": args.epochs or cfg.epochs,
        "lambda_l1": cfg.lambda_l1,
        "lambda_perceptual": cfg.lambda_perceptual,
        "lambda_gan": cfg.lambda_gan,
        "lambda_colorfulness": cfg.lambda_colorfulness,
        "gan_warmup_epochs": cfg.gan_warmup_epochs,
        "upsample_mode": cfg.upsample_mode,
        "grad_clip_norm": cfg.grad_clip_norm,
        "use_amp": cfg.use_amp,
        "exp_id": cfg.exp_id,
    }
    opt_g, opt_d, sched_g, sched_d = build_optimizers_and_schedulers(generator, discriminator, exp_dict)

    trainer = ColorizationTrainer(
        generator=generator,
        discriminator=discriminator,
        optimizer_g=opt_g,
        optimizer_d=opt_d,
        scheduler_g=sched_g,
        scheduler_d=sched_d,
        criterion_chrom=criterion_chrom,
        perceptual_fn=perceptual_fn,
        adversarial_loss=adversarial_loss,
        config=exp_dict,
        device=device,
        save_dir=str(exp_out_dir),
        colorfulness_fn=colorfulness_fn,
    )

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        print(f"[Resume] Restoring full checkpoint state from {args.resume_ckpt}")
        trainer.load_state(args.resume_ckpt, restore_rng=True, expected_exp_id=cfg.exp_id)
        print(f"[Resume] Resumed successfully. Next epoch: {trainer.start_epoch}")

    if args.dry_run:
        print("[Smoke Test] Executing single-batch dry-run verification...")
        sample = next(iter(train_loader))
        step_res = train_step(
            L=sample["L"],
            ab=sample["ab"],
            generator=trainer.generator,
            discriminator=trainer.discriminator,
            optimizer_g=trainer.optimizer_g,
            optimizer_d=trainer.optimizer_d,
            scaler_g=trainer.scaler_g,
            scaler_d=trainer.scaler_d,
            criterion_chrom=trainer.criterion_chrom,
            perceptual_fn=trainer.perceptual_fn,
            adversarial_loss=trainer.adversarial_loss,
            exp_cfg=exp_dict,
            device=device,
            step_idx=0,
            colorfulness_fn=trainer.colorfulness_fn,
            epoch=1,
        )
        print("  Dry-run step metrics:", step_res)
        trainer.save_state(1, exp_out_dir / "smoke_ckpt.pth")
        print("[Smoke Test PASSED]\n")
        return

    epochs_to_run = args.epochs or cfg.epochs
    for epoch in range(trainer.start_epoch, epochs_to_run + 1):
        train_m = trainer.train_epoch(train_loader, epoch=epoch)
        sched_g.step()
        if sched_d:
            sched_d.step()

        val_m = evaluate_model_comprehensive(
            predict_ab_fn=lambda L: generator(L),
            dataloader=val_loader,
            device=device,
            label=f"{cfg.exp_id}_Ep{epoch}",
            split_name="validation",
            compute_lpips=False,
            max_batches=args.val_max_batches,
        )

        epoch_record = {
            "epoch": epoch,
            **train_m,
            "val_psnr": val_m["psnr_rgb"],
            "val_ssim": val_m["ssim_rgb"],
            "val_mae": val_m["chrominance_mae"],
            "val_delta_e": val_m["delta_e_2000"],
        }
        trainer.history.append(epoch_record)

        print(f"Epoch [{epoch:02d}/{epochs_to_run:02d}] Loss_G: {train_m['loss_g']:.4f} | Val PSNR: {val_m['psnr_rgb']:.2f} dB | Val MAE: {val_m['chrominance_mae']:.4f}")

        # Update best state before saving latest.pth so resume keeps consistent metadata.
        is_improved = val_m["chrominance_mae"] < trainer.best_metric
        if is_improved:
            trainer.best_metric = val_m["chrominance_mae"]
            trainer.best_epoch = epoch

        trainer.save_state(epoch, exp_out_dir / "latest.pth", val_metrics=val_m)

        if is_improved:
            trainer.save_state(epoch, exp_out_dir / "best_generator.pth", is_best=True, val_metrics=val_m)

    with open(exp_out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.history, f, indent=2)
    print(f"\n[Completed] Experiment {cfg.exp_id} finished successfully. Artifacts saved in {exp_out_dir}")


def mode_infer(args, device):
    print(f"\n[Mode: Infer] Processing '{args.input}' with checkpoint '{args.ckpt}'")
    if args.model_type == "v2":
        generator = build_v2_generator(unfreeze_from="layer3", use_attention=True, pretrained=False)
    else:
        generator = build_v1_generator(pretrained=False)

    load_checkpoint(args.ckpt, generator=generator, device=device)
    generator.to(device).eval()

    in_p = Path(args.input)
    image_paths = [in_p] if in_p.is_file() else list_jpg_paths(in_p)
    out_dir = Path(args.output_dir or "inference_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    from skimage.color import rgb2lab
    for idx, p in enumerate(image_paths):
        orig_img = Image.open(p).convert("RGB")
        orig_w, orig_h = orig_img.size
        orig_np = np.asarray(orig_img).astype(np.float32) / 255.0

        lab_orig = rgb2lab(orig_np).astype(np.float32)
        L_orig = lab_orig[:, :, 0]
        L_norm = (L_orig / 50.0) - 1.0

        L_tensor = torch.from_numpy(L_norm).unsqueeze(0).unsqueeze(0).float()
        L_resized = torch.nn.functional.interpolate(L_tensor, size=(256, 256), mode="bilinear", align_corners=False).to(device)

        with torch.no_grad():
            pred_ab = generator(L_resized)

        pred_ab_orig = torch.nn.functional.interpolate(pred_ab, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        pred_ab_np = pred_ab_orig.squeeze(0).permute(1, 2, 0).cpu().numpy()

        recon_rgb = lab_to_rgb_numpy(L_norm, pred_ab_np)
        color_uint8 = np.clip(recon_rgb * 255.0, 0, 255).astype(np.uint8)

        out_path = out_dir / f"{p.stem}_colorized.png"
        Image.fromarray(color_uint8).save(out_path)
        print(f"  [{idx+1}/{len(image_paths)}] Saved: {out_path.name}")

        if args.save_comparison:
            comp_path = out_dir / f"{p.stem}_comparison.png"
            plot_image_colorization_comparison(
                gray_img=L_orig / 100.0,
                pred_rgb=recon_rgb,
                real_rgb=orig_np,
                save_path=comp_path,
                title=f"Colorized: {p.name}",
            )


def mode_eval(args, device):
    """Evaluate a trained experiment checkpoint (or exp_A_grayscale) on a test/val manifest."""
    cfg = EXPERIMENT_REGISTRY.get(args.exp_id)
    if cfg is None:
        raise ValueError(f"Unknown exp_id: {args.exp_id}. Choose from: {list(EXPERIMENT_REGISTRY.keys())}")

    is_grayscale = cfg.exp_id == "exp_A_grayscale"
    ckpt_path = args.ckpt_g or args.ckpt
    if not is_grayscale:
        if not ckpt_path:
            raise ValueError("Evaluation mode requires --ckpt_g (or --ckpt) pointing to a valid generator checkpoint.")
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    manifest_path = args.test_manifest or args.val_manifest
    if manifest_path:
        image_paths = load_manifest_paths(manifest_path)
        split_label = "held_out_test" if args.test_manifest else "validation"
    else:
        image_paths = list_jpg_paths(args.data_dir)
        split_label = args.split_name

    if len(image_paths) == 0:
        raise ValueError("No evaluation images found for mode_eval.")

    print(f"\n[Mode: Eval] Evaluating '{cfg.exp_id}' on {len(image_paths):,} images ({split_label})")
    nw = args.num_workers if getattr(args, "num_workers", None) is not None else (2 if device.type == "cuda" else 0)
    dataset = ColorizationDataset(image_paths, training=False, image_size=cfg.image_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size or cfg.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
    )

    if is_grayscale:
        predict_fn = lambda L: torch.zeros(L.size(0), 2, L.size(2), L.size(3), device=L.device)
    else:
        if "v2" in cfg.architecture.lower() or cfg.use_attention or cfg.unfreeze_from != "none":
            generator = build_v2_generator(
                unfreeze_from=cfg.unfreeze_from,
                use_attention=cfg.use_attention,
                pretrained=False,
                upsample_mode=cfg.upsample_mode,
            )
        else:
            generator = build_v1_generator(pretrained=False)

        load_checkpoint(ckpt_path, generator=generator, device=device)
        generator.to(device).eval()
        predict_fn = lambda L: generator(L)

    lpips_model = None
    if args.compute_lpips:
        try:
            import lpips as lpips_lib
            lpips_model = lpips_lib.LPIPS(net="alex").to(device).eval()
        except Exception as e:
            print(f"[Eval] LPIPS skipped ({e})")

    results = evaluate_model_comprehensive(
        predict_ab_fn=predict_fn,
        dataloader=dataloader,
        device=device,
        label=args.model_label if args.model_label != "Model" else cfg.exp_id,
        split_name=split_label,
        compute_lpips=lpips_model is not None,
        lpips_model=lpips_model,
        max_batches=args.max_batches,
    )

    if args.compute_fid:
        real_imgs: list[np.ndarray] = []
        pred_imgs: list[np.ndarray] = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if args.max_batches is not None and batch_idx >= args.max_batches:
                    break
                L = batch["L"].to(device)
                ab = batch["ab"].to(device)
                pred_ab = predict_fn(L)
                real_rgb = lab_to_rgb_torch(L.float(), ab.float()).permute(0, 2, 3, 1).cpu().numpy()
                pred_rgb = lab_to_rgb_torch(L.float(), pred_ab.float()).permute(0, 2, 3, 1).cpu().numpy()
                real_imgs.extend(list(real_rgb))
                pred_imgs.extend(list(pred_rgb))

        fid_score, fid_status = compute_verified_clean_fid(
            real_images=real_imgs,
            pred_images=pred_imgs,
            num_samples=len(real_imgs),
            min_samples=DEFAULT_CONFIG.get("min_fid_samples", 2048),
            device=str(device),
        )
        results["clean_fid"] = fid_score
        results["clean_fid_status"] = fid_status

    results["checkpoint_path"] = str(ckpt_path) if ckpt_path else "none (grayscale baseline)"
    out_p = Path(args.output_json or f"reports/{cfg.exp_id}_eval_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[Mode: Eval] Saved evaluation report to {out_p.resolve()}")
    return results


def mode_benchmark_ddcolor(args):
    print("\n[Benchmark Audit: DDColor (ICCV 2023)]")
    for k, v in DDCOLOR_METADATA.items():
        print(f"  {k}: {v}")
    print("\n[Exploratory Diffusion Scope]")
    for k, v in DIFFUSION_EXPLORATORY_METADATA.items():
        print(f"  {k}: {v}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Master Deep Learning Image Colorization System (COCO CIELAB)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["eval_v1", "diag_v1", "train", "eval", "infer", "benchmark_ddcolor", "smoke_test"],
        help="Execution mode",
    )
    parser.add_argument("--data_dir", type=str, default="tests/samples")
    parser.add_argument("--train_manifest", type=str, default=None, help="Explicit path to train manifest (.txt or .json)")
    parser.add_argument("--val_manifest", type=str, default=None, help="Explicit path to val manifest (.txt or .json)")
    parser.add_argument("--test_manifest", type=str, default=None, help="Path to test manifest (verified disjoint, never used in train)")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--ckpt_g", type=str, default=None, help="Explicit path to generator checkpoint")
    parser.add_argument("--ckpt_d", type=str, default=None, help="Explicit path to discriminator checkpoint")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--model_label", type=str, default="Model")
    parser.add_argument("--split_name", type=str, default="historical_v1_val")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--exp_id", type=str, default="exp_E_v2_full")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader workers (auto: 2 on CUDA, 0 on CPU)")
    parser.add_argument("--lr_g", type=float, default=None)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--val_max_batches", type=int, default=None, help="Limit validation batches per epoch (None = full val)")
    parser.add_argument("--compute_fid", action="store_true", help="Compute guarded Clean-FID in eval mode")
    parser.add_argument("--compute_lpips", action="store_true", help="Compute AlexNet LPIPS in eval mode")
    parser.add_argument("--input", type=str, default="tests/samples/000000039769.jpg")
    parser.add_argument("--model_type", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--save_comparison", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"[Master] Running mode '{args.mode}' on device '{device}'")

    if args.mode == "eval_v1":
        mode_eval_v1(args, device)
    elif args.mode == "diag_v1":
        mode_diag_v1(args, device)
    elif args.mode in ("train", "smoke_test"):
        if args.mode == "smoke_test":
            args.dry_run = True
        mode_train(args, device)
    elif args.mode == "eval":
        mode_eval(args, device)
    elif args.mode == "infer":
        mode_infer(args, device)
    elif args.mode == "benchmark_ddcolor":
        mode_benchmark_ddcolor(args)


if __name__ == "__main__":
    main()
