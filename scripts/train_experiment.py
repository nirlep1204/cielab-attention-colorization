"""CLI runner for training controlled image colorization ablation experiments."""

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
from src.losses.chrominance_losses import build_chrominance_loss, ColorfulnessLoss
from src.losses.perceptual_losses import build_perceptual_loss
from src.losses.adversarial_losses import build_adversarial_loss
from src.training.optimizers import build_optimizers_and_schedulers
from src.training.trainer import ColorizationTrainer, train_step, _make_grad_scaler
from src.training.checkpoints import save_checkpoint, load_checkpoint, assert_not_v1_path
from src.evaluation.metrics import evaluate_model_comprehensive
from src.utils.seed import set_seed, worker_init_fn
from src.utils.hardware import get_device, memory_summary


def main():
    parser = argparse.ArgumentParser(description="Train Colorization Experiment")
    parser.add_argument(
        "--exp_id",
        type=str,
        default="exp_B_l1_only",
        choices=list(EXPERIMENT_REGISTRY.keys()),
        help="Experiment ID to execute",
    )
    parser.add_argument("--data_dir", type=str, default="tests/samples", help="Path to training image directory")
    parser.add_argument("--val_data_dir", type=str, default=None, help="Path to validation image directory")
    parser.add_argument("--train_manifest", type=str, default=None, help="Explicit path to train manifest (.txt or .json)")
    parser.add_argument("--val_manifest", type=str, default=None, help="Explicit path to val manifest (.txt or .json)")
    parser.add_argument("--test_manifest", type=str, default=None, help="Path to test manifest (verified disjoint, never used in train)")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr_g", type=float, default=None, help="Override generator learning rate")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--val_max_batches", type=int, default=None, help="Limit validation batches per epoch (None = full val)")
    parser.add_argument("--dry_run", action="store_true", help="Run 1 batch sanity smoke test then exit")
    args = parser.parse_args()

    cfg = EXPERIMENT_REGISTRY[args.exp_id]
    set_seed(cfg.seed)
    device = get_device()
    print(f"\n[Experiment] Initializing '{cfg.exp_id}' ({cfg.name}) on device {device}")
    print(f"[Hardware] {memory_summary()}")

    # Setup directories
    exp_out_dir = Path(args.output_dir) / cfg.exp_id
    assert_not_v1_path(exp_out_dir)
    exp_out_dir.mkdir(parents=True, exist_ok=True)

    # Enforce research manifest usage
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

    bs = args.batch_size or cfg.batch_size
    train_dataset = ColorizationDataset(train_paths, training=True, image_size=cfg.image_size)
    val_dataset = ColorizationDataset(val_paths, training=False, image_size=cfg.image_size)

    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False)
    print(f"[Data] Training set: {len(train_dataset)} images | Validation set: {len(val_dataset)} images")

    # Build Generator
    if "v2" in cfg.architecture.lower() or cfg.use_attention or cfg.unfreeze_from != "none":
        print(f"[Model] Building V2 Generator (unfreeze={cfg.unfreeze_from}, attention={cfg.use_attention}, upsample={cfg.upsample_mode})")
        generator = build_v2_generator(
            unfreeze_from=cfg.unfreeze_from,
            use_attention=cfg.use_attention,
            pretrained=True,
            upsample_mode=cfg.upsample_mode,
        )
    else:
        print("[Model] Building V1 Architecture Generator (ResNet50 frozen encoder + U-Net decoder)")
        generator = build_v1_generator(pretrained=True)

    # Build Discriminator
    discriminator = None
    if cfg.discriminator_type == "SpectralPatchGAN_NoBN":
        print("[Model] Building Spectral Normalization PatchGAN Discriminator (No BatchNorm)")
        discriminator = build_v2_discriminator()
    elif cfg.discriminator_type == "PatchGAN_BatchNorm":
        print("[Model] Building Standard PatchGAN Discriminator with BatchNorm")
        discriminator = build_v1_discriminator()

    # Build Losses
    criterion_chrom = build_chrominance_loss(loss_type=cfg.loss_chrom, chroma_alpha=cfg.chroma_alpha)
    perceptual_fn = build_perceptual_loss(perceptual_type=cfg.perceptual_type, pretrained=True)
    adversarial_loss = build_adversarial_loss(loss_type=cfg.adversarial_loss_type) if cfg.adversarial_loss_type else None
    colorfulness_fn = ColorfulnessLoss() if cfg.lambda_colorfulness > 0.0 else None

    # Build Optimizers & Schedulers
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

    # Full training loop trainer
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

    # Handle resume
    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        print(f"[Resume] Loading full checkpoint state from {args.resume_ckpt}")
        trainer.load_state(args.resume_ckpt, restore_rng=True, expected_exp_id=cfg.exp_id)
        print(f"[Resume] Resumed from epoch {trainer.start_epoch - 1}. Next epoch: {trainer.start_epoch}")

    # Dry-run smoke test mode
    if args.dry_run:
        print("\n" + "=" * 50)
        print(" EXECUTING DRY-RUN SMOKE TEST (1 BATCH)")
        print("=" * 50)
        generator.to(device)
        if discriminator:
            discriminator.to(device)
        sample_batch = next(iter(train_loader))
        use_amp = cfg.use_amp and device.type == "cuda"
        scaler_g = _make_grad_scaler(enabled=use_amp)
        scaler_d = _make_grad_scaler(enabled=use_amp)

        step_res = train_step(
            L=sample_batch["L"],
            ab=sample_batch["ab"],
            generator=generator,
            discriminator=discriminator,
            optimizer_g=opt_g,
            optimizer_d=opt_d,
            scaler_g=scaler_g,
            scaler_d=scaler_d,
            criterion_chrom=criterion_chrom,
            perceptual_fn=perceptual_fn,
            adversarial_loss=adversarial_loss,
            exp_cfg=exp_dict,
            device=device,
            step_idx=0,
            colorfulness_fn=colorfulness_fn,
            epoch=1,
        )
        print("  Step metrics:")
        for k, v in step_res.items():
            print(f"    {k:20s}: {v:.4f}")

        # Test checkpoint saving
        smoke_ckpt_path = exp_out_dir / "smoke_test_ckpt.pth"
        trainer.save_state(1, smoke_ckpt_path)
        print(f"  Saved test checkpoint to: {smoke_ckpt_path}")

        print("=" * 50)
        print(" [PASSED] Dry-run smoke test verified successfully!")
        return

    epochs_to_run = args.epochs or cfg.epochs
    print(f"\n[Training] Starting {epochs_to_run} epochs...")
    for epoch in range(trainer.start_epoch, epochs_to_run + 1):
        train_metrics = trainer.train_epoch(train_loader, epoch=epoch)
        sched_g.step()
        if sched_d:
            sched_d.step()

        # Validation
        generator.eval()
        val_metrics = evaluate_model_comprehensive(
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
            **train_metrics,
            "val_psnr": val_metrics["psnr_rgb"],
            "val_ssim": val_metrics["ssim_rgb"],
            "val_mae": val_metrics["chrominance_mae"],
            "val_delta_e": val_metrics["delta_e_2000"],
        }
        trainer.history.append(epoch_record)

        print(
            f"Epoch [{epoch:02d}/{epochs_to_run:02d}] "
            f"Loss_G: {train_metrics['loss_g']:.4f} | "
            f"Val PSNR: {val_metrics['psnr_rgb']:.2f} dB | "
            f"Val SSIM: {val_metrics['ssim_rgb']:.4f} | "
            f"Val MAE: {val_metrics['chrominance_mae']:.4f}"
        )

        # Correct checkpoint ordering: evaluate -> update best metric & epoch -> save latest.pth -> save best_generator.pth
        is_improved = val_metrics["chrominance_mae"] < trainer.best_metric
        if is_improved:
            trainer.best_metric = val_metrics["chrominance_mae"]
            trainer.best_epoch = epoch

        # Save latest checkpoint with up-to-date best_metric and best_epoch
        trainer.save_state(epoch, exp_out_dir / "latest.pth", val_metrics=val_metrics)

        # Save best checkpoint if this epoch improved
        if is_improved:
            trainer.save_state(epoch, exp_out_dir / "best_generator.pth", is_best=True, val_metrics=val_metrics)

    with open(exp_out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.history, f, indent=2)

    print(f"\n[Completed] Experiment {cfg.exp_id} finished successfully. Artifacts saved in {exp_out_dir}")


if __name__ == "__main__":
    main()
