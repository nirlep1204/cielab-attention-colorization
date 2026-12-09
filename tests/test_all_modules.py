"""Automated Unit & Integration Test Suite for Deep Learning Image Colorization."""

import json
import os
import sys
import unittest
import unittest.mock
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.color_conversions import lab_to_rgb_torch, lab_to_rgb_numpy, rgb_to_lab_numpy
from src.utils.seed import set_seed
from src.datasets.coco_dataset import ColorizationDataset
from src.datasets.splits import (
    list_jpg_paths,
    create_disjoint_splits,
    save_split_manifests,
    verify_splits_disjoint,
    load_manifest_paths,
    assert_no_test_leakage,
    resolve_research_manifests,
    assert_val2017_isolation,
    create_v2_coco_research_splits,
)
from src.models.v1_generator import build_v1_generator
from src.models.v1_discriminator import build_v1_discriminator
from src.models.v2_generator import build_v2_generator
from src.models.v2_discriminator import build_v2_discriminator
from src.models.attention import AttentionGate, CBAM
from configs.default_config import EXPERIMENT_REGISTRY
from src.losses.chrominance_losses import (
    CharbonnierLoss,
    ChromaReweightedL1Loss,
    ColorfulnessLoss,
    build_chrominance_loss,
)
from src.losses.perceptual_losses import build_perceptual_loss
from src.losses.adversarial_losses import build_adversarial_loss
from src.training.optimizers import build_optimizers_and_schedulers
from src.training.trainer import ColorizationTrainer, train_step
from src.training.checkpoints import save_checkpoint, load_checkpoint, assert_not_v1_path
from src.evaluation.metrics import evaluate_model_comprehensive, compute_colorfulness_hs
from src.evaluation.discriminator_diagnostics import (
    run_discriminator_diagnostics,
    compute_distribution_overlap,
    compute_score_statistics,
)
from scripts.infer import colorize_single_image


class TestImageColorizationSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_seed(42)
        cls.device = torch.device("cpu")
        cls.samples_dir = Path(PROJECT_ROOT) / "tests" / "samples"
        cls.sample_images = list_jpg_paths(cls.samples_dir)
        assert len(cls.sample_images) > 0, "Test suite requires sample images in tests/samples"

    def test_01_color_conversions(self):
        L = torch.zeros(1, 1, 64, 64)  # 50% lightness
        ab = torch.zeros(1, 2, 64, 64)  # Neutral gray
        rgb_torch = lab_to_rgb_torch(L, ab)
        self.assertEqual(rgb_torch.shape, (1, 3, 64, 64))
        self.assertTrue(torch.all(rgb_torch >= 0.0) and torch.all(rgb_torch <= 1.0))

        L_np = np.zeros((64, 64, 1), dtype=np.float32)
        ab_np = np.zeros((64, 64, 2), dtype=np.float32)
        rgb_np = lab_to_rgb_numpy(L_np, ab_np)
        self.assertEqual(rgb_np.shape, (64, 64, 3))
        diff = np.abs(rgb_torch.squeeze(0).permute(1, 2, 0).numpy() - rgb_np)
        self.assertLess(float(np.mean(diff)), 0.05)

    def test_02_datasets_and_splits(self):
        splits = create_disjoint_splits(self.sample_images, val_size=1, test_size=1, seed=42)
        self.assertEqual(len(set(splits["train"]) & set(splits["val"])), 0)
        self.assertEqual(len(set(splits["train"]) & set(splits["test"])), 0)
        self.assertEqual(len(set(splits["val"]) & set(splits["test"])), 0)

        tmp_manifests = Path(PROJECT_ROOT) / "tests" / "tmp_manifests"
        manifest_paths = save_split_manifests(splits, tmp_manifests)
        self.assertTrue(verify_splits_disjoint(manifest_paths))

        dataset = ColorizationDataset(self.sample_images, training=False, image_size=128)
        self.assertEqual(len(dataset), len(self.sample_images))
        item = dataset[0]
        self.assertEqual(item["L"].shape, (1, 128, 128))
        self.assertEqual(item["ab"].shape, (2, 128, 128))

    def test_03_model_architectures(self):
        L_batch = torch.randn(2, 1, 128, 128)
        ab_batch = torch.randn(2, 2, 128, 128)

        # V1
        gen_v1 = build_v1_generator(pretrained=False)
        out_v1 = gen_v1(L_batch)
        self.assertEqual(out_v1.shape, (2, 2, 128, 128))

        disc_v1 = build_v1_discriminator()
        d_out_v1 = disc_v1(L_batch, ab_batch)
        self.assertEqual(d_out_v1.shape[1], 1)

        # V2
        att_gate = AttentionGate(gate_channels=64, skip_channels=32, inter_channels=16)
        att_out = att_gate(torch.randn(2, 64, 16, 16), torch.randn(2, 32, 16, 16))
        self.assertEqual(att_out.shape, (2, 32, 16, 16))

        cbam = CBAM(in_channels=32)
        cbam_out = cbam(torch.randn(2, 32, 16, 16))
        self.assertEqual(cbam_out.shape, (2, 32, 16, 16))

        gen_v2 = build_v2_generator(unfreeze_from="layer3", use_attention=True, pretrained=False)
        out_v2 = gen_v2(L_batch)
        self.assertEqual(out_v2.shape, (2, 2, 128, 128))

        disc_v2 = build_v2_discriminator()
        d_out_v2 = disc_v2(L_batch, ab_batch)
        self.assertEqual(d_out_v2.shape[1], 1)

    def test_04_loss_functions(self):
        pred_ab = torch.randn(2, 2, 64, 64, requires_grad=True)
        real_ab = torch.randn(2, 2, 64, 64)

        loss_charb = CharbonnierLoss()(pred_ab, real_ab)
        loss_charb.backward()
        self.assertIsNotNone(pred_ab.grad)
        self.assertGreater(float(loss_charb.item()), 0.0)

        loss_reweight = ChromaReweightedL1Loss()(pred_ab, real_ab)
        self.assertGreater(float(loss_reweight.item()), 0.0)

        hinge = build_adversarial_loss("hinge")
        d_real = torch.randn(2, 1, 8, 8)
        d_fake = torch.randn(2, 1, 8, 8)
        self.assertGreater(float(hinge.d_loss(d_real, d_fake).item()), 0.0)
        self.assertTrue(torch.is_tensor(hinge.g_loss(d_fake)))

    def test_05_train_step_gradient_flow(self):
        gen = build_v2_generator(unfreeze_from="layer3", use_attention=True, pretrained=False)
        disc = build_v2_discriminator()
        opt_g, opt_d, _, _ = build_optimizers_and_schedulers(gen, disc, {"lr_g": 1e-4, "lr_d": 1e-4})

        L = torch.randn(2, 1, 128, 128)
        ab = torch.randn(2, 2, 128, 128)

        scaler_g = torch.cuda.amp.GradScaler(enabled=False)
        scaler_d = torch.cuda.amp.GradScaler(enabled=False)

        metrics = train_step(
            L=L,
            ab=ab,
            generator=gen,
            discriminator=disc,
            optimizer_g=opt_g,
            optimizer_d=opt_d,
            scaler_g=scaler_g,
            scaler_d=scaler_d,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=build_adversarial_loss("hinge"),
            exp_cfg={"lambda_l1": 100.0, "lambda_gan": 1.0, "use_amp": False},
            device=self.device,
            step_idx=0,
        )

        self.assertIn("loss_g", metrics)
        self.assertIn("loss_d", metrics)
        self.assertGreater(metrics["g_grad_norm"], 0.0)
        self.assertGreater(metrics["d_grad_norm"], 0.0)

        # Verify frozen encoder layers have 0 gradients
        for p in gen.encoder.layer1.parameters():
            self.assertIsNone(p.grad)

    def test_06_checkpoint_write_protection(self):
        with self.assertRaises(PermissionError):
            assert_not_v1_path("/content/drive/MyDrive/historical_v1/checkpoints/best_generator.pth")

        with self.assertRaises(PermissionError):
            assert_not_v1_path("checkpoints/latest.pth")

        safe_path = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test" / "test_ckpt.pth"
        assert_not_v1_path(safe_path)

        gen = build_v1_generator(pretrained=False)
        opt = torch.optim.Adam(gen.parameters(), lr=1e-4)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5)
        for p in gen.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
        sched.step()
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        save_checkpoint({
            "epoch": 3,
            "generator_state_dict": gen.state_dict(),
            "optimizer_g_state_dict": opt.state_dict(),
            "scheduler_g_state_dict": sched.state_dict(),
            "scaler_g_state_dict": scaler.state_dict(),
        }, safe_path)
        self.assertTrue(safe_path.exists())

        gen2 = build_v1_generator(pretrained=False)
        opt2 = torch.optim.Adam(gen2.parameters(), lr=1e-4)
        sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=5)
        scaler2 = torch.cuda.amp.GradScaler(enabled=False)

        meta = load_checkpoint(
            safe_path,
            generator=gen2,
            optimizer_g=opt2,
            scheduler_g=sched2,
            scaler_g=scaler2,
        )
        self.assertEqual(meta["epoch"], 3)
        self.assertEqual(sched2.state_dict()["last_epoch"], sched.state_dict()["last_epoch"])
        if safe_path.exists():
            safe_path.unlink()
        if safe_path.parent.exists():
            try:
                safe_path.parent.rmdir()
            except OSError:
                pass

    @classmethod
    def tearDownClass(cls):
        tmp_manifests = Path(PROJECT_ROOT) / "tests" / "tmp_manifests"
        if tmp_manifests.exists():
            for f in tmp_manifests.glob("*"):
                f.unlink()
            try:
                tmp_manifests.rmdir()
            except OSError:
                pass
        unit_test_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        if unit_test_dir.exists():
            for f in unit_test_dir.glob("*"):
                f.unlink()
            try:
                unit_test_dir.rmdir()
            except OSError:
                pass

    def test_07_evaluation_metrics(self):
        dataset = ColorizationDataset(self.sample_images, training=False, image_size=128)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        # Test Grayscale baseline evaluation
        res = evaluate_model_comprehensive(
            predict_ab_fn=lambda L: torch.zeros(L.size(0), 2, L.size(2), L.size(3)),
            dataloader=loader,
            device=self.device,
            label="GrayscaleTest",
            compute_lpips=False,
            max_batches=2,
        )

        self.assertGreater(res["chrominance_mae"], 0.0)
        self.assertGreater(res["delta_e_2000"], 0.0)
        self.assertGreater(res["psnr_rgb"], 10.0)
        self.assertGreater(res["ssim_rgb"], 0.8)
        self.assertLess(res["colorfulness_pred"], 1e-2)

    def test_08_discriminator_diagnostics(self):
        gen = build_v1_generator(pretrained=False)
        disc = build_v1_discriminator()
        dataset = ColorizationDataset(self.sample_images, training=False, image_size=128)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        diag = run_discriminator_diagnostics(
            generator=gen,
            discriminator=disc,
            dataloader=loader,
            device=self.device,
            max_batches=2,
        )

        self.assertIn("distribution_overlap", diag)
        self.assertIn("discriminator_accuracy", diag)
        self.assertFalse(diag["has_nans"])
        self.assertFalse(diag["has_infs"])

    def test_09_standalone_inference(self):
        gen = build_v2_generator(unfreeze_from="layer3", use_attention=True, pretrained=False)
        color_rgb, gray_img, infer_sec = colorize_single_image(
            image_path=self.sample_images[0],
            generator=gen,
            device=self.device,
            image_size=128,
        )

        self.assertEqual(color_rgb.ndim, 3)
        self.assertEqual(color_rgb.shape[2], 3)
        self.assertTrue(np.all(color_rgb >= 0.0) and np.all(color_rgb <= 1.0))
        self.assertGreater(infer_sec, 0.0)

    def test_10_manifest_dataset_loading_and_leakage_guard(self):
        tmp_dir = Path(PROJECT_ROOT) / "tests" / "tmp_manifests"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        train_txt = tmp_dir / "train.txt"
        val_txt = tmp_dir / "val.txt"
        test_txt = tmp_dir / "test.txt"
        leakage_test_txt = tmp_dir / "leakage_test.txt"

        with open(train_txt, "w") as f:
            f.write(f"# Training manifest\n{self.sample_images[0]}\n{self.sample_images[1]}\n")
        with open(val_txt, "w") as f:
            f.write(f"{self.sample_images[2]}\n")
        with open(test_txt, "w") as f:
            f.write(f"{self.sample_images[3]}\n")
        with open(leakage_test_txt, "w") as f:
            f.write(f"{self.sample_images[0]}\n")  # Overlaps with train!

        # 1. Test load_manifest_paths on .txt
        train_paths = load_manifest_paths(train_txt)
        val_paths = load_manifest_paths(val_txt)
        test_paths = load_manifest_paths(test_txt)

        self.assertEqual(len(train_paths), 2)
        self.assertEqual(len(val_paths), 1)
        self.assertEqual(len(test_paths), 1)
        self.assertEqual(train_paths[0], self.sample_images[0])

        # 2. Test disjointness guard passes with valid test split
        assert_no_test_leakage(train_paths, val_paths, test_paths)

        # 3. Test disjointness guard raises ValueError on contaminated test split
        contaminated_test_paths = load_manifest_paths(leakage_test_txt)
        with self.assertRaises(ValueError):
            assert_no_test_leakage(train_paths, val_paths, contaminated_test_paths)

        # 4. Verify training dataset consumed exact manifest paths
        train_ds = ColorizationDataset(train_paths, training=True, image_size=128)
        self.assertEqual(len(train_ds), 2)
        self.assertEqual(train_ds.image_paths, train_paths)

        # 5. Verify test set is NEVER part of train_ds
        for tp in test_paths:
            self.assertNotIn(tp, train_ds.image_paths)

    def test_11_interrupted_training_and_full_resumption(self):
        ckpt_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "resumption_checkpoint.pth"

        dataset = ColorizationDataset(self.sample_images[:2], training=True, image_size=64)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        cfg_dict = {
            "lr_g": 2e-4,
            "lr_d": 1e-4,
            "encoder_lr_mult": 0.5,
            "epochs": 5,
            "lambda_l1": 10.0,
            "lambda_perceptual": 0.0,
            "lambda_gan": 1.0,
            "grad_clip_norm": 5.0,
            "use_amp": False,
            "exp_id": "unit_test_resumption",
        }

        # Trainer 1: Initialize and train 1 epoch
        gen_1 = build_v1_generator(pretrained=False)
        disc_1 = build_v1_discriminator()
        opt_g_1, opt_d_1, sched_g_1, sched_d_1 = build_optimizers_and_schedulers(gen_1, disc_1, cfg_dict)

        trainer_1 = ColorizationTrainer(
            generator=gen_1,
            discriminator=disc_1,
            optimizer_g=opt_g_1,
            optimizer_d=opt_d_1,
            scheduler_g=sched_g_1,
            scheduler_d=sched_d_1,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=build_adversarial_loss("vanilla"),
            config=cfg_dict,
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        metrics_ep1 = trainer_1.train_epoch(loader, epoch=1)
        sched_g_1.step()
        sched_d_1.step()
        trainer_1.history.append({"epoch": 1, **metrics_ep1})
        trainer_1.best_metric = 0.035
        trainer_1.best_epoch = 1

        # Save checkpoint from trainer 1
        trainer_1.save_state(epoch=1, path=ckpt_path)
        self.assertTrue(ckpt_path.exists())

        # Trainer 2: Fresh instance with randomly initialized weights
        gen_2 = build_v1_generator(pretrained=False)
        disc_2 = build_v1_discriminator()
        opt_g_2, opt_d_2, sched_g_2, sched_d_2 = build_optimizers_and_schedulers(gen_2, disc_2, cfg_dict)

        trainer_2 = ColorizationTrainer(
            generator=gen_2,
            discriminator=disc_2,
            optimizer_g=opt_g_2,
            optimizer_d=opt_d_2,
            scheduler_g=sched_g_2,
            scheduler_d=sched_d_2,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=build_adversarial_loss("vanilla"),
            config=cfg_dict,
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        # Confirm fresh trainer weights do NOT match trained trainer_1
        p1 = next(trainer_1.generator.parameters())
        p2 = next(trainer_2.generator.parameters())
        self.assertFalse(torch.allclose(p1, p2))

        # Restore Trainer 2 from Trainer 1 checkpoint
        meta = trainer_2.load_state(ckpt_path, restore_rng=True)

        # Verify exact full restoration
        self.assertEqual(trainer_2.start_epoch, 2)
        self.assertEqual(trainer_2.best_metric, 0.035)
        self.assertEqual(trainer_2.best_epoch, 1)
        self.assertEqual(len(trainer_2.history), 1)
        self.assertEqual(trainer_2.history[0]["epoch"], 1)

        # Verify weights match exactly
        for (n1, param1), (n2, param2) in zip(trainer_1.generator.named_parameters(), trainer_2.generator.named_parameters()):
            self.assertTrue(torch.allclose(param1, param2), f"Generator weight mismatch at {n1}")

        for (n1, param1), (n2, param2) in zip(trainer_1.discriminator.named_parameters(), trainer_2.discriminator.named_parameters()):
            self.assertTrue(torch.allclose(param1, param2), f"Discriminator weight mismatch at {n1}")

        # Verify scheduler state matches
        self.assertEqual(sched_g_2.state_dict()["last_epoch"], sched_g_1.state_dict()["last_epoch"])
        self.assertEqual(sched_d_2.state_dict()["last_epoch"], sched_d_1.state_dict()["last_epoch"])

        # Run Epoch 2 on restored trainer to verify continuous execution
        metrics_ep2 = trainer_2.train_epoch(loader, epoch=2)
        self.assertIn("loss_g", metrics_ep2)
        self.assertGreater(metrics_ep2["loss_g"], 0.0)

        # Cleanup test file
        if ckpt_path.exists():
            ckpt_path.unlink()

    def test_12_discriminator_diagnostic_edge_cases(self):
        # 1. Distribution statistics function (median, quantiles, robust non-finite filtering)
        empty_stats = compute_score_statistics(np.array([]))
        self.assertEqual(empty_stats["count"], 0)
        self.assertEqual(empty_stats["mean"], 0.0)

        nan_stats = compute_score_statistics(np.array([np.nan, 2.0, np.inf, 4.0, 6.0, -np.inf]))
        self.assertEqual(nan_stats["count"], 3)
        self.assertEqual(nan_stats["mean"], 4.0)
        self.assertEqual(nan_stats["median"], 4.0)
        self.assertEqual(nan_stats["q25"], 3.0)
        self.assertEqual(nan_stats["q75"], 5.0)

        # 2. Identical continuous score distributions -> overlap = 1.0
        scores = np.linspace(-3.0, 3.0, 100)
        overlap_identical = compute_distribution_overlap(scores, scores.copy())
        self.assertAlmostEqual(overlap_identical, 1.0, places=4)

        # 3. Constant identical scores -> overlap = 1.0
        c_real = np.full(50, 0.5)
        c_fake = np.full(50, 0.5)
        self.assertEqual(compute_distribution_overlap(c_real, c_fake), 1.0)

        # 4. Constant distinguishable scores -> overlap = 0.0
        c_real_dist = np.full(50, 1.0)
        c_fake_dist = np.full(50, -1.0)
        self.assertEqual(compute_distribution_overlap(c_real_dist, c_fake_dist), 0.0)

        # 5. Empty distributions -> overlap = 0.0 without crashing
        self.assertEqual(compute_distribution_overlap(np.array([]), np.array([])), 0.0)
        self.assertEqual(compute_distribution_overlap(np.array([1.0, 2.0]), np.array([])), 0.0)

        # 6. Non-finite values (NaN / Inf) -> handled safely, finite output in [0, 1]
        nan_scores_1 = np.array([np.nan, 0.1, 0.5, np.inf, 0.9])
        nan_scores_2 = np.array([-np.inf, 0.1, 0.5, np.nan, 0.9])
        overlap_nan = compute_distribution_overlap(nan_scores_1, nan_scores_2)
        self.assertFalse(np.isnan(overlap_nan))
        self.assertTrue(0.0 <= overlap_nan <= 1.0)

        # 7. Checkpoint isolation: generator checkpoint must NEVER overwrite discriminator and vice versa
        ckpt_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_g_path = ckpt_dir / "gen_only.pth"
        ckpt_d_path = ckpt_dir / "disc_only.pth"

        gen_a = build_v1_generator(pretrained=False)
        disc_a = build_v1_discriminator()
        save_checkpoint({"generator_state_dict": gen_a.state_dict()}, ckpt_g_path)
        save_checkpoint({"discriminator_state_dict": disc_a.state_dict()}, ckpt_d_path)

        gen_target = build_v1_generator(pretrained=False)
        disc_target = build_v1_discriminator()

        disc_initial_weight = next(disc_target.parameters()).clone()
        gen_initial_weight = next(gen_target.parameters()).clone()

        # Loading gen checkpoint into both: discriminator should remain untouched
        load_checkpoint(ckpt_g_path, generator=gen_target, discriminator=disc_target)
        self.assertTrue(torch.allclose(next(disc_target.parameters()), disc_initial_weight), "Discriminator weights modified by generator-only checkpoint!")

        # Now test discriminator checkpoint loading with generator=None: generator must remain untouched
        gen_weight_before_d = next(gen_target.parameters()).clone()
        load_checkpoint(ckpt_d_path, generator=None, discriminator=disc_target)
        self.assertTrue(torch.allclose(next(gen_target.parameters()), gen_weight_before_d), "Generator weights modified by discriminator checkpoint!")

        # Also test loading discriminator checkpoint while passing generator=gen_target:
        # Since ckpt_d has NO generator weights, generator weights must STILL remain untouched!
        load_checkpoint(ckpt_d_path, generator=gen_target, discriminator=disc_target)
        self.assertTrue(torch.allclose(next(gen_target.parameters()), gen_weight_before_d), "Generator weights corrupted by discriminator checkpoint without generator keys!")

        # 8. Diagnostic execution reporting quantiles, medians, provenance, and no unproven causal claims
        loader = DataLoader(ColorizationDataset(self.sample_images[:2], training=False, image_size=64), batch_size=2)
        provenance_test = {"generator_ckpt": "test_gen.pth", "discriminator_ckpt": "test_disc.pth"}
        diag_res = run_discriminator_diagnostics(
            gen_a, disc_a, loader, device=self.device, max_batches=1, provenance=provenance_test
        )
        self.assertIn("median_d_real", diag_res)
        self.assertIn("q25_d_real", diag_res)
        self.assertIn("q75_d_real", diag_res)
        self.assertIn("median_d_fake", diag_res)
        self.assertIn("q25_d_fake", diag_res)
        self.assertIn("q75_d_fake", diag_res)
        self.assertEqual(diag_res["provenance"], provenance_test)
        self.assertNotIn("due to BatchNorm train/eval mismatch in V1.", diag_res["interpretation"])

        # Cleanup test files
        if ckpt_g_path.exists():
            ckpt_g_path.unlink()
        if ckpt_d_path.exists():
            ckpt_d_path.unlink()

    def test_13_checkpoint_save_order_and_best_state_regression(self):
        ckpt_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        latest_path = ckpt_dir / "order_latest.pth"
        best_path = ckpt_dir / "order_best.pth"

        gen = build_v1_generator(pretrained=False)
        opt_g, _, sched_g, _ = build_optimizers_and_schedulers(gen, None, {"lr_g": 1e-4, "epochs": 5})
        trainer = ColorizationTrainer(
            generator=gen,
            discriminator=None,
            optimizer_g=opt_g,
            optimizer_d=None,
            scheduler_g=sched_g,
            scheduler_d=None,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=None,
            config={"exp_id": "test_order_exp"},
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        # Epoch 1: Validation score 0.080 improves initial inf
        val_score_ep1 = 0.080
        is_improved_1 = val_score_ep1 < trainer.best_metric
        self.assertTrue(is_improved_1)
        trainer.best_metric = val_score_ep1
        trainer.best_epoch = 1
        trainer.save_state(1, latest_path, val_metrics={"chrominance_mae": val_score_ep1})
        trainer.save_state(1, best_path, is_best=True, val_metrics={"chrominance_mae": val_score_ep1})

        # Reload latest.pth into a fresh trainer and assert best_metric and best_epoch match
        gen_reload = build_v1_generator(pretrained=False)
        opt_g_r, _, sched_g_r, _ = build_optimizers_and_schedulers(gen_reload, None, {"lr_g": 1e-4, "epochs": 5})
        trainer_reload = ColorizationTrainer(
            generator=gen_reload,
            discriminator=None,
            optimizer_g=opt_g_r,
            optimizer_d=None,
            scheduler_g=sched_g_r,
            scheduler_d=None,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=None,
            config={"exp_id": "test_order_exp"},
            device=self.device,
            save_dir=str(ckpt_dir),
        )
        trainer_reload.load_state(latest_path)
        self.assertEqual(trainer_reload.best_metric, 0.080)
        self.assertEqual(trainer_reload.best_epoch, 1)

        # Epoch 2: Improved validation score 0.045
        val_score_ep2 = 0.045
        is_improved_2 = val_score_ep2 < trainer.best_metric
        self.assertTrue(is_improved_2)
        # Update before save
        trainer.best_metric = val_score_ep2
        trainer.best_epoch = 2
        trainer.save_state(2, latest_path, val_metrics={"chrominance_mae": val_score_ep2})
        trainer.save_state(2, best_path, is_best=True, val_metrics={"chrominance_mae": val_score_ep2})

        # Reload latest.pth again and verify updated best_metric is 0.045 and best_epoch is 2
        trainer_reload.load_state(latest_path)
        self.assertEqual(trainer_reload.best_metric, 0.045)
        self.assertEqual(trainer_reload.best_epoch, 2)

        # Cleanup
        if latest_path.exists():
            latest_path.unlink()
        if best_path.exists():
            best_path.unlink()

    def test_14_strict_manifest_enforcement_and_rejection_of_silent_split(self):
        tmp_dir = Path(PROJECT_ROOT) / "tests" / "tmp_manifests"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        empty_file = tmp_dir / "empty.txt"
        empty_file.touch()

        # 1. Missing manifests without defaults must raise ValueError
        with self.assertRaises(ValueError):
            resolve_research_manifests(
                train_manifest_arg="non_existent_train.txt",
                val_manifest_arg="non_existent_val.txt",
            )

        # 2. Empty manifest must raise ValueError
        with self.assertRaises(ValueError):
            resolve_research_manifests(
                train_manifest_arg=str(empty_file),
                val_manifest_arg=str(empty_file),
            )

        # 3. Train and Val overlapping must raise ValueError
        overlap_train = tmp_dir / "overlap_train.txt"
        overlap_val = tmp_dir / "overlap_val.txt"
        with open(overlap_train, "w") as f:
            f.write(f"{self.sample_images[0]}\n{self.sample_images[1]}\n")
        with open(overlap_val, "w") as f:
            f.write(f"{self.sample_images[0]}\n")  # Overlaps!

        with self.assertRaises(ValueError):
            resolve_research_manifests(
                train_manifest_arg=str(overlap_train),
                val_manifest_arg=str(overlap_val),
            )

        # 4. Valid disjoint manifests succeed and return exact lists
        clean_val = tmp_dir / "clean_val.txt"
        clean_test = tmp_dir / "clean_test.txt"
        with open(clean_val, "w") as f:
            f.write(f"{self.sample_images[2]}\n")
        with open(clean_test, "w") as f:
            f.write(f"{self.sample_images[3]}\n")

        tr, va, te = resolve_research_manifests(
            train_manifest_arg=str(overlap_train),
            val_manifest_arg=str(clean_val),
            test_manifest_arg=str(clean_test),
        )
        self.assertEqual(len(tr), 2)
        self.assertEqual(len(va), 1)
        self.assertEqual(len(te), 1)

        # Cleanup tmp manifests
        for f in tmp_dir.glob("*"):
            try:
                f.unlink()
            except Exception:
                pass
        try:
            tmp_dir.rmdir()
        except Exception:
            pass

    def test_15_experiment_id_resume_validation_and_rejection(self):
        ckpt_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        exp_b_ckpt = ckpt_dir / "exp_b_dummy.pth"

        gen = build_v1_generator(pretrained=False)
        save_checkpoint({
            "epoch": 3,
            "generator_state_dict": gen.state_dict(),
            "exp_id": "exp_B_l1_only",
        }, exp_b_ckpt)

        trainer_e = ColorizationTrainer(
            generator=gen,
            discriminator=None,
            optimizer_g=torch.optim.Adam(gen.parameters(), lr=1e-4),
            optimizer_d=None,
            scheduler_g=None,
            scheduler_d=None,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=None,
            config={"exp_id": "exp_E_v2_full"},
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        # Attempting to resume exp_B checkpoint into exp_E must raise ValueError
        with self.assertRaises(ValueError):
            trainer_e.load_state(exp_b_ckpt, expected_exp_id="exp_E_v2_full")

        # Loading with matching expected_exp_id succeeds
        meta = trainer_e.load_state(exp_b_ckpt, expected_exp_id="exp_B_l1_only")
        self.assertEqual(meta["exp_id"], "exp_B_l1_only")

        if exp_b_ckpt.exists():
            exp_b_ckpt.unlink()

    def test_16_standalone_cli_exp_id_save_and_resume_regression(self):
        """Verify that scripts/train_experiment.py config propagates exp_id to checkpoints and enables safe resumption."""
        ckpt_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        test_ckpt = ckpt_dir / "cli_regression_test.pth"

        # 1. Simulate scripts/train_experiment.py config construction
        cfg = EXPERIMENT_REGISTRY["exp_B_l1_only"]
        exp_dict = {
            "lr_g": cfg.lr_g,
            "lr_d": cfg.lr_d,
            "encoder_lr_mult": cfg.encoder_lr_mult,
            "epochs": cfg.epochs,
            "lambda_l1": cfg.lambda_l1,
            "lambda_perceptual": cfg.lambda_perceptual,
            "lambda_gan": cfg.lambda_gan,
            "grad_clip_norm": cfg.grad_clip_norm,
            "use_amp": False,
            "exp_id": cfg.exp_id,
        }

        # Verify exp_id is explicitly set in configuration
        self.assertEqual(exp_dict["exp_id"], "exp_B_l1_only")

        # 2. Build generator and optimizers using this config
        gen = build_v1_generator(pretrained=False)
        opt_g, opt_d, sched_g, sched_d = build_optimizers_and_schedulers(gen, None, exp_dict)

        trainer = ColorizationTrainer(
            generator=gen,
            discriminator=None,
            optimizer_g=opt_g,
            optimizer_d=None,
            scheduler_g=sched_g,
            scheduler_d=None,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=None,
            config=exp_dict,
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        # Confirm trainer received the exact experiment ID
        self.assertEqual(trainer.exp_id, "exp_B_l1_only")

        # 3. Save checkpoint
        trainer.save_state(1, test_ckpt, val_metrics={"chrominance_mae": 0.048})
        self.assertTrue(test_ckpt.exists())

        # Inspect raw checkpoint metadata on disk
        raw_meta = load_checkpoint(test_ckpt, device=self.device)
        self.assertEqual(raw_meta.get("exp_id"), "exp_B_l1_only")
        self.assertNotEqual(raw_meta.get("exp_id"), "colorization_exp")

        # 4. Resume using standalone CLI's resume logic
        resume_trainer = ColorizationTrainer(
            generator=build_v1_generator(pretrained=False),
            discriminator=None,
            optimizer_g=opt_g,
            optimizer_d=None,
            scheduler_g=sched_g,
            scheduler_d=None,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=None,
            config=exp_dict,
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        # Must succeed when expected_exp_id matches cfg.exp_id
        resumed_meta = resume_trainer.load_state(test_ckpt, restore_rng=True, expected_exp_id=cfg.exp_id)
        self.assertEqual(resumed_meta["exp_id"], "exp_B_l1_only")
        self.assertEqual(resume_trainer.start_epoch, 2)

        # Must strictly fail when resuming into a mismatched experiment
        with self.assertRaises(ValueError):
            resume_trainer.load_state(test_ckpt, restore_rng=True, expected_exp_id="exp_E_v2_full")

        # Cleanup
        if test_ckpt.exists():
            test_ckpt.unlink()
        try:
            ckpt_dir.rmdir()
        except Exception:
            pass

    def test_17_val2017_historical_isolation_and_split_integrity(self):
        """Verify strict isolation of COCO val2017 from V2 splits and count enforcement."""
        # 1. Rejection of incomplete dataset when full COCO (118,287 images) is expected
        with self.assertRaises(ValueError) as ctx:
            create_disjoint_splits(self.sample_images, expected_total=118287)
        self.assertIn("Dataset integrity error", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx2:
            create_v2_coco_research_splits(
                train2017_dir=str(self.samples_dir),
                verify_full_coco=True,
            )
        self.assertIn("Dataset integrity error", str(ctx2.exception))

        # 2. Strict partition of synthetic train2017 paths (100 images) with val=10, test=10
        synthetic_train = [f"data/coco/train2017/{i:012d}.jpg" for i in range(100)]
        synthetic_val2017 = [f"data/coco/val2017/val_{i:06d}.jpg" for i in range(20)]

        v2_splits = create_disjoint_splits(
            synthetic_train,
            val_size=10,
            test_size=10,
            seed=42,
            expected_total=100,
        )
        self.assertEqual(len(v2_splits["train"]), 80)
        self.assertEqual(len(v2_splits["val"]), 10)
        self.assertEqual(len(v2_splits["test"]), 10)

        # 3. Clean isolation check must pass with 0 overlap
        assert_val2017_isolation(v2_splits, synthetic_val2017)

        # Explicit set disjointness verification
        val2017_set = set(synthetic_val2017)
        self.assertEqual(len(set(v2_splits["train"]) & val2017_set), 0)
        self.assertEqual(len(set(v2_splits["val"]) & val2017_set), 0)
        self.assertEqual(len(set(v2_splits["test"]) & val2017_set), 0)

        # 4. Accidental contamination with exact path must be caught and raise ValueError
        contaminated_splits = {
            "train": v2_splits["train"] + [synthetic_val2017[0]],
            "val": v2_splits["val"],
            "test": v2_splits["test"],
        }
        with self.assertRaises(ValueError) as ctx_contam:
            assert_val2017_isolation(contaminated_splits, synthetic_val2017)
        self.assertIn("CRITICAL SPLIT CONTAMINATION", str(ctx_contam.exception))

        # 5. Filename-only overlap across different directory prefixes must also be caught
        diff_prefix_val_img = f"custom_mount/different_dir/{Path(synthetic_val2017[5]).name}"
        contaminated_by_filename = {
            "train": v2_splits["train"],
            "val": v2_splits["val"],
            "test": v2_splits["test"] + [diff_prefix_val_img],
        }
        with self.assertRaises(ValueError) as ctx_fn:
            assert_val2017_isolation(contaminated_by_filename, synthetic_val2017)
        self.assertIn("CRITICAL SPLIT CONTAMINATION", str(ctx_fn.exception))

        # 6. Verify existing sample fixtures remain intact and valid for dry-runs
        fixtures_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_E_v2_full" / "manifests"
        tr_fix = load_manifest_paths(fixtures_dir / "train_manifest.json")
        va_fix = load_manifest_paths(fixtures_dir / "val_manifest.json")
        te_fix = load_manifest_paths(fixtures_dir / "test_manifest.json")
        self.assertEqual(len(tr_fix), 3)
        self.assertEqual(len(va_fix), 1)
        self.assertEqual(len(te_fix), 0)
        for p in tr_fix + va_fix:
            self.assertTrue(Path(p).name.endswith(".jpg"))

        # 7. Non-existent directories must raise FileNotFoundError
        with self.assertRaises(FileNotFoundError) as ctx_missing_val:
            create_v2_coco_research_splits(
                train2017_dir=str(self.samples_dir),
                val2017_dir="non_existent/path/to/val2017",
                verify_full_coco=False,
            )
        self.assertIn("val2017 directory does not exist", str(ctx_missing_val.exception))

        with self.assertRaises(FileNotFoundError) as ctx_missing_train:
            create_v2_coco_research_splits(
                train2017_dir="non_existent/path/to/train2017",
                verify_full_coco=False,
            )
        self.assertIn("train2017 directory does not exist", str(ctx_missing_train.exception))

    def test_18_checkpoint_full_lifecycle_and_state_preservation(self):
        """Verify that checkpoints comprehensively capture and restore all training state components."""
        ckpt_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        test_ckpt_path = ckpt_dir / "lifecycle_full_test.pth"

        # 1. Setup trainer with full components
        gen = build_v1_generator(pretrained=False)
        disc = build_v1_discriminator()
        opt_g = torch.optim.Adam(gen.parameters(), lr=2e-4)
        opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4)
        sched_g = torch.optim.lr_scheduler.StepLR(opt_g, step_size=2)
        sched_d = torch.optim.lr_scheduler.StepLR(opt_d, step_size=2)
        cfg = {"exp_id": "exp_E_v2_full", "use_amp": False}

        trainer = ColorizationTrainer(
            generator=gen,
            discriminator=disc,
            optimizer_g=opt_g,
            optimizer_d=opt_d,
            scheduler_g=sched_g,
            scheduler_d=sched_d,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=None,
            config=cfg,
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        # 2. Simulate state progression
        trainer.global_step = 320
        trainer.best_metric = 0.038
        trainer.best_epoch = 2
        trainer.history = [
            {"epoch": 1, "loss_g": 0.42, "val_mae": 0.045},
            {"epoch": 2, "loss_g": 0.35, "val_mae": 0.038},
        ]

        # Simulate optimization step so optimizers hold internal state
        dummy_L = torch.randn(2, 1, 64, 64)
        dummy_ab = torch.randn(2, 2, 64, 64)
        pred_ab = gen(dummy_L)
        loss_g = ((pred_ab - dummy_ab) ** 2).sum()
        loss_g.backward()
        opt_g.step()
        sched_g.step()

        d_out = disc(dummy_L, dummy_ab)
        loss_d = (d_out ** 2).sum()
        loss_d.backward()
        opt_d.step()
        sched_d.step()

        # Save state at epoch 2
        trainer.save_state(epoch=2, path=test_ckpt_path, is_best=True, val_metrics={"val_mae": 0.038})
        self.assertTrue(test_ckpt_path.exists())

        # 3. Direct checkpoint inspection
        raw = load_checkpoint(test_ckpt_path, device=self.device)
        self.assertEqual(raw["epoch"], 2)
        self.assertEqual(raw["global_step"], 320)
        self.assertEqual(raw["step"], 320)
        self.assertEqual(raw["best_metric"], 0.038)
        self.assertEqual(raw["best_epoch"], 2)
        self.assertEqual(raw["exp_id"], "exp_E_v2_full")
        self.assertEqual(len(raw["history"]), 2)
        self.assertIn("generator_state_dict", raw)
        self.assertIn("discriminator_state_dict", raw)
        self.assertIn("optimizer_g_state_dict", raw)
        self.assertIn("optimizer_d_state_dict", raw)
        self.assertIn("scheduler_g_state_dict", raw)
        self.assertIn("scheduler_d_state_dict", raw)
        self.assertIn("scaler_g_state_dict", raw)
        self.assertIn("scaler_d_state_dict", raw)
        self.assertIn("torch_rng_state", raw)
        self.assertIn("numpy_rng_state", raw)
        self.assertIn("python_rng_state", raw)

        # 4. Instantiate fresh trainer and restore
        fresh_gen = build_v1_generator(pretrained=False)
        fresh_disc = build_v1_discriminator()
        fresh_opt_g = torch.optim.Adam(fresh_gen.parameters(), lr=1e-3)
        fresh_opt_d = torch.optim.Adam(fresh_disc.parameters(), lr=1e-3)
        fresh_sched_g = torch.optim.lr_scheduler.StepLR(fresh_opt_g, step_size=2)
        fresh_sched_d = torch.optim.lr_scheduler.StepLR(fresh_opt_d, step_size=2)

        resumed_trainer = ColorizationTrainer(
            generator=fresh_gen,
            discriminator=fresh_disc,
            optimizer_g=fresh_opt_g,
            optimizer_d=fresh_opt_d,
            scheduler_g=fresh_sched_g,
            scheduler_d=fresh_sched_d,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=None,
            config={"exp_id": "exp_E_v2_full"},
            device=self.device,
            save_dir=str(ckpt_dir),
        )

        resumed_meta = resumed_trainer.load_state(test_ckpt_path, restore_rng=True, expected_exp_id="exp_E_v2_full")
        self.assertEqual(resumed_trainer.start_epoch, 3)
        self.assertEqual(resumed_trainer.global_step, 320)
        self.assertEqual(resumed_trainer.best_metric, 0.038)
        self.assertEqual(resumed_trainer.best_epoch, 2)
        self.assertEqual(len(resumed_trainer.history), 2)
        self.assertEqual(resumed_trainer.exp_id, "exp_E_v2_full")

        # Verify weights were restored to fresh models
        for p1, p2 in zip(gen.parameters(), fresh_gen.parameters()):
            self.assertTrue(torch.allclose(p1, p2))
        for p1, p2 in zip(disc.parameters(), fresh_disc.parameters()):
            self.assertTrue(torch.allclose(p1, p2))

        # Verify fresh optimizer state was populated and bound to fresh model parameters
        self.assertGreater(len(fresh_opt_g.state), 0)
        self.assertGreater(len(fresh_opt_d.state), 0)
        fresh_gen_param_set = set(fresh_gen.parameters())
        fresh_disc_param_set = set(fresh_disc.parameters())
        for p in fresh_opt_g.state.keys():
            self.assertIn(p, fresh_gen_param_set)
        for p in fresh_opt_d.state.keys():
            self.assertIn(p, fresh_disc_param_set)

        # Cleanup
        if test_ckpt_path.exists():
            test_ckpt_path.unlink()
        try:
            ckpt_dir.rmdir()
        except Exception:
            pass

    def test_19_create_v2_splits_missing_val2017_full_mode(self):
        """Verify that create_v2_coco_research_splits requires val2017 and raises FileNotFoundError when missing."""
        tmp_dir = Path(PROJECT_ROOT) / "tests" / "tmp_val_missing_test"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_train = tmp_dir / "train2017"
        tmp_train.mkdir(parents=True, exist_ok=True)
        (tmp_train / "sample_img.jpg").touch()

        # 1. When verify_full_coco=False but explicitly supplied val2017_dir does not exist -> FileNotFoundError
        with self.assertRaises(FileNotFoundError) as ctx1:
            create_v2_coco_research_splits(
                train2017_dir=str(tmp_train),
                val2017_dir="non_existent/path/to/val2017",
                verify_full_coco=False,
            )
        self.assertIn("val2017 directory does not exist", str(ctx1.exception))

        # 2. When verify_full_coco=True and val2017_dir is None, but default data/coco/val2017 does not exist -> FileNotFoundError
        with unittest.mock.patch("src.datasets.splits.list_jpg_paths", return_value=[f"{i:012d}.jpg" for i in range(118287)]):
            with self.assertRaises(FileNotFoundError) as ctx2:
                create_v2_coco_research_splits(
                    train2017_dir=str(tmp_train),
                    val2017_dir=None,
                    verify_full_coco=True,
                )
            self.assertIn("requires a valid val2017 directory", str(ctx2.exception))

        # 3. When verify_full_coco=False and val2017_dir is None -> succeeds (fixtures mode)
        splits = create_v2_coco_research_splits(
            train2017_dir=str(tmp_train),
            val2017_dir=None,
            verify_full_coco=False,
        )
        self.assertIn("train", splits)
        self.assertIn("val", splits)
        self.assertIn("test", splits)

        # Cleanup
        (tmp_train / "sample_img.jpg").unlink()
        tmp_train.rmdir()
        tmp_dir.rmdir()

    def test_20_sota_techniques_colorfulness_pixelshuffle_nogan(self):
        """Verify ColorfulnessLoss, PixelShuffle+ICNR decoder, NoGAN warmup, and controlled ablation weights."""
        # 1. Differentiable ColorfulnessLoss gives higher reward (more negative loss) to colorful vs gray inputs
        col_fn = ColorfulnessLoss()
        gray_rgb = torch.full((2, 3, 64, 64), 0.5, requires_grad=True)
        vivid_rgb = torch.zeros(2, 3, 64, 64)
        vivid_rgb[:, 0, :32, :] = 1.0  # saturated red half
        vivid_rgb[:, 2, 32:, :] = 1.0  # saturated blue half
        vivid_rgb.requires_grad_(True)

        loss_gray = col_fn(gray_rgb)
        loss_vivid = col_fn(vivid_rgb)
        self.assertLess(float(loss_vivid.item()), float(loss_gray.item()))
        loss_vivid.backward()
        self.assertIsNotNone(vivid_rgb.grad)

        # 2. PixelShuffle + ICNR V2 generator forward shape & gradient flow
        gen_ps = build_v2_generator(
            unfreeze_from="layer3",
            use_attention=True,
            pretrained=False,
            upsample_mode="pixelshuffle",
        )
        disc = build_v2_discriminator()
        opt_g, opt_d, _, _ = build_optimizers_and_schedulers(gen_ps, disc, {"lr_g": 1e-4, "lr_d": 1e-4})
        scaler_g = torch.amp.GradScaler("cuda", enabled=False) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=False)
        scaler_d = torch.amp.GradScaler("cuda", enabled=False) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=False)

        L = torch.randn(2, 1, 128, 128)
        ab = torch.randn(2, 2, 128, 128)
        exp_cfg = {
            "lambda_l1": 100.0,
            "lambda_perceptual": 0.0,
            "lambda_gan": 1.0,
            "lambda_colorfulness": 0.5,
            "gan_warmup_epochs": 2,
            "use_amp": False,
        }

        # 3. During NoGAN warmup (epoch 1 <= 2), GAN loss and discriminator updates must be paused
        m_warmup = train_step(
            L=L,
            ab=ab,
            generator=gen_ps,
            discriminator=disc,
            optimizer_g=opt_g,
            optimizer_d=opt_d,
            scaler_g=scaler_g,
            scaler_d=scaler_d,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=build_adversarial_loss("hinge"),
            exp_cfg=exp_cfg,
            device=self.device,
            step_idx=0,
            colorfulness_fn=col_fn,
            epoch=1,
        )
        self.assertEqual(m_warmup["loss_gan"], 0.0)
        self.assertEqual(m_warmup["loss_d"], 0.0)
        self.assertEqual(m_warmup["d_grad_norm"], 0.0)
        self.assertNotEqual(m_warmup["loss_colorfulness"], 0.0)
        self.assertGreater(m_warmup["g_grad_norm"], 0.0)

        # 4. After NoGAN warmup (epoch 3 > 2), GAN loss and discriminator updates activate
        m_active = train_step(
            L=L,
            ab=ab,
            generator=gen_ps,
            discriminator=disc,
            optimizer_g=opt_g,
            optimizer_d=opt_d,
            scaler_g=scaler_g,
            scaler_d=scaler_d,
            criterion_chrom=CharbonnierLoss(),
            perceptual_fn=None,
            adversarial_loss=build_adversarial_loss("hinge"),
            exp_cfg=exp_cfg,
            device=self.device,
            step_idx=0,
            colorfulness_fn=col_fn,
            epoch=3,
        )
        self.assertGreater(m_active["loss_d"], 0.0)
        self.assertGreater(m_active["d_grad_norm"], 0.0)

        # 5. Registry integrity check: exp_E_L4 and exp_E_Chroma hold ceteris paribus weights, exp_F exists
        self.assertEqual(EXPERIMENT_REGISTRY["exp_E_L4_layer4_only"].lambda_perceptual, 10.0)
        self.assertEqual(EXPERIMENT_REGISTRY["exp_E_L4_layer4_only"].lambda_gan, 1.0)
        self.assertEqual(EXPERIMENT_REGISTRY["exp_E_Chroma_reweighted"].lambda_perceptual, 10.0)
        self.assertEqual(EXPERIMENT_REGISTRY["exp_E_Chroma_reweighted"].lambda_gan, 1.0)
        self.assertIn("exp_F_nogan_ddcolor", EXPERIMENT_REGISTRY)
        self.assertEqual(EXPERIMENT_REGISTRY["exp_F_nogan_ddcolor"].upsample_mode, "pixelshuffle")
        self.assertGreater(EXPERIMENT_REGISTRY["exp_F_nogan_ddcolor"].gan_warmup_epochs, 0)
        self.assertGreater(EXPERIMENT_REGISTRY["exp_F_nogan_ddcolor"].lambda_colorfulness, 0.0)

    def test_21_main_eval_mode_cli(self):
        """Verify main.py mode_eval evaluates a manifest and writes Clean-FID guarded JSON report."""
        from argparse import Namespace
        from main import mode_eval

        tmp_dir = Path(PROJECT_ROOT) / "tests" / "tmp_eval_test"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = Path(PROJECT_ROOT) / "checkpoints" / "exp_unit_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        test_manifest = tmp_dir / "test_eval.txt"
        with open(test_manifest, "w") as f:
            f.write(f"{self.sample_images[0]}\n{self.sample_images[1]}\n")

        ckpt_path = ckpt_dir / "eval_mode_gen.pth"
        out_json = tmp_dir / "eval_out.json"
        gen = build_v2_generator(unfreeze_from="layer3", use_attention=True, pretrained=False)
        save_checkpoint({"generator_state_dict": gen.state_dict(), "exp_id": "exp_E_v2_full"}, ckpt_path)

        args = Namespace(
            exp_id="exp_E_v2_full",
            ckpt_g=str(ckpt_path),
            ckpt=None,
            test_manifest=str(test_manifest),
            val_manifest=None,
            data_dir=str(self.samples_dir),
            split_name="held_out_test",
            model_label="Model",
            batch_size=2,
            max_batches=1,
            compute_fid=True,
            compute_lpips=False,
            output_json=str(out_json),
        )
        res = mode_eval(args, self.device)
        self.assertTrue(out_json.exists())
        self.assertEqual(res["split_name"], "held_out_test")
        self.assertIn("clean_fid_status", res)
        self.assertIn("skipped_insufficient_samples", res["clean_fid_status"])

        # Cleanup
        for p in [ckpt_path, test_manifest, out_json]:
            if p.exists():
                p.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    unittest.main()
