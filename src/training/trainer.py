"""Training step, epoch execution, and full training orchestration."""

import os
from typing import Any, Callable, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.color_conversions import lab_to_rgb_torch
from src.training.checkpoints import save_checkpoint, load_checkpoint


def set_requires_grad(model: nn.Module, requires_grad: bool) -> None:
    for p in model.parameters():
        p.requires_grad = requires_grad


def compute_gradient_norm(model: nn.Module) -> float:
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def _make_grad_scaler(enabled: bool):
    """Create GradScaler compatible across PyTorch 2.0-2.11+ without deprecation warnings."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_step(
    L: torch.Tensor,
    ab: torch.Tensor,
    generator: nn.Module,
    discriminator: Optional[nn.Module],
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: Optional[torch.optim.Optimizer],
    scaler_g: Any,
    scaler_d: Any,
    criterion_chrom: nn.Module,
    perceptual_fn: Optional[nn.Module],
    adversarial_loss: Optional[nn.Module],
    exp_cfg: dict,
    device: torch.device,
    step_idx: int = 0,
    colorfulness_fn: Optional[nn.Module] = None,
    epoch: int = 1,
) -> dict[str, float]:
    use_amp = exp_cfg.get("use_amp", True) and device.type == "cuda"
    use_gan = discriminator is not None and exp_cfg.get("lambda_gan", 0.0) > 0.0
    gan_warmup_epochs = exp_cfg.get("gan_warmup_epochs", 0)
    gan_active = use_gan and (epoch > gan_warmup_epochs)
    d_update_every = exp_cfg.get("d_update_every", 1)
    grad_clip = exp_cfg.get("grad_clip_norm", 5.0)

    if hasattr(generator, "set_train_mode"):
        generator.set_train_mode()
    else:
        generator.train()
        if hasattr(generator, "encoder"):
            generator.encoder.eval()

    L = L.to(device, non_blocking=True)
    ab = ab.to(device, non_blocking=True)

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        fake_ab = generator(L)

    loss_d_val = 0.0
    d_real_mean = 0.0
    d_fake_mean = 0.0
    d_grad_norm = 0.0

    if gan_active and (step_idx % d_update_every == 0) and optimizer_d is not None and adversarial_loss is not None:
        discriminator.train()
        set_requires_grad(discriminator, True)
        optimizer_d.zero_grad(set_to_none=True)

        L_joint = torch.cat([L, L], dim=0)
        ab_joint = torch.cat([ab, fake_ab.detach()], dim=0)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            d_out = discriminator(L_joint, ab_joint)
            d_real, d_fake = torch.chunk(d_out, 2, dim=0)
            loss_d = adversarial_loss.d_loss(d_real, d_fake)

        scaler_d.scale(loss_d).backward()
        scaler_d.unscale_(optimizer_d)
        d_grad_norm = compute_gradient_norm(discriminator)
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
        scaler_d.step(optimizer_d)
        scaler_d.update()

        loss_d_val = float(loss_d.item())
        d_real_mean = float(d_real.detach().mean().item())
        d_fake_mean = float(d_fake.detach().mean().item())

    if discriminator is not None:
        set_requires_grad(discriminator, False)
        discriminator.eval()

    optimizer_g.zero_grad(set_to_none=True)

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        loss_chrom = criterion_chrom(fake_ab, ab)

        lambda_perc = exp_cfg.get("lambda_perceptual", 0.0)
        lambda_col = exp_cfg.get("lambda_colorfulness", 0.0)
        need_pred_rgb = (perceptual_fn is not None and lambda_perc > 0.0) or (
            colorfulness_fn is not None and lambda_col > 0.0
        )
        pred_rgb = lab_to_rgb_torch(L, fake_ab) if need_pred_rgb else None

        loss_perceptual = torch.tensor(0.0, device=device)
        if perceptual_fn is not None and lambda_perc > 0.0:
            real_rgb = lab_to_rgb_torch(L, ab)
            loss_perceptual = perceptual_fn(pred_rgb, real_rgb)

        loss_colorfulness = torch.tensor(0.0, device=device)
        if colorfulness_fn is not None and lambda_col > 0.0 and pred_rgb is not None:
            loss_colorfulness = colorfulness_fn(pred_rgb)

        loss_gan = torch.tensor(0.0, device=device)
        lambda_gan = exp_cfg.get("lambda_gan", 0.0)
        if gan_active and adversarial_loss is not None:
            d_fake_for_g = discriminator(L, fake_ab)
            loss_gan = adversarial_loss.g_loss(d_fake_for_g)

        loss_g = (
            exp_cfg.get("lambda_l1", 100.0) * loss_chrom
            + lambda_perc * loss_perceptual
            + lambda_gan * loss_gan
            + lambda_col * loss_colorfulness
        )

    scaler_g.scale(loss_g).backward()
    scaler_g.unscale_(optimizer_g)
    g_grad_norm = compute_gradient_norm(generator)
    torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
    scaler_g.step(optimizer_g)
    scaler_g.update()

    return {
        "loss_g": float(loss_g.item()),
        "loss_d": loss_d_val,
        "loss_chrom": float(loss_chrom.item()),
        "loss_perceptual": float(loss_perceptual.item()),
        "loss_gan": float(loss_gan.item()),
        "loss_colorfulness": float(loss_colorfulness.item()),
        "d_real_mean": d_real_mean,
        "d_fake_mean": d_fake_mean,
        "g_grad_norm": g_grad_norm,
        "d_grad_norm": d_grad_norm,
    }


class ColorizationTrainer:
    """End-to-end Trainer supporting resume, logging, and model selection."""

    def __init__(
        self,
        generator: nn.Module,
        discriminator: Optional[nn.Module],
        optimizer_g: torch.optim.Optimizer,
        optimizer_d: Optional[torch.optim.Optimizer],
        scheduler_g: Any,
        scheduler_d: Optional[Any],
        criterion_chrom: nn.Module,
        perceptual_fn: Optional[nn.Module],
        adversarial_loss: Optional[nn.Module],
        config: dict,
        device: torch.device,
        save_dir: str,
        colorfulness_fn: Optional[nn.Module] = None,
    ):
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device) if discriminator is not None else None
        self.optimizer_g = optimizer_g
        self.optimizer_d = optimizer_d
        self.scheduler_g = scheduler_g
        self.scheduler_d = scheduler_d
        self.criterion_chrom = criterion_chrom
        self.perceptual_fn = perceptual_fn.to(device) if perceptual_fn is not None else None
        self.adversarial_loss = adversarial_loss
        self.colorfulness_fn = colorfulness_fn.to(device) if colorfulness_fn is not None else None
        self.config = config
        self.device = device
        self.save_dir = save_dir

        use_amp = config.get("use_amp", True) and device.type == "cuda"
        self.scaler_g = _make_grad_scaler(enabled=use_amp)
        self.scaler_d = _make_grad_scaler(enabled=use_amp)

        self.history: list[dict[str, Any]] = []
        self.best_metric: float = float("inf")
        self.best_epoch: int = 0
        self.start_epoch: int = 1
        self.resume_step: int = 0
        self.global_step: int = 0
        self.exp_id: str = config.get("exp_id", "colorization_exp")

    def capture_state(
        self,
        epoch: int,
        is_best: bool = False,
        val_metrics: Optional[dict] = None,
    ) -> dict[str, Any]:
        """Capture complete training state, including all model/optimizer/scheduler/scaler weights and metrics."""
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "step": self.global_step,
            "generator_state_dict": self.generator.state_dict(),
            "discriminator_state_dict": self.discriminator.state_dict() if self.discriminator else None,
            "optimizer_g_state_dict": self.optimizer_g.state_dict(),
            "optimizer_d_state_dict": self.optimizer_d.state_dict() if self.optimizer_d else None,
            "scheduler_g_state_dict": self.scheduler_g.state_dict() if self.scheduler_g else None,
            "scheduler_d_state_dict": self.scheduler_d.state_dict() if self.scheduler_d else None,
            "scaler_g_state_dict": self.scaler_g.state_dict() if self.scaler_g else None,
            "scaler_d_state_dict": self.scaler_d.state_dict() if self.scaler_d else None,
            "history": list(self.history),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "exp_id": self.exp_id,
            "config": self.config,
            "val_metrics": val_metrics,
        }

    def save_state(
        self,
        epoch: int,
        path: str | os.PathLike,
        is_best: bool = False,
        val_metrics: Optional[dict] = None,
    ) -> None:
        """Save complete training state atomically."""
        state = self.capture_state(epoch, is_best=is_best, val_metrics=val_metrics)
        save_checkpoint(state, path)

    def load_state(
        self,
        path: str | os.PathLike,
        restore_rng: bool = True,
        expected_exp_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Restore complete state from checkpoint into this trainer instance.

        Enforces experiment identity verification to prevent resuming across mismatched experiments.
        """
        meta = load_checkpoint(
            path=path,
            generator=self.generator,
            discriminator=self.discriminator,
            optimizer_g=self.optimizer_g,
            optimizer_d=self.optimizer_d,
            scheduler_g=self.scheduler_g,
            scheduler_d=self.scheduler_d,
            scaler_g=self.scaler_g,
            scaler_d=self.scaler_d,
            restore_rng=restore_rng,
            device=self.device,
        )

        # Experiment identity verification
        ckpt_exp_id = meta.get("exp_id")
        target_exp_id = expected_exp_id or self.exp_id
        if ckpt_exp_id and target_exp_id and ckpt_exp_id != target_exp_id:
            raise ValueError(
                f"Checkpoint experiment ID mismatch!\n"
                f"Checkpoint at '{path}' belongs to experiment: '{ckpt_exp_id}',\n"
                f"but current trainer is configured for:         '{target_exp_id}'.\n"
                f"Resuming cross-experiment checkpoints is strictly forbidden to preserve scientific integrity."
            )

        self.start_epoch = meta.get("epoch", 0) + 1
        self.global_step = meta.get("global_step", meta.get("step", 0))
        if "history" in meta and meta["history"] is not None:
            self.history = list(meta["history"])
        if "best_metric" in meta and meta["best_metric"] is not None:
            self.best_metric = meta["best_metric"]
        if "best_epoch" in meta and meta["best_epoch"] is not None:
            self.best_epoch = meta["best_epoch"]
        if ckpt_exp_id:
            self.exp_id = ckpt_exp_id
        return meta

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> dict[str, float]:
        running = {
            "loss_g": 0.0,
            "loss_d": 0.0,
            "loss_chrom": 0.0,
            "loss_perceptual": 0.0,
            "loss_gan": 0.0,
            "loss_colorfulness": 0.0,
            "d_real_mean": 0.0,
            "d_fake_mean": 0.0,
            "g_grad_norm": 0.0,
            "d_grad_norm": 0.0,
        }
        steps_counted = 0

        try:
            from tqdm import tqdm
            show_bar = len(dataloader) > 10
        except ImportError:
            show_bar = False

        iterator = tqdm(dataloader, desc=f"Epoch {epoch:02d}", leave=True, mininterval=2.0) if show_bar else dataloader
        for step_idx, batch in enumerate(iterator):
            if epoch == self.start_epoch and step_idx < self.resume_step:
                continue

            self.global_step += 1
            L = batch["L"]
            ab = batch["ab"]

            metrics = train_step(
                L=L,
                ab=ab,
                generator=self.generator,
                discriminator=self.discriminator,
                optimizer_g=self.optimizer_g,
                optimizer_d=self.optimizer_d,
                scaler_g=self.scaler_g,
                scaler_d=self.scaler_d,
                criterion_chrom=self.criterion_chrom,
                perceptual_fn=self.perceptual_fn,
                adversarial_loss=self.adversarial_loss,
                exp_cfg=self.config,
                device=self.device,
                step_idx=step_idx,
                colorfulness_fn=self.colorfulness_fn,
                epoch=epoch,
            )

            for k in running:
                running[k] += metrics[k]
            steps_counted += 1

            if show_bar and (step_idx % 25 == 0):
                iterator.set_postfix(
                    g=f"{running['loss_g'] / steps_counted:.3f}",
                    d=f"{running['loss_d'] / steps_counted:.3f}",
                )

        avg_metrics = {k: running[k] / max(1, steps_counted) for k in running}
        return avg_metrics
