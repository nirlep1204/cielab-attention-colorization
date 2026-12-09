"""Optimizer and Learning Rate Scheduler configuration."""

import math
from typing import Callable, Optional
import torch
import torch.nn as nn


def make_cosine_lr_lambda(total_epochs: int, min_factor: float = 0.05) -> Callable[[int], float]:
    def lr_lambda(epoch: int) -> float:
        progress = min(1.0, max(0.0, float(epoch) / float(max(1, total_epochs))))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine_decay

    return lr_lambda


def build_optimizers_and_schedulers(
    generator: nn.Module,
    discriminator: Optional[nn.Module],
    config: dict,
) -> tuple[
    torch.optim.Optimizer,
    Optional[torch.optim.Optimizer],
    torch.optim.lr_scheduler.LambdaLR,
    Optional[torch.optim.lr_scheduler.LambdaLR],
]:
    lr_g = config.get("lr_g", 2e-4)
    lr_d = config.get("lr_d", 1e-4)
    encoder_lr_mult = config.get("encoder_lr_mult", 0.1)
    total_epochs = config.get("epochs", 10)

    enc_params = [p for p in generator.encoder.parameters() if p.requires_grad]
    dec_params = [p for p in generator.decoder.parameters() if p.requires_grad]

    param_groups = []
    if len(enc_params) > 0:
        param_groups.append({"params": enc_params, "lr": lr_g * encoder_lr_mult})
    param_groups.append({"params": dec_params, "lr": lr_g})

    optimizer_g = torch.optim.Adam(param_groups, betas=(0.5, 0.999))
    scheduler_g = torch.optim.lr_scheduler.LambdaLR(
        optimizer_g, lr_lambda=make_cosine_lr_lambda(total_epochs, min_factor=0.05)
    )

    optimizer_d = None
    scheduler_d = None
    if discriminator is not None:
        optimizer_d = torch.optim.Adam(
            discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999)
        )
        scheduler_d = torch.optim.lr_scheduler.LambdaLR(
            optimizer_d, lr_lambda=make_cosine_lr_lambda(total_epochs, min_factor=0.05)
        )

    return optimizer_g, optimizer_d, scheduler_g, scheduler_d
