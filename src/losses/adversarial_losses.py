"""Adversarial loss implementations: Hinge loss and BCEWithLogits."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HingeAdversarialLoss(nn.Module):
    """Geometric Hinge loss for stabilized GAN training with Spectral Normalization."""

    def __init__(self):
        super().__init__()

    def d_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        loss_real = torch.mean(F.relu(1.0 - real_logits))
        loss_fake = torch.mean(F.relu(1.0 + fake_logits))
        return loss_real + loss_fake

    def g_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        return -torch.mean(fake_logits)


class BCEAdversarialLoss(nn.Module):
    """Standard conditional GAN loss with BCEWithLogits."""

    def __init__(self):
        super().__init__()
        self.criterion = nn.BCEWithLogitsLoss()

    def d_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        real_targets = torch.ones_like(real_logits)
        fake_targets = torch.zeros_like(fake_logits)
        loss_real = self.criterion(real_logits, real_targets)
        loss_fake = self.criterion(fake_logits, fake_targets)
        return (loss_real + loss_fake) * 0.5

    def g_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        real_targets = torch.ones_like(fake_logits)
        return self.criterion(fake_logits, real_targets)


def build_adversarial_loss(loss_type: str = "hinge") -> nn.Module:
    t = loss_type.lower()
    if t == "hinge":
        return HingeAdversarialLoss()
    if t in ("bce", "vanilla"):
        return BCEAdversarialLoss()
    raise ValueError(f"Unknown adversarial loss_type: {loss_type}")
