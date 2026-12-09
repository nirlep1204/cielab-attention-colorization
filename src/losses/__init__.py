"""Losses module."""

from src.losses.chrominance_losses import (
    CharbonnierLoss,
    ChromaReweightedL1Loss,
    ColorfulnessLoss,
    build_chrominance_loss,
)
from src.losses.perceptual_losses import (
    VGG19PerceptualLoss,
    ResNetPerceptualLoss,
    build_perceptual_loss,
)
from src.losses.adversarial_losses import (
    HingeAdversarialLoss,
    BCEAdversarialLoss,
    build_adversarial_loss,
)

__all__ = [
    "CharbonnierLoss",
    "ChromaReweightedL1Loss",
    "ColorfulnessLoss",
    "build_chrominance_loss",
    "VGG19PerceptualLoss",
    "ResNetPerceptualLoss",
    "build_perceptual_loss",
    "HingeAdversarialLoss",
    "BCEAdversarialLoss",
    "build_adversarial_loss",
]
