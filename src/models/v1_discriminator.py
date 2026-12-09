"""Version 1 PatchGAN Discriminator with BatchNorm (strictly matching historical checkpoints)."""

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """Conditional 70x70 PatchGAN Discriminator with BatchNorm layers.

    Note: Used for V1 evaluation and diagnostic inspection. Contains BatchNorm
    which suffered train/eval mismatch in V1 training.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, 4, stride=1, padding=1),
        )

    def forward(self, L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        x = torch.cat([L, ab], dim=1)
        return self.model(x)


def build_v1_discriminator() -> PatchGANDiscriminator:
    return PatchGANDiscriminator(in_channels=3)
