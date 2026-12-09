"""Version 2 PatchGAN Discriminator with Spectral Normalization and no BatchNorm."""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class SpectralPatchGANDiscriminator(nn.Module):
    """Conditional 70x70 PatchGAN Discriminator with Spectral Normalization.

    Eliminating BatchNorm prevents batch statistics leakage between real and fake
    samples, while Spectral Normalization bounds the Lipschitz constant to <= 1.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.model = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 512, 4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(512, 1, 4, stride=1, padding=1)),
        )

    def forward(self, L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        x = torch.cat([L, ab], dim=1)
        return self.model(x)


def build_v2_discriminator() -> SpectralPatchGANDiscriminator:
    return SpectralPatchGANDiscriminator(in_channels=3)
