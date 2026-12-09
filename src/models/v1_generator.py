"""Version 1 Generator and submodules (strictly matching historical checkpoints)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class ConvBlock(nn.Module):
    """Standard double convolution block with BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResNetEncoder(nn.Module):
    """Frozen ResNet50 encoder extracting hierarchical multiscale feature maps."""

    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.layer1(self.maxpool(x1))
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)
        return x1, x2, x3, x4, x5


class ResNetDecoder(nn.Module):
    """U-Net style decoder with bilinear upsampling and skip-concatenation."""

    def __init__(self):
        super().__init__()
        self.dec4 = ConvBlock(2048 + 1024, 512)
        self.dec3 = ConvBlock(512 + 512, 256)
        self.dec2 = ConvBlock(256 + 256, 128)
        self.dec1 = ConvBlock(128 + 64, 64)

        self.final = nn.Sequential(
            ConvBlock(64, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 2, 3, padding=1),
            nn.Tanh(),
        )

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        x4: torch.Tensor,
        x5: torch.Tensor,
    ) -> torch.Tensor:
        x = F.interpolate(x5, size=x4.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec4(torch.cat([x, x4], dim=1))

        x = F.interpolate(x, size=x3.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec3(torch.cat([x, x3], dim=1))

        x = F.interpolate(x, size=x2.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat([x, x2], dim=1))

        x = F.interpolate(x, size=x1.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat([x, x1], dim=1))

        return self.final(x)


class ColorizationGenerator(nn.Module):
    """Complete V1 Colorization Generator."""

    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.encoder = ResNetEncoder(resnet)
        self.decoder = ResNetDecoder()

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        x = L.repeat(1, 3, 1, 1)
        x = (x + 1.0) / 2.0
        x = (x - self.mean) / self.std
        features = self.encoder(x)
        return self.decoder(*features)


def build_v1_generator(pretrained: bool = True) -> ColorizationGenerator:
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    backbone = resnet50(weights=weights)
    return ColorizationGenerator(backbone)
