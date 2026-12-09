"""Version 2 Improved Generator with Attention Gates and Flexible Layer Unfreezing."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from src.models.v1_generator import ConvBlock
from src.models.attention import AttentionGate


class ResNetEncoderV2(nn.Module):
    """ResNet50 encoder supporting controlled layer unfreezing and frozen BN enforcement."""

    def __init__(self, resnet: nn.Module, unfreeze_from: str = "none"):
        super().__init__()
        self.unfreeze_from = unfreeze_from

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

        unfreeze_map = {
            "none": [],
            "layer4": [self.layer4],
            "layer3": [self.layer3, self.layer4],
        }
        if unfreeze_from not in unfreeze_map:
            raise ValueError(f"Unsupported unfreeze_from={unfreeze_from}. Choose from {list(unfreeze_map.keys())}")

        for module in unfreeze_map[unfreeze_from]:
            for parameter in module.parameters():
                parameter.requires_grad = True

    def set_frozen_bn_eval(self) -> None:
        frozen_modules = [self.conv1, self.bn1, self.relu, self.maxpool, self.layer1, self.layer2]
        if self.unfreeze_from in ("none", "layer4"):
            frozen_modules.append(self.layer3)
        if self.unfreeze_from == "none":
            frozen_modules.append(self.layer4)

        for module in frozen_modules:
            module.eval()
            if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                for p in module.parameters():
                    p.requires_grad = False

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.layer1(self.maxpool(x1))
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)
        return x1, x2, x3, x4, x5


def icnr_init_(tensor: torch.Tensor, scale: int = 2, initializer=nn.init.kaiming_normal_) -> None:
    """ICNR initialization (Aitken et al., 2017) for sub-pixel convolution to avoid grid artifacts."""
    ni, nf, h, w = tensor.shape
    ni2 = int(ni / (scale ** 2))
    if ni2 <= 0:
        initializer(tensor)
        return
    k = initializer(torch.zeros([ni2, nf, h, w], device=tensor.device, dtype=tensor.dtype))
    k = k.repeat_interleave(scale ** 2, dim=0)
    with torch.no_grad():
        tensor.copy_(k)


class PixelShuffleUpsample(nn.Module):
    """DeOldify-inspired 2x sub-pixel upsampling block with ICNR initialization."""

    def __init__(self, in_channels: int, scale: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * (scale ** 2), kernel_size=1)
        icnr_init_(self.conv.weight, scale=scale)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
        self.shuffle = nn.PixelShuffle(scale)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, target_size: tuple[int, int] | None = None) -> torch.Tensor:
        out = self.act(self.shuffle(self.conv(x)))
        if target_size is not None and out.shape[2:] != target_size:
            out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
        return out


class ResNetDecoderV2(nn.Module):
    """U-Net decoder equipped with Attention Gates and configurable upsampling."""

    def __init__(self, use_attention: bool = True, upsample_mode: str = "bilinear"):
        super().__init__()
        if upsample_mode not in ("bilinear", "pixelshuffle"):
            raise ValueError(f"Unsupported upsample_mode={upsample_mode}. Choose 'bilinear' or 'pixelshuffle'.")
        self.use_attention = use_attention
        self.upsample_mode = upsample_mode

        self.dec4 = ConvBlock(2048 + 1024, 512)
        self.dec3 = ConvBlock(512 + 512, 256)
        self.dec2 = ConvBlock(256 + 256, 128)
        self.dec1 = ConvBlock(128 + 64, 64)

        if upsample_mode == "pixelshuffle":
            self.up4 = PixelShuffleUpsample(2048)
            self.up3 = PixelShuffleUpsample(512)
            self.up2 = PixelShuffleUpsample(256)
            self.up1 = PixelShuffleUpsample(128)

        if use_attention:
            self.att4 = AttentionGate(2048, 1024, 512)
            self.att3 = AttentionGate(512, 512, 256)
            self.att2 = AttentionGate(256, 256, 128)
            self.att1 = AttentionGate(128, 64, 32)

        final_upsample = (
            PixelShuffleUpsample(64)
            if upsample_mode == "pixelshuffle"
            else nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )
        self.final = nn.Sequential(
            ConvBlock(64, 64),
            final_upsample,
            nn.Conv2d(64, 2, 3, padding=1),
            nn.Tanh(),
        )

    def _upsample(self, x: torch.Tensor, target: torch.Tensor, up_module_name: str) -> torch.Tensor:
        if self.upsample_mode == "pixelshuffle":
            return getattr(self, up_module_name)(x, target_size=target.shape[2:])
        return F.interpolate(x, size=target.shape[2:], mode="bilinear", align_corners=False)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        x4: torch.Tensor,
        x5: torch.Tensor,
    ) -> torch.Tensor:
        s4 = self.att4(x5, x4) if self.use_attention else x4
        x = self._upsample(x5, x4, "up4")
        x = self.dec4(torch.cat([x, s4], dim=1))

        s3 = self.att3(x, x3) if self.use_attention else x3
        x = self._upsample(x, x3, "up3")
        x = self.dec3(torch.cat([x, s3], dim=1))

        s2 = self.att2(x, x2) if self.use_attention else x2
        x = self._upsample(x, x2, "up2")
        x = self.dec2(torch.cat([x, s2], dim=1))

        s1 = self.att1(x, x1) if self.use_attention else x1
        x = self._upsample(x, x1, "up1")
        x = self.dec1(torch.cat([x, s1], dim=1))

        return self.final(x)


class ColorizationGeneratorV2(nn.Module):
    """Complete V2 Colorization Generator with Attention and Layer-Unfreezing."""

    def __init__(
        self,
        resnet: nn.Module,
        unfreeze_from: str = "none",
        use_attention: bool = True,
        upsample_mode: str = "bilinear",
    ):
        super().__init__()
        self.encoder = ResNetEncoderV2(resnet, unfreeze_from=unfreeze_from)
        self.decoder = ResNetDecoderV2(use_attention=use_attention, upsample_mode=upsample_mode)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def set_train_mode(self) -> None:
        self.train()
        self.encoder.set_frozen_bn_eval()

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        x = L.repeat(1, 3, 1, 1)
        x = (x + 1.0) / 2.0
        x = (x - self.mean) / self.std
        features = self.encoder(x)
        return self.decoder(*features)


def build_v2_generator(
    unfreeze_from: str = "layer3",
    use_attention: bool = True,
    pretrained: bool = True,
    upsample_mode: str = "bilinear",
) -> ColorizationGeneratorV2:
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    backbone = resnet50(weights=weights)
    return ColorizationGeneratorV2(
        backbone,
        unfreeze_from=unfreeze_from,
        use_attention=use_attention,
        upsample_mode=upsample_mode,
    )
