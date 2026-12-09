"""Perceptual loss modules using pretrained VGG19 and ResNet50 backbones."""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import resnet50, ResNet50_Weights

from src.models.v1_generator import ResNetEncoder


class VGG19PerceptualLoss(nn.Module):
    """Multiscale perceptual loss using frozen VGG19 feature representations."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        vgg_features = models.vgg19(weights=weights).features

        self.slice1 = nn.Sequential(*list(vgg_features.children())[:4])
        self.slice2 = nn.Sequential(*list(vgg_features.children())[4:9])
        self.slice3 = nn.Sequential(*list(vgg_features.children())[9:18])
        self.slice4 = nn.Sequential(*list(vgg_features.children())[18:27])

        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.layer_weights = [1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0]
        self.eval()

    def train(self, mode: bool = True) -> nn.Module:
        return super().train(False)

    def forward(self, pred_rgb: torch.Tensor, real_rgb: torch.Tensor) -> torch.Tensor:
        pred = (pred_rgb - self.mean) / self.std
        real = (real_rgb - self.mean) / self.std

        loss = torch.tensor(0.0, device=pred.device)
        p_feat = pred
        r_feat = real
        for sl, w in zip([self.slice1, self.slice2, self.slice3, self.slice4], self.layer_weights):
            p_feat = sl(p_feat)
            with torch.no_grad():
                r_feat = sl(r_feat)
            loss = loss + w * F.l1_loss(p_feat, r_feat)
        return loss


class ResNetPerceptualLoss(nn.Module):
    """Historical V1 perceptual loss using frozen ResNet50 encoder features."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        self.encoder = ResNetEncoder(backbone)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.layer_weights = [1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0]
        self.eval()

    def train(self, mode: bool = True) -> nn.Module:
        return super().train(False)

    def forward(self, pred_rgb: torch.Tensor, real_rgb: torch.Tensor) -> torch.Tensor:
        pred = (pred_rgb - self.mean) / self.std
        real = (real_rgb - self.mean) / self.std

        p_feats = self.encoder(pred)
        with torch.no_grad():
            r_feats = self.encoder(real)

        loss = torch.tensor(0.0, device=pred.device)
        for pf, rf, w in zip(p_feats, r_feats, self.layer_weights):
            loss = loss + w * F.l1_loss(pf, rf)
        return loss


def build_perceptual_loss(
    perceptual_type: Optional[str] = "vgg19", pretrained: bool = True
) -> Optional[nn.Module]:
    if perceptual_type is None or perceptual_type == "none":
        return None
    if perceptual_type == "vgg19":
        return VGG19PerceptualLoss(pretrained=pretrained)
    if perceptual_type == "resnet50":
        return ResNetPerceptualLoss(pretrained=pretrained)
    raise ValueError(f"Unknown perceptual_type: {perceptual_type}")
