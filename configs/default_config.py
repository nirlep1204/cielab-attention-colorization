"""Centralized experiment configuration and experiment definitions."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExperimentConfig:
    exp_id: str
    name: str
    architecture: str
    unfreeze_from: str = "none"
    use_attention: bool = False
    upsample_mode: str = "bilinear"
    discriminator_type: Optional[str] = None
    loss_chrom: str = "l1"
    chroma_alpha: float = 2.0
    perceptual_type: Optional[str] = None
    adversarial_loss_type: Optional[str] = None
    lambda_l1: float = 100.0
    lambda_perceptual: float = 0.0
    lambda_gan: float = 0.0
    lambda_colorfulness: float = 0.0
    gan_warmup_epochs: int = 0
    lr_g: float = 2e-4
    lr_d: float = 1e-4
    encoder_lr_mult: float = 0.1
    d_update_every: int = 1
    grad_clip_norm: float = 5.0
    batch_size: int = 8
    epochs: int = 10
    image_size: int = 256
    resize_size: int = 286
    seed: int = 42
    use_amp: bool = True
    checkpoint_dir: str = "checkpoints"
    status: str = "implemented_not_run"
    notes: str = ""


# Default base configuration
DEFAULT_CONFIG = {
    "image_size": 256,
    "resize_size": 286,
    "batch_size": 8,
    "num_workers": 2,
    "seed": 42,
    "use_amp": True,
    "min_fid_samples": 2048,
    "v1_historical_val_size": 5000,
    "v2_val_size": 5000,
    "v2_test_size": 5000,
}

# Controlled Ablation Experiment Registry
EXPERIMENT_REGISTRY: dict[str, ExperimentConfig] = {
    "exp_A_grayscale": ExperimentConfig(
        exp_id="exp_A_grayscale",
        name="Grayscale Baseline (a=0, b=0)",
        architecture="Zero-Chrominance Dummy Predictor",
        status="fully_evaluated",
        notes="Non-parametric sanity baseline.",
    ),
    "v1_epoch8": ExperimentConfig(
        exp_id="v1_epoch8",
        name="Historical V1 (Epoch 8 Checkpoint)",
        architecture="ResNet50 Encoder (Frozen) + U-Net Decoder",
        discriminator_type="PatchGAN_BatchNorm",
        loss_chrom="l1",
        perceptual_type="resnet50",
        adversarial_loss_type="bce",
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=1.0,
        status="fully_evaluated",
        notes="Historical best-SSIM checkpoint (SSIM=0.9256).",
    ),
    "v1_epoch10": ExperimentConfig(
        exp_id="v1_epoch10",
        name="Historical V1 (Epoch 10 Checkpoint)",
        architecture="ResNet50 Encoder (Frozen) + U-Net Decoder",
        discriminator_type="PatchGAN_BatchNorm",
        loss_chrom="l1",
        perceptual_type="resnet50",
        adversarial_loss_type="bce",
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=1.0,
        status="fully_evaluated",
        notes="Historical best-PSNR/L1 checkpoint (PSNR=24.55 dB).",
    ),
    "exp_B_l1_only": ExperimentConfig(
        exp_id="exp_B_l1_only",
        name="Ablation B: L1 Regression Only",
        architecture="ResNet50 Encoder (Frozen) + U-Net Decoder",
        loss_chrom="l1",
        perceptual_type=None,
        adversarial_loss_type=None,
        lambda_l1=100.0,
        lambda_perceptual=0.0,
        lambda_gan=0.0,
        status="implemented_not_run",
        notes="Direct continuous L1 regression in CIELAB.",
    ),
    "exp_C0_resnet_perceptual": ExperimentConfig(
        exp_id="exp_C0_resnet_perceptual",
        name="Ablation C0: L1 + ResNet50 Perceptual",
        architecture="ResNet50 Encoder (Frozen) + U-Net Decoder",
        loss_chrom="l1",
        perceptual_type="resnet50",
        adversarial_loss_type=None,
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=0.0,
        status="implemented_not_run",
        notes="Isolates the historical ResNet50 perceptual loss without GAN.",
    ),
    "exp_C_vgg19_perceptual": ExperimentConfig(
        exp_id="exp_C_vgg19_perceptual",
        name="Ablation C: L1 + VGG19 Perceptual",
        architecture="ResNet50 Encoder (Frozen) + U-Net Decoder",
        loss_chrom="l1",
        perceptual_type="vgg19",
        adversarial_loss_type=None,
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=0.0,
        status="implemented_not_run",
        notes="Multiscale VGG19 perceptual supervision.",
    ),
    "exp_D_sn_gan": ExperimentConfig(
        exp_id="exp_D_sn_gan",
        name="Ablation D: Spectral-Normalized GAN + Hinge Loss",
        architecture="ResNet50 Encoder (Frozen) + U-Net Decoder",
        discriminator_type="SpectralPatchGAN_NoBN",
        loss_chrom="l1",
        perceptual_type="vgg19",
        adversarial_loss_type="hinge",
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=1.0,
        status="implemented_not_run",
        notes="Corrected adversarial training with Spectral Normalization and Hinge loss.",
    ),
    "exp_E_v2_full": ExperimentConfig(
        exp_id="exp_E_v2_full",
        name="Version 2 Full: Attention U-Net + L3/L4 Fine-Tuning + SN-GAN",
        architecture="ColorizationGeneratorV2 (Attention + Unfreeze L3/L4)",
        unfreeze_from="layer3",
        use_attention=True,
        discriminator_type="SpectralPatchGAN_NoBN",
        loss_chrom="charbonnier",
        perceptual_type="vgg19",
        adversarial_loss_type="hinge",
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=1.0,
        lr_g=2e-4,
        lr_d=1e-4,
        encoder_lr_mult=0.1,
        status="implemented_not_run",
        notes="Complete upgraded V2 architecture.",
    ),
    "exp_E_L4_layer4_only": ExperimentConfig(
        exp_id="exp_E_L4_layer4_only",
        name="Ablation E_L4: Layer 4 Only Fine-Tuning",
        architecture="ColorizationGeneratorV2 (Attention + Unfreeze L4 Only)",
        unfreeze_from="layer4",
        use_attention=True,
        discriminator_type="SpectralPatchGAN_NoBN",
        loss_chrom="charbonnier",
        perceptual_type="vgg19",
        adversarial_loss_type="hinge",
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=1.0,
        lr_g=2e-4,
        lr_d=1e-4,
        encoder_lr_mult=0.1,
        status="implemented_not_run",
        notes="Tests whether fine-tuning layer 4 alone is sufficient (ceteris paribus vs Exp E).",
    ),
    "exp_E_Chroma_reweighted": ExperimentConfig(
        exp_id="exp_E_Chroma_reweighted",
        name="Ablation E_Chroma: Saturation Reweighted Loss",
        architecture="ColorizationGeneratorV2 (Attention + Unfreeze L3/L4)",
        unfreeze_from="layer3",
        use_attention=True,
        discriminator_type="SpectralPatchGAN_NoBN",
        loss_chrom="chroma_reweighted_l1",
        chroma_alpha=2.0,
        perceptual_type="vgg19",
        adversarial_loss_type="hinge",
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=1.0,
        lr_g=2e-4,
        lr_d=1e-4,
        encoder_lr_mult=0.1,
        status="implemented_not_run",
        notes="Dynamic saturation reweighting to combat desaturation collapse (ceteris paribus vs Exp E).",
    ),
    "exp_F_nogan_ddcolor": ExperimentConfig(
        exp_id="exp_F_nogan_ddcolor",
        name="Ablation F: V2 + PixelShuffle/ICNR + NoGAN Warmup + DDColor Colorfulness Loss",
        architecture="ColorizationGeneratorV2 (Attention + Unfreeze L3/L4 + PixelShuffle ICNR)",
        unfreeze_from="layer3",
        use_attention=True,
        upsample_mode="pixelshuffle",
        discriminator_type="SpectralPatchGAN_NoBN",
        loss_chrom="charbonnier",
        perceptual_type="vgg19",
        adversarial_loss_type="hinge",
        lambda_l1=100.0,
        lambda_perceptual=10.0,
        lambda_gan=1.0,
        lambda_colorfulness=0.5,
        gan_warmup_epochs=3,
        lr_g=2e-4,
        lr_d=1e-4,
        encoder_lr_mult=0.1,
        status="implemented_not_run",
        notes="Synthesizes DeOldify (NoGAN warmup + PixelShuffle/ICNR) and DDColor (Hasler-Susstrunk Colorfulness Loss).",
    ),
    "ddcolor_pretrained_benchmark": ExperimentConfig(
        exp_id="ddcolor_pretrained_benchmark",
        name="DDColor Pretrained Benchmark (ICCV 2023)",
        architecture="Dual-Decoder Colorization Transformer (DDColor)",
        status="implemented_not_run",
        notes="Dedicated external state-of-the-art quantitative benchmark.",
    ),
}
