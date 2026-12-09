"""Models module."""

from src.models.attention import AttentionGate, ChannelAttention, SpatialAttention, CBAM
from src.models.v1_generator import (
    ConvBlock,
    ResNetEncoder,
    ResNetDecoder,
    ColorizationGenerator,
    build_v1_generator,
)
from src.models.v1_discriminator import PatchGANDiscriminator, build_v1_discriminator
from src.models.v2_generator import (
    ResNetEncoderV2,
    ResNetDecoderV2,
    ColorizationGeneratorV2,
    build_v2_generator,
)
from src.models.v2_discriminator import (
    SpectralPatchGANDiscriminator,
    build_v2_discriminator,
)
from src.models.ddcolor_wrapper import (
    DDColorBenchmarkModel,
    DDCOLOR_METADATA,
    DIFFUSION_EXPLORATORY_METADATA,
)

__all__ = [
    "AttentionGate",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "ConvBlock",
    "ResNetEncoder",
    "ResNetDecoder",
    "ColorizationGenerator",
    "build_v1_generator",
    "PatchGANDiscriminator",
    "build_v1_discriminator",
    "ResNetEncoderV2",
    "ResNetDecoderV2",
    "ColorizationGeneratorV2",
    "build_v2_generator",
    "SpectralPatchGANDiscriminator",
    "build_v2_discriminator",
    "DDColorBenchmarkModel",
    "DDCOLOR_METADATA",
    "DIFFUSION_EXPLORATORY_METADATA",
]
