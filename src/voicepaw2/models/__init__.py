"""2026 Zero-GAN Improved MeanFlow architectures for voicepaw2."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .architectures import (
    ALL_ARCHS,
    ConditionEncoder,
    DeltaProductMHCBackbone,
    ImprovedMeanFlowVC,
    OrthogonalConditionEncoder,
    ResidualMeanFlowVC,
    RWKV7ConvNeXtSnakeBackbone,
    TrainLoss,
    ZipformerMHCBackbone,
)
from .blocks import extract_lora_state_dict, inject_lora

if TYPE_CHECKING:
    from voicepaw2.config import ArchName, BottleneckType


def create_model(
    arch: ArchName,
    num_speakers: int,
    *,
    model_dim: int = 384,
    num_layers: int = 8,
    num_heads: int = 8,
    content_dim: int = 816,
    bottleneck_type: BottleneckType = "tanh",
    use_imf_jvp: bool = True,
    energy_balanced_loss: bool = True,
    dispersive_weight: float = 0.05,
    diff_mel_weight: float = 0.25,
) -> ImprovedMeanFlowVC:
    """Instantiate one of the 2026 Zero-GAN Improved MeanFlow VC architectures."""
    return ImprovedMeanFlowVC(
        arch=arch,
        num_speakers=num_speakers,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        content_dim=content_dim,
        bottleneck_type=bottleneck_type,
        use_imf_jvp=use_imf_jvp,
        energy_balanced_loss=energy_balanced_loss,
        dispersive_weight=dispersive_weight,
        diff_mel_weight=diff_mel_weight,
    )


__all__ = [
    "ALL_ARCHS",
    "ConditionEncoder",
    "DeltaProductMHCBackbone",
    "ImprovedMeanFlowVC",
    "OrthogonalConditionEncoder",
    "RWKV7ConvNeXtSnakeBackbone",
    "ResidualMeanFlowVC",
    "TrainLoss",
    "ZipformerMHCBackbone",
    "create_model",
    "extract_lora_state_dict",
    "inject_lora",
]
