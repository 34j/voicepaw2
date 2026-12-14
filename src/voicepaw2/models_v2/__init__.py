"""Next-generation 2026 Zero-GAN Residual MeanFlow architectures for voicepaw2."""

from __future__ import annotations

from .architectures import (
    ALL_V2_ARCHS,
    ConditionEncoderV2,
    ConvNeXtSnakeUNetBackbone,
    DeltaNetHybridBackbone,
    ResidualMeanFlowVC,
    RWKV7Backbone,
    V2ArchName,
    V2TrainLoss,
)


def create_v2_model(
    arch: V2ArchName,
    num_speakers: int,
    *,
    model_dim: int = 384,
    num_layers: int = 8,
    num_heads: int = 8,
) -> ResidualMeanFlowVC:
    """Instantiate one of the 2026 Zero-GAN Residual MeanFlow architectures."""
    return ResidualMeanFlowVC(
        arch=arch,
        num_speakers=num_speakers,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
    )


__all__ = [
    "ALL_V2_ARCHS",
    "ConditionEncoderV2",
    "ConvNeXtSnakeUNetBackbone",
    "DeltaNetHybridBackbone",
    "RWKV7Backbone",
    "ResidualMeanFlowVC",
    "V2ArchName",
    "V2TrainLoss",
    "create_v2_model",
]
