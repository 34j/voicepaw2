"""Zero-GAN Residual MeanFlow architectures for voicepaw2."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .architectures import (
    ALL_ARCHS,
    ConditionEncoder,
    ConvNeXtSnakeUNetBackbone,
    DeltaNetHybridBackbone,
    ResidualMeanFlowVC,
    RWKV7Backbone,
    TrainLoss,
)

if TYPE_CHECKING:
    from voicepaw2.config import ArchName


def create_model(
    arch: ArchName,
    num_speakers: int,
    *,
    model_dim: int = 384,
    num_layers: int = 8,
    num_heads: int = 8,
    content_dim: int = 1024,
) -> ResidualMeanFlowVC:
    """Instantiate one of the Zero-GAN Residual MeanFlow architectures."""
    return ResidualMeanFlowVC(
        arch=arch,
        num_speakers=num_speakers,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        content_dim=content_dim,
    )


__all__ = [
    "ALL_ARCHS",
    "ConditionEncoder",
    "ConvNeXtSnakeUNetBackbone",
    "DeltaNetHybridBackbone",
    "RWKV7Backbone",
    "ResidualMeanFlowVC",
    "TrainLoss",
    "create_model",
]
