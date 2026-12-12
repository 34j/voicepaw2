"""Model registry and factory for voicepaw2's three distinct VC paradigms."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .common import ModelOutput
from .dual_formant import DualStreamFormantModel
from .flow_instrument import FlowInstrumentModel
from .harmonic_instrument import HarmonicInstrumentModel

if TYPE_CHECKING:
    from torch import nn

    from voicepaw2.config import ArchName, AudioConfig, FeatureConfig, ModelConfig

ALL_ARCHS: tuple[ArchName, ...] = (
    "harmonic_instrument",
    "flow_instrument",
    "dual_formant",
)


def create_model(
    audio_cfg: AudioConfig,
    feat_cfg: FeatureConfig,
    model_cfg: ModelConfig,
) -> nn.Module:
    """Instantiate one of the three voicepaw2 architectures from config."""
    if model_cfg.arch == "harmonic_instrument":
        return HarmonicInstrumentModel(audio_cfg, feat_cfg, model_cfg)
    if model_cfg.arch == "flow_instrument":
        return FlowInstrumentModel(audio_cfg, feat_cfg, model_cfg)
    if model_cfg.arch == "dual_formant":
        return DualStreamFormantModel(audio_cfg, feat_cfg, model_cfg)
    msg = f"Unknown architecture: {model_cfg.arch}"
    raise ValueError(msg)


__all__ = [
    "ALL_ARCHS",
    "DualStreamFormantModel",
    "FlowInstrumentModel",
    "HarmonicInstrumentModel",
    "ModelOutput",
    "create_model",
]
