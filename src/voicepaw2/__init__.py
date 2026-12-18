"""voicepaw2: Realtime musical-instrument Japanese voice conversion."""

from .config import (
    AdaptConfig,
    ArchName,
    AudioConfig,
    ConvertConfig,
    TrainConfig,
    VocoderFinetuneConfig,
)
from .content import calibrate_source_profile
from .dsp import SourceProfile
from .models import ALL_ARCHS, create_model
from .trainer import VoiceConverter, adapt_few_shot, evaluate_checkpoint, run_arena, train_model
from .vocoder_ft import finetune_bigvgan_vocoder

__version__ = "0.0.0"

__all__ = [
    "ALL_ARCHS",
    "AdaptConfig",
    "ArchName",
    "AudioConfig",
    "ConvertConfig",
    "SourceProfile",
    "TrainConfig",
    "VocoderFinetuneConfig",
    "VoiceConverter",
    "__version__",
    "adapt_few_shot",
    "calibrate_source_profile",
    "create_model",
    "evaluate_checkpoint",
    "finetune_bigvgan_vocoder",
    "run_arena",
    "train_model",
]
