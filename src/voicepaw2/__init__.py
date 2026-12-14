"""voicepaw2: Realtime musical-instrument Japanese voice conversion."""

from .config import ArchName, AudioConfig, TrainConfig
from .models import ALL_ARCHS, create_model
from .trainer import VoiceConverter, run_arena, train_model

__version__ = "0.0.0"

__all__ = [
    "ALL_ARCHS",
    "ArchName",
    "AudioConfig",
    "TrainConfig",
    "VoiceConverter",
    "__version__",
    "create_model",
    "run_arena",
    "train_model",
]
