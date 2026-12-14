"""Dataclass configurations for voicepaw2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ArchName = Literal["deltanet_meanflow", "rwkv7_resflow", "convnext_snake_cfm"]
LoggerBackend = Literal["tensorboard", "mlflow", "both", "none"]
OptimizerName = Literal["muon", "adamw"]


@dataclass
class AudioConfig:
    """Audio & DSP constants aligned to BigVGAN-v2 (24 kHz, hop=256 = 93.75 Hz)."""

    sample_rate: int = 24_000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 100
    fmin: float = 0.0
    fmax: float = 12_000.0
    yingram_bins: int = 80
    yingram_fmin: float = 55.0
    yingram_fmax: float = 1100.0
    f0_min: float = 55.0
    f0_max: float = 1000.0


@dataclass
class TrainConfig:
    """Configuration for Zero-GAN 2026 Residual MeanFlow voice conversion training."""

    data_dir: str = "data/genshin_ja"
    output_dir: str = "runs/voicepaw2"
    arch: ArchName = "deltanet_meanflow"
    model_dim: int = 384
    num_layers: int = 8
    num_heads: int = 8
    segment_frames: int = 192
    batch_size: int = 32
    auto_batch_size: bool = False
    max_batch_size: int = 128
    target_vram_fraction: float = 0.78
    num_workers: int = 4
    max_steps: int = 50_000
    warmup_steps: int = 1000
    optimizer: OptimizerName = "muon"
    muon_lr: float = 0.012
    adam_lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    log_every: int = 50
    val_every: int = 2000
    save_every: int = 2000
    val_steps: int = 4
    val_cfg_scale: float = 1.75
    val_index_rate: float = 0.45
    female_sample_weight: float = 0.78
    use_pretrained_content: bool = True
    content_model: str = "facebook/w2v-bert-2.0"
    content_dim: int = 1024
    use_pretrained_vocoder: bool = True
    resume: bool = True
    hf_repo: str | None = None
    hf_private: bool = True
    logger: LoggerBackend = "tensorboard"
    experiment_name: str = "voicepaw2"
    seed: int = 42
