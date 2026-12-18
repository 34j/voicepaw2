"""Dataclass configurations for voicepaw2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ArchName = Literal["zipformer_mhc", "deltaproduct_mhc", "rwkv7_convnext_snake"]
LoggerBackend = Literal["tensorboard", "mlflow", "both", "none"]
OptimizerName = Literal["normuon", "muon", "adamw"]
F0Backend = Literal["swiftf0", "yin"]
BottleneckType = Literal["tanh", "fsq"]
FlowParam = Literal["x1", "v"]
OdeSolver = Literal["heun", "euler"]
DatasetPreset = Literal["compact", "balanced", "full_anime", "all_ja"]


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
    """Configuration for Zero-GAN Improved MeanFlow voice conversion training."""

    data_dir: str = "data/genshin_ja"
    output_dir: str = "runs/voicepaw2"
    arch: ArchName = "zipformer_mhc"
    model_dim: int = 384
    num_layers: int = 8
    num_heads: int = 8
    segment_frames: int = 256
    batch_size: int = 32
    auto_batch_size: bool = False
    max_batch_size: int = 256
    target_vram_fraction: float = 0.84
    compile_model: bool = False
    num_workers: int = 6
    max_steps: int = 35_000
    warmup_steps: int = 1000
    optimizer: OptimizerName = "normuon"
    muon_lr: float = 0.012
    adam_lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    use_phema: bool = True
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    log_every: int = 50
    val_every: int = 2000
    save_every: int = 2000
    val_steps: int = 4
    val_cfg_scale: float = 1.35
    val_index_rate: float = 0.25
    val_pitch_adherence: float = 1.0
    val_breathiness_adherence: float = 1.0
    val_ode_solver: OdeSolver = "heun"
    eval_max_pairs: int = 8
    female_sample_weight: float = 0.75
    use_pretrained_content: bool = True
    content_model: str = "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4"
    content_dim: int = 816
    f0_backend: F0Backend = "swiftf0"
    bottleneck_type: BottleneckType = "tanh"
    flow_param: FlowParam = "x1"
    residual_mode: bool = False
    use_imf_jvp: bool = True
    energy_balanced_loss: bool = True
    hf_boost: float = 0.0
    dispersive_weight: float = 0.05
    diff_mel_weight: float = 0.25
    freq_diff_weight: float = 0.15
    formant_aug_prob: float = 0.5
    prosody_aug_prob: float = 0.5
    cache_batch_size: int = 16
    use_pretrained_vocoder: bool = True
    use_pretrained_eval: bool = True
    resume: bool = True
    hf_repo: str | None = None
    hf_subdir: str | None = None
    hf_cache_repo: str | None = None
    hf_cache_key: str | None = None
    hf_cache_private: bool = False
    hf_private: bool = True
    ram_cache: Literal["auto", "on", "off"] = "auto"
    logger: LoggerBackend = "tensorboard"
    experiment_name: str = "voicepaw2"
    seed: int = 42


@dataclass
class ConvertConfig:
    """User-controllable inference preferences (musical-instrument control surface)."""

    steps: int = 4
    ode_solver: OdeSolver = "heun"
    timbre_strength: float = 1.35
    pitch_adherence: float = 1.0
    pitch_expressiveness: float = 1.0
    breathiness_adherence: float = 1.0
    formant_cuteness: float = 0.0
    index_rate: float = 0.25
    pitch_shift: float | None = None
    cfg_zero_star: bool = True
    vocoder_checkpoint: str | None = None
    seed: int = 42


@dataclass
class AdaptConfig:
    """Configuration for optional one(few-shot)-to-one LoRA specialization."""

    checkpoint: str = ""
    target_dir: str = ""
    target_speaker: str = "Furina"
    output_path: str = "adapted_lora.safetensors"
    steps: int = 300
    batch_size: int = 8
    lr: float = 2e-4
    lora_rank: int = 8
    lora_alpha: float = 16.0
    segment_frames: int = 256
    use_pretrained_content: bool = True
    f0_backend: F0Backend = "swiftf0"
    seed: int = 42


@dataclass
class VocoderFinetuneConfig:
    """Configuration for optional Stage-2 BigVGAN-v2 paired mastering fine-tuning."""

    vc_checkpoint: str = ""
    data_dir: str = "data/genshin_ja"
    output_path: str = "runs/vocoder_ft/bigvgan_ft.pt"
    steps: int = 3000
    batch_size: int = 8
    segment_frames: int = 96
    lr: float = 2e-5
    ema_decay: float = 0.995
    paired_vc_ratio: float = 0.5
    vc_sample_steps: int = 4
    vc_ode_solver: OdeSolver = "heun"
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    use_pretrained_vocoder: bool = True
    use_pretrained_content: bool = True
    f0_backend: F0Backend = "swiftf0"
    seed: int = 42
