"""Configuration dataclasses for voicepaw2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ArchName = Literal["harmonic_instrument", "flow_instrument", "dual_formant"]
LoggerBackend = Literal["tensorboard", "mlflow", "both", "none"]


@dataclass
class AudioConfig:
    """Audio framing and spectral analysis parameters (50 Hz frame rate by default)."""

    sample_rate: int = 24000
    hop_length: int = 480
    n_fft: int = 1920
    win_length: int = 1920
    n_mels: int = 100
    fmin: float = 40.0
    fmax: float = 12000.0
    f0_min: float = 55.0
    f0_max: float = 1100.0
    yingram_bins: int = 48
    yingram_fmin: float = 65.0
    yingram_fmax: float = 1046.5
    segment_frames: int = 128

    @property
    def segment_samples(self) -> int:
        """Number of PCM samples per training crop."""
        return self.segment_frames * self.hop_length

    @property
    def frame_rate(self) -> float:
        """Acoustic feature frame rate in Hz."""
        return self.sample_rate / self.hop_length


@dataclass
class FeatureConfig:
    """Optional plug-in conditioning and anti-manliness perturbation settings."""

    use_yingram: bool = True
    use_whitened_articulation: bool = True
    use_f0: bool = True
    use_ssl: bool = False
    ssl_model_name: str = "microsoft/wavlm-base-plus"
    ssl_dim: int = 768
    ssl_dropout_prob: float = 0.5
    f0_dropout_prob: float = 0.2
    whitened_ceps_bins: int = 64
    pitch_lock_default: float = 0.85
    enable_masculinizing_perturbation: bool = True
    masc_prob: float = 0.85
    masc_pitch_shift_min: float = -14.0
    masc_pitch_shift_max: float = -5.0
    masc_formant_warp_min: float = 0.74
    masc_formant_warp_max: float = 0.92


@dataclass
class ModelConfig:
    """Unified model configuration supporting elastic Matryoshka widths and 3 paradigms."""

    arch: ArchName = "harmonic_instrument"
    num_speakers: int = 32
    speaker_dim: int = 128
    hidden_dim: int = 384
    bottleneck_dim: int = 128
    num_layers: int = 8
    conv_kernel_size: int = 7
    causal: bool = False
    lookahead_frames: int = 2
    matryoshka_scales: tuple[float, ...] = (0.5, 0.75, 1.0)
    use_matryoshka: bool = True
    use_grl_disentangle: bool = True
    grl_lambda: float = 0.5
    nsf_harmonics: int = 12
    # FlowInstrument-specific parameters
    flow_dim: int = 320
    flow_layers: int = 6
    flow_heads: int = 5
    flow_default_steps: int = 2
    # DualFormant-specific parameters
    formant_control_points: int = 16


@dataclass
class TrainConfig:
    """Training hyperparameters sized for <=24h on an NVIDIA L4 (24 GB)."""

    data_dir: str = "data/genshin_ja"
    output_dir: str = "runs/voicepaw2"
    batch_size: int = 16
    auto_batch_size: bool = False
    max_batch_size: int = 64
    target_vram_fraction: float = 0.80
    num_workers: int = 4
    max_steps: int = 120_000
    gan_start_step: int = 15_000
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    weight_decay: float = 1e-2
    grad_clip: float = 5.0
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    compile_model: bool = False
    log_every: int = 50
    val_every: int = 2000
    save_every: int = 2000
    resume: bool = True
    hf_repo: str | None = None
    hf_private: bool = True
    seed: int = 42
    logger: LoggerBackend = "tensorboard"
    experiment_name: str = "voicepaw2"
    female_sample_weight: float = 0.72
    cross_gender_adv_weight: float = 0.25
    grl_loss_weight: float = 0.25
    expr_loss_weight: float = 2.0
    mel_loss_weight: float = 45.0
    stft_loss_weight: float = 15.0
    adv_loss_weight: float = 1.0
    fm_loss_weight: float = 2.0
    distill_loss_weight: float = 1.5
    audio: AudioConfig = field(default_factory=AudioConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
