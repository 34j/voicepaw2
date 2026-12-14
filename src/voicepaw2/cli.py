"""Command-line interface for voicepaw2 (prepare, train, arena, convert, export-onnx, colab)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from cyclopts import App

from .config import ArchName, AudioConfig, FeatureConfig, LoggerBackend, ModelConfig, TrainConfig
from .content import prepare_feature_cache_v2
from .data.genshin import prepare_genshin_dataset
from .inference import VoiceConverter, export_onnx
from .models import ALL_ARCHS
from .models_v2 import V2ArchName  # noqa: TC001
from .trainer import run_arena, train_model
from .trainer_v2 import TrainV2Config, VoiceConverterV2, train_v2_model

app = App(name="voicepaw2", help="Realtime musical-instrument Japanese voice conversion.")


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@app.command
def prepare(
    output_dir: str = "data/genshin_ja",
    preset: Literal["compact", "balanced", "full_anime"] = "balanced",
    sample_rate: int = 24000,
    max_clips_per_speaker: int = 1200,
    val_clips_per_speaker: int = 12,
    cleanup_zips: bool = True,
) -> None:
    """Download curated Japanese speakers from simon3000/genshin-voice and build manifest."""
    _configure_logging()
    manifest = prepare_genshin_dataset(
        output_dir=output_dir,
        preset=preset,
        target_sr=sample_rate,
        max_clips_per_speaker=max_clips_per_speaker,
        val_clips_per_speaker=val_clips_per_speaker,
        cleanup_zips=cleanup_zips,
    )
    print(f"Prepared manifest: {manifest}")


@app.command
def train(
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/voicepaw2",
    arch: ArchName = "harmonic_instrument",
    max_steps: int = 120_000,
    gan_start_step: int = 15_000,
    batch_size: int = 16,
    auto_batch_size: bool = False,
    max_batch_size: int = 64,
    num_workers: int = 4,
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16",
    logger: LoggerBackend = "tensorboard",
    use_f0: bool = True,
    use_ssl: bool = False,
    use_yingram: bool = True,
    causal: bool = False,
    use_matryoshka: bool = True,
    compile_model: bool = False,
    val_every: int = 2000,
    save_every: int = 2000,
    resume: bool = True,
    hf_repo: str | None = None,
    hf_private: bool = True,
) -> None:
    """Train a single voicepaw2 model architecture."""
    _configure_logging()
    cfg = TrainConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        batch_size=batch_size,
        auto_batch_size=auto_batch_size,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        max_steps=max_steps,
        gan_start_step=gan_start_step,
        mixed_precision=mixed_precision,
        compile_model=compile_model,
        logger=logger,
        val_every=val_every,
        save_every=save_every,
        resume=resume,
        hf_repo=hf_repo,
        hf_private=hf_private,
        audio=AudioConfig(),
        features=FeatureConfig(
            use_f0=use_f0,
            use_ssl=use_ssl,
            use_yingram=use_yingram,
        ),
        model=ModelConfig(
            arch=arch,
            causal=causal,
            use_matryoshka=use_matryoshka,
        ),
    )
    ckpt = train_model(cfg)
    print(f"Saved checkpoint: {ckpt}")


@app.command
def arena(
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/arena",
    steps_per_arch: int = 35_000,
    gan_start_step: int = 8_000,
    batch_size: int = 16,
    auto_batch_size: bool = False,
    max_batch_size: int = 64,
    num_workers: int = 4,
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16",
    logger: LoggerBackend = "tensorboard",
    use_f0: bool = True,
    use_ssl: bool = False,
    causal: bool = False,
    val_every: int = 2000,
    save_every: int = 2000,
    resume: bool = True,
    hf_repo: str | None = None,
    hf_private: bool = True,
) -> None:
    """Train and compare all 3 distinct architectures side-by-side (sized for <=24h on L4)."""
    _configure_logging()
    base_cfg = TrainConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        batch_size=batch_size,
        auto_batch_size=auto_batch_size,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        max_steps=steps_per_arch,
        gan_start_step=gan_start_step,
        mixed_precision=mixed_precision,
        logger=logger,
        val_every=val_every,
        save_every=save_every,
        resume=resume,
        hf_repo=hf_repo,
        hf_private=hf_private,
        audio=AudioConfig(),
        features=FeatureConfig(use_f0=use_f0, use_ssl=use_ssl),
        model=ModelConfig(causal=causal),
    )
    results = run_arena(base_cfg, archs=ALL_ARCHS, steps_per_arch=steps_per_arch)
    for name, path in results.items():
        print(f"{name}: {path}")


@app.command
def convert(
    checkpoint: str,
    input_wav: str,
    output_wav: str,
    target_speaker: str = "Nahida",
    pitch_shift: float | None = None,
    pitch_lock: float = 0.85,
    expressiveness: float = 1.0,
    width_scale: float = 1.0,
    use_f0: bool = True,
) -> None:
    """Convert an input WAV file into a cute anime target voice."""
    _configure_logging()
    conv = VoiceConverter(checkpoint)
    out = conv.convert_file(
        input_path=input_wav,
        output_path=output_wav,
        target_speaker=target_speaker,
        pitch_shift_semitones=pitch_shift,
        pitch_lock=pitch_lock,
        expressiveness=expressiveness,
        width_scale=width_scale,
        use_f0=use_f0,
    )
    print(f"Converted audio written to: {out}")


@app.command(name="export-onnx")
def export_onnx_cmd(
    checkpoint: str,
    output_onnx: str,
    width_scale: float = 1.0,
    pitch_lock: float = 0.85,
) -> None:
    """Export a trained checkpoint slice to ONNX for real-time C++/Rust inference."""
    _configure_logging()
    out = export_onnx(
        checkpoint_path=Path(checkpoint),
        output_path=Path(output_onnx),
        width_scale=width_scale,
        pitch_lock=pitch_lock,
    )
    print(f"Exported ONNX model: {out}")


@app.command(name="prepare-v2")
def prepare_v2(
    data_dir: str = "data/genshin_ja",
    use_wavlm: bool = True,
) -> None:
    """Pre-extract BigVGAN-v2 100-band mel, frozen WavLM content, prosody & anime kNN banks."""
    _configure_logging()
    cache_dir = prepare_feature_cache_v2(data_dir, use_wavlm=use_wavlm)
    print(f"Prepared v2 feature cache: {cache_dir}")


@app.command(name="train-v2")
def train_v2(
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/voicepaw2_v2",
    arch: V2ArchName = "deltanet_meanflow",
    model_dim: int = 384,
    num_layers: int = 8,
    num_heads: int = 8,
    max_steps: int = 50_000,
    batch_size: int = 32,
    auto_batch_size: bool = False,
    max_batch_size: int = 128,
    num_workers: int = 4,
    optimizer: Literal["muon", "adamw"] = "muon",
    muon_lr: float = 0.012,
    adam_lr: float = 3e-4,
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16",
    logger: LoggerBackend = "tensorboard",
    val_every: int = 2000,
    save_every: int = 2000,
    val_steps: int = 4,
    val_cfg_scale: float = 1.75,
    val_index_rate: float = 0.45,
    use_wavlm: bool = True,
    use_pretrained_vocoder: bool = True,
    resume: bool = True,
    hf_repo: str | None = None,
    hf_private: bool = True,
) -> None:
    """Train a 2026 Zero-GAN Residual MeanFlow + BigVGAN-v2 model."""
    _configure_logging()
    cfg = TrainV2Config(
        data_dir=data_dir,
        output_dir=output_dir,
        arch=arch,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        max_steps=max_steps,
        batch_size=batch_size,
        auto_batch_size=auto_batch_size,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        optimizer=optimizer,
        muon_lr=muon_lr,
        adam_lr=adam_lr,
        mixed_precision=mixed_precision,
        logger=logger,
        val_every=val_every,
        save_every=save_every,
        val_steps=val_steps,
        val_cfg_scale=val_cfg_scale,
        val_index_rate=val_index_rate,
        use_wavlm=use_wavlm,
        use_pretrained_vocoder=use_pretrained_vocoder,
        resume=resume,
        hf_repo=hf_repo,
        hf_private=hf_private,
    )
    ckpt = train_v2_model(cfg)
    print(f"Saved v2 checkpoint: {ckpt}")


@app.command(name="convert-v2")
def convert_v2(
    checkpoint: str,
    input_wav: str,
    output_wav: str,
    target_speaker: str = "Nahida",
    speaker_banks: str | None = None,
    steps: int = 4,
    cfg_scale: float = 1.75,
    index_rate: float = 0.45,
    pitch_shift: float | None = None,
) -> None:
    """Convert an audio file with a v2 Zero-GAN Residual MeanFlow + BigVGAN-v2 model."""
    _configure_logging()
    conv = VoiceConverterV2(checkpoint, speaker_banks_path=speaker_banks)
    out = conv.convert_file(
        input_wav,
        output_wav,
        target_speaker=target_speaker,
        steps=steps,
        cfg_scale=cfg_scale,
        index_rate=index_rate,
        pitch_shift=pitch_shift,
    )
    print(f"Converted v2 audio -> {out}")
