"""Command-line interface for voicepaw2 (prepare, cache, train, arena, convert)."""

from __future__ import annotations

import logging
from typing import Literal

from cyclopts import App

from .config import (
    ArchName,
    LoggerBackend,
    OptimizerName,
    TrainConfig,
)
from .content import prepare_feature_cache
from .data.genshin import prepare_genshin_dataset
from .models import ALL_ARCHS
from .trainer import VoiceConverter, run_arena, train_model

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
    sample_rate: int = 24_000,
    max_clips_per_speaker: int = 900,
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
def cache(
    data_dir: str = "data/genshin_ja",
    content_model: str = "facebook/w2v-bert-2.0",
    use_pretrained_content: bool = True,
) -> None:
    """Pre-extract BigVGAN-v2 100-band mel, permissive speech content, prosody & kNN banks."""
    _configure_logging()
    cache_dir = prepare_feature_cache(
        data_dir,
        use_pretrained=use_pretrained_content,
        content_model=content_model,
    )
    print(f"Prepared feature cache: {cache_dir}")


@app.command
def train(
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/voicepaw2",
    arch: ArchName = "deltanet_meanflow",
    model_dim: int = 384,
    num_layers: int = 8,
    num_heads: int = 8,
    max_steps: int = 50_000,
    batch_size: int = 32,
    auto_batch_size: bool = False,
    max_batch_size: int = 128,
    num_workers: int = 4,
    optimizer: OptimizerName = "muon",
    muon_lr: float = 0.012,
    adam_lr: float = 3e-4,
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16",
    logger: LoggerBackend = "tensorboard",
    val_every: int = 2000,
    save_every: int = 2000,
    val_steps: int = 4,
    val_cfg_scale: float = 1.75,
    val_index_rate: float = 0.45,
    content_model: str = "facebook/w2v-bert-2.0",
    use_pretrained_content: bool = True,
    use_pretrained_vocoder: bool = True,
    resume: bool = True,
    hf_repo: str | None = None,
    hf_private: bool = True,
) -> None:
    """Train a Zero-GAN Residual MeanFlow + BigVGAN-v2 model."""
    _configure_logging()
    cfg = TrainConfig(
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
        content_model=content_model,
        use_pretrained_content=use_pretrained_content,
        use_pretrained_vocoder=use_pretrained_vocoder,
        resume=resume,
        hf_repo=hf_repo,
        hf_private=hf_private,
    )
    ckpt = train_model(cfg)
    print(f"Saved checkpoint: {ckpt}")


@app.command
def arena(
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/arena",
    steps_per_arch: int = 50_000,
    batch_size: int = 32,
    auto_batch_size: bool = False,
    max_batch_size: int = 128,
    num_workers: int = 4,
    optimizer: OptimizerName = "muon",
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16",
    logger: LoggerBackend = "tensorboard",
    val_every: int = 2000,
    save_every: int = 2000,
    resume: bool = True,
    hf_repo: str | None = None,
    hf_private: bool = True,
) -> None:
    """Train and compare all 3 Zero-GAN Residual MeanFlow architectures side-by-side."""
    _configure_logging()
    base_cfg = TrainConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        max_steps=steps_per_arch,
        batch_size=batch_size,
        auto_batch_size=auto_batch_size,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        optimizer=optimizer,
        mixed_precision=mixed_precision,
        logger=logger,
        val_every=val_every,
        save_every=save_every,
        resume=resume,
        hf_repo=hf_repo,
        hf_private=hf_private,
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
    speaker_banks: str | None = None,
    steps: int = 4,
    cfg_scale: float = 1.75,
    index_rate: float = 0.45,
    pitch_shift: float | None = None,
) -> None:
    """Convert an audio file into a cute anime voice using 1..4 MeanFlow steps + BigVGAN-v2."""
    _configure_logging()
    conv = VoiceConverter(checkpoint, speaker_banks_path=speaker_banks)
    out = conv.convert_file(
        input_wav,
        output_wav,
        target_speaker=target_speaker,
        steps=steps,
        cfg_scale=cfg_scale,
        index_rate=index_rate,
        pitch_shift=pitch_shift,
    )
    print(f"Converted audio -> {out}")
