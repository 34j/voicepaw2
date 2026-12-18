"""CLI for voicepaw2 (prepare, cache, train, arena, evaluate, calibrate, adapt, convert)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from cyclopts import App

from .config import (
    AdaptConfig,
    ArchName,
    BottleneckType,
    DatasetPreset,
    F0Backend,
    FlowParam,
    LoggerBackend,
    OdeSolver,
    OptimizerName,
    TrainConfig,
    VocoderFinetuneConfig,
)
from .content import DEFAULT_CONTENT_MODEL, calibrate_source_profile, prepare_feature_cache
from .data.genshin import prepare_genshin_dataset
from .models import ALL_ARCHS
from .trainer import VoiceConverter, adapt_few_shot, evaluate_checkpoint, run_arena, train_model
from .vocoder_ft import finetune_bigvgan_vocoder

app = App(name="voicepaw2", help="Realtime musical-instrument Japanese voice conversion.")


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@app.command
def prepare(
    output_dir: str = "data/genshin_ja",
    preset: DatasetPreset = "all_ja",
    sample_rate: int = 24_000,
    max_clips_per_speaker: int = 650,
    val_clips_per_speaker: int = 8,
    clean_filter: bool = True,
    holdout_unseen_males: bool = True,
    min_11_500_mb: float = 45.0,
    cleanup_zips: bool = True,
    max_workers: int = 6,
) -> None:
    """Download Japanese speakers from simon3000/genshin-voice, filter noise & build manifest."""
    _configure_logging()
    manifest = prepare_genshin_dataset(
        output_dir=output_dir,
        preset=preset,
        target_sr=sample_rate,
        max_clips_per_speaker=max_clips_per_speaker,
        val_clips_per_speaker=val_clips_per_speaker,
        clean_filter=clean_filter,
        holdout_unseen_males=holdout_unseen_males,
        min_11_500_mb=min_11_500_mb,
        cleanup_zips=cleanup_zips,
        max_workers=max_workers,
    )
    print(f"Prepared manifest: {manifest}")


@app.command
def cache(
    data_dir: str = "data/genshin_ja",
    content_model: str = DEFAULT_CONTENT_MODEL,
    f0_backend: F0Backend = "swiftf0",
    use_pretrained_content: bool = True,
    cache_formant_aug: bool = True,
    cache_batch_size: int = 16,
    hf_cache_repo: str | None = None,
    hf_cache_key: str | None = None,
    hf_private: bool = False,
) -> None:
    """Pre-extract (or pull from HF Hub) BigVGAN mel, 50 Hz content, SwiftF0/YIN & profiles."""
    _configure_logging()
    cache_dir = prepare_feature_cache(
        data_dir,
        use_pretrained=use_pretrained_content,
        content_model=content_model,
        f0_backend=f0_backend,
        cache_formant_aug=cache_formant_aug,
        cache_batch_size=cache_batch_size,
        hf_cache_repo=hf_cache_repo,
        hf_cache_key=hf_cache_key,
        hf_private=hf_private,
    )
    print(f"Prepared feature cache: {cache_dir}")


@app.command
def train(
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/voicepaw2",
    arch: ArchName = "zipformer_mhc",
    model_dim: int = 384,
    num_layers: int = 8,
    num_heads: int = 8,
    max_steps: int = 35_000,
    segment_frames: int = 256,
    batch_size: int = 32,
    auto_batch_size: bool = False,
    max_batch_size: int = 256,
    compile_model: bool = False,
    num_workers: int = 6,
    optimizer: OptimizerName = "normuon",
    muon_lr: float = 0.012,
    adam_lr: float = 3e-4,
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16",
    logger: LoggerBackend = "tensorboard",
    val_every: int = 2000,
    save_every: int = 2000,
    val_steps: int = 4,
    val_cfg_scale: float = 1.35,
    val_index_rate: float = 0.25,
    val_ode_solver: OdeSolver = "heun",
    eval_max_pairs: int = 8,
    content_model: str = DEFAULT_CONTENT_MODEL,
    f0_backend: F0Backend = "swiftf0",
    bottleneck_type: BottleneckType = "tanh",
    flow_param: FlowParam = "x1",
    residual_mode: bool = False,
    hf_boost: float = 0.0,
    freq_diff_weight: float = 0.15,
    formant_aug_prob: float = 0.5,
    prosody_aug_prob: float = 0.5,
    cache_batch_size: int = 16,
    use_pretrained_content: bool = True,
    use_pretrained_vocoder: bool = True,
    use_pretrained_eval: bool = True,
    resume: bool = True,
    hf_repo: str | None = None,
    hf_subdir: str | None = None,
    hf_cache_repo: str | None = None,
    hf_cache_key: str | None = None,
    hf_private: bool = True,
    ram_cache: Literal["auto", "on", "off"] = "auto",
) -> None:
    """Train a Zero-GAN Improved MeanFlow + BigVGAN-v2 model with perceptual VC selection."""
    _configure_logging()
    cfg = TrainConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        arch=arch,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        max_steps=max_steps,
        segment_frames=segment_frames,
        batch_size=batch_size,
        auto_batch_size=auto_batch_size,
        max_batch_size=max_batch_size,
        compile_model=compile_model,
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
        val_ode_solver=val_ode_solver,
        eval_max_pairs=eval_max_pairs,
        content_model=content_model,
        f0_backend=f0_backend,
        bottleneck_type=bottleneck_type,
        flow_param=flow_param,
        residual_mode=residual_mode,
        hf_boost=hf_boost,
        freq_diff_weight=freq_diff_weight,
        formant_aug_prob=formant_aug_prob,
        prosody_aug_prob=prosody_aug_prob,
        cache_batch_size=cache_batch_size,
        use_pretrained_content=use_pretrained_content,
        use_pretrained_vocoder=use_pretrained_vocoder,
        use_pretrained_eval=use_pretrained_eval,
        resume=resume,
        hf_repo=hf_repo,
        hf_subdir=hf_subdir,
        hf_cache_repo=hf_cache_repo,
        hf_cache_key=hf_cache_key,
        hf_private=hf_private,
        ram_cache=ram_cache,
    )
    ckpt = train_model(cfg)
    print(f"Saved checkpoint: {ckpt}")


@app.command
def arena(
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/arena",
    steps_per_arch: int = 35_000,
    segment_frames: int = 256,
    batch_size: int = 32,
    auto_batch_size: bool = False,
    max_batch_size: int = 256,
    compile_model: bool = False,
    num_workers: int = 6,
    optimizer: OptimizerName = "normuon",
    flow_param: FlowParam = "x1",
    residual_mode: bool = False,
    val_ode_solver: OdeSolver = "heun",
    content_model: str = DEFAULT_CONTENT_MODEL,
    f0_backend: F0Backend = "swiftf0",
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16",
    logger: LoggerBackend = "tensorboard",
    val_every: int = 2000,
    save_every: int = 2000,
    resume: bool = True,
    hf_repo: str | None = None,
    hf_subdir: str | None = None,
    hf_cache_repo: str | None = None,
    hf_cache_key: str | None = None,
    hf_private: bool = True,
    ram_cache: Literal["auto", "on", "off"] = "auto",
) -> None:
    """Train and compare all 3 distinct architectures side-by-side."""
    _configure_logging()
    base_cfg = TrainConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        max_steps=steps_per_arch,
        segment_frames=segment_frames,
        batch_size=batch_size,
        auto_batch_size=auto_batch_size,
        max_batch_size=max_batch_size,
        compile_model=compile_model,
        num_workers=num_workers,
        optimizer=optimizer,
        flow_param=flow_param,
        residual_mode=residual_mode,
        val_ode_solver=val_ode_solver,
        content_model=content_model,
        f0_backend=f0_backend,
        mixed_precision=mixed_precision,
        logger=logger,
        val_every=val_every,
        save_every=save_every,
        resume=resume,
        hf_repo=hf_repo,
        hf_subdir=hf_subdir,
        hf_cache_repo=hf_cache_repo,
        hf_cache_key=hf_cache_key,
        hf_private=hf_private,
        ram_cache=ram_cache,
    )
    results = run_arena(base_cfg, archs=ALL_ARCHS, steps_per_arch=steps_per_arch)
    for name, path in results.items():
        print(f"{name}: {path}")


@app.command
def evaluate(
    checkpoint: str,
    data_dir: str = "data/genshin_ja",
    output_dir: str = "runs/eval",
    steps: int = 4,
    ode_solver: OdeSolver = "heun",
    cfg_scale: float = 1.35,
    index_rate: float = 0.25,
    max_pairs: int = 8,
    vocoder_checkpoint: str | None = None,
    use_pretrained_vocoder: bool = True,
    use_pretrained_eval: bool = True,
    f0_backend: F0Backend = "swiftf0",
) -> None:
    """Evaluate a checkpoint on unseen M->F pairs and generate an interactive HTML audio gallery."""
    _configure_logging()
    metrics = evaluate_checkpoint(
        checkpoint,
        data_dir=data_dir,
        output_dir=output_dir,
        steps=steps,
        ode_solver=ode_solver,
        cfg_scale=cfg_scale,
        index_rate=index_rate,
        max_pairs=max_pairs,
        vocoder_checkpoint=vocoder_checkpoint,
        use_pretrained_vocoder=use_pretrained_vocoder,
        use_pretrained_eval=use_pretrained_eval,
        f0_backend=f0_backend,
    )
    print(json.dumps(metrics, indent=2))


@app.command
def calibrate(
    source_path: str,
    output_path: str = "source_profile.pt",
    source_name: str = "user",
    content_model: str = DEFAULT_CONTENT_MODEL,
    f0_backend: F0Backend = "swiftf0",
    use_pretrained_content: bool = True,
) -> None:
    """Calibrate a few-shot source profile (10s..2min of user's voice) for zero-lag 1-to-1 mode."""
    _configure_logging()
    prof = calibrate_source_profile(
        Path(source_path),
        source_name=source_name,
        content_model=content_model,
        use_pretrained=use_pretrained_content,
        f0_backend=f0_backend,
    )
    saved = prof.save(output_path)
    print(
        f"Saved SourceProfile -> {saved} "
        f"(med_F0={prof.f0_median_hz:.1f}Hz, {prof.num_seconds:.1f}s)"
    )


@app.command
def adapt(
    checkpoint: str,
    target_dir: str,
    output_path: str = "adapted_lora.safetensors",
    target_speaker: str = "Furina",
    steps: int = 300,
    batch_size: int = 8,
    lr: float = 2e-4,
    lora_rank: int = 8,
    f0_backend: F0Backend = "swiftf0",
    use_pretrained_content: bool = True,
) -> None:
    """Run optional one(few-shot)-to-one LoRA specialization on a pretrained base checkpoint."""
    _configure_logging()
    cfg = AdaptConfig(
        checkpoint=checkpoint,
        target_dir=target_dir,
        target_speaker=target_speaker,
        output_path=output_path,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        lora_rank=lora_rank,
        f0_backend=f0_backend,
        use_pretrained_content=use_pretrained_content,
    )
    saved = adapt_few_shot(cfg)
    print(f"Saved few-shot LoRA adapter -> {saved}")


@app.command(name="finetune-vocoder")
def finetune_vocoder(
    vc_checkpoint: str,
    data_dir: str = "data/genshin_ja",
    output_path: str = "runs/vocoder_ft/bigvgan_ft.pt",
    steps: int = 3000,
    batch_size: int = 8,
    segment_frames: int = 96,
    lr: float = 2e-5,
    paired_vc_ratio: float = 0.5,
    vc_sample_steps: int = 4,
    vc_ode_solver: OdeSolver = "heun",
    f0_backend: F0Backend = "swiftf0",
) -> None:
    """Fine-tune BigVGAN-v2 (Stage-2) on paired (VC mel_hat + GT mel) -> GT waveform."""
    _configure_logging()
    cfg = VocoderFinetuneConfig(
        vc_checkpoint=vc_checkpoint,
        data_dir=data_dir,
        output_path=output_path,
        steps=steps,
        batch_size=batch_size,
        segment_frames=segment_frames,
        lr=lr,
        paired_vc_ratio=paired_vc_ratio,
        vc_sample_steps=vc_sample_steps,
        vc_ode_solver=vc_ode_solver,
        f0_backend=f0_backend,
    )
    saved = finetune_bigvgan_vocoder(cfg)
    print(f"Saved fine-tuned BigVGAN-v2 vocoder -> {saved}")


@app.command
def convert(
    checkpoint: str,
    input_wav: str,
    output_wav: str,
    target_speaker: str = "Furina",
    speaker_banks: str | None = None,
    source_profile: str | None = None,
    adapter: str | None = None,
    vocoder_checkpoint: str | None = None,
    steps: int = 4,
    ode_solver: OdeSolver = "heun",
    timbre_strength: float = 1.35,
    pitch_adherence: float = 1.0,
    pitch_expressiveness: float = 1.0,
    breathiness_adherence: float = 1.0,
    formant_cuteness: float = 0.0,
    index_rate: float = 0.25,
    pitch_shift: float | None = None,
    cfg_zero_star: bool = True,
    f0_backend: F0Backend = "swiftf0",
) -> None:
    """Convert audio into a cute anime voice (Any-to-One default or optional Few-Shot 1-to-1)."""
    _configure_logging()
    conv = VoiceConverter(
        checkpoint,
        speaker_banks_path=speaker_banks,
        source_profile_path=source_profile,
        adapter_path=adapter,
        vocoder_checkpoint=vocoder_checkpoint,
        f0_backend=f0_backend,
    )
    out = conv.convert_file(
        input_wav,
        output_wav,
        target_speaker=target_speaker,
        steps=steps,
        ode_solver=ode_solver,
        cfg_scale=timbre_strength,
        index_rate=index_rate,
        pitch_shift=pitch_shift,
        pitch_adherence=pitch_adherence,
        pitch_expressiveness=pitch_expressiveness,
        breathiness_adherence=breathiness_adherence,
        formant_cuteness=formant_cuteness,
        cfg_zero_star=cfg_zero_star,
    )
    print(f"Converted audio -> {out}")
