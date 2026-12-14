"""Comprehensive tests for voicepaw2 (Zero-GAN Residual MeanFlow + BigVGAN-v2)."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import soundfile as sf
import torch

from voicepaw2.config import ArchName, TrainConfig
from voicepaw2.content import knn_replace_content, prepare_feature_cache
from voicepaw2.models import ALL_ARCHS, create_model
from voicepaw2.optim import ModelEMA, build_optimizer, update_cosine_lr
from voicepaw2.trainer import VoiceConverter, run_arena, train_model
from voicepaw2.vocoder import (
    BIGVGAN_N_MELS,
    BIGVGAN_SR,
    BigVGANMelSpectrogram,
    BigVGANv2Vocoder,
    denormalize_mel,
    normalize_mel,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_synthetic_dataset(root: Path) -> Path:
    rng = np.random.default_rng(7)
    speakers = [
        {
            "speaker_id": 0,
            "name": "Nahida",
            "gender": "female",
            "f0_log_mean": math.log(320.0),
            "f0_log_std": 0.2,
        },
        {
            "speaker_id": 1,
            "name": "Dainsleif",
            "gender": "male",
            "f0_log_mean": math.log(105.0),
            "f0_log_std": 0.2,
        },
    ]
    train_items = []
    val_items = []
    t = np.arange(BIGVGAN_SR, dtype=np.float32) / BIGVGAN_SR
    for spk in speakers:
        spk_name = str(spk["name"])
        is_fem = spk["gender"] == "female"
        spk_dir = root / "wavs" / spk_name
        spk_dir.mkdir(parents=True, exist_ok=True)
        f0 = 320.0 if is_fem else 105.0
        for idx in range(3):
            wav = 0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.08 * np.sin(4.0 * np.pi * f0 * t)
            wav += 0.01 * rng.standard_normal(len(t)).astype(np.float32)
            rel = f"wavs/{spk_name}/clip_{idx:03d}.wav"
            sf.write(root / rel, wav, BIGVGAN_SR)
            rec = {
                "path": rel,
                "speaker": spk_name,
                "speaker_id": spk["speaker_id"],
                "gender": spk["gender"],
                "is_female": is_fem,
            }
            if idx == 2:
                val_items.append(rec)
            else:
                train_items.append(rec)
    (root / "manifest.json").write_text(
        json.dumps({"speakers": speakers, "train": train_items, "val": val_items}, indent=2),
        encoding="utf-8",
    )
    return root


def test_bigvgan_mel_and_fallback_vocoder() -> None:
    mel_ext = BigVGANMelSpectrogram()
    wav = torch.randn(2, BIGVGAN_SR // 2) * 0.1
    mel = mel_ext(wav)
    assert mel.shape[0] == 2
    assert mel.shape[1] == BIGVGAN_N_MELS
    assert torch.isfinite(mel).all()

    mel_rt = denormalize_mel(normalize_mel(mel))
    assert torch.allclose(mel, mel_rt, atol=1e-4)

    voc = BigVGANv2Vocoder(use_pretrained=False)
    rec = voc(mel)
    assert rec.shape[0] == 2
    assert torch.isfinite(rec).all()


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_architectures_muon_and_sampling(arch: ArchName) -> None:
    model = create_model(arch, num_speakers=4, model_dim=64, num_layers=4, num_heads=4)
    ema = ModelEMA(model)
    opt = build_optimizer(model, optimizer_name="muon")

    bsz, t = 4, 64
    mel = torch.randn(bsz, BIGVGAN_N_MELS, t) - 5.0
    content = torch.randn(bsz, 1024, t)
    f0 = torch.full((bsz, 1, t), 280.0)
    uv = torch.ones(bsz, 1, t)
    rms = torch.zeros(bsz, 1, t)
    hnr = torch.full((bsz, 1, t), 0.7)
    flux = torch.zeros(bsz, 1, t)
    spk = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    update_cosine_lr(opt, step=0, max_steps=100, warmup_steps=10)
    losses = model.compute_loss(
        mel_gt=mel,
        content=content,
        target_f0=f0,
        uv=uv,
        rms=rms,
        hnr=hnr,
        flux=flux,
        speaker_id=spk,
        ema_model=ema.shadow,
    )
    assert torch.isfinite(losses.total)
    losses.total.backward()
    opt.step()
    ema.update(model, step=1)

    bank = torch.randn(32, 1024)
    ret = knn_replace_content(content[:1], bank, index_rate=0.5, top_k=4)
    assert ret.shape == (1, 1024, t)

    mel_1 = ema.shadow.sample_mel(
        content=ret,
        target_f0=f0[:1],
        uv=uv[:1],
        rms=rms[:1],
        hnr=hnr[:1],
        flux=flux[:1],
        speaker_id=spk[:1],
        steps=1,
        cfg_scale=1.75,
        seed=0,
    )
    mel_4 = ema.shadow.sample_mel(
        content=ret,
        target_f0=f0[:1],
        uv=uv[:1],
        rms=rms[:1],
        hnr=hnr[:1],
        flux=flux[:1],
        speaker_id=spk[:1],
        steps=4,
        cfg_scale=1.75,
        seed=0,
    )
    assert mel_1.shape == (1, BIGVGAN_N_MELS, t)
    assert mel_4.shape == (1, BIGVGAN_N_MELS, t)
    assert torch.isfinite(mel_1).all()
    assert torch.isfinite(mel_4).all()


def test_end_to_end_cache_train_resume_arena_and_convert(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path / "data")
    out_dir = tmp_path / "runs"

    cache_dir = prepare_feature_cache(data_dir, use_pretrained=False, device="cpu")
    assert (cache_dir / "speaker_banks.pt").exists()

    cfg = TrainConfig(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        arch="deltanet_meanflow",
        model_dim=64,
        num_layers=4,
        num_heads=4,
        segment_frames=64,
        batch_size=2,
        num_workers=0,
        max_steps=2,
        warmup_steps=1,
        mixed_precision="no",
        val_every=2,
        save_every=2,
        use_pretrained_content=False,
        use_pretrained_vocoder=False,
        logger="tensorboard",
    )
    ckpt = train_model(cfg)
    assert ckpt.exists()

    # Resume for 1 more step
    cfg.max_steps = 3
    cfg.save_every = 1
    ckpt2 = train_model(cfg)
    assert ckpt2.exists()

    # Arena helper on 1 arch
    res = run_arena(cfg, archs=("rwkv7_resflow",), steps_per_arch=1)
    assert res["rwkv7_resflow"].exists()

    # Run VoiceConverter inference
    conv = VoiceConverter(
        ckpt2,
        speaker_banks_path=cache_dir / "speaker_banks.pt",
        device="cpu",
        use_pretrained_vocoder=False,
        use_pretrained_content=False,
    )
    out_wav = conv.convert_file(
        data_dir / "wavs" / "Dainsleif" / "clip_002.wav",
        tmp_path / "converted.wav",
        target_speaker="Nahida",
        steps=2,
    )
    assert out_wav.exists()
    y, sr = sf.read(out_wav)
    assert sr == BIGVGAN_SR
    assert len(y) > 0
