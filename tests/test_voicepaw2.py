"""Core unit & end-to-end smoke tests for voicepaw2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from voicepaw2.config import ArchName, AudioConfig, FeatureConfig, ModelConfig, TrainConfig
from voicepaw2.dsp import (
    InstrumentFeatureExtractor,
    map_pitch_to_target,
    shift_yingram_semitones,
)
from voicepaw2.inference import VoiceConverter
from voicepaw2.losses import (
    AnimeClarityMelLoss,
    CombinedAudioDiscriminator,
    ExpressionPreservationLoss,
    MultiResolutionSTFTLoss,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
)
from voicepaw2.models import ALL_ARCHS, create_model
from voicepaw2.perturbation import MasculinizingPerturber
from voicepaw2.trainer import run_arena


def _make_sine_wav(freq_hz: float, sr: int = 24000, n_samples: int = 15360) -> torch.Tensor:
    t = torch.arange(n_samples, dtype=torch.float32) / sr
    return 0.5 * torch.sin(2.0 * math.pi * freq_hz * t) + 0.2 * torch.sin(
        4.0 * math.pi * freq_hz * t
    )


def test_dsp_and_perturbation_pipeline():
    cfg = AudioConfig(segment_frames=32)
    feat_cfg = FeatureConfig()
    ext = InstrumentFeatureExtractor(cfg, whitened_bins=feat_cfg.whitened_ceps_bins)
    pert = MasculinizingPerturber(cfg, feat_cfg)

    wav_f = _make_sine_wav(320.0, cfg.sample_rate, cfg.segment_samples)
    wav_m = _make_sine_wav(115.0, cfg.sample_rate, cfg.segment_samples)
    batch = torch.stack([wav_f, wav_m], dim=0)
    is_female = torch.tensor([1, 0], dtype=torch.long)

    p_wav, shift_st = pert(batch, is_female=is_female)
    assert p_wav.shape == batch.shape
    assert torch.isfinite(p_wav).all()
    assert shift_st.shape == (2,)

    feats = ext.extract_spectral_and_expression(batch)
    assert feats["yingram"].shape == (2, cfg.yingram_bins, cfg.segment_frames)
    assert feats["f0"].shape == (2, 1, cfg.segment_frames)
    assert feats["whitened"].shape == (2, feat_cfg.whitened_ceps_bins, cfg.segment_frames)
    # Female clip F0 should be detected near 320 Hz, male near 115 Hz
    med_f = float(feats["f0"][0, 0, 4:-4].median().item())
    med_m = float(feats["f0"][1, 0, 4:-4].median().item())
    assert 270.0 < med_f < 370.0
    assert 90.0 < med_m < 145.0

    shifted = shift_yingram_semitones(feats["yingram"], torch.tensor([12.0, -12.0]), cfg)
    assert shifted.shape == feats["yingram"].shape
    assert torch.isfinite(shifted).all()

    mapped_f0, st = map_pitch_to_target(
        feats["f0"],
        feats["uv"],
        src_log_mean=torch.tensor([math.log(320.0), math.log(115.0)]),
        src_log_std=torch.tensor([0.2, 0.2]),
        tgt_log_mean=torch.tensor([math.log(320.0), math.log(320.0)]),
        tgt_log_std=torch.tensor([0.2, 0.2]),
    )
    assert mapped_f0.shape == feats["f0"].shape
    assert float(st[1].item()) > 10.0


@pytest.mark.parametrize("arch", ALL_ARCHS)
@pytest.mark.parametrize("causal", [False, True])
def test_all_architectures_forward_backward(arch: ArchName, causal: bool):
    audio_cfg = AudioConfig(segment_frames=16)
    feat_cfg = FeatureConfig(use_ssl=False)
    model_cfg = ModelConfig(
        arch=arch,
        num_speakers=4,
        hidden_dim=96,
        bottleneck_dim=48,
        num_layers=4,
        flow_dim=96,
        flow_layers=2,
        flow_heads=4,
        causal=causal,
    )
    model = create_model(audio_cfg, feat_cfg, model_cfg)
    ext = InstrumentFeatureExtractor(audio_cfg, whitened_bins=feat_cfg.whitened_ceps_bins)
    wav = torch.stack([_make_sine_wav(300.0, audio_cfg.sample_rate, audio_cfg.segment_samples)] * 2)
    feats = ext.extract_spectral_and_expression(wav)
    spk = torch.tensor([0, 1], dtype=torch.long)

    # Full width + Matryoshka sub-width + optional F0 dropped
    for width_scale, drop_f0 in [(1.0, False), (0.5, True)]:
        out = model(
            whitened=feats["whitened"],
            yingram=feats["yingram"],
            log_mag=feats["log_mag"],
            target_f0=feats["f0"],
            uv=feats["uv"],
            rms=feats["rms"],
            hnr=feats["hnr"],
            flux=feats["flux"],
            speaker_id=spk,
            target_mel=feats["mel"],
            width_scale=width_scale,
            force_drop_f0=drop_f0,
        )
        assert out.wav.shape == wav.shape
        assert torch.isfinite(out.wav).all()
        loss = out.wav.pow(2).mean()
        if out.flow_loss is not None:
            loss = loss + out.flow_loss
        loss.backward()


def test_losses_and_discriminators():
    cfg = AudioConfig(segment_frames=16)
    wav = torch.stack([_make_sine_wav(280.0, cfg.sample_rate, cfg.segment_samples)] * 2)
    fake = wav + 0.05 * torch.randn_like(wav)

    mel_l = AnimeClarityMelLoss(cfg)(fake, wav)
    stft_l = MultiResolutionSTFTLoss()(fake, wav)
    expr_l = ExpressionPreservationLoss(cfg.hop_length)(fake, wav)
    assert torch.isfinite(mel_l)
    assert torch.isfinite(stft_l)
    assert torch.isfinite(expr_l)

    disc = CombinedAudioDiscriminator()
    r_logits, r_fmaps = disc(wav)
    f_logits, f_fmaps = disc(fake)
    assert torch.isfinite(hinge_disc_loss(r_logits, f_logits))
    assert torch.isfinite(hinge_gen_loss(f_logits))
    assert torch.isfinite(feature_matching_loss(r_fmaps, f_fmaps))


def test_end_to_end_arena_and_inference(tmp_path: Path):
    data_dir = tmp_path / "data"
    wav_dir = data_dir / "wavs"
    wav_dir.mkdir(parents=True)

    sr = 24000
    n_samples = 480 * 24  # 0.48 s synthetic clips for fast unit test
    train_items = []
    val_items = []
    speakers = [
        {
            "speaker_id": 0,
            "name": "Nahida",
            "gender": "female",
            "num_train": 3,
            "num_val": 1,
            "total_seconds": 2.0,
            "f0_log_mean": math.log(320.0),
            "f0_log_std": 0.2,
            "f0_median_hz": 320.0,
        },
        {
            "speaker_id": 1,
            "name": "Dainsleif",
            "gender": "male",
            "num_train": 3,
            "num_val": 1,
            "total_seconds": 2.0,
            "f0_log_mean": math.log(110.0),
            "f0_log_std": 0.2,
            "f0_median_hz": 110.0,
        },
    ]
    for spk in speakers:
        freq = 320.0 if spk["gender"] == "female" else 110.0
        for idx in range(4):
            rel = f"wavs/{spk['name']}_{idx}.wav"
            wav_np = _make_sine_wav(freq + idx * 5.0, sr, n_samples).numpy().astype(np.float32)
            sf.write(data_dir / rel, wav_np, sr, subtype="PCM_16")
            rec = {
                "path": rel,
                "speaker": spk["name"],
                "speaker_id": spk["speaker_id"],
                "gender": spk["gender"],
                "is_female": spk["gender"] == "female",
                "duration": n_samples / sr,
                "text": "テスト",
            }
            if idx == 0:
                val_items.append(rec)
            else:
                train_items.append(rec)

    manifest = {
        "dataset": "synthetic",
        "preset": "test",
        "sample_rate": sr,
        "speakers": speakers,
        "train": train_items,
        "val": val_items,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cfg = TrainConfig(
        data_dir=str(data_dir),
        output_dir=str(tmp_path / "runs"),
        batch_size=2,
        num_workers=0,
        max_steps=2,
        gan_start_step=1,
        mixed_precision="no",
        log_every=1,
        val_every=2,
        save_every=2,
        logger="tensorboard",
        audio=AudioConfig(segment_frames=16),
        features=FeatureConfig(use_ssl=False),
        model=ModelConfig(
            num_speakers=2,
            hidden_dim=64,
            bottleneck_dim=32,
            num_layers=2,
            flow_dim=64,
            flow_layers=2,
            flow_heads=4,
        ),
    )

    results = run_arena(cfg, archs=ALL_ARCHS, steps_per_arch=2)
    assert set(results.keys()) == set(ALL_ARCHS)
    for ckpt in results.values():
        assert ckpt.exists()
        assert (ckpt.parent / "latest_state.pt").exists()

    # Verify seamless checkpoint resume (step 2 -> 4) & skip when already done
    cfg_resume = TrainConfig(
        data_dir=str(data_dir),
        output_dir=str(tmp_path / "runs"),
        batch_size=2,
        num_workers=0,
        max_steps=4,
        gan_start_step=1,
        mixed_precision="no",
        log_every=1,
        val_every=4,
        save_every=2,
        resume=True,
        logger="tensorboard",
        audio=AudioConfig(segment_frames=16),
        features=FeatureConfig(use_ssl=False),
        model=ModelConfig(
            arch="harmonic_instrument",
            num_speakers=2,
            hidden_dim=64,
            bottleneck_dim=32,
            num_layers=2,
            flow_dim=64,
            flow_layers=2,
            flow_heads=4,
        ),
    )
    resumed = run_arena(cfg_resume, archs=("harmonic_instrument",), steps_per_arch=4)
    state = torch.load(
        resumed["harmonic_instrument"].parent / "latest_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert state["step"] == 4
    assert state["done"] is True
    # Running again when already done should return immediately without error
    run_arena(cfg_resume, archs=("harmonic_instrument",), steps_per_arch=4)

    # Verify safetensors loading + conversion on a male clip -> Nahida
    conv = VoiceConverter(results["harmonic_instrument"], device="cpu")
    out_wav = tmp_path / "converted.wav"
    conv.convert_file(data_dir / "wavs/Dainsleif_0.wav", out_wav, target_speaker="Nahida")
    assert out_wav.exists()
    audio_out, out_sr = sf.read(out_wav, dtype="float32")
    assert out_sr == sr
    assert len(audio_out) == n_samples
    assert np.isfinite(audio_out).all()
