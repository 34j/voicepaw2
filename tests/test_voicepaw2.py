"""Comprehensive tests for 2026 voicepaw2 (iMF + 3 Backbones + Any-to-1 & Few-Shot 1-to-1)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from voicepaw2.config import AdaptConfig, ArchName, AudioConfig, TrainConfig
from voicepaw2.content import (
    DEFAULT_CONTENT_DIM,
    CachedMelFeatureDataset,
    calibrate_source_profile,
    knn_replace_content,
    prepare_feature_cache,
)
from voicepaw2.dsp import InstrumentFeatureExtractor, SourceProfile, perturb_formant_pitch_wav
from voicepaw2.hf_sync import pull_feature_cache_from_hf, push_feature_cache_to_hf
from voicepaw2.models import ALL_ARCHS, create_model
from voicepaw2.optim import ModelEMA, build_optimizer, update_cosine_lr
from voicepaw2.trainer import VoiceConverter, adapt_few_shot, run_arena, train_model
from voicepaw2.vocoder import (
    BIGVGAN_N_MELS,
    BIGVGAN_SR,
    BigVGANMelSpectrogram,
    BigVGANv2Vocoder,
    denormalize_mel,
    normalize_mel,
)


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
            "f0_log_mean": math.log(92.0),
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
        f0 = 320.0 if is_fem else 92.0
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


def test_exact_unbiased_yin_tracks_deep_male_f0_and_formant_perturbation() -> None:
    t = torch.arange(BIGVGAN_SR, dtype=torch.float32) / BIGVGAN_SR
    # Deep 85 Hz male harmonic signal
    wav = (
        0.3 * torch.sin(2 * math.pi * 85.0 * t) + 0.15 * torch.sin(4 * math.pi * 85.0 * t)
    ).unsqueeze(0)
    ext = InstrumentFeatureExtractor(AudioConfig())
    _, f0, uv, hnr = ext.extract_yingram_and_f0(wav)
    voiced = uv[0, 0] > 0.5
    assert voiced.float().mean().item() > 0.75
    med_f0 = float(f0[0, 0][voiced].median().item())
    assert 80.0 <= med_f0 <= 90.0
    assert torch.isfinite(hnr).all()

    warped = perturb_formant_pitch_wav(wav, formant_ratio=0.82, tilt_db=-4.0)
    assert warped.shape == wav.shape
    assert torch.isfinite(warped).all()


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
def test_architectures_normuon_imf_and_user_controls(arch: ArchName) -> None:
    model = create_model(
        arch,
        num_speakers=4,
        model_dim=64,
        num_layers=4,
        num_heads=4,
        content_dim=DEFAULT_CONTENT_DIM,
    )
    model.set_mel_channel_std(torch.linspace(3.0, 1.5, BIGVGAN_N_MELS))
    ema = ModelEMA(model, use_phema=True)
    opt = build_optimizer(model, optimizer_name="normuon")

    bsz, t = 4, 64
    mel = torch.randn(bsz, BIGVGAN_N_MELS, t) - 5.0
    content = torch.randn(bsz, DEFAULT_CONTENT_DIM, t)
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
    assert torch.isfinite(losses.imf_l1)
    assert torch.isfinite(losses.diff_mel)
    assert torch.isfinite(losses.dispersive)
    losses.total.backward()
    opt.step()
    ema.update(model, step=1)

    bank = torch.randn(32, DEFAULT_CONTENT_DIM)
    ret = knn_replace_content(content[:1], bank, index_rate=0.4, top_k=4)
    assert ret.shape == (1, DEFAULT_CONTENT_DIM, t)

    for steps, p_adh, b_adh, cuteness in [(1, 1.0, 1.0, 0.0), (4, 0.5, 0.5, 1.0)]:
        mel_out = ema.shadow.sample_mel(
            content=ret,
            target_f0=f0[:1],
            uv=uv[:1],
            rms=rms[:1],
            hnr=hnr[:1],
            flux=flux[:1],
            speaker_id=spk[:1],
            steps=steps,
            cfg_scale=1.75,
            pitch_adherence=p_adh,
            breathiness_adherence=b_adh,
            formant_cuteness=cuteness,
            cfg_zero_star=True,
            seed=0,
        )
        assert mel_out.shape == (1, BIGVGAN_N_MELS, t)
        assert torch.isfinite(mel_out).all()


def test_end_to_end_any_to_one_and_optional_few_shot_one_to_one(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path / "data")
    out_dir = tmp_path / "runs"

    cache_dir = prepare_feature_cache(
        data_dir, use_pretrained=False, f0_backend="yin", device="cpu"
    )
    assert (cache_dir / "speaker_banks.pt").exists()
    assert (cache_dir / "speaker_profiles.pt").exists()
    assert (cache_dir / "mel_channel_std.pt").exists()

    cfg = TrainConfig(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        arch="zipformer_mhc",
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
        f0_backend="yin",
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
    res = run_arena(cfg, archs=("rwkv7_convnext_snake",), steps_per_arch=1)
    assert res["rwkv7_convnext_snake"].exists()

    # Mode A: Pure Any-to-One conversion (no SourceProfile, no LoRA adapter)
    conv_any = VoiceConverter(
        ckpt2,
        speaker_banks_path=cache_dir / "speaker_banks.pt",
        device="cpu",
        use_pretrained_vocoder=False,
        use_pretrained_content=False,
        f0_backend="yin",
    )
    out_any = conv_any.convert_file(
        data_dir / "wavs" / "Dainsleif" / "clip_002.wav",
        tmp_path / "converted_any.wav",
        target_speaker="Nahida",
        steps=2,
        pitch_adherence=0.8,
        formant_cuteness=0.5,
    )
    assert out_any.exists()
    y, sr = sf.read(out_any)
    assert sr == BIGVGAN_SR
    assert len(y) > 0

    # Mode B: Optional One(Few-Shot)-to-One (SourceProfile calibration + LoRA adapter)
    prof = calibrate_source_profile(
        data_dir / "wavs" / "Dainsleif",
        source_name="Dainsleif",
        use_pretrained=False,
        f0_backend="yin",
        device="cpu",
    )
    prof_path = prof.save(tmp_path / "dainsleif_profile.pt")
    loaded_prof = SourceProfile.load(prof_path)
    assert 80.0 <= loaded_prof.f0_median_hz <= 105.0

    lora_path = adapt_few_shot(
        AdaptConfig(
            checkpoint=str(ckpt2),
            target_dir=str(data_dir / "wavs" / "Nahida"),
            target_speaker="Nahida",
            output_path=str(tmp_path / "nahida_lora.safetensors"),
            steps=2,
            batch_size=2,
            lora_rank=4,
            segment_frames=64,
            use_pretrained_content=False,
            f0_backend="yin",
        )
    )
    assert lora_path.exists()

    conv_1to1 = VoiceConverter(
        ckpt2,
        speaker_banks_path=cache_dir / "speaker_banks.pt",
        source_profile_path=prof_path,
        adapter_path=lora_path,
        device="cpu",
        use_pretrained_vocoder=False,
        use_pretrained_content=False,
        f0_backend="yin",
    )
    out_1to1 = conv_1to1.convert_file(
        data_dir / "wavs" / "Dainsleif" / "clip_002.wav",
        tmp_path / "converted_1to1.wav",
        target_speaker="Nahida",
        steps=2,
    )
    assert out_1to1.exists()


def test_ram_cache_and_hf_cache_shard_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = _write_synthetic_dataset(tmp_path / "src_data")
    cache_dir = prepare_feature_cache(
        data_dir, use_pretrained=False, f0_backend="yin", device="cpu"
    )

    # 1. Verify RAM cache preloads all split payloads and serves valid items
    ds = CachedMelFeatureDataset(
        data_dir,
        use_pretrained=False,
        f0_backend="yin",
        split="train",
        segment_frames=64,
        ram_cache="on",
    )
    assert ds._ram_store is not None
    assert len(ds._ram_store) == len(ds)
    sample = ds[0]
    assert sample["mel"].shape == (BIGVGAN_N_MELS, 64)

    # 2. Verify HF dataset tar-shard push/pull round-trip with a fake in-memory HF repo
    fake_hub = tmp_path / "fake_hf_dataset"
    fake_hub.mkdir()

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def create_repo(self, **_kwargs: object) -> None:
            fake_hub.mkdir(parents=True, exist_ok=True)

        def list_repo_files(self, **_kwargs: object) -> list[str]:
            return [
                str(p.relative_to(fake_hub)).replace("\\", "/")
                for p in fake_hub.rglob("*")
                if p.is_file()
            ]

        def upload_file(
            self,
            *,
            path_or_fileobj: str,
            path_in_repo: str,
            **_kwargs: object,
        ) -> None:
            dst = fake_hub / path_in_repo
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(path_or_fileobj).read_bytes())

        def upload_folder(
            self,
            *,
            folder_path: str,
            path_in_repo: str,
            **_kwargs: object,
        ) -> None:
            src = Path(folder_path)
            for p in src.rglob("*"):
                if p.is_file():
                    dst = fake_hub / path_in_repo / p.relative_to(src)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(p.read_bytes())

    def _fake_snapshot_download(*, local_dir: str, **_kwargs: object) -> str:
        shutil.copytree(fake_hub, Path(local_dir), dirs_exist_ok=True)
        return local_dir

    import voicepaw2.hf_sync as hf_sync_mod

    monkeypatch.setattr(hf_sync_mod, "HfApi", _FakeHfApi)
    monkeypatch.setattr(hf_sync_mod, "snapshot_download", _fake_snapshot_download)

    ok_push = push_feature_cache_to_hf(
        repo_id="user/fake-cache",
        cache_key="unit__synthetic",
        data_dir=data_dir,
        cache_dir=cache_dir,
        num_shards=2,
    )
    assert ok_push
    assert (fake_hub / "unit__synthetic" / "READY.json").exists()

    # Pull into a completely empty target directory (zero wavs / zero manifest!)
    dst_data = tmp_path / "restored_data"
    dst_cache = dst_data / "cache" / "synthetic_fallback__yin"
    ok_pull = pull_feature_cache_from_hf(
        repo_id="user/fake-cache",
        cache_key="unit__synthetic",
        data_dir=dst_data,
        cache_dir=dst_cache,
    )
    assert ok_pull
    assert (dst_data / "manifest.json").exists()
    assert (dst_cache / "cache_meta.json").exists()
    assert (dst_cache / "000000.pt").exists()

    # prepare_feature_cache should reuse restored cache without touching raw wavs
    reused = prepare_feature_cache(
        dst_data,
        use_pretrained=False,
        f0_backend="yin",
        hf_cache_repo="user/fake-cache",
        hf_cache_key="unit__synthetic",
    )
    assert reused == dst_cache
