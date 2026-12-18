"""Comprehensive tests for voicepaw2 (Clean-x1 iMF, Heun ODE, Eval Suite, Few-Shot & Vocoder FT)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from voicepaw2.config import AdaptConfig, ArchName, AudioConfig, FlowParam, OdeSolver, TrainConfig
from voicepaw2.content import (
    DEFAULT_CONTENT_DIM,
    CachedMelFeatureDataset,
    calibrate_source_profile,
    knn_replace_content,
    prepare_feature_cache,
)
from voicepaw2.data.genshin import assess_clip_cleanliness
from voicepaw2.dsp import InstrumentFeatureExtractor, SourceProfile, perturb_formant_pitch_wav
from voicepaw2.eval import compute_acoustic_forensics
from voicepaw2.hf_sync import pull_feature_cache_from_hf, push_feature_cache_to_hf
from voicepaw2.models import ALL_ARCHS, create_model
from voicepaw2.optim import ModelEMA, build_optimizer, update_cosine_lr
from voicepaw2.trainer import (
    VoiceConverter,
    adapt_few_shot,
    evaluate_checkpoint,
    run_arena,
    train_model,
)
from voicepaw2.vocoder import (
    BIGVGAN_N_MELS,
    BIGVGAN_SR,
    BigVGANMelSpectrogram,
    BigVGANv2Vocoder,
    denormalize_mel,
    normalize_mel,
)
from voicepaw2.vocoder_ft import MultiResolutionSTFTLoss


def _write_synthetic_dataset(root: Path) -> Path:
    rng = np.random.default_rng(7)
    speakers = [
        {
            "speaker_id": 0,
            "name": "Furina",
            "gender": "female",
            "f0_log_mean": math.log(320.0),
            "f0_log_std": 0.2,
            "is_unseen": False,
        },
        {
            "speaker_id": 1,
            "name": "Neuvillette",
            "gender": "male",
            "f0_log_mean": math.log(105.0),
            "f0_log_std": 0.2,
            "is_unseen": False,
        },
        {
            "speaker_id": 2,
            "name": "Dainsleif",
            "gender": "male",
            "f0_log_mean": math.log(92.0),
            "f0_log_std": 0.2,
            "is_unseen": True,
        },
    ]
    train_items = []
    val_items = []
    unseen_items = []
    t = np.arange(BIGVGAN_SR, dtype=np.float32) / BIGVGAN_SR
    for spk in speakers:
        spk_name = str(spk["name"])
        is_fem = spk["gender"] == "female"
        is_unseen = bool(spk["is_unseen"])
        spk_dir = root / "wavs" / spk_name
        spk_dir.mkdir(parents=True, exist_ok=True)
        f0 = 320.0 if is_fem else (92.0 if is_unseen else 105.0)
        for idx in range(3):
            wav = 0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.08 * np.sin(4.0 * np.pi * f0 * t)
            wav += 0.005 * rng.standard_normal(len(t)).astype(np.float32)
            rel = f"wavs/{spk_name}/clip_{idx:03d}.wav"
            sf.write(root / rel, wav, BIGVGAN_SR)
            rec = {
                "path": rel,
                "speaker": spk_name,
                "speaker_id": spk["speaker_id"],
                "gender": spk["gender"],
                "is_female": is_fem,
                "duration": 1.0,
            }
            if is_unseen:
                unseen_items.append(rec)
            elif idx == 2:
                val_items.append(rec)
            else:
                train_items.append(rec)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "speakers": speakers,
                "train": train_items,
                "val": val_items,
                "unseen_val": unseen_items,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def test_cleanliness_filter_and_acoustic_forensics() -> None:
    rng = np.random.default_rng(123)
    t = np.arange(BIGVGAN_SR * 2, dtype=np.float32) / BIGVGAN_SR
    # Clean harmonic speech with quiet pause at start/end
    env = np.where((t > 0.35) & (t < 1.65), 1.0, 0.002).astype(np.float32)
    clean = env * (0.4 * np.sin(2.0 * np.pi * 300.0 * t) + 0.15 * np.sin(2.0 * np.pi * 600.0 * t))
    ok_clean, st_clean = assess_clip_cleanliness(clean, BIGVGAN_SR, raw_clip_ratio=0.0)
    assert ok_clean
    assert st_clean["flat_2_10k"] < 0.15

    # Loud broadband white noise fails cleanliness filter
    noisy = (0.3 * rng.standard_normal(len(t))).astype(np.float32)
    ok_noisy, st_noisy = assess_clip_cleanliness(noisy, BIGVGAN_SR, raw_clip_ratio=0.0)
    assert not ok_noisy
    assert st_noisy["flat_2_10k"] > 0.4

    ac_clean = compute_acoustic_forensics(clean, BIGVGAN_SR)
    ac_noisy = compute_acoustic_forensics(noisy, BIGVGAN_SR)
    assert ac_noisy["flatness_2_10k"] > ac_clean["flatness_2_10k"] + 0.3


def test_exact_unbiased_yin_tracks_deep_male_f0_and_formant_perturbation() -> None:
    t = torch.arange(BIGVGAN_SR, dtype=torch.float32) / BIGVGAN_SR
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


def test_bigvgan_mel_fallback_vocoder_and_mr_stft() -> None:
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

    mr_loss = MultiResolutionSTFTLoss()(wav, wav + 0.01 * torch.randn_like(wav))
    assert torch.isfinite(mr_loss)
    assert mr_loss.item() > 0.0


@pytest.mark.parametrize("arch", ALL_ARCHS)
@pytest.mark.parametrize("flow_param", ["x1", "v"])
def test_architectures_clean_x1_heun_and_user_controls(
    arch: ArchName, flow_param: FlowParam
) -> None:
    model = create_model(
        arch,
        num_speakers=4,
        model_dim=64,
        num_layers=4,
        num_heads=4,
        content_dim=DEFAULT_CONTENT_DIM,
        flow_param=flow_param,
        residual_mode=False,
        hf_boost=0.0,
    )
    model.set_mel_channel_std(torch.linspace(3.0, 1.5, BIGVGAN_N_MELS))
    ema = ModelEMA(model, use_phema=True)
    opt = build_optimizer(model, optimizer_name="normuon")

    bsz, n_frames = 4, 48
    mel = torch.randn(bsz, BIGVGAN_N_MELS, n_frames) * 2.0 - 5.5
    content = torch.randn(bsz, DEFAULT_CONTENT_DIM, n_frames)
    f0 = torch.full((bsz, 1, n_frames), 280.0)
    uv = torch.ones(bsz, 1, n_frames)
    rms = torch.zeros(bsz, 1, n_frames)
    hnr = torch.full((bsz, 1, n_frames), 0.7)
    flux = torch.zeros(bsz, 1, n_frames)
    spk = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    opt.zero_grad(set_to_none=True)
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
    assert torch.isfinite(losses.freq_diff)
    losses.total.backward()
    opt.step()
    ema.update(model, step=1)
    assert update_cosine_lr(opt, step=1, max_steps=100, warmup_steps=10) > 0.0

    # Test 0-step, 1-step realtime, 2-step Heun & 2-step Euler + user sliders
    solver_cases: tuple[tuple[int, OdeSolver], ...] = (
        (0, "euler"),
        (1, "euler"),
        (2, "heun"),
        (2, "euler"),
    )
    for steps, solver in solver_cases:
        out = ema.shadow.sample_mel(
            content=content[:1],
            target_f0=f0[:1],
            uv=uv[:1],
            rms=rms[:1],
            hnr=hnr[:1],
            flux=flux[:1],
            speaker_id=spk[:1],
            steps=steps,
            ode_solver=solver,
            cfg_scale=1.35,
            pitch_adherence=0.8,
            breathiness_adherence=0.6,
            formant_cuteness=0.3,
            cfg_zero_star=True,
            seed=42,
        )
        assert out.shape == (1, BIGVGAN_N_MELS, n_frames)
        assert torch.isfinite(out).all()


def test_knn_content_replacement() -> None:
    content = torch.randn(1, DEFAULT_CONTENT_DIM, 20)
    bank = torch.randn(32, DEFAULT_CONTENT_DIM)
    out = knn_replace_content(content, bank, index_rate=0.25, top_k=4)
    assert out.shape == content.shape
    assert torch.isfinite(out).all()


def test_end_to_end_train_eval_gallery_few_shot_and_arena(tmp_path: Path) -> None:
    data_dir = _write_synthetic_dataset(tmp_path / "data")
    out_dir = tmp_path / "runs"

    cache_dir = prepare_feature_cache(
        data_dir,
        use_pretrained=False,
        f0_backend="yin",
        cache_batch_size=2,
        device="cpu",
    )
    # Verify native 50 Hz content storage & exact alignment on load
    sample_pt = torch.load(cache_dir / "000000.pt", map_location="cpu", weights_only=False)
    assert sample_pt["content_rate"] == "native"
    assert sample_pt["content"].shape[-1] < sample_pt["mel"].shape[-1]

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
        val_every=2,
        save_every=2,
        val_steps=2,
        eval_max_pairs=2,
        mixed_precision="no",
        logger="none",
        use_pretrained_content=False,
        use_pretrained_vocoder=False,
        use_pretrained_eval=False,
        f0_backend="yin",
    )
    ckpt1 = train_model(cfg)
    assert ckpt1.exists()
    assert (out_dir / "zipformer_mhc" / "checkpoints" / "best.safetensors").exists()
    assert (out_dir / "zipformer_mhc" / "eval_history.jsonl").exists()
    assert (out_dir / "zipformer_mhc" / "samples" / "index.html").exists()

    # Standalone evaluate_checkpoint
    eval_metrics = evaluate_checkpoint(
        ckpt1,
        data_dir=data_dir,
        output_dir=tmp_path / "standalone_eval",
        steps=2,
        max_pairs=2,
        use_pretrained_vocoder=False,
        use_pretrained_eval=False,
        f0_backend="yin",
        device="cpu",
    )
    assert "val/vc_score" in eval_metrics
    assert (tmp_path / "standalone_eval" / "samples" / "index.html").exists()

    # Resume training
    cfg.max_steps = 4
    ckpt2 = train_model(cfg)
    assert ckpt2.exists()

    # Arena comparison across 2 architectures
    arena_res = run_arena(cfg, archs=("rwkv7_convnext_snake",), steps_per_arch=2)
    assert "rwkv7_convnext_snake" in arena_res
    assert (out_dir / "arena_summary.json").exists()

    # Any-to-One inference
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
        target_speaker="Furina",
        steps=2,
        ode_solver="heun",
    )
    assert out_any.exists()

    # Optional One(Few-Shot)-to-One: calibrate SourceProfile + LoRA adapt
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
            target_dir=str(data_dir / "wavs" / "Furina"),
            target_speaker="Furina",
            output_path=str(tmp_path / "furina_lora.safetensors"),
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
        target_speaker="Furina",
        steps=2,
    )
    assert out_1to1.exists()


def test_ram_cache_and_hf_cache_shard_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = _write_synthetic_dataset(tmp_path / "src_data")
    cache_dir = prepare_feature_cache(
        data_dir, use_pretrained=False, f0_backend="yin", cache_batch_size=2, device="cpu"
    )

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
    assert sample["content"].shape == (DEFAULT_CONTENT_DIM, 64)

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

    reused = prepare_feature_cache(
        dst_data,
        use_pretrained=False,
        f0_backend="yin",
        hf_cache_repo="user/fake-cache",
        hf_cache_key="unit__synthetic",
    )
    assert reused == dst_cache
