"""Zero-GAN 2026 Residual MeanFlow Training Engine & Inference for voicepaw2 v2.

Highlights:
- Pure Residual Shortcut / MeanFlow in exact BigVGAN-v2 100-band 24 kHz mel space (ZERO GAN!)
- Pre-cached WavLM + BigVGAN mel + 93.75 Hz prosody for 10-20x faster throughput on A100/L4
- Cautious Muon + AdamW hybrid optimizer + Warmup-Cosine LR + EMA (0.999)
- Validation with frozen pretrained BigVGAN-v2 + RVC/kNN-VC soft content retrieval + CFG
- Autonomous Hugging Face Hub auto-resume & background auto-save (safe when PC is shut down)
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import soundfile as sf
import torch
from accelerate import Accelerator
from safetensors.torch import load_file, save_file
from scipy.signal import resample_poly
from torch import Tensor
from tqdm import tqdm

from .content import (
    WAVLM_DEFAULT_MODEL,
    CachedMelFeatureDataset,
    WavLMContentExtractor,
    build_v2_dataloaders,
    extract_prosody_93hz,
    knn_replace_content,
    prepare_feature_cache_v2,
)
from .dsp import map_pitch_to_target
from .hf_sync import HFCheckpointSyncer, pull_arch_from_hf
from .logging_utils import ExperimentLogger
from .models_v2 import ResidualMeanFlowVC, V2ArchName, create_v2_model
from .optim import ModelEMA, build_v2_optimizer, update_cosine_lr
from .vocoder import BIGVGAN_SR, BigVGANMelSpectrogram, BigVGANv2Vocoder

if TYPE_CHECKING:
    from .config import LoggerBackend

logger = logging.getLogger(__name__)


@dataclass
class TrainV2Config:
    """Configuration for Zero-GAN 2026 Residual MeanFlow training."""

    data_dir: str = "data/genshin_ja"
    output_dir: str = "runs/voicepaw2_v2"
    arch: V2ArchName = "deltanet_meanflow"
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
    optimizer: Literal["muon", "adamw"] = "muon"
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
    use_wavlm: bool = True
    wavlm_model: str = WAVLM_DEFAULT_MODEL
    use_pretrained_vocoder: bool = True
    resume: bool = True
    hf_repo: str | None = None
    hf_private: bool = True
    logger: LoggerBackend = "tensorboard"
    experiment_name: str = "voicepaw2_v2"
    seed: int = 42


def _save_v2_checkpoint(
    model: ResidualMeanFlowVC,
    cfg: TrainV2Config,
    speakers: dict[int, dict[str, Any]],
    out_dir: Path,
    tag: str,
) -> Path:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / f"{tag}.safetensors"
    tmp_w = ckpt_dir / f".{tag}.safetensors.tmp"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(tmp_w))
    tmp_w.replace(weights_path)
    meta = {
        "version": 2,
        "config": asdict(cfg),
        "speakers": list(speakers.values()),
    }
    meta_path = ckpt_dir / f"{tag}.json"
    tmp_m = ckpt_dir / f".{tag}.json.tmp"
    tmp_m.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_m.replace(meta_path)
    return weights_path


def _save_v2_state(
    *,
    out_dir: Path,
    step: int,
    best_mel: float,
    done: bool,
    ema: ModelEMA,
    opt: torch.optim.Optimizer,
) -> Path:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_dir / "latest_state.pt"
    tmp_path = ckpt_dir / ".latest_state.pt.tmp"
    payload = {
        "step": step,
        "best_mel": best_mel,
        "done": done,
        "ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
        "opt": opt.state_dict(),
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(state_path)
    return state_path


def _try_resume_v2(
    *,
    out_dir: Path,
    model: ResidualMeanFlowVC,
    ema: ModelEMA,
    opt: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float, bool]:
    ckpt_dir = out_dir / "checkpoints"
    weights_path = ckpt_dir / "latest.safetensors"
    state_path = ckpt_dir / "latest_state.pt"
    if not weights_path.exists() or not state_path.exists():
        return 0, float("inf"), False
    try:
        model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
        payload = torch.load(state_path, map_location=device, weights_only=False)
        if "ema" in payload:
            ema.load_state_dict({k: v.to(device) for k, v in payload["ema"].items()})
        if "opt" in payload:
            opt.load_state_dict(payload["opt"])
        step = int(payload.get("step", 0))
        best_mel = float(payload.get("best_mel", float("inf")))
        done = bool(payload.get("done", False))
        logger.info(
            "Resumed v2 %s from step=%d (best_mel=%.4f, done=%s)",
            out_dir.name,
            step,
            best_mel,
            done,
        )
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        logger.warning("Failed resuming v2 checkpoint in %s (%s); starting fresh.", ckpt_dir, exc)
        return 0, float("inf"), False
    else:
        return step, best_mel, done


def _probe_v2_batch_size(
    *,
    cfg: TrainV2Config,
    num_speakers: int,
    device: torch.device,
) -> int:
    """Safely probe the largest VRAM-fitting batch size for ResidualMeanFlowVC on CUDA."""
    if not cfg.auto_batch_size or device.type != "cuda":
        return cfg.batch_size

    total_vram = torch.cuda.get_device_properties(device).total_memory
    limit_bytes = int(total_vram * cfg.target_vram_fraction)
    probe_model = create_v2_model(
        cfg.arch,
        num_speakers=num_speakers,
        model_dim=cfg.model_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
    ).to(device)
    probe_ema = ModelEMA(probe_model)
    probe_opt = build_v2_optimizer(probe_model, optimizer_name=cfg.optimizer)
    use_bf16 = cfg.mixed_precision == "bf16"

    best_bs = cfg.batch_size
    cand = cfg.batch_size
    while cand <= cfg.max_batch_size:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            t = cfg.segment_frames
            mel = torch.randn(cand, 100, t, device=device)
            content = torch.randn(cand, 768, t, device=device)
            f0 = torch.full((cand, 1, t), 260.0, device=device)
            uv = torch.ones(cand, 1, t, device=device)
            rms = torch.zeros(cand, 1, t, device=device)
            hnr = torch.full((cand, 1, t), 0.7, device=device)
            flux = torch.zeros(cand, 1, t, device=device)
            spk = torch.zeros(cand, dtype=torch.long, device=device)

            probe_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                losses = probe_model.compute_loss(
                    mel_gt=mel,
                    content=content,
                    target_f0=f0,
                    uv=uv,
                    rms=rms,
                    hnr=hnr,
                    flux=flux,
                    speaker_id=spk,
                    ema_model=probe_ema.shadow,
                )
            losses.total.backward()
            probe_opt.step()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            logger.info(
                "v2 auto-batch probe[%s]: bs=%d -> peak %.2f / %.2f GB",
                cfg.arch,
                cand,
                peak / 1e9,
                total_vram / 1e9,
            )
            if peak <= limit_bytes:
                best_bs = cand
                cand = (
                    cand * 2
                    if cand * 2 <= cfg.max_batch_size
                    else (cand + 16 if cand < cfg.max_batch_size else cfg.max_batch_size + 1)
                )
            else:
                break
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            torch.cuda.empty_cache()
            break

    del probe_model, probe_ema, probe_opt
    torch.cuda.empty_cache()
    logger.info("v2 auto-batch selected bs=%d for %s", best_bs, cfg.arch)
    return best_bs


@torch.no_grad()
def _run_v2_validation(
    *,
    ema_model: ResidualMeanFlowVC,
    val_ds: CachedMelFeatureDataset,
    vocoder: BigVGANv2Vocoder,
    cfg: TrainV2Config,
    exp_logger: ExperimentLogger,
    device: torch.device,
    step: int,
) -> dict[str, float]:
    """Evaluate 1-step & 4-step reconstruction mel L1 + real Dainsleif -> Nahida/Furina audio."""
    ema_model.eval()
    mel_l1_4: list[float] = []
    mel_l1_1: list[float] = []

    n_eval = min(16, len(val_ds))
    for i in range(n_eval):
        item = val_ds[i]
        vf = int(item["valid_frames"])
        mel_gt = item["mel"].unsqueeze(0).to(device)
        content = item["content"].unsqueeze(0).to(device)
        f0 = item["f0"].unsqueeze(0).to(device)
        uv = item["uv"].unsqueeze(0).to(device)
        rms = item["rms"].unsqueeze(0).to(device)
        hnr = item["hnr"].unsqueeze(0).to(device)
        flux = item["flux"].unsqueeze(0).to(device)
        spk = item["speaker_id"].unsqueeze(0).to(device)

        pred_4 = ema_model.sample_mel(
            content=content,
            target_f0=f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            flux=flux,
            speaker_id=spk,
            steps=cfg.val_steps,
            cfg_scale=1.0,
            seed=42,
        )
        pred_1 = ema_model.sample_mel(
            content=content,
            target_f0=f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            flux=flux,
            speaker_id=spk,
            steps=1,
            cfg_scale=1.0,
            seed=42,
        )
        mel_l1_4.append(float(torch.abs(pred_4[..., :vf] - mel_gt[..., :vf]).mean().item()))
        mel_l1_1.append(float(torch.abs(pred_1[..., :vf] - mel_gt[..., :vf]).mean().item()))

    metrics = {
        "val/mel_l1_4step": sum(mel_l1_4) / max(1, len(mel_l1_4)),
        "val/mel_l1_1step": sum(mel_l1_1) / max(1, len(mel_l1_1)),
    }
    exp_logger.log_scalars(metrics, step)

    # Real deep-male -> cute anime female conversion samples with BigVGAN-v2!
    if val_ds.female_speaker_ids:
        target_fem_ids = val_ds.female_speaker_ids[:2]
        male_indices = [idx for idx, it in enumerate(val_ds.items) if not it["is_female"]]
        if not male_indices:
            male_indices = [0]

        src_item = val_ds[male_indices[0]]
        vf = int(src_item["valid_frames"])
        src_name = str(src_item["speaker"])
        src_mel = src_item["mel"].unsqueeze(0).to(device)
        src_content = src_item["content"].unsqueeze(0).to(device)
        src_f0 = src_item["f0"].unsqueeze(0).to(device)
        src_uv = src_item["uv"].unsqueeze(0).to(device)
        src_rms = src_item["rms"].unsqueeze(0).to(device)
        src_hnr = src_item["hnr"].unsqueeze(0).to(device)
        src_flux = src_item["flux"].unsqueeze(0).to(device)

        if step in {0, cfg.val_every}:
            src_copy_wav = vocoder(src_mel[..., :vf])[0]
            exp_logger.log_audio(f"val_src/{src_name}", src_copy_wav, BIGVGAN_SR, step)

        for tgt_id in target_fem_ids:
            tgt_meta = val_ds.speakers[tgt_id]
            tgt_name = str(tgt_meta["name"])
            mapped_f0, _ = map_pitch_to_target(
                f0=src_f0,
                uv=src_uv,
                src_log_mean=src_item["f0_log_mean"].unsqueeze(0).to(device),
                src_log_std=src_item["f0_log_std"].unsqueeze(0).to(device),
                tgt_log_mean=torch.tensor([float(tgt_meta["f0_log_mean"])], device=device),
                tgt_log_std=torch.tensor([float(tgt_meta["f0_log_std"])], device=device),
            )
            tgt_bank = val_ds.speaker_banks.get(tgt_id)
            ret_content = (
                knn_replace_content(src_content, tgt_bank, index_rate=cfg.val_index_rate)
                if tgt_bank is not None
                else src_content
            )
            tgt_spk = torch.tensor([tgt_id], dtype=torch.long, device=device)

            mel_4 = ema_model.sample_mel(
                content=ret_content,
                target_f0=mapped_f0,
                uv=src_uv,
                rms=src_rms,
                hnr=src_hnr,
                flux=src_flux,
                speaker_id=tgt_spk,
                steps=cfg.val_steps,
                cfg_scale=cfg.val_cfg_scale,
                seed=42,
            )
            wav_4 = vocoder(mel_4[..., :vf])[0]
            exp_logger.log_audio(f"val_vc_4step/{src_name}_to_{tgt_name}", wav_4, BIGVGAN_SR, step)

            mel_1 = ema_model.sample_mel(
                content=ret_content,
                target_f0=mapped_f0,
                uv=src_uv,
                rms=src_rms,
                hnr=src_hnr,
                flux=src_flux,
                speaker_id=tgt_spk,
                steps=1,
                cfg_scale=cfg.val_cfg_scale,
                seed=42,
            )
            wav_1 = vocoder(mel_1[..., :vf])[0]
            exp_logger.log_audio(f"val_vc_1step/{src_name}_to_{tgt_name}", wav_1, BIGVGAN_SR, step)

    return metrics


def train_v2_model(cfg: TrainV2Config) -> Path:
    """Train a Zero-GAN 2026 Residual MeanFlow voicepaw2 v2 model."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # Ensure pre-extracted BigVGAN mel + WavLM + prosody cache exists
    prepare_feature_cache_v2(
        cfg.data_dir,
        use_wavlm=cfg.use_wavlm,
        wavlm_model=cfg.wavlm_model,
    )

    arch_tag = f"v2_{cfg.arch}"
    out_dir = Path(cfg.output_dir) / arch_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(mixed_precision=cfg.mixed_precision)
    device = accelerator.device

    # Read speaker count before probing batch size
    manifest = json.loads((Path(cfg.data_dir) / "manifest.json").read_text(encoding="utf-8"))
    num_speakers = (
        max(
            (int(s.get("speaker_id", s.get("id", 0))) for s in manifest["speakers"]),
            default=0,
        )
        + 1
    )

    if cfg.auto_batch_size and accelerator.is_main_process:
        cfg.batch_size = _probe_v2_batch_size(cfg=cfg, num_speakers=num_speakers, device=device)

    train_loader, train_ds, val_ds = build_v2_dataloaders(
        cfg.data_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        segment_frames=cfg.segment_frames,
        female_sample_weight=cfg.female_sample_weight,
    )

    model = create_v2_model(
        cfg.arch,
        num_speakers=num_speakers,
        model_dim=cfg.model_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Initialized %s (%.2fM params, optimizer=%s)", arch_tag, n_params / 1e6, cfg.optimizer
    )

    opt = build_v2_optimizer(
        model,
        optimizer_name=cfg.optimizer,
        muon_lr=cfg.muon_lr,
        adam_lr=cfg.adam_lr,
        weight_decay=cfg.weight_decay,
    )

    model, opt, train_loader = accelerator.prepare(model, opt, train_loader)
    ema = ModelEMA(accelerator.unwrap_model(model), decay=cfg.ema_decay)
    ema.shadow.to(device)

    vocoder = BigVGANv2Vocoder(use_pretrained=cfg.use_pretrained_vocoder)
    if accelerator.is_main_process:
        vocoder.load(device)

    hf_syncer: HFCheckpointSyncer | None = None
    if cfg.hf_repo and accelerator.is_main_process:
        hf_syncer = HFCheckpointSyncer(
            repo_id=cfg.hf_repo,
            arch=arch_tag,
            out_dir=out_dir,
            private=cfg.hf_private,
        )
        if cfg.resume:
            pull_arch_from_hf(repo_id=cfg.hf_repo, arch=arch_tag, out_dir=out_dir)

    exp_logger = (
        ExperimentLogger(
            log_dir=out_dir,
            backend=cfg.logger,
            experiment_name=cfg.experiment_name,
            run_name=arch_tag,
            hparams={
                "arch": arch_tag,
                "params_m": round(n_params / 1e6, 2),
                "batch_size": cfg.batch_size,
                "optimizer": cfg.optimizer,
                "max_steps": cfg.max_steps,
            },
        )
        if accelerator.is_main_process
        else None
    )

    step = 0
    best_mel = float("inf")
    last_ckpt = out_dir / "checkpoints" / "latest.safetensors"

    if cfg.resume:
        step, best_mel, _ = _try_resume_v2(
            out_dir=out_dir,
            model=accelerator.unwrap_model(model),
            ema=ema,
            opt=opt,
            device=device,
        )
        if step >= cfg.max_steps:
            logger.info("%s already reached step %d/%d; skipping.", arch_tag, step, cfg.max_steps)
            if exp_logger is not None:
                exp_logger.close()
            return last_ckpt

    pbar = tqdm(
        total=cfg.max_steps,
        initial=step,
        desc=f"train[{arch_tag}]",
        disable=not accelerator.is_main_process,
    )
    data_iter = iter(train_loader)
    model.train()

    while step < cfg.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        lr_mult = update_cosine_lr(
            opt,
            step=step,
            max_steps=cfg.max_steps,
            warmup_steps=cfg.warmup_steps,
        )
        mel = batch["mel"].to(device, non_blocking=True)
        content = batch["content"].to(device, non_blocking=True)
        f0 = batch["f0"].to(device, non_blocking=True)
        uv = batch["uv"].to(device, non_blocking=True)
        rms = batch["rms"].to(device, non_blocking=True)
        hnr = batch["hnr"].to(device, non_blocking=True)
        flux = batch["flux"].to(device, non_blocking=True)
        spk = batch["speaker_id"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with accelerator.autocast():
            losses = model.compute_loss(
                mel_gt=mel,
                content=content,
                target_f0=f0,
                uv=uv,
                rms=rms,
                hnr=hnr,
                flux=flux,
                speaker_id=spk,
                ema_model=ema.shadow if step >= 200 else None,
            )

        accelerator.backward(losses.total)
        accelerator.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        step += 1
        ema.update(accelerator.unwrap_model(model), step)
        pbar.update(1)

        if step % cfg.log_every == 0 or step == 1:
            metrics = {
                "train/total": float(losses.total.item()),
                "train/base_mel": float(losses.base_l1.item()),
                "train/flow": float(losses.flow_l1.item()),
                "train/shortcut": float(losses.shortcut_l1.item()),
                "train/lr_mult": lr_mult,
            }
            pbar.set_postfix(
                base=f"{metrics['train/base_mel']:.3f}",
                flow=f"{metrics['train/flow']:.3f}",
                sc=f"{metrics['train/shortcut']:.3f}",
            )
            if exp_logger is not None:
                exp_logger.log_scalars(metrics, step)

        if (
            (step % cfg.val_every == 0 or step == cfg.max_steps)
            and accelerator.is_main_process
            and exp_logger is not None
        ):
            val_m = _run_v2_validation(
                ema_model=ema.shadow,
                val_ds=val_ds,
                vocoder=vocoder,
                cfg=cfg,
                exp_logger=exp_logger,
                device=device,
                step=step,
            )
            if val_m["val/mel_l1_4step"] < best_mel:
                best_mel = val_m["val/mel_l1_4step"]
                _save_v2_checkpoint(ema.shadow, cfg, train_ds.speakers, out_dir, "best")

        if (step % cfg.save_every == 0 or step == cfg.max_steps) and accelerator.is_main_process:
            last_ckpt = _save_v2_checkpoint(
                accelerator.unwrap_model(model), cfg, train_ds.speakers, out_dir, "latest"
            )
            _save_v2_checkpoint(ema.shadow, cfg, train_ds.speakers, out_dir, "latest_ema")
            _save_v2_state(
                out_dir=out_dir,
                step=step,
                best_mel=best_mel,
                done=step >= cfg.max_steps,
                ema=ema,
                opt=opt,
            )
            if hf_syncer is not None:
                if step >= cfg.max_steps:
                    hf_syncer.flush(step)
                else:
                    hf_syncer.push_async(step)

    pbar.close()
    if hf_syncer is not None and 0 < step < cfg.max_steps:
        hf_syncer.flush(step)
    if exp_logger is not None:
        exp_logger.close()
    return last_ckpt


class VoiceConverterV2:
    """High-level inference converter for v2 Zero-GAN Residual MeanFlow + BigVGAN-v2 checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        speaker_banks_path: str | Path | None = None,
        device: str | None = None,
        use_pretrained_vocoder: bool = True,
        use_wavlm: bool = True,
    ) -> None:
        """Load v2 safetensors checkpoint, metadata, WavLM encoder, and frozen BigVGAN-v2."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = Path(checkpoint_path)
        meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        cfg_d = meta["config"]
        self.speakers: list[dict[str, Any]] = meta["speakers"]
        self.speaker_by_name = {s["name"].lower(): s for s in self.speakers}

        self.model = create_v2_model(
            cfg_d["arch"],
            num_speakers=max(
                (int(s.get("speaker_id", s.get("id", 0))) for s in self.speakers),
                default=0,
            )
            + 1,
            model_dim=int(cfg_d.get("model_dim", 384)),
            num_layers=int(cfg_d.get("num_layers", 8)),
            num_heads=int(cfg_d.get("num_heads", 8)),
        )
        self.model.load_state_dict(load_file(str(ckpt), device="cpu"), strict=True)
        self.model.eval().to(self.device)

        self.mel_ext = BigVGANMelSpectrogram().to(self.device)
        self.wavlm = WavLMContentExtractor(use_pretrained=use_wavlm).to(self.device)
        self.wavlm.load(self.device)
        self.vocoder = BigVGANv2Vocoder(use_pretrained=use_pretrained_vocoder)
        self.vocoder.load(self.device)

        self.speaker_banks: dict[int, Tensor] = {}
        if speaker_banks_path is not None and Path(speaker_banks_path).exists():
            self.speaker_banks = torch.load(
                speaker_banks_path, map_location="cpu", weights_only=False
            )

    @torch.no_grad()
    def convert_file(
        self,
        input_wav: str | Path,
        output_wav: str | Path,
        *,
        target_speaker: str = "Nahida",
        steps: int = 4,
        cfg_scale: float = 1.75,
        index_rate: float = 0.45,
        pitch_shift: float | None = None,
    ) -> Path:
        """Convert an audio file into ``target_speaker`` anime voice using 1..N MeanFlow steps."""
        tgt = self.speaker_by_name.get(target_speaker.lower(), self.speakers[0])
        tgt_id = int(tgt.get("speaker_id", tgt.get("id", 0)))

        audio, sr = sf.read(input_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if sr != BIGVGAN_SR:
            g = math.gcd(sr, BIGVGAN_SR)
            audio = resample_poly(audio, BIGVGAN_SR // g, sr // g).astype(np.float32)

        wav_t = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        feats = extract_prosody_93hz(wav_t, mel_extractor=self.mel_ext)
        n_frames = feats["mel"].shape[-1]
        content = self.wavlm(wav_t, target_frames=n_frames, mel_fallback=feats["mel"])

        tgt_bank = self.speaker_banks.get(tgt_id)
        if tgt_bank is not None and index_rate > 0.0:
            content = knn_replace_content(content, tgt_bank, index_rate=index_rate)

        f0 = feats["f0"]
        uv = feats["uv"]
        if pitch_shift is not None:
            mapped_f0 = torch.where(
                uv > 0.5, f0 * (2.0 ** (pitch_shift / 12.0)), torch.zeros_like(f0)
            )
        else:
            voiced = f0[uv > 0.5]
            if voiced.numel() > 4:
                log_v = torch.log(voiced.clamp_min(40.0))
                src_mu = log_v.mean().unsqueeze(0)
                src_sd = log_v.std().clamp_min(0.1).unsqueeze(0)
            else:
                src_mu = torch.tensor([math.log(120.0)], device=self.device)
                src_sd = torch.tensor([0.22], device=self.device)
            mapped_f0, _ = map_pitch_to_target(
                f0=f0,
                uv=uv,
                src_log_mean=src_mu,
                src_log_std=src_sd,
                tgt_log_mean=torch.tensor([float(tgt["f0_log_mean"])], device=self.device),
                tgt_log_std=torch.tensor([float(tgt["f0_log_std"])], device=self.device),
            )

        mel_out = self.model.sample_mel(
            content=content,
            target_f0=mapped_f0,
            uv=uv,
            rms=feats["rms"],
            hnr=feats["hnr"],
            flux=feats["flux"],
            speaker_id=torch.tensor([tgt_id], dtype=torch.long, device=self.device),
            steps=steps,
            cfg_scale=cfg_scale,
            seed=42,
        )
        out_wav = self.vocoder(mel_out)[0].cpu().numpy()
        out_path = Path(output_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, out_wav, BIGVGAN_SR)
        return out_path
