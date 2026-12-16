"""2026 Zero-GAN Improved MeanFlow Training Engine, Few-Shot Adaptation & Inference.

Highlights:
- Pure Improved MeanFlow (iMF) + Energy-Balanced RFM + Clean-x1 Diff-Mel + Dispersive Loss
- Japanese HuBERT Phoneme CTC (816-d) + SwiftF0 (MIT, 118x RT CPU) + Formant Perturbation
- NorMuon + AdEMAMix hybrid optimizer + Warmup-Cosine LR + EDM2 Power-Function EMA (phEMA)
- Unified Any-to-One base model + optional One(Few-Shot)-to-One SourceProfile & LoRA specialization
- Live user-controllable adherence sliders (pitch/breathiness/timbre/formant/CFG-Zero*)
- Autonomous Hugging Face Hub auto-resume & background auto-save (safe when PC is shut down)
"""

from __future__ import annotations

import copy
import json
import logging
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
import torch
from accelerate import Accelerator
from safetensors.torch import load_file, save_file
from scipy.signal import resample_poly
from torch import Tensor
from tqdm import tqdm

from .content import (
    DEFAULT_CONTENT_DIM,
    DEFAULT_CONTENT_MODEL,
    CachedMelFeatureDataset,
    SpeechContentExtractor,
    build_dataloaders,
    extract_prosody_93hz,
    knn_replace_content,
    prepare_feature_cache,
)
from .dsp import SourceProfile, SwiftF0Extractor, map_pitch_to_target
from .hf_sync import HFCheckpointSyncer, pull_arch_from_hf
from .logging_utils import ExperimentLogger
from .models import (
    ALL_ARCHS,
    ImprovedMeanFlowVC,
    create_model,
    extract_lora_state_dict,
    inject_lora,
)
from .optim import ModelEMA, build_optimizer, update_cosine_lr
from .vocoder import BIGVGAN_SR, BigVGANMelSpectrogram, BigVGANv2Vocoder

if TYPE_CHECKING:
    from .config import AdaptConfig, ArchName, F0Backend, TrainConfig

logger = logging.getLogger(__name__)


def _save_checkpoint(
    model: ImprovedMeanFlowVC,
    cfg: TrainConfig,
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
        "config": asdict(cfg),
        "speakers": list(speakers.values()),
    }
    meta_path = ckpt_dir / f"{tag}.json"
    tmp_m = ckpt_dir / f".{tag}.json.tmp"
    tmp_m.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_m.replace(meta_path)
    return weights_path


def _save_state(
    *,
    out_dir: Path,
    step: int,
    best_mel: float,
    done: bool,
    ema: ModelEMA[ImprovedMeanFlowVC],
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


def _try_resume(
    *,
    out_dir: Path,
    model: ImprovedMeanFlowVC,
    ema: ModelEMA[ImprovedMeanFlowVC],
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
            "Resumed %s from step=%d (best_mel=%.4f, done=%s)",
            out_dir.name,
            step,
            best_mel,
            done,
        )
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        logger.warning("Failed resuming checkpoint in %s (%s); starting fresh.", ckpt_dir, exc)
        return 0, float("inf"), False
    else:
        return step, best_mel, done


def _probe_batch_size(
    *,
    cfg: TrainConfig,
    num_speakers: int,
    device: torch.device,
) -> int:
    """Safely probe the largest VRAM-fitting batch size for ImprovedMeanFlowVC on CUDA."""
    if not cfg.auto_batch_size or device.type != "cuda":
        return cfg.batch_size

    total_vram = torch.cuda.get_device_properties(device).total_memory
    limit_bytes = int(total_vram * cfg.target_vram_fraction)
    probe_model = create_model(
        cfg.arch,
        num_speakers=num_speakers,
        model_dim=cfg.model_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        content_dim=cfg.content_dim,
        bottleneck_type=cfg.bottleneck_type,
        use_imf_jvp=cfg.use_imf_jvp,
        energy_balanced_loss=cfg.energy_balanced_loss,
        dispersive_weight=cfg.dispersive_weight,
        diff_mel_weight=cfg.diff_mel_weight,
    ).to(device)
    probe_ema = ModelEMA(probe_model, use_phema=cfg.use_phema)
    probe_opt = build_optimizer(probe_model, optimizer_name=cfg.optimizer)
    use_bf16 = cfg.mixed_precision == "bf16"

    best_bs = cfg.batch_size
    cand = cfg.batch_size
    failed_hi: int | None = None

    def _try_bs(
        bs: int,
        m: ImprovedMeanFlowVC = probe_model,
        e: ModelEMA[ImprovedMeanFlowVC] = probe_ema,
        o: torch.optim.Optimizer = probe_opt,
    ) -> bool:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            t = cfg.segment_frames
            mel = torch.randn(bs, 100, t, device=device)
            content = torch.randn(bs, cfg.content_dim, t, device=device)
            f0 = torch.full((bs, 1, t), 260.0, device=device)
            uv = torch.ones(bs, 1, t, device=device)
            rms = torch.zeros(bs, 1, t, device=device)
            hnr = torch.full((bs, 1, t), 0.7, device=device)
            flux = torch.zeros(bs, 1, t, device=device)
            spk = torch.zeros(bs, dtype=torch.long, device=device)

            o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                losses = m.compute_loss(
                    mel_gt=mel,
                    content=content,
                    target_f0=f0,
                    uv=uv,
                    rms=rms,
                    hnr=hnr,
                    flux=flux,
                    speaker_id=spk,
                    ema_model=e.shadow,
                )
            losses.total.backward()
            o.step()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            logger.info(
                "Auto-batch probe[%s]: bs=%d (T=%d) -> peak %.2f / %.2f GB",
                cfg.arch,
                bs,
                t,
                peak / 1e9,
                total_vram / 1e9,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            torch.cuda.empty_cache()
            return False
        else:
            return peak <= limit_bytes

    while cand <= cfg.max_batch_size:
        if _try_bs(cand):
            best_bs = cand
            if cand * 2 <= cfg.max_batch_size:
                cand *= 2
            elif cand < cfg.max_batch_size:
                cand = cfg.max_batch_size
            else:
                break
        else:
            failed_hi = cand
            break

    # Refine midpoint in multiples of 16 when doubling overshoots (e.g. 128 ok, 256 OOM -> 192)
    if failed_hi is not None and failed_hi - best_bs >= 32:
        lo, hi = best_bs, failed_hi
        while hi - lo >= 32:
            mid = ((lo + hi) // 2 // 16) * 16
            if mid <= lo:
                break
            if _try_bs(mid):
                best_bs = mid
                lo = mid
            else:
                hi = mid

    del _try_bs, probe_model, probe_ema, probe_opt
    torch.cuda.empty_cache()
    logger.info("Auto-batch selected bs=%d for %s (T=%d)", best_bs, cfg.arch, cfg.segment_frames)
    return best_bs


@torch.no_grad()
def _run_validation(
    *,
    ema_model: ImprovedMeanFlowVC,
    val_ds: CachedMelFeatureDataset,
    vocoder: BigVGANv2Vocoder,
    cfg: TrainConfig,
    exp_logger: ExperimentLogger,
    device: torch.device,
    step: int,
    swiftf0: SwiftF0Extractor | None = None,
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

    metrics: dict[str, float] = {
        "val/mel_l1_4step": sum(mel_l1_4) / max(1, len(mel_l1_4)),
        "val/mel_l1_1step": sum(mel_l1_1) / max(1, len(mel_l1_1)),
    }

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

        for idx_t, tgt_id in enumerate(target_fem_ids):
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
                pitch_adherence=cfg.val_pitch_adherence,
                breathiness_adherence=cfg.val_breathiness_adherence,
                cfg_zero_star=True,
                seed=42,
            )
            wav_4 = vocoder(mel_4[..., :vf])[0]
            exp_logger.log_audio(f"val_vc_4step/{src_name}_to_{tgt_name}", wav_4, BIGVGAN_SR, step)

            # Log objective SwiftF0 pitch accuracy & voiced confidence on primary M->F conversion!
            if idx_t == 0 and swiftf0 is not None and swiftf0.available:
                f0_out, uv_out = swiftf0.extract(
                    wav_4.unsqueeze(0), sample_rate=BIGVGAN_SR, target_frames=vf
                )
                v_mask = uv_out[0, 0] >= 0.5
                metrics["val/vc_voiced_ratio"] = float(v_mask.float().mean().item())
                if v_mask.any():
                    metrics["val/vc_f0_med_hz"] = float(f0_out[0, 0][v_mask].median().item())
                    metrics["val/vc_f0_conf"] = float(uv_out[0, 0][v_mask].mean().item())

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
                pitch_adherence=cfg.val_pitch_adherence,
                breathiness_adherence=cfg.val_breathiness_adherence,
                cfg_zero_star=True,
                seed=42,
            )
            wav_1 = vocoder(mel_1[..., :vf])[0]
            exp_logger.log_audio(f"val_vc_1step/{src_name}_to_{tgt_name}", wav_1, BIGVGAN_SR, step)

    exp_logger.log_scalars(metrics, step)
    return metrics


def train_model(cfg: TrainConfig) -> Path:
    """Train a 2026 Zero-GAN Improved MeanFlow voicepaw2 model."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")

    cache_dir = prepare_feature_cache(
        cfg.data_dir,
        use_pretrained=cfg.use_pretrained_content,
        content_model=cfg.content_model,
        f0_backend=cfg.f0_backend,
        cache_formant_aug=cfg.formant_aug_prob > 0.0,
        hf_cache_repo=cfg.hf_cache_repo,
        hf_cache_key=cfg.hf_cache_key,
        hf_private=cfg.hf_cache_private,
    )
    cache_meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
    cfg.content_dim = int(cache_meta.get("content_dim", cfg.content_dim))

    arch_tag = cfg.arch
    out_dir = Path(cfg.output_dir) / arch_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(mixed_precision=cfg.mixed_precision)
    device = accelerator.device

    manifest = json.loads((Path(cfg.data_dir) / "manifest.json").read_text(encoding="utf-8"))
    num_speakers = (
        max(
            (int(s.get("speaker_id", s.get("id", 0))) for s in manifest["speakers"]),
            default=0,
        )
        + 1
    )

    if cfg.auto_batch_size and accelerator.is_main_process:
        cfg.batch_size = _probe_batch_size(cfg=cfg, num_speakers=num_speakers, device=device)

    train_loader, train_ds, val_ds = build_dataloaders(
        cfg.data_dir,
        content_model=cfg.content_model,
        use_pretrained=cfg.use_pretrained_content,
        f0_backend=cfg.f0_backend,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        segment_frames=cfg.segment_frames,
        female_sample_weight=cfg.female_sample_weight,
        formant_aug_prob=cfg.formant_aug_prob,
        ram_cache=cfg.ram_cache,
    )

    model = create_model(
        cfg.arch,
        num_speakers=num_speakers,
        model_dim=cfg.model_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        content_dim=cfg.content_dim,
        bottleneck_type=cfg.bottleneck_type,
        use_imf_jvp=cfg.use_imf_jvp,
        energy_balanced_loss=cfg.energy_balanced_loss,
        dispersive_weight=cfg.dispersive_weight,
        diff_mel_weight=cfg.diff_mel_weight,
    )
    model.set_mel_channel_std(train_ds.mel_channel_std)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Initialized %s (%.2fM params, opt=%s, f0=%s, content=%s[%d])",
        arch_tag,
        n_params / 1e6,
        cfg.optimizer,
        cfg.f0_backend,
        cfg.content_model,
        cfg.content_dim,
    )

    opt = build_optimizer(
        model,
        optimizer_name=cfg.optimizer,
        muon_lr=cfg.muon_lr,
        adam_lr=cfg.adam_lr,
        weight_decay=cfg.weight_decay,
    )

    model, opt, train_loader = accelerator.prepare(model, opt, train_loader)
    ema = ModelEMA(
        accelerator.unwrap_model(model),
        decay=cfg.ema_decay,
        use_phema=cfg.use_phema,
    )
    ema.shadow.to(device)
    if cfg.compile_model and device.type == "cuda":
        accelerator.unwrap_model(model).enable_compile()
        ema.shadow.enable_compile()
        logger.info("Enabled torch.compile on %s backbone (zero state_dict overhead).", arch_tag)

    vocoder = BigVGANv2Vocoder(use_pretrained=cfg.use_pretrained_vocoder)
    swiftf0_val = SwiftF0Extractor() if cfg.f0_backend == "swiftf0" else None
    if accelerator.is_main_process:
        vocoder.load(device)

    hf_arch_path = f"{cfg.hf_subdir.strip('/')}/{arch_tag}" if cfg.hf_subdir else arch_tag
    hf_syncer: HFCheckpointSyncer | None = None
    if cfg.hf_repo and accelerator.is_main_process:
        hf_syncer = HFCheckpointSyncer(
            repo_id=cfg.hf_repo,
            arch=hf_arch_path,
            out_dir=out_dir,
            private=cfg.hf_private,
        )
        if cfg.resume:
            pull_arch_from_hf(repo_id=cfg.hf_repo, arch=hf_arch_path, out_dir=out_dir)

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
                "f0_backend": cfg.f0_backend,
                "content_model": cfg.content_model,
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
        step, best_mel, _ = _try_resume(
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
                ema_model=ema.shadow if step >= 150 else None,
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
                "train/imf": float(losses.imf_l1.item()),
                "train/diff_mel": float(losses.diff_mel.item()),
                "train/dispersive": float(losses.dispersive.item()),
                "train/lr_mult": lr_mult,
            }
            pbar.set_postfix(
                base=f"{metrics['train/base_mel']:.3f}",
                flow=f"{metrics['train/flow']:.3f}",
                imf=f"{metrics['train/imf']:.3f}",
                dm=f"{metrics['train/diff_mel']:.3f}",
            )
            if exp_logger is not None:
                exp_logger.log_scalars(metrics, step)

        if (
            (step % cfg.val_every == 0 or step == cfg.max_steps)
            and accelerator.is_main_process
            and exp_logger is not None
        ):
            val_m = _run_validation(
                ema_model=ema.shadow,
                val_ds=val_ds,
                vocoder=vocoder,
                cfg=cfg,
                exp_logger=exp_logger,
                device=device,
                step=step,
                swiftf0=swiftf0_val,
            )
            if val_m["val/mel_l1_4step"] < best_mel:
                best_mel = val_m["val/mel_l1_4step"]
                _save_checkpoint(ema.shadow, cfg, train_ds.speakers, out_dir, "best")

        if (step % cfg.save_every == 0 or step == cfg.max_steps) and accelerator.is_main_process:
            last_ckpt = _save_checkpoint(
                accelerator.unwrap_model(model), cfg, train_ds.speakers, out_dir, "latest"
            )
            _save_checkpoint(ema.shadow, cfg, train_ds.speakers, out_dir, "latest_ema")
            _save_state(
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


def run_arena(
    base_cfg: TrainConfig,
    archs: tuple[ArchName, ...] = ALL_ARCHS,
    steps_per_arch: int | None = None,
) -> dict[str, Path]:
    """Train and compare multiple distinct 2026 architectures under one unified output directory."""
    results: dict[str, Path] = {}
    for arch in archs:
        cfg = copy.deepcopy(base_cfg)
        cfg.arch = arch
        if steps_per_arch is not None:
            cfg.max_steps = steps_per_arch
        logger.info("=== Arena: training '%s' (%d steps) ===", arch, cfg.max_steps)
        results[arch] = train_model(cfg)
    summary_path = Path(base_cfg.output_dir) / "arena_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({k: str(v) for k, v in results.items()}, indent=2), encoding="utf-8"
    )
    return results


def adapt_few_shot(cfg: AdaptConfig) -> Path:
    """Run optional One(Few-Shot)-to-One LoRA specialization on a pretrained base model.

    Adapts tiny LoRA matrices (~1-3 MB) on 30s..5min of target anime audio without modifying
    the Any-to-One base checkpoint.
    """
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = Path(cfg.checkpoint)
    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    cfg_d = meta["config"]
    speakers: list[dict[str, Any]] = meta["speakers"]
    spk_by_name = {s["name"].lower(): s for s in speakers}
    tgt = spk_by_name.get(cfg.target_speaker.lower(), speakers[0])
    tgt_id = int(tgt.get("speaker_id", tgt.get("id", 0)))

    content_model = str(cfg_d.get("content_model", DEFAULT_CONTENT_MODEL))
    content_dim = int(cfg_d.get("content_dim", DEFAULT_CONTENT_DIM))
    model = create_model(
        cfg_d["arch"],
        num_speakers=max((int(s.get("speaker_id", s.get("id", 0))) for s in speakers), default=0)
        + 1,
        model_dim=int(cfg_d.get("model_dim", 384)),
        num_layers=int(cfg_d.get("num_layers", 8)),
        num_heads=int(cfg_d.get("num_heads", 8)),
        content_dim=content_dim,
        bottleneck_type=cfg_d.get("bottleneck_type", "tanh"),
    )
    model.load_state_dict(load_file(str(ckpt), device="cpu"), strict=True)
    replaced = inject_lora(model, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
    model.to(device)
    logger.info(
        "Injected LoRA (rank=%d) into %d layers for few-shot adaptation.",
        cfg.lora_rank,
        len(replaced),
    )

    wav_paths = sorted(Path(cfg.target_dir).rglob("*.wav"))
    if not wav_paths:
        msg = f"No .wav files found in {cfg.target_dir}"
        raise FileNotFoundError(msg)

    mel_ext = BigVGANMelSpectrogram().to(device)
    sf0_ext = SwiftF0Extractor() if cfg.f0_backend == "swiftf0" else None
    content_ext = SpeechContentExtractor(
        content_model, use_pretrained=cfg.use_pretrained_content, fallback_dim=content_dim
    ).to(device)
    content_ext.load(device)

    clips: list[dict[str, Tensor]] = []
    for p in wav_paths:
        audio, sr = sf.read(p, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if sr != BIGVGAN_SR:
            g = math.gcd(sr, BIGVGAN_SR)
            audio = resample_poly(audio, BIGVGAN_SR // g, sr // g).astype(np.float32)
        if len(audio) < BIGVGAN_SR // 2:
            continue
        wav_t = torch.from_numpy(audio).unsqueeze(0).to(device)
        feats = extract_prosody_93hz(
            wav_t,
            mel_extractor=mel_ext,
            swiftf0_extractor=sf0_ext,
            f0_backend=cfg.f0_backend,
        )
        c = content_ext(wav_t, target_frames=feats["mel"].shape[-1], mel_fallback=feats["mel"])
        c_mu = c.mean(dim=-1, keepdim=True)
        c_sd = c.std(dim=-1, keepdim=True).clamp_min(1e-4)
        clips.append({
            "mel": feats["mel"][0].cpu(),
            "content": ((c - c_mu) / c_sd)[0].cpu(),
            "f0": feats["f0"][0].cpu(),
            "uv": feats["uv"][0].cpu(),
            "rms": feats["rms"][0].cpu(),
            "hnr": feats["hnr"][0].cpu(),
            "flux": feats["flux"][0].cpu(),
        })

    if not clips:
        msg = "No usable audio clips found for few-shot LoRA adaptation."
        raise RuntimeError(msg)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=cfg.lr, weight_decay=0.01)
    model.train()
    seg = cfg.segment_frames
    bsz = min(cfg.batch_size, max(1, len(clips)))

    for step in tqdm(range(1, cfg.steps + 1), desc="adapt[lora]"):
        batch_items = [random.choice(clips) for _ in range(bsz)]

        def _crop_stack(key: str, items: list[dict[str, Tensor]] = batch_items) -> Tensor:
            out_list: list[Tensor] = []
            for it in items:
                x = it[key]
                t = x.shape[-1]
                if t >= seg:
                    st = random.randint(0, t - seg)
                    out_list.append(x[..., st : st + seg])
                else:
                    out_list.append(torch.nn.functional.pad(x, (0, seg - t)))
            return torch.stack(out_list, dim=0).to(device)

        opt.zero_grad(set_to_none=True)
        losses = model.compute_loss(
            mel_gt=_crop_stack("mel"),
            content=_crop_stack("content"),
            target_f0=_crop_stack("f0"),
            uv=_crop_stack("uv"),
            rms=_crop_stack("rms"),
            hnr=_crop_stack("hnr"),
            flux=_crop_stack("flux"),
            speaker_id=torch.full((bsz,), tgt_id, dtype=torch.long, device=device),
            ema_model=None,
        )
        losses.total.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        if step % 50 == 0 or step == cfg.steps:
            logger.info("adapt step %d/%d | loss=%.4f", step, cfg.steps, losses.total.item())

    out_path = Path(cfg.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(extract_lora_state_dict(model), str(out_path))
    out_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "base_checkpoint": str(ckpt),
                "target_speaker": str(tgt["name"]),
                "lora_rank": cfg.lora_rank,
                "lora_alpha": cfg.lora_alpha,
                "steps": cfg.steps,
                "num_clips": len(clips),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


class VoiceConverter:
    """Unified Any-to-One & Optional One(Few-Shot)-to-One Voice Converter.

    - Default (no ``source_profile_path`` / ``adapter_path``): pure **Any-to-One** mode.
    - With ``source_profile_path``: calibrated **One(Few-Shot)-to-One** zero-lag pitch &
      male vocal-tract de-biasing.
    - With ``adapter_path``: loads tiny rank-8 LoRA specialist weights on top of base model.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        speaker_banks_path: str | Path | None = None,
        source_profile_path: str | Path | None = None,
        adapter_path: str | Path | None = None,
        device: str | None = None,
        use_pretrained_vocoder: bool = True,
        use_pretrained_content: bool = True,
        f0_backend: F0Backend = "swiftf0",
    ) -> None:
        """Load base checkpoint, optional SourceProfile & LoRA adapter, content encoder, vocoder."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.f0_backend: F0Backend = f0_backend
        ckpt = Path(checkpoint_path)
        meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        cfg_d = meta["config"]
        self.speakers: list[dict[str, Any]] = meta["speakers"]
        self.speaker_by_name = {s["name"].lower(): s for s in self.speakers}
        content_model = str(cfg_d.get("content_model", DEFAULT_CONTENT_MODEL))
        content_dim = int(cfg_d.get("content_dim", DEFAULT_CONTENT_DIM))

        self.model = create_model(
            cfg_d["arch"],
            num_speakers=max(
                (int(s.get("speaker_id", s.get("id", 0))) for s in self.speakers),
                default=0,
            )
            + 1,
            model_dim=int(cfg_d.get("model_dim", 384)),
            num_layers=int(cfg_d.get("num_layers", 8)),
            num_heads=int(cfg_d.get("num_heads", 8)),
            content_dim=content_dim,
            bottleneck_type=cfg_d.get("bottleneck_type", "tanh"),
        )
        self.model.load_state_dict(load_file(str(ckpt), device="cpu"), strict=True)

        if adapter_path is not None and Path(adapter_path).exists():
            a_path = Path(adapter_path)
            a_meta = json.loads(a_path.with_suffix(".json").read_text(encoding="utf-8"))
            inject_lora(
                self.model,
                rank=int(a_meta.get("lora_rank", 8)),
                alpha=float(a_meta.get("lora_alpha", 16.0)),
            )
            self.model.load_state_dict(load_file(str(a_path), device="cpu"), strict=False)
            logger.info("Loaded optional few-shot LoRA adapter: %s", a_path)

        self.model.eval().to(self.device)

        self.source_profile: SourceProfile | None = (
            SourceProfile.load(source_profile_path)
            if source_profile_path is not None and Path(source_profile_path).exists()
            else None
        )

        self.mel_ext = BigVGANMelSpectrogram().to(self.device)
        self.swiftf0 = SwiftF0Extractor() if f0_backend == "swiftf0" else None
        self.content_ext = SpeechContentExtractor(
            content_model,
            use_pretrained=use_pretrained_content,
            fallback_dim=content_dim,
        ).to(self.device)
        self.content_ext.load(self.device)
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
        index_rate: float = 0.35,
        pitch_shift: float | None = None,
        pitch_adherence: float = 1.0,
        pitch_expressiveness: float = 1.0,
        breathiness_adherence: float = 1.0,
        formant_cuteness: float = 0.0,
        cfg_zero_star: bool = True,
    ) -> Path:
        """Convert an audio file into ``target_speaker`` anime voice with live user controls."""
        tgt = self.speaker_by_name.get(target_speaker.lower(), self.speakers[0])
        tgt_id = int(tgt.get("speaker_id", tgt.get("id", 0)))

        audio, sr = sf.read(input_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if sr != BIGVGAN_SR:
            g = math.gcd(sr, BIGVGAN_SR)
            audio = resample_poly(audio, BIGVGAN_SR // g, sr // g).astype(np.float32)

        wav_t = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        feats = extract_prosody_93hz(
            wav_t,
            mel_extractor=self.mel_ext,
            swiftf0_extractor=self.swiftf0,
            f0_backend=self.f0_backend,
        )
        n_frames = feats["mel"].shape[-1]
        content = self.content_ext(wav_t, target_frames=n_frames, mel_fallback=feats["mel"])

        # Normalize content: calibrated SourceProfile (1-to-1) OR utterance InstanceNorm (any-to-1)
        if self.source_profile is not None:
            content = self.source_profile.normalize_content(content)
        else:
            c_mu = content.mean(dim=-1, keepdim=True)
            c_sd = content.std(dim=-1, keepdim=True).clamp_min(1e-4)
            content = (content - c_mu) / c_sd

        tgt_bank = self.speaker_banks.get(tgt_id)
        if tgt_bank is not None and index_rate > 0.0:
            content = knn_replace_content(content, tgt_bank, index_rate=index_rate)

        f0 = feats["f0"]
        uv = feats["uv"]
        if pitch_shift is not None:
            mapped_f0 = torch.where(
                uv > 0.45, f0 * (2.0 ** (pitch_shift / 12.0)), torch.zeros_like(f0)
            )
        else:
            if self.source_profile is not None:
                src_mu = torch.tensor([self.source_profile.f0_log_mean], device=self.device)
                src_sd = torch.tensor([self.source_profile.f0_log_std], device=self.device)
            else:
                voiced = f0[uv > 0.45]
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
                expressiveness_scale=pitch_expressiveness,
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
            pitch_adherence=pitch_adherence,
            breathiness_adherence=breathiness_adherence,
            formant_cuteness=formant_cuteness,
            cfg_zero_star=cfg_zero_star,
            seed=42,
        )
        out_wav = self.vocoder(mel_out)[0].cpu().numpy()
        out_path = Path(output_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, out_wav, BIGVGAN_SR)
        return out_path
