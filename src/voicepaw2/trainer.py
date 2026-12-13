"""Accelerate-based training engine & multi-architecture Arena for voicepaw2.

Supports:
- Mixed-precision bf16 training with Hugging Face Accelerate
- Asymmetric masculinizing source perturbation + GRL gender/speaker disentanglement
- Elastic Matryoshka multi-width training + SSL-ON -> SSL-OFF in-place self-distillation
- Two-stage training: Stage 1 (spectral + expression + GRL) -> Stage 2 (Real-Only MPD+MRSD GAN
  + cross-gender real deep-male -> cute-anime adversarial realism!)
- Live validation conversion of real deep Japanese male voices into cute anime targets
- Simultaneous multi-architecture Arena mode comparing all 3 paradigms under one logger
"""

from __future__ import annotations

import copy
import json
import logging
import random
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from tqdm import tqdm

from .data.dataset import VoiceDataset, build_dataloaders
from .dsp import InstrumentFeatureExtractor, map_pitch_to_target, shift_yingram_semitones
from .hf_sync import HFCheckpointSyncer, pull_arch_from_hf
from .logging_utils import ExperimentLogger
from .losses import (
    AnimeClarityMelLoss,
    CombinedAudioDiscriminator,
    ExpressionPreservationLoss,
    MultiResolutionSTFTLoss,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
)
from .models import ALL_ARCHS, ModelOutput, create_model
from .perturbation import MasculinizingPerturber
from .ssl import OptionalSSLAnchor

if TYPE_CHECKING:
    from .config import ArchName, TrainConfig

logger = logging.getLogger(__name__)


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _save_checkpoint(
    model: nn.Module,
    cfg: TrainConfig,
    speakers: dict[int, dict[str, Any]],
    out_dir: Path,
    tag: str,
) -> Path:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / f"{tag}.safetensors"
    tmp_weights = ckpt_dir / f".{tag}.safetensors.tmp"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(tmp_weights))
    tmp_weights.replace(weights_path)
    meta = {
        "config": asdict(cfg),
        "speakers": list(speakers.values()),
    }
    meta_path = ckpt_dir / f"{tag}.json"
    tmp_meta = ckpt_dir / f".{tag}.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return weights_path


def _save_training_state(
    *,
    out_dir: Path,
    step: int,
    best_mel: float,
    done: bool,
    disc: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
) -> Path:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_dir / "latest_state.pt"
    tmp_path = ckpt_dir / ".latest_state.pt.tmp"
    payload = {
        "step": step,
        "best_mel": best_mel,
        "done": done,
        "disc": {k: v.detach().cpu() for k, v in disc.state_dict().items()},
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(state_path)
    return state_path


def _try_resume_training_state(
    *,
    out_dir: Path,
    model: nn.Module,
    disc: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float, bool]:
    """Load latest safetensors weights + optimizer/discriminator state if present."""
    ckpt_dir = out_dir / "checkpoints"
    weights_path = ckpt_dir / "latest.safetensors"
    state_path = ckpt_dir / "latest_state.pt"
    if not weights_path.exists() or not state_path.exists():
        return 0, float("inf"), False

    try:
        state_dict = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state_dict, strict=True)
        payload = torch.load(state_path, map_location=device, weights_only=False)
        disc.load_state_dict(payload["disc"], strict=True)
        opt_g.load_state_dict(payload["opt_g"])
        opt_d.load_state_dict(payload["opt_d"])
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
        logger.warning("Failed to resume checkpoint in %s (%s); starting fresh.", ckpt_dir, exc)
        return 0, float("inf"), False
    else:
        return step, best_mel, done


def _prepare_batch_inputs(
    *,
    wav_clean: Tensor,
    is_female: Tensor,
    perturber: MasculinizingPerturber,
    extractor: InstrumentFeatureExtractor,
    ssl_anchor: OptionalSSLAnchor,
    cfg: TrainConfig,
) -> tuple[dict[str, Tensor], dict[str, Tensor], Tensor | None]:
    """Perturb source audio into low-male-like inputs and extract aligned 50 Hz features."""
    wav_src, shift_st = perturber(wav_clean, is_female=is_female)
    src_feats = extractor.extract_spectral_and_expression(wav_src)
    tgt_feats = extractor.extract_spectral_and_expression(wav_clean)

    # Shift the perturbed Yingram back by -shift_st so it aligns with clean target pitch register
    yingram_aligned = shift_yingram_semitones(src_feats["yingram"], -shift_st, cfg.audio)
    src_feats["yingram_aligned"] = yingram_aligned

    ssl_feat = ssl_anchor(wav_src, target_frames=tgt_feats["mel"].shape[-1])
    return src_feats, tgt_feats, ssl_feat


@torch.no_grad()
def _run_validation(
    *,
    model: nn.Module,
    val_ds: VoiceDataset,
    extractor: InstrumentFeatureExtractor,
    ssl_anchor: OptionalSSLAnchor,
    mel_loss_fn: AnimeClarityMelLoss,
    stft_loss_fn: MultiResolutionSTFTLoss,
    cfg: TrainConfig,
    exp_logger: ExperimentLogger,
    device: torch.device,
    step: int,
    prefix: str = "val",
) -> dict[str, float]:
    """Evaluate reconstruction AND real deep-male -> cute-anime conversion."""
    model.eval()
    mel_vals: list[float] = []
    stft_vals: list[float] = []

    # 1) Evaluate up to 16 validation clips for reconstruction metrics
    n_eval = min(16, len(val_ds))
    for i in range(n_eval):
        item = val_ds[i]
        wav = item["wav"].unsqueeze(0).to(device)
        spk_id = item["speaker_id"].unsqueeze(0).to(device)
        feats = extractor.extract_spectral_and_expression(wav)
        ssl_feat = ssl_anchor(wav, target_frames=feats["mel"].shape[-1])
        out: ModelOutput = model(
            whitened=feats["whitened"],
            yingram=feats["yingram"],
            log_mag=feats["log_mag"],
            target_f0=feats["f0"],
            uv=feats["uv"],
            rms=feats["rms"],
            hnr=feats["hnr"],
            flux=feats["flux"],
            speaker_id=spk_id,
            ssl_feat=ssl_feat,
            width_scale=1.0,
            pitch_lock=cfg.features.pitch_lock_default,
        )
        mel_vals.append(float(mel_loss_fn(out.wav, wav).item()))
        stft_vals.append(float(stft_loss_fn(out.wav, wav).item()))

    metrics = {
        f"{prefix}/mel_l1": sum(mel_vals) / max(len(mel_vals), 1),
        f"{prefix}/stft": sum(stft_vals) / max(len(stft_vals), 1),
    }

    # 2) Live Real Deep-Male -> Cute Anime Female conversion samples!
    if val_ds.female_speaker_ids:
        target_fem_ids = val_ds.female_speaker_ids[:2]
        male_indices = [idx for idx, it in enumerate(val_ds.items) if not it["is_female"]]
        if not male_indices:
            male_indices = [0]

        for m_idx in male_indices[:2]:
            src_item = val_ds[m_idx]
            src_wav = src_item["wav"].unsqueeze(0).to(device)
            src_name = str(src_item["speaker"])
            src_feats = extractor.extract_spectral_and_expression(src_wav)
            ssl_feat = ssl_anchor(src_wav, target_frames=src_feats["mel"].shape[-1])

            if step in {0, cfg.val_every}:
                exp_logger.log_audio(
                    f"{prefix}_src/{src_name}", src_wav[0], cfg.audio.sample_rate, step
                )

            for tgt_id in target_fem_ids:
                tgt_meta = val_ds.speakers[tgt_id]
                tgt_name = str(tgt_meta["name"])
                mapped_f0, shift_st = map_pitch_to_target(
                    f0=src_feats["f0"],
                    uv=src_feats["uv"],
                    src_log_mean=src_item["f0_log_mean"].unsqueeze(0).to(device),
                    src_log_std=src_item["f0_log_std"].unsqueeze(0).to(device),
                    tgt_log_mean=torch.tensor([float(tgt_meta["f0_log_mean"])], device=device),
                    tgt_log_std=torch.tensor([float(tgt_meta["f0_log_std"])], device=device),
                    f0_min=cfg.audio.f0_min,
                    f0_max=cfg.audio.f0_max,
                )
                shifted_yin = shift_yingram_semitones(src_feats["yingram"], shift_st, cfg.audio)
                out = model(
                    whitened=src_feats["whitened"],
                    yingram=shifted_yin,
                    log_mag=src_feats["log_mag"],
                    target_f0=mapped_f0,
                    uv=src_feats["uv"],
                    rms=src_feats["rms"],
                    hnr=src_feats["hnr"],
                    flux=src_feats["flux"],
                    speaker_id=torch.tensor([tgt_id], device=device, dtype=torch.long),
                    ssl_feat=ssl_feat,
                    width_scale=1.0,
                    pitch_lock=cfg.features.pitch_lock_default,
                )
                tag = f"{prefix}_vc/{src_name}_to_{tgt_name}"
                exp_logger.log_audio(tag, out.wav[0], cfg.audio.sample_rate, step)
                out_mel = mel_loss_fn.mel(out.wav)[0]
                exp_logger.log_mel_image(f"{tag}_mel", out_mel, step)

    exp_logger.log_scalars(metrics, step)
    model.train()
    return metrics


def _probe_max_batch_size(
    *,
    cfg: TrainConfig,
    model: nn.Module,
    disc: nn.Module,
    extractor: InstrumentFeatureExtractor,
    perturber: MasculinizingPerturber,
    mel_loss_fn: AnimeClarityMelLoss,
    stft_loss_fn: MultiResolutionSTFTLoss,
    expr_loss_fn: ExpressionPreservationLoss,
    accelerator: Accelerator,
    device: torch.device,
) -> int:
    """Probe the largest safe batch size under worst-case Stage-2 GAN + Matryoshka VRAM."""
    if not cfg.auto_batch_size or device.type != "cuda":
        return cfg.batch_size

    total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    budget_bytes = int(total_bytes * cfg.target_vram_fraction)

    base_grid = [cfg.batch_size, 24, 32, 40, 48, 56, 64, 80, 96]
    candidates = sorted({b for b in base_grid if cfg.batch_size <= b <= cfg.max_batch_size})
    if not candidates:
        return cfg.batch_size

    best_bs = cfg.batch_size
    best_peak_gb = 0.0
    model.train()
    disc.train()

    for bs in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            wav_clean = torch.randn(bs, cfg.audio.segment_samples, device=device) * 0.2
            spk_id = torch.zeros(bs, device=device, dtype=torch.long)
            is_female = torch.ones(bs, device=device, dtype=torch.long)
            if bs >= 2:
                is_female[-1] = 0

            wav_src, shift_st = perturber(wav_clean, is_female=is_female)
            src_feats = extractor.extract_spectral_and_expression(wav_src)
            tgt_feats = extractor.extract_spectral_and_expression(wav_clean)
            yin_aligned = shift_yingram_semitones(src_feats["yingram"], -shift_st, cfg.audio)

            with accelerator.autocast():
                out_full: ModelOutput = model(
                    whitened=src_feats["whitened"],
                    yingram=yin_aligned,
                    log_mag=src_feats["log_mag"],
                    target_f0=tgt_feats["f0"],
                    uv=tgt_feats["uv"],
                    rms=tgt_feats["rms"],
                    hnr=tgt_feats["hnr"],
                    flux=src_feats["flux"],
                    speaker_id=spk_id,
                    ssl_feat=None,
                    target_mel=tgt_feats["mel"],
                    width_scale=1.0,
                    pitch_lock=cfg.features.pitch_lock_default,
                )
                r_logits, r_fmaps = disc(wav_clean)
                f_logits, f_fmaps = disc(out_full.wav)
                loss = (
                    mel_loss_fn(out_full.wav, wav_clean)
                    + stft_loss_fn(out_full.wav, wav_clean)
                    + expr_loss_fn(out_full.wav, wav_clean)
                    + hinge_disc_loss(r_logits, f_logits)
                    + hinge_gen_loss(f_logits)
                    + feature_matching_loss(r_fmaps, f_fmaps)
                )
                if out_full.flow_loss is not None:
                    loss = loss + out_full.flow_loss
                if cfg.model.use_matryoshka:
                    out_sub: ModelOutput = model(
                        whitened=src_feats["whitened"],
                        yingram=yin_aligned,
                        log_mag=src_feats["log_mag"],
                        target_f0=tgt_feats["f0"],
                        uv=tgt_feats["uv"],
                        rms=tgt_feats["rms"],
                        hnr=tgt_feats["hnr"],
                        flux=src_feats["flux"],
                        speaker_id=spk_id,
                        ssl_feat=None,
                        target_mel=tgt_feats["mel"],
                        width_scale=0.5,
                        pitch_lock=cfg.features.pitch_lock_default,
                        force_drop_ssl=True,
                        grl_lambda=0.0,
                    )
                    loss = loss + mel_loss_fn(out_sub.wav, out_full.wav.detach())
            accelerator.backward(loss)
            model.zero_grad(set_to_none=True)
            disc.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            peak = int(torch.cuda.max_memory_allocated(device))
            peak_gb = peak / 1e9
            logger.info(
                "Auto-batch probe B=%d -> peak=%.2f GB / %.2f GB (budget=%.2f GB)",
                bs,
                peak_gb,
                total_bytes / 1e9,
                budget_bytes / 1e9,
            )
            if peak <= budget_bytes:
                best_bs = bs
                best_peak_gb = peak_gb
            else:
                break
        except torch.cuda.OutOfMemoryError:
            logger.info("Auto-batch probe B=%d -> OOM; keeping B=%d", bs, best_bs)
            model.zero_grad(set_to_none=True)
            disc.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break

    torch.cuda.empty_cache()
    logger.info(
        "Auto-batch-size selected B=%d (peak=%.2f GB / %.2f GB)",
        best_bs,
        best_peak_gb,
        total_bytes / 1e9,
    )
    return best_bs


def train_model(cfg: TrainConfig) -> Path:
    """Train a single voicepaw2 architecture using Accelerate + TensorBoard/MLflow."""
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    accelerator = Accelerator(mixed_precision=cfg.mixed_precision)
    device = accelerator.device

    train_loader, _val_loader, train_ds, val_ds = build_dataloaders(cfg)
    cfg.model.num_speakers = max(cfg.model.num_speakers, train_ds.num_speakers)

    model: nn.Module = create_model(cfg.audio, cfg.features, cfg.model)
    disc = CombinedAudioDiscriminator()

    if cfg.compile_model and hasattr(torch, "compile"):
        model = cast("nn.Module", torch.compile(model))

    opt_g = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr_g,
        betas=(0.8, 0.99),
        weight_decay=cfg.weight_decay,
    )
    opt_d = torch.optim.AdamW(
        disc.parameters(),
        lr=cfg.lr_d,
        betas=(0.8, 0.99),
        weight_decay=cfg.weight_decay,
    )

    model, disc, opt_g, opt_d, train_loader = accelerator.prepare(
        model, disc, opt_g, opt_d, train_loader
    )

    extractor = InstrumentFeatureExtractor(
        cfg.audio, whitened_bins=cfg.features.whitened_ceps_bins
    ).to(device)
    perturber = MasculinizingPerturber(cfg.audio, cfg.features).to(device)
    ssl_anchor = OptionalSSLAnchor(
        model_name=cfg.features.ssl_model_name,
        sample_rate=cfg.audio.sample_rate,
        enabled=cfg.features.use_ssl,
    ).to(device)

    mel_loss_fn = AnimeClarityMelLoss(cfg.audio).to(device)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)
    expr_loss_fn = ExpressionPreservationLoss(cfg.audio.hop_length).to(device)

    # Probe optimal batch size for this GPU & architecture under worst-case Stage-2 VRAM
    if cfg.auto_batch_size and device.type == "cuda":
        probed_bs = _probe_max_batch_size(
            cfg=cfg,
            model=model,
            disc=disc,
            extractor=extractor,
            perturber=perturber,
            mel_loss_fn=mel_loss_fn,
            stft_loss_fn=stft_loss_fn,
            expr_loss_fn=expr_loss_fn,
            accelerator=accelerator,
            device=device,
        )
        if probed_bs != cfg.batch_size:
            lr_scale = min(1.5, (probed_bs / max(cfg.batch_size, 1)) ** 0.5)
            cfg.batch_size = probed_bs
            for pg in opt_g.param_groups:
                pg["lr"] = cfg.lr_g * lr_scale
            for pg in opt_d.param_groups:
                pg["lr"] = cfg.lr_d * lr_scale
            train_loader, _val_loader, train_ds, val_ds = build_dataloaders(cfg)
            train_loader = accelerator.prepare(train_loader)
            logger.info("Rebuilt DataLoader with B=%d (lr_scale=%.2fx)", probed_bs, lr_scale)

    out_dir = Path(cfg.output_dir) / cfg.model.arch
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_logger: ExperimentLogger | None = None
    if accelerator.is_main_process:
        n_params = _count_params(accelerator.unwrap_model(model))
        logger.info(
            "Starting training arch=%s params=%.2fM max_steps=%d device=%s mp=%s",
            cfg.model.arch,
            n_params / 1e6,
            cfg.max_steps,
            device,
            cfg.mixed_precision,
        )
        exp_logger = ExperimentLogger(
            log_dir=out_dir,
            backend=cfg.logger,
            experiment_name=cfg.experiment_name,
            run_name=cfg.model.arch,
            hparams={
                "arch": cfg.model.arch,
                "params_m": round(n_params / 1e6, 2),
                "batch_size": cfg.batch_size,
                "max_steps": cfg.max_steps,
                "use_f0": cfg.features.use_f0,
                "use_ssl": cfg.features.use_ssl,
                "use_yingram": cfg.features.use_yingram,
                "causal": cfg.model.causal,
            },
        )

    female_ids_tensor = (
        torch.tensor(train_ds.female_speaker_ids, device=device, dtype=torch.long)
        if train_ds.female_speaker_ids
        else None
    )
    female_meta = {
        fid: (
            float(train_ds.speakers[fid]["f0_log_mean"]),
            float(train_ds.speakers[fid]["f0_log_std"]),
        )
        for fid in train_ds.female_speaker_ids
    }

    step = 0
    best_mel = float("inf")
    last_ckpt = out_dir / "checkpoints" / "latest.safetensors"

    hf_syncer: HFCheckpointSyncer | None = None
    if cfg.hf_repo and accelerator.is_main_process:
        hf_syncer = HFCheckpointSyncer(
            repo_id=cfg.hf_repo,
            arch=cfg.model.arch,
            out_dir=out_dir,
            private=cfg.hf_private,
        )
        if cfg.resume:
            pull_arch_from_hf(repo_id=cfg.hf_repo, arch=cfg.model.arch, out_dir=out_dir)

    if cfg.resume:
        resumed_step, resumed_best, _was_done = _try_resume_training_state(
            out_dir=out_dir,
            model=accelerator.unwrap_model(model),
            disc=accelerator.unwrap_model(disc),
            opt_g=opt_g,
            opt_d=opt_d,
            device=device,
        )
        step = resumed_step
        best_mel = resumed_best
        if step >= cfg.max_steps:
            logger.info(
                "Architecture %s already reached step %d/%d; skipping.",
                cfg.model.arch,
                step,
                cfg.max_steps,
            )
            if exp_logger is not None:
                exp_logger.close()
            return last_ckpt

    pbar = tqdm(
        total=cfg.max_steps,
        initial=step,
        desc=f"train[{cfg.model.arch}]",
        disable=not accelerator.is_main_process,
    )

    data_iter = iter(train_loader)
    model.train()
    disc.train()

    while step < cfg.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        wav_clean: Tensor = batch["wav"].to(device, non_blocking=True)
        speaker_id: Tensor = batch["speaker_id"].to(device, non_blocking=True)
        is_female: Tensor = batch["is_female"].to(device, non_blocking=True)
        f0_log_mean: Tensor = batch["f0_log_mean"].to(device, non_blocking=True)
        f0_log_std: Tensor = batch["f0_log_std"].to(device, non_blocking=True)

        src_feats, tgt_feats, ssl_feat = _prepare_batch_inputs(
            wav_clean=wav_clean,
            is_female=is_female,
            perturber=perturber,
            extractor=extractor,
            ssl_anchor=ssl_anchor,
            cfg=cfg,
        )

        # Ramp GRL strength smoothly over first 5000 steps
        grl_progress = min(1.0, step / 5000.0)
        grl_lam = cfg.model.grl_lambda * grl_progress
        use_gan = step >= cfg.gan_start_step

        # -------- Generator forward (full width 1.0x) --------
        with accelerator.autocast():
            out_full: ModelOutput = model(
                whitened=src_feats["whitened"],
                yingram=src_feats["yingram_aligned"],
                log_mag=src_feats["log_mag"],
                target_f0=tgt_feats["f0"],
                uv=tgt_feats["uv"],
                rms=tgt_feats["rms"],
                hnr=tgt_feats["hnr"],
                flux=src_feats["flux"],
                speaker_id=speaker_id,
                ssl_feat=ssl_feat,
                target_mel=tgt_feats["mel"],
                width_scale=1.0,
                pitch_lock=cfg.features.pitch_lock_default,
                grl_lambda=grl_lam,
            )

        # -------- Optional Discriminator step (Stage 2: Real-Only targets) --------
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with accelerator.autocast():
                real_logits, _ = disc(wav_clean)
                fake_logits, _ = disc(out_full.wav.detach())
                loss_d = hinge_disc_loss(real_logits, fake_logits)
            accelerator.backward(loss_d)
            accelerator.clip_grad_norm_(disc.parameters(), cfg.grad_clip)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # -------- Generator Loss & Update --------
        opt_g.zero_grad(set_to_none=True)
        with accelerator.autocast():
            loss_mel = mel_loss_fn(out_full.wav, wav_clean)
            loss_stft = stft_loss_fn(out_full.wav, wav_clean)
            loss_expr = expr_loss_fn(out_full.wav, wav_clean)
            loss_g = (
                cfg.mel_loss_weight * loss_mel
                + cfg.stft_loss_weight * loss_stft
                + cfg.expr_loss_weight * loss_expr
            )

            # Flow matching / MeanFlow auxiliary loss (for FlowInstrument)
            loss_flow_val = 0.0
            if out_full.flow_loss is not None:
                loss_g = loss_g + 10.0 * out_full.flow_loss
                loss_flow_val = float(out_full.flow_loss.item())

            # Direct formant-warp guidance (for DualStreamFormantNet)
            if out_full.warped_log_mag is not None:
                loss_g = loss_g + 2.0 * F.l1_loss(
                    out_full.warped_log_mag.float(), tgt_feats["log_mag"].float()
                )

            # GRL Gender & Speaker Anti-Manliness Loss
            loss_grl_val = 0.0
            if (
                out_full.adv_speaker_logits is not None
                and out_full.adv_gender_logits is not None
                and cfg.grl_loss_weight > 0.0
            ):
                loss_spk = F.cross_entropy(out_full.adv_speaker_logits.float(), speaker_id)
                loss_gen = F.cross_entropy(out_full.adv_gender_logits.float(), is_female)
                loss_grl = loss_spk + 2.0 * loss_gen
                loss_g = loss_g + cfg.grl_loss_weight * loss_grl
                loss_grl_val = float(loss_grl.item())

            # Matryoshka Elastic Sub-Width + SSL-OFF In-Place Self-Distillation
            loss_distill_val = 0.0
            if cfg.model.use_matryoshka and len(cfg.model.matryoshka_scales) > 1:
                sub_scales = [s for s in cfg.model.matryoshka_scales if s < 0.999]
                if sub_scales and step % 2 == 0:
                    sub_scale = random.choice(sub_scales)
                    out_sub: ModelOutput = model(
                        whitened=src_feats["whitened"],
                        yingram=src_feats["yingram_aligned"],
                        log_mag=src_feats["log_mag"],
                        target_f0=tgt_feats["f0"],
                        uv=tgt_feats["uv"],
                        rms=tgt_feats["rms"],
                        hnr=tgt_feats["hnr"],
                        flux=src_feats["flux"],
                        speaker_id=speaker_id,
                        ssl_feat=None,  # Student learns to match SSL-ON teacher without SSL!
                        target_mel=tgt_feats["mel"],
                        width_scale=sub_scale,
                        pitch_lock=cfg.features.pitch_lock_default,
                        force_drop_ssl=True,
                        grl_lambda=0.0,
                    )
                    loss_distill = mel_loss_fn(
                        out_sub.wav, out_full.wav.detach()
                    ) + 0.5 * F.l1_loss(out_sub.log_mag.float(), out_full.log_mag.detach().float())
                    loss_g = loss_g + cfg.distill_loss_weight * loss_distill
                    loss_distill_val = float(loss_distill.item())

            # Stage-2 GAN + Feature Matching + Cross-Gender Male->Cute-Anime Adversarial Realism
            loss_adv_val = 0.0
            if use_gan:
                with torch.no_grad():
                    _, real_fmaps = disc(wav_clean)
                fake_logits_g, fake_fmaps_g = disc(out_full.wav)
                loss_adv = hinge_gen_loss(fake_logits_g)
                loss_fm = feature_matching_loss(real_fmaps, fake_fmaps_g)
                loss_g = loss_g + cfg.adv_loss_weight * loss_adv + cfg.fm_loss_weight * loss_fm
                loss_adv_val = float(loss_adv.item())

                # Cross-gender real deep-male -> cute-anime pass every 4 steps
                if (
                    cfg.cross_gender_adv_weight > 0.0
                    and female_ids_tensor is not None
                    and step % 4 == 0
                ):
                    male_mask = is_female == 0
                    if bool(male_mask.any()):
                        m_idx = torch.nonzero(male_mask, as_tuple=False).squeeze(-1)[:4]
                        tgt_idx = female_ids_tensor[
                            torch.randint(0, len(female_ids_tensor), (len(m_idx),), device=device)
                        ]
                        t_mu = torch.tensor(
                            [female_meta[int(i)][0] for i in tgt_idx], device=device
                        )
                        t_sd = torch.tensor(
                            [female_meta[int(i)][1] for i in tgt_idx], device=device
                        )
                        mapped_f0, shift_st = map_pitch_to_target(
                            f0=tgt_feats["f0"][m_idx],
                            uv=tgt_feats["uv"][m_idx],
                            src_log_mean=f0_log_mean[m_idx],
                            src_log_std=f0_log_std[m_idx],
                            tgt_log_mean=t_mu,
                            tgt_log_std=t_sd,
                            f0_min=cfg.audio.f0_min,
                            f0_max=cfg.audio.f0_max,
                        )
                        shifted_yin = shift_yingram_semitones(
                            tgt_feats["yingram"][m_idx], shift_st, cfg.audio
                        )
                        out_cg: ModelOutput = model(
                            whitened=tgt_feats["whitened"][m_idx],
                            yingram=shifted_yin,
                            log_mag=tgt_feats["log_mag"][m_idx],
                            target_f0=mapped_f0,
                            uv=tgt_feats["uv"][m_idx],
                            rms=tgt_feats["rms"][m_idx],
                            hnr=tgt_feats["hnr"][m_idx],
                            flux=tgt_feats["flux"][m_idx],
                            speaker_id=tgt_idx,
                            ssl_feat=ssl_feat[m_idx] if ssl_feat is not None else None,
                            width_scale=1.0,
                            pitch_lock=cfg.features.pitch_lock_default,
                            grl_lambda=0.0,
                        )
                        cg_logits, _ = disc(out_cg.wav)
                        loss_cg_adv = hinge_gen_loss(cg_logits)
                        loss_cg_expr = expr_loss_fn(out_cg.wav, wav_clean[m_idx])
                        loss_g = loss_g + cfg.cross_gender_adv_weight * (loss_cg_adv + loss_cg_expr)

        accelerator.backward(loss_g)
        accelerator.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt_g.step()

        step += 1
        pbar.update(1)

        if step % cfg.log_every == 0 or step == 1:
            metrics = {
                "train/loss_g": float(loss_g.item()),
                "train/mel": float(loss_mel.item()),
                "train/stft": float(loss_stft.item()),
                "train/expr": float(loss_expr.item()),
                "train/grl": loss_grl_val,
                "train/distill": loss_distill_val,
                "train/flow": loss_flow_val,
                "train/adv_g": loss_adv_val,
                "train/adv_d": loss_d_val,
            }
            pbar.set_postfix(mel=f"{metrics['train/mel']:.3f}", stft=f"{metrics['train/stft']:.3f}")
            if exp_logger is not None:
                exp_logger.log_scalars(metrics, step)

        if (
            (step % cfg.val_every == 0 or step == cfg.max_steps)
            and accelerator.is_main_process
            and exp_logger is not None
        ):
            val_metrics = _run_validation(
                model=accelerator.unwrap_model(model),
                val_ds=val_ds,
                extractor=extractor,
                ssl_anchor=ssl_anchor,
                mel_loss_fn=mel_loss_fn,
                stft_loss_fn=stft_loss_fn,
                cfg=cfg,
                exp_logger=exp_logger,
                device=device,
                step=step,
            )
            if val_metrics["val/mel_l1"] < best_mel:
                best_mel = val_metrics["val/mel_l1"]
                _save_checkpoint(
                    accelerator.unwrap_model(model), cfg, train_ds.speakers, out_dir, "best"
                )

        if (step % cfg.save_every == 0 or step == cfg.max_steps) and accelerator.is_main_process:
            last_ckpt = _save_checkpoint(
                accelerator.unwrap_model(model), cfg, train_ds.speakers, out_dir, "latest"
            )
            _save_training_state(
                out_dir=out_dir,
                step=step,
                best_mel=best_mel,
                done=step >= cfg.max_steps,
                disc=accelerator.unwrap_model(disc),
                opt_g=opt_g,
                opt_d=opt_d,
            )
            if hf_syncer is not None:
                if step >= cfg.max_steps:
                    hf_syncer.flush(step)
                else:
                    hf_syncer.push_async(step)

    pbar.close()
    if hf_syncer is not None and step > 0 and step < cfg.max_steps:
        hf_syncer.flush(step)
    if exp_logger is not None:
        exp_logger.close()
    return last_ckpt


def run_arena(
    base_cfg: TrainConfig,
    archs: tuple[ArchName, ...] = ALL_ARCHS,
    steps_per_arch: int | None = None,
) -> dict[str, Path]:
    """Train and compare multiple distinct architectures under one unified output directory."""
    results: dict[str, Path] = {}
    for arch in archs:
        cfg = copy.deepcopy(base_cfg)
        cfg.model.arch = arch
        if steps_per_arch is not None:
            cfg.max_steps = steps_per_arch
        logger.info("=== Arena: training paradigm '%s' (%d steps) ===", arch, cfg.max_steps)
        ckpt = train_model(cfg)
        results[arch] = ckpt
    summary = {k: str(v) for k, v in results.items()}
    summary_path = Path(base_cfg.output_dir) / "arena_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return results
