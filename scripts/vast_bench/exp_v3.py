"""exp_v3: Bold Single-GPU Exploration with Fixed Encoder (kotoba_whisper_v2_last) & Vocoder (BigVGAN-v2).

Strict Data & Legal Boundary:
- Training / adaptation uses ONLY Genshin JA studio corpus (`TRAIN_FEMALES` + `TRAIN_MALES`, plus
  held-out `Dainsleif` & `Childe` split cleanly into unlabelled `adapt` vs untouched `test` for 1-to-1).
- `437aewuh/jvs_ver1` (6 diverse professional Tokyo Japanese male voice actors: `jvs006`, `jvs021`,
  `jvs020`, `jvs045`, `jvs011`, `jvs098`) is STRICTLY EVAL-ONLY (zero weights, adapters, GRL, or
  prosody models ever trained on JVS).

Weight Safety Guarantee:
- Verifies HF write access (`437aewuh/voicepaw2-checkpoints`) BEFORE training starts.
- Immediately saves & uploads compact bf16 EMA checkpoints after every stage (plus mid-run save).

5 Bold, Distinct Experiments Tested Head-to-Head (all 168M `dim=768, layers=12, heads=12`):
1. `Base-DeMasc-168M`: Multi-view extreme asymmetric deep-male-ification + residual `DeMascAdapter`
   with exact frame-aligned perturbation invariance loss + Genshin-only GRL gender/speaker erasure.
2. Zero-Training Inference Innovations:
   - Contrastive Negative-Male CFG (`w_neg` steering away from learned male speaker manifold).
   - Fujisaki Breath-Group Pitch Conversion (pause-segmented breath groups, slow declination &
     phrase-end vocal-fry lift, strictly monotonic quantile/CDF warp, expressive accent gain).
3. `Furina-Specialist-168M`: True Any-Man-to-One target specialization on `Furina` (+8k steps).
4. `LongCtx-DeclinationUndo-F0`: Target-female-only long-context (8s) bounded-residual pitch refiner
   trained by synthetically injecting male breath declination + fry + monotone compression into clean female F0.
5. One-to-One Input Specialization (`Dainsleif -> Furina` & `Childe -> Furina`, zero parallel data, zero JVS):
   - CORAL / Optimal-Transport Feature Whitening (<1s zero-backprop covariance transport).
   - Cycle-Consistent Self-Distilled `InputAdapter` + LoRA (synthesizes quality-filtered pseudo-Furina
     with heavy WORLD Pre-Lift teacher, then trains a ~9MB per-speaker adapter to convert raw male
     audio directly without pre-lift at inference!).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import logging
import math
import os
import random
import shutil
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyworld
import soundfile as sf
import torch
import torch.nn.functional as F
import torchfcpe
from huggingface_hub import hf_hub_download
from scipy.ndimage import gaussian_filter1d
from torch import Tensor, nn

from voicepaw2.data.genshin import prepare_genshin_dataset
from voicepaw2.models.blocks import RMSNorm
from voicepaw2.vocoder import (
    BIGVGAN_HOP,
    BIGVGAN_N_MELS,
    BIGVGAN_WIN,
    BigVGANMelSpectrogram,
    BigVGANv2Vocoder,
)

from .common import (
    DEFAULT_HF_REPO,
    HOP,
    SR,
    FourJudgeEvaluator,
    add_mic_noise_reverb,
    free_gpu,
    hf_pull_state,
    hf_push_file,
    hf_push_folder,
    hf_token,
    resample_audio,
    retry_hf,
    setup_logging,
)
from .encoders import UnifiedEncoderAdapter
from .phase3_4_vc import SinusoidalEmb
from .qgate import (
    TRAIN_FEMALES,
    TRAIN_MALES,
    UViTBlock,
    band_forensics,
    sample_sway_t,
    sway_time_schedule,
)

logger = logging.getLogger("vast_bench.exp_v3")

TARGET_SPEAKER = "Furina"
ONE_TO_ONE_MALES = ["Dainsleif", "Childe"]
JVS_HF_REPO = "437aewuh/jvs_ver1"
JVS_EVAL_SPEAKERS = [
    ("jvs006", "jvs_deep"),    # 70-190 Hz (deepest)
    ("jvs021", "jvs_deep"),    # 70-220 Hz (deep)
    ("jvs020", "jvs_normal"),  # 70-280 Hz (normal)
    ("jvs045", "jvs_normal"),  # 70-280 Hz (normal)
    ("jvs011", "jvs_bright"),  # 70-310 Hz (bright)
    ("jvs098", "jvs_bright"),  # 70-340 Hz (bright)
]
ENC_NAME = "kotoba_whisper_v2_last"


# ---------------------------------------------------------------------------
# 0. Bulletproof Checkpoint Saving & HF Verification
# ---------------------------------------------------------------------------

def verify_hf_write_access(hf_repo: str | None, hf_prefix: str, out_dir: Path, dry_run: bool) -> None:
    """Assert HF token & write permissions BEFORE spending any GPU time."""
    if dry_run or not hf_repo:
        return
    if not hf_token():
        raise RuntimeError("HF_TOKEN is not set! Refusing to train without guaranteed checkpoint upload.")
    probe = out_dir / "run_started.json"
    probe.write_text(
        json.dumps({"started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prefix": hf_prefix}, indent=2),
        encoding="utf-8",
    )
    ok = hf_push_file(probe, f"{hf_prefix}/run_started.json", repo_id=hf_repo, commit_message=f"exp_v3: start {hf_prefix}")
    if not ok:
        raise RuntimeError(f"Failed to push startup probe to hf://{hf_repo}/{hf_prefix}! Check HF_TOKEN permissions.")
    logger.info("Verified HF write access -> hf://%s/%s", hf_repo, hf_prefix)


def _state_to_bf16(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for k, v in sd.items():
        t = v.detach().cpu()
        if t.is_floating_point():
            t = t.to(torch.bfloat16)
        out[k] = t
    return out


def save_and_push_ckpt(
    local_path: Path,
    payload: dict[str, Any],
    *,
    hf_repo: str | None,
    hf_rel_path: str,
    dry_run: bool = False,
) -> None:
    """Atomically save checkpoint locally & immediately push to HF Hub."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = local_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, local_path)
    mb = local_path.stat().st_size / (1024 * 1024)
    logger.info("Saved checkpoint %s (%.1f MB)", local_path.name, mb)
    if not dry_run and hf_repo:
        ok = hf_push_file(
            local_path,
            hf_rel_path,
            repo_id=hf_repo,
            commit_message=f"exp_v3: upload checkpoint {local_path.name}",
        )
        if ok:
            logger.info("Uploaded checkpoint -> hf://%s/%s (%.1f MB)", hf_repo, hf_rel_path, mb)
        else:
            logger.error("CRITICAL: Failed to upload %s to HF!", hf_rel_path)


# ---------------------------------------------------------------------------
# 1. Extreme Asymmetric Deep-Male-ification & Heavy Pre-Lift DSP
# ---------------------------------------------------------------------------

def world_deep_maleify(
    wav: np.ndarray,
    sr: int = SR,
    *,
    pitch_semitones: float = -10.5,
    formant_ratio: float = 0.78,
    chest_tilt_db: float = 6.0,
    declination_st: float = -2.2,
    tail_fry_ap: float = 0.12,
    mic_snr_db: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Extreme asymmetric male-ification preserving exact 1:1 frame alignment.

    Shifts female audio downward in pitch & formants, adds male chest-resonance spectral tilt,
    steep breath-group declination, and phrase-tail vocal-fry aperiodicity.
    """
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < int(0.15 * sr):
        return wav.astype(np.float32)
    try:
        _f0, t = pyworld.dio(x, sr, f0_floor=55.0, f0_ceil=900.0, frame_period=10.0)
        f0 = pyworld.stonemask(x, _f0, t, sr)
        sp = pyworld.cheaptrick(x, f0, t, sr)
        ap = pyworld.d4c(x, f0, t, sr)

        n_frames, n_bins = sp.shape
        # 1) Pitch shift + downward breath declination across the utterance
        rel = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
        st_curve = pitch_semitones + declination_st * (rel - 0.35)
        f0_shifted = np.where(f0 > 0, np.clip(f0 * (2.0 ** (st_curve / 12.0)), 52.0, 750.0), 0.0)

        # 2) Formant frequency warp (<1.0 = longer male vocal tract)
        bins_new = np.arange(n_bins, dtype=np.float64)
        bins_src = np.clip(bins_new / max(0.55, formant_ratio), 0.0, n_bins - 1.0)
        sp_warped = np.empty_like(sp)
        for i in range(n_frames):
            sp_warped[i] = np.interp(bins_src, bins_new, sp[i])

        # 3) Chest-resonance spectral tilt EQ (+lows @ 120-400Hz, -highs @ 3-8kHz)
        freqs = np.linspace(0.0, sr * 0.5, n_bins, dtype=np.float64)
        # Smooth ramp from +1 at 200 Hz to -1 at 5000 Hz
        log_f = np.log10(np.maximum(freqs, 60.0))
        tilt_shape = np.clip((3.0 - log_f) / 0.70, -1.0, 1.0)  # +1 below ~200Hz, 0 at 1kHz, -1 above ~5kHz
        # Power spectrum gain = 10^(dB/10)
        tilt_gain = 10.0 ** ((chest_tilt_db * tilt_shape) / 10.0)
        sp_warped = np.maximum(sp_warped * tilt_gain[None, :], 1e-12)

        # 4) Phrase-tail vocal-fry / creak aperiodicity bump
        if tail_fry_ap > 0.0:
            tail_mask = np.clip((rel - 0.65) / 0.35, 0.0, 1.0)[:, None]
            ap = np.clip(ap + tail_fry_ap * tail_mask * (1.0 - ap), 0.0, 0.99)

        y = pyworld.synthesize(f0_shifted, sp_warped, ap, sr, frame_period=10.0)
        if len(y) > len(x):
            y = y[: len(x)]
        elif len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        peak = float(np.max(np.abs(y)) + 1e-8)
        orig_peak = float(np.max(np.abs(x)) + 1e-8)
        y = (y / peak * min(0.95, orig_peak)).astype(np.float32)
        if mic_snr_db is not None:
            y = add_mic_noise_reverb(y, sr, mic_snr_db, seed=seed)
        return y
    except Exception as exc:
        logger.debug("world_deep_maleify fallback: %s", exc)
        return wav.astype(np.float32)


def world_heavy_prelift(
    wav: np.ndarray,
    sr: int = SR,
    *,
    pitch_semitones: float = 8.5,
    formant_ratio: float = 1.20,
    dechest_db: float = -4.5,
) -> np.ndarray:
    """Heavy male -> pseudo-female pre-lift (for teacher synthesis & pre-lift baseline)."""
    return world_deep_maleify(
        wav,
        sr,
        pitch_semitones=pitch_semitones,
        formant_ratio=formant_ratio,
        chest_tilt_db=dechest_db,
        declination_st=0.0,
        tail_fry_ap=0.0,
        mic_snr_db=None,
    )


def _worker_synth_views(task: tuple[int, str, str, list[dict[str, Any]]]) -> tuple[int, list[str]]:
    """Multiprocessing worker for fast parallel WORLD view generation."""
    cid, wav_path, out_dir_str, specs = task
    out_dir = Path(out_dir_str)
    w, sr = sf.read(wav_path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        w = resample_audio(w, sr, SR)
    paths: list[str] = []
    for vi, sp in enumerate(specs):
        dst = out_dir / f"c{cid:05d}_v{vi}.wav"
        if not dst.exists():
            if sp["kind"] == "maleify":
                y = world_deep_maleify(
                    w,
                    SR,
                    pitch_semitones=sp["pitch"],
                    formant_ratio=sp["formant"],
                    chest_tilt_db=sp["tilt"],
                    declination_st=sp["decl"],
                    tail_fry_ap=sp["fry"],
                    mic_snr_db=sp["snr"],
                    seed=sp["seed"],
                )
            else:
                y = world_heavy_prelift(
                    w,
                    SR,
                    pitch_semitones=sp["pitch"],
                    formant_ratio=sp["formant"],
                    dechest_db=sp["tilt"],
                )
            sf.write(dst, np.clip(y, -0.99, 0.99), SR, subtype="PCM_16")
        paths.append(str(dst))
    return cid, paths


# ---------------------------------------------------------------------------
# 2. Physics-Aware Fujisaki Breath-Group Pitch Conversion (Zero Training!)
# ---------------------------------------------------------------------------

QUANTILE_GRID = np.array([0.05, 0.15, 0.25, 0.50, 0.75, 0.85, 0.95], dtype=np.float64)


def compute_f0_speaker_stats(f0_list: list[np.ndarray], uv_list: list[np.ndarray]) -> dict[str, Any]:
    """Compute speaker-level log-F0 mean, std, and quantile grid from voiced frames."""
    vals = []
    for f0, uv in zip(f0_list, uv_list, strict=True):
        m = (f0 > 45.0) & (uv > 0.5)
        if np.any(m):
            vals.append(np.log(f0[m].astype(np.float64)))
    if not vals:
        med = math.log(150.0)
        return {
            "log_mean": med,
            "log_std": 0.20,
            "quantiles": (med + np.array([-0.35, -0.22, -0.14, 0.0, 0.14, 0.22, 0.35])).tolist(),
        }
    all_lf = np.concatenate(vals)
    # Trim extreme tracker outliers (1% / 99%)
    lo, hi = np.quantile(all_lf, [0.01, 0.99])
    clean = all_lf[(all_lf >= lo) & (all_lf <= hi)]
    if len(clean) < 10:
        clean = all_lf
    qs = np.quantile(clean, QUANTILE_GRID)
    # Guarantee strict monotonicity for invertible CDF mapping
    for i in range(1, len(qs)):
        if qs[i] <= qs[i - 1] + 1e-4:
            qs[i] = qs[i - 1] + 1e-4
    return {
        "log_mean": float(np.mean(clean)),
        "log_std": float(max(0.10, np.std(clean))),
        "quantiles": qs.tolist(),
    }


def _monotonic_quantile_warp(x: np.ndarray, q_src: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    """Strictly monotonic piecewise-linear CDF map with safe tail extrapolation."""
    y = np.interp(x, q_src, q_tgt)
    # Extrapolate below q_src[0] and above q_src[-1] using end slopes (clamped for stability)
    lo_slope = np.clip((q_tgt[1] - q_tgt[0]) / max(q_src[1] - q_src[0], 1e-3), 0.35, 1.5)
    hi_slope = np.clip((q_tgt[-1] - q_tgt[-2]) / max(q_src[-1] - q_src[-2], 1e-3), 0.45, 1.8)
    below = x < q_src[0]
    above = x > q_src[-1]
    y[below] = q_tgt[0] + lo_slope * (x[below] - q_src[0])
    y[above] = q_tgt[-1] + hi_slope * (x[above] - q_src[-1])
    return y


def fujisaki_breath_pitch_convert(
    f0_hz: np.ndarray,
    uv: np.ndarray,
    src_stats: dict[str, Any],
    tgt_stats: dict[str, Any],
    *,
    strength: float = 0.5,
    pause_gap_frames: int = 15,
    slow_sigma_frames: float = 26.0,
) -> np.ndarray:
    """Physics-aware, accent-preserving breath-group pitch conversion.

    - strength=0.0: exact linear affine log-F0 mapping (singing / exact acting).
    - strength in (0, 1]: decomposes each pause-delimited breath group into slow breath-declination/fry
      layer + fast mora H/L pitch-accent layer; lifts male declination & phrase-end vocal fry,
      boosts expressive accent contrast (strictly preserving sign!), and applies strictly monotonic
      quantile/CDF warp onto target female distribution.
    """
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    uv_b = (np.asarray(uv, dtype=np.float64).reshape(-1) > 0.5) & (f0 > 40.0)
    t_len = len(f0)
    if not np.any(uv_b):
        return np.zeros(t_len, dtype=np.float32)

    q_src = np.asarray(src_stats["quantiles"], dtype=np.float64)
    q_tgt = np.asarray(tgt_stats["quantiles"], dtype=np.float64)
    src_m, src_s = float(src_stats["log_mean"]), float(src_stats["log_std"])
    tgt_m, tgt_s = float(tgt_stats["log_mean"]), float(tgt_stats["log_std"])

    log_f0 = np.zeros(t_len, dtype=np.float64)
    log_f0[uv_b] = np.log(f0[uv_b])

    # Baseline exact linear affine map (preserves 100% of original contour)
    scale_lin = min(1.35, max(0.65, tgt_s / max(src_s, 0.08)))
    log_lin = tgt_m + (log_f0 - src_m) * scale_lin

    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        out_hz = np.where(uv_b, np.clip(np.exp(log_lin), 130.0, 760.0), 0.0)
        return out_hz.astype(np.float32)

    # Identify breath groups: split whenever unvoiced gap >= pause_gap_frames (~160 ms)
    v_idx = np.flatnonzero(uv_b)
    splits = np.where(np.diff(v_idx) >= pause_gap_frames)[0] + 1
    groups = np.split(v_idx, splits)

    log_phys = log_f0.copy()
    p15_src = float(q_src[1])
    p35_src = float(0.6 * q_src[2] + 0.4 * q_src[3])

    for grp in groups:
        if len(grp) < 6:
            continue
        g_start, g_end = int(grp[0]), int(grp[-1])
        span = np.arange(g_start, g_end + 1)
        # Smoothly interpolate across short consonant unvoiced gaps inside the breath group
        interp_lf = np.interp(span, grp, log_f0[grp])
        # Two-layer Fujisaki decomposition
        sigma = min(slow_sigma_frames, max(4.0, len(span) * 0.22))
        slow = gaussian_filter1d(interp_lf, sigma=sigma, mode="nearest")
        fast = interp_lf - slow

        # (A) Cancel steep downward male breath-group F0 declination
        if len(span) >= 24:
            rel = np.linspace(0.0, 1.0, len(span), dtype=np.float64)
            slope, _intercept = np.polyfit(rel, slow, 1)
            if slope < -0.02:
                # Cancel up to 70% of downward declination (clamped so we never over-shoot)
                cancel = min(-slope, 0.45) * (0.70 * s)
                slow = slow + cancel * (rel - 0.30)

            # (B) Phrase-end vocal-fry floor lift (last 30% of breath group)
            tail_w = np.clip((rel - 0.65) / 0.35, 0.0, 1.0)
            fry_deficit = np.maximum(0.0, p35_src - slow)
            # Only lift drops that fall into the bottom tail (< p35_src, strongly < p15_src)
            deep_mask = np.clip((p35_src - slow) / max(p35_src - p15_src, 0.06), 0.0, 1.0)
            slow = slow + (0.65 * s) * tail_w * deep_mask * fry_deficit

        # (C) Accent expressiveness gain on fast mora H/L layer (strictly sign-preserving!)
        pos_gain = 1.0 + 0.28 * s
        neg_gain = 1.0 + 0.12 * s
        fast_enh = np.where(fast >= 0.0, fast * pos_gain, fast * neg_gain)

        recomb = slow + fast_enh
        log_phys[grp] = recomb[grp - g_start]

    # Strictly monotonic quantile / CDF warp from source male -> target anime female
    log_cdf = _monotonic_quantile_warp(log_phys, q_src, q_tgt)
    log_out = (1.0 - s) * log_lin + s * log_cdf
    # Softly guard phrase-end floor in target female register
    fem_floor = float(q_tgt[0]) - 0.12
    log_out = np.where(uv_b, np.maximum(log_out, fem_floor), 0.0)
    out_hz = np.where(uv_b, np.clip(np.exp(log_out), 135.0, 760.0), 0.0)
    return out_hz.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Architectures: DeMascAdapter + GRL + LoRA + Heavy 168M U-ViT + LongCtx F0
# ---------------------------------------------------------------------------

class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, lam: float) -> Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        return -ctx.lam * grad_output, None


def grad_reverse(x: Tensor, lam: float) -> Tensor:
    return _GradReverseFn.apply(x, lam)


class DeMascAdapter(nn.Module):
    """Residual feature purifier removing male acoustic shift while preserving phonetic nuance."""

    def __init__(self, content_dim: int = 1280, bottleneck: int = 384) -> None:
        super().__init__()
        self.norm = RMSNorm(content_dim)
        self.out_norm = RMSNorm(content_dim)
        self.net = nn.Sequential(
            nn.Conv1d(content_dim, bottleneck, 1),
            nn.SiLU(),
            nn.Conv1d(bottleneck, bottleneck, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(bottleneck, content_dim, 1),
        )
        # Zero-init last conv so it starts as exact identity!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, c: Tensor) -> Tensor:
        # c: (B, D, T) — strictly unit-RMS bounded output prevents GRL/invariance scale explosion!
        cn = self.norm(c.transpose(1, 2)).transpose(1, 2)
        out = cn + 0.5 * torch.tanh(self.net(cn))
        return self.out_norm(out.transpose(1, 2)).transpose(1, 2)


class InputSpeakerAdapter(nn.Module):
    """Tiny (~1.3M) per-input-speaker residual adapter for 1-to-1 voice specialization."""

    def __init__(self, content_dim: int = 1280, bottleneck: int = 256) -> None:
        super().__init__()
        self.norm = RMSNorm(content_dim)
        self.net = nn.Sequential(
            nn.Conv1d(content_dim, bottleneck, 1),
            nn.SiLU(),
            nn.Conv1d(bottleneck, bottleneck, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(bottleneck, content_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, c: Tensor) -> Tensor:
        cn = self.norm(c.transpose(1, 2)).transpose(1, 2)
        return c + self.net(cn)


class LoRALinear(nn.Module):
    """Drop-in low-rank adapter wrapping an existing frozen nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def inject_lora_into_uvit(model: nn.Module, rank: int = 16) -> list[nn.Parameter]:
    """Wrap attention QKV / output projections in UViT blocks with trainable LoRA."""
    lora_params: list[nn.Parameter] = []
    for blk in model.blocks:
        for attr in ("attn", "cross", "self_attn", "cross_attn"):
            mod = getattr(blk, attr, None)
            if mod is None:
                continue
            for proj_name in ("qkv", "proj", "q_proj", "kv_proj", "k_proj", "v_proj", "o_proj", "out_proj"):
                sub = getattr(mod, proj_name, None)
                if isinstance(sub, nn.Linear):
                    wrapped = LoRALinear(sub, rank=rank, alpha=float(rank)).to(sub.weight.device)
                    setattr(mod, proj_name, wrapped)
                    lora_params.extend([wrapped.lora_a.weight, wrapped.lora_b.weight])
    assert lora_params, "inject_lora_into_uvit matched 0 linear layers!"
    return lora_params


class GRLDiscriminators(nn.Module):
    """Auxiliary gender + speaker adversaries attached to DeMascAdapter output during base training."""

    def __init__(self, content_dim: int, num_speakers: int) -> None:
        super().__init__()
        self.gender_head = nn.Sequential(
            nn.Linear(content_dim, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 1),
        )
        self.spk_head = nn.Sequential(
            nn.Linear(content_dim, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, num_speakers),
        )

    def forward(self, c_clean: Tensor, lam_g: float, lam_s: float) -> tuple[Tensor, Tensor]:
        # Unit-sphere normalized pooling so GRL can ONLY erase gender direction, never inflate scale!
        pooled = F.normalize(c_clean.mean(dim=-1), dim=-1) * math.sqrt(c_clean.shape[1])
        g_logits = self.gender_head(grad_reverse(pooled, lam_g)).squeeze(-1).clamp(-12.0, 12.0)
        s_logits = self.spk_head(grad_reverse(pooled, lam_s)).clamp(-12.0, 12.0)
        return g_logits, s_logits


class DeMascVFlowVC(nn.Module):
    """168M Heavy Direct-v U-ViT Flow Matching VC with DeMascAdapter & Anti-Male Contrastive CFG."""

    def __init__(
        self,
        num_speakers: int,
        content_dim: int = 1280,
        dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.num_speakers = num_speakers
        self.content_dim = content_dim
        self.sigma_min = 1e-4

        self.demasc = DeMascAdapter(content_dim=content_dim, bottleneck=min(384, content_dim // 2))
        self.c_proj = nn.Sequential(
            nn.Conv1d(content_dim, dim, 1), nn.SiLU(), nn.Conv1d(dim, dim, 3, padding=1),
        )
        self.f0_proj = nn.Sequential(nn.Conv1d(2, dim // 2, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))
        self.rms_proj = nn.Sequential(nn.Conv1d(1, dim // 4, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 4, dim, 1))
        self.spk_emb = nn.Embedding(num_speakers + 1, 256)
        self.null_spk_id = num_speakers
        self.spk_proj = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.ref_enc = nn.Sequential(
            nn.Conv1d(BIGVGAN_N_MELS, dim, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv1d(dim, dim, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv1d(dim, dim, 3, stride=2, padding=1),
        )
        self.null_ref = nn.Parameter(torch.zeros(1, 1, dim))

        self.x_in = nn.Linear(BIGVGAN_N_MELS, dim)
        self.t_emb = SinusoidalEmb(dim)
        half = num_layers // 2
        self.blocks = nn.ModuleList([
            UViTBlock(dim, num_heads, use_skip=(i >= half), use_cross=(i % 3 == 1))
            for i in range(num_layers)
        ])
        self.final_norm = RMSNorm(dim)
        self.v_out = nn.Linear(dim, BIGVGAN_N_MELS)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def purify_content(self, content: Tensor) -> Tensor:
        return self.demasc(content)

    def _encode_cond(
        self,
        *,
        c_clean: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        speaker_id: Tensor | None = None,
        spk_emb_override: Tensor | None = None,
        ref_mel_norm: Tensor | None = None,
        force_uncond: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz = c_clean.shape[0]
        device = c_clean.device
        c_feat = self.c_proj(c_clean)
        log_f0 = torch.where(
            (f0 > 1.0) & (uv > 0.5),
            (torch.log(f0.clamp_min(1.0)) - 5.3) / 0.5,
            torch.zeros_like(f0),
        )

        if self.training and not force_uncond:
            drop_cfg = (torch.rand(bsz, device=device) < 0.15)
            eff_spk = torch.where(drop_cfg, torch.full_like(speaker_id, self.null_spk_id), speaker_id)
            spk_vec = self.spk_emb(eff_spk)
            keep_f0 = (~drop_cfg).float().view(bsz, 1, 1)
            if ref_mel_norm is not None:
                rk = self.ref_enc(ref_mel_norm).transpose(1, 2)
                keep_ref = (~drop_cfg).float().view(bsz, 1, 1)
                ref_kv = rk * keep_ref + self.null_ref.expand(bsz, rk.shape[1], -1) * (1.0 - keep_ref)
            else:
                ref_kv = self.null_ref.expand(bsz, -1, -1)
        elif force_uncond:
            spk_vec = self.spk_emb(torch.full((bsz,), self.null_spk_id, device=device, dtype=torch.long))
            keep_f0 = torch.zeros((bsz, 1, 1), device=device)
            ref_kv = self.null_ref.expand(bsz, -1, -1)
        else:
            spk_vec = spk_emb_override if spk_emb_override is not None else self.spk_emb(speaker_id)
            keep_f0 = torch.ones((bsz, 1, 1), device=device)
            ref_kv = (
                self.ref_enc(ref_mel_norm).transpose(1, 2)
                if ref_mel_norm is not None
                else self.null_ref.expand(bsz, -1, -1)
            )

        p_feat = self.f0_proj(torch.cat([log_f0 * keep_f0, uv * keep_f0], dim=1))
        rms_smooth = F.avg_pool1d(rms, kernel_size=11, stride=1, padding=5)
        e_feat = self.rms_proj(rms_smooth)

        frame_cond = (c_feat + p_feat + e_feat).transpose(1, 2)
        spk_cond = self.spk_proj(spk_vec).unsqueeze(1)
        return frame_cond, spk_cond, ref_kv

    def forward_v(self, x_t: Tensor, t: Tensor, frame_cond: Tensor, spk_cond: Tensor, ref_kv: Tensor) -> Tensor:
        h = self.x_in(x_t.transpose(1, 2)) + frame_cond
        c = spk_cond + self.t_emb(t).unsqueeze(1)
        half = self.num_layers // 2
        skips: list[Tensor] = []
        for i, blk in enumerate(self.blocks):
            if i < half:
                h = blk(h, c, ref_kv=ref_kv)
                skips.append(h)
            else:
                h = blk(h, c, skip=skips[self.num_layers - 1 - i], ref_kv=ref_kv)
        return self.v_out(self.final_norm(h)).transpose(1, 2)

    def training_loss_with_clean(self, batch: dict[str, Tensor], c_clean: Tensor) -> Tensor:
        x1 = batch["mel_norm"]
        bsz = x1.shape[0]
        device = x1.device
        fc, sc, rk = self._encode_cond(
            c_clean=c_clean, f0=batch["f0"], uv=batch["uv"], rms=batch["rms"],
            speaker_id=batch["speaker_id"], ref_mel_norm=batch["ref_mel_norm"],
        )
        t = sample_sway_t(bsz, device, s=-0.8)
        x0 = torch.randn_like(x1)
        tv = t.view(bsz, 1, 1)
        x_t = (1.0 - (1.0 - self.sigma_min) * tv) * x0 + tv * x1
        v_target = x1 - (1.0 - self.sigma_min) * x0
        v_pred = self.forward_v(x_t, t, fc, sc, rk)
        return F.mse_loss(v_pred, v_target)

    @torch.inference_mode()
    def sample_mel_norm(
        self,
        *,
        c_clean: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        speaker_id: Tensor,
        ref_mel_norm: Tensor | None,
        steps: int = 16,
        cfg_scale: float = 1.5,
        neg_cfg_scale: float = 0.0,
        neg_spk_emb: Tensor | None = None,
        seed: int = 42,
    ) -> Tensor:
        """Integrate Midpoint ODE cleanly from t=0 to t=1 with optional Contrastive Negative-Male CFG."""
        bsz, _, t_len = c_clean.shape
        device = c_clean.device
        fc_c, sc_c, rk_c = self._encode_cond(
            c_clean=c_clean, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=ref_mel_norm, force_uncond=False,
        )
        fc_u, sc_u, rk_u = self._encode_cond(
            c_clean=c_clean, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=None, force_uncond=True,
        )
        use_neg = (neg_cfg_scale > 1e-3) and (neg_spk_emb is not None)
        if use_neg:
            # Negative-male branch uses same content/F0/RMS but male speaker embedding & null ref
            fc_n, sc_n, rk_n = self._encode_cond(
                c_clean=c_clean, f0=f0, uv=uv, rms=rms,
                spk_emb_override=neg_spk_emb.expand(bsz, -1),
                ref_mel_norm=None, force_uncond=False,
            )

        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((bsz, BIGVGAN_N_MELS, t_len), device=device, generator=g, dtype=torch.float32)
        ts = sway_time_schedule(steps=steps, s=-1.0)

        def _vel(cur_x: Tensor, t_val: float) -> Tensor:
            tv = torch.full((bsz,), t_val, device=device)
            vc = self.forward_v(cur_x, tv, fc_c, sc_c, rk_c)
            if abs(cfg_scale - 1.0) < 1e-3 and not use_neg:
                return vc
            vu = self.forward_v(cur_x, tv, fc_u, sc_u, rk_u)
            v = vu + cfg_scale * (vc - vu)
            if use_neg:
                vn = self.forward_v(cur_x, tv, fc_n, sc_n, rk_n)
                v = v - neg_cfg_scale * (vn - vu)
            return v

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v1 = _vel(x, t0)
            v2 = _vel(x + 0.5 * dt * v1, t0 + 0.5 * dt)
            x = x + dt * v2
        return x


class LongCtxF0Refiner(nn.Module):
    """Long-context (8s) target-female-only bounded-residual pitch refiner (Zero JVS!).

    Takes synthetically declination/fry/monotone-corrupted log-F0 z-score + kotoba content + RMS
    and predicts a strictly bounded residual delta in [-0.30, +0.30] log-F0 z-units to restore
    cute anime phrase endings & breath support without ever flipping local Japanese pitch accent.
    """

    def __init__(self, num_speakers: int, content_dim: int = 1280, dim: int = 256, num_layers: int = 6) -> None:
        super().__init__()
        self.c_norm = RMSNorm(content_dim)
        self.c_proj = nn.Sequential(nn.Conv1d(content_dim, dim, 1), nn.SiLU(), nn.Conv1d(dim, dim, 3, padding=1))
        self.f0_in = nn.Sequential(nn.Conv1d(3, dim // 2, 5, padding=2), nn.SiLU(), nn.Conv1d(dim // 2, dim, 3, padding=1))
        self.spk_emb = nn.Embedding(num_speakers, 128)
        self.spk_proj = nn.Linear(128, dim)
        self.blocks = nn.ModuleList([UViTBlock(dim, num_heads=4) for _ in range(num_layers)])
        self.norm = RMSNorm(dim)
        self.out = nn.Linear(dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.max_delta = 0.35

    def forward(self, f0_z_in: Tensor, uv: Tensor, rms: Tensor, content: Tensor, spk_id: Tensor) -> Tensor:
        c = self.c_norm(content.transpose(1, 2)).transpose(1, 2)
        h = (self.c_proj(c) + self.f0_in(torch.cat([f0_z_in, uv, rms], dim=1))).transpose(1, 2)
        cond = self.spk_proj(self.spk_emb(spk_id)).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, cond)
        delta = self.max_delta * torch.tanh(self.out(self.norm(h)).transpose(1, 2))
        return f0_z_in + delta * uv


def corrupt_female_f0_like_male(f0_z: Tensor, uv: Tensor) -> Tensor:
    """Synthetically inject realistic male breath declination, phrase-end fry & monotone into female F0."""
    bsz, _, t_len = f0_z.shape
    device = f0_z.device
    out = f0_z.clone()
    rel = torch.linspace(0.0, 1.0, t_len, device=device)
    for b in range(bsz):
        z = out[b, 0]
        v = uv[b, 0] > 0.5
        if v.sum() < 16:
            continue
        # 1) Compress dynamic range (monotone male speech)
        mean_z = z[v].mean()
        comp = random.uniform(0.58, 0.90)
        z = mean_z + (z - mean_z) * comp
        # 2) Add steep downward breath declination across random phrase spans
        decl = random.uniform(0.15, 0.55)
        z = z - decl * (rel - 0.30)
        # 3) Add phrase-end vocal fry drop in final 25% of voiced window
        fry = random.uniform(0.10, 0.45)
        tail = torch.clamp((rel - 0.70) / 0.30, 0.0, 1.0)
        z = z - fry * tail
        # 4) Mild local jitter
        z = z + torch.randn_like(z) * 0.03
        out[b, 0] = torch.where(v, z.clamp(-3.0, 3.0), torch.zeros_like(z))
    return out


# ---------------------------------------------------------------------------
# 4. CORAL / Optimal-Transport Covariance Alignment (Zero-Backprop 1-to-1!)
# ---------------------------------------------------------------------------

def fit_coral_transport(
    src_feats: list[Tensor],
    tgt_feats: list[Tensor],
    reg: float = 0.08,
    max_frames: int = 25_000,
) -> dict[str, Tensor]:
    """Fit regularized CORAL/Monge Gaussian OT map in DeMasc feature space (<1 second!)."""
    xs = torch.cat([t.float() for t in src_feats], dim=-1).T  # (Ns, D)
    xt = torch.cat([t.float() for t in tgt_feats], dim=-1).T  # (Nt, D)
    if xs.shape[0] > max_frames:
        idx = torch.linspace(0, xs.shape[0] - 1, max_frames).long()
        xs = xs[idx]
    if xt.shape[0] > max_frames:
        idx = torch.linspace(0, xt.shape[0] - 1, max_frames).long()
        xt = xt[idx]

    xs64 = xs.double()
    xt64 = xt.double()
    mu_s = xs64.mean(dim=0)
    mu_t = xt64.mean(dim=0)
    xc_s = xs64 - mu_s
    xc_t = xt64 - mu_t
    d = xs64.shape[1]
    eye = torch.eye(d, dtype=torch.float64)
    cov_s = (xc_s.T @ xc_s) / max(1, xs64.shape[0] - 1) + reg * eye
    cov_t = (xc_t.T @ xc_t) / max(1, xt64.shape[0] - 1) + reg * eye

    es, vs = torch.linalg.eigh(cov_s)
    et, vt = torch.linalg.eigh(cov_t)
    inv_sqrt_s = vs @ torch.diag(es.clamp_min(1e-5).rsqrt()) @ vs.T
    sqrt_t = vt @ torch.diag(et.clamp_min(1e-5).sqrt()) @ vt.T
    w_map = (sqrt_t @ inv_sqrt_s).float()
    return {"mu_s": mu_s.float(), "mu_t": mu_t.float(), "W": w_map}


def apply_coral_transport(c_clean: Tensor, coral: dict[str, Tensor], alpha: float = 0.75) -> Tensor:
    """Apply regularized Gaussian OT map to c_clean: (B, D, T)."""
    device = c_clean.device
    mu_s = coral["mu_s"].to(device).view(1, -1, 1)
    mu_t = coral["mu_t"].to(device).view(1, -1, 1)
    w_mat = coral["W"].to(device)
    centered = c_clean - mu_s
    # (B, D, T) -> (B, T, D) @ W.T -> (B, D, T)
    mapped = torch.einsum("bdt,kd->bkt", centered, w_mat) + mu_t
    return (1.0 - alpha) * c_clean + alpha * mapped


# ---------------------------------------------------------------------------
# 5. Normalization & Feature Prep Helpers
# ---------------------------------------------------------------------------

def norm_kotoba(c_nat: Tensor, nf: int) -> Tensor:
    """Interpolate (D, T_nat) -> (D, nf) and normalize cleanly per channel."""
    c = F.interpolate(c_nat.float().unsqueeze(0), size=nf, mode="linear", align_corners=False)[0]
    return (c - c.mean(dim=-1, keepdim=True)) / c.std(dim=-1, keepdim=True).clamp_min(1e-4)


def prepare_jvs_eval_only(out_dir: Path, dry_run: bool = False) -> tuple[list[dict[str, Any]], dict[str, list[Path]]]:
    """Download 437aewuh/jvs_ver1 strictly into an isolated eval_only folder. NEVER used for training!"""
    jvs_root = out_dir / "eval_jvs_STRICTLY_EVAL_ONLY"
    meta_p = jvs_root / "jvs_eval_manifest.json"
    if meta_p.exists():
        obj = json.loads(meta_p.read_text(encoding="utf-8"))
        return obj["eval_clips"], {k: [Path(p) for p in v] for k, v in obj["calib_wavs"].items()}

    jvs_root.mkdir(parents=True, exist_ok=True)
    if dry_run:
        # Synthetic eval clips for local dry-run without downloading 3.3 GB zip
        eval_clips: list[dict[str, Any]] = []
        calib_wavs: dict[str, list[Path]] = {}
        t = np.linspace(0.0, 2.5, int(SR * 2.5), dtype=np.float32)
        for spk, tier in JVS_EVAL_SPEAKERS[:2]:
            w = (0.3 * np.sin(2 * np.pi * 120.0 * t)).astype(np.float32)
            p = jvs_root / f"{spk}_test0.wav"
            sf.write(p, w, SR, subtype="PCM_16")
            eval_clips.append({
                "speaker": spk, "tier": tier, "path": str(p),
                "text": "北海道に行ったら海の幸を食べたいですね。", "clip_name": f"{spk}_nonpara0",
            })
            calib_wavs[spk] = [p]
        meta_p.write_text(json.dumps({"eval_clips": eval_clips, "calib_wavs": {k: [str(x) for x in v] for k, v in calib_wavs.items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
        return eval_clips, calib_wavs

    # Check if local NAS copy exists, otherwise pull private HF dataset 437aewuh/jvs_ver1
    nas_dir = Path("/mnt/nas/voice-convertion/jvs_ver1/jvs_ver1")
    use_nas = nas_dir.exists()
    zf: zipfile.ZipFile | None = None
    if not use_nas:
        logger.info("Downloading strictly EVAL-ONLY corpus %s (jvs_ver1.zip)...", JVS_HF_REPO)
        zip_path = retry_hf(
            hf_hub_download,
            JVS_HF_REPO,
            "jvs_ver1.zip",
            repo_type="dataset",
            token=hf_token(),
        )
        zf = zipfile.ZipFile(zip_path, "r")
        namelist = set(zf.namelist())
    else:
        namelist = set()

    def _read_text(rel: str) -> str:
        if use_nas:
            p = nas_dir / rel
            return p.read_text(encoding="utf-8") if p.exists() else ""
        assert zf is not None
        for cand in (f"jvs_ver1/{rel}", rel):
            if cand in namelist:
                return zf.read(cand).decode("utf-8")
        return ""

    def _extract_wav(rel: str, dst: Path) -> bool:
        if dst.exists():
            return True
        if use_nas:
            src = nas_dir / rel
            if not src.exists():
                return False
            w, sr = sf.read(src, dtype="float32")
        else:
            assert zf is not None
            hit = None
            for cand in (f"jvs_ver1/{rel}", rel):
                if cand in namelist:
                    hit = cand
                    break
            if hit is None:
                return False
            w, sr = sf.read(io.BytesIO(zf.read(hit)), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = resample_audio(w, sr, SR)
        peak = float(np.max(np.abs(w)) + 1e-8)
        w = (w / peak) * 0.89
        sf.write(dst, np.clip(w, -0.99, 0.99), SR, subtype="PCM_16")
        return True

    eval_clips = []
    calib_wavs = {}
    for spk, tier in JVS_EVAL_SPEAKERS:
        # Parse natural conversational nonpara30 transcripts for clean Japanese listening eval!
        txt_map: dict[str, str] = {}
        raw_txt = _read_text(f"{spk}/nonpara30/transcripts_utf8.txt")
        for line in raw_txt.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                txt_map[k.strip()] = v.strip()

        # Pick 1-2 clean natural conversational clips (3.5s - 7.5s) for eval
        picked = 0
        for utt_id, text in txt_map.items():
            if picked >= 1:
                break
            dst = jvs_root / f"{spk}_{utt_id}.wav"
            rel = f"{spk}/nonpara30/wav24kHz16bit/{utt_id}.wav"
            if not _extract_wav(rel, dst):
                continue
            info = sf.info(dst)
            if 3.2 <= info.duration <= 7.8:
                eval_clips.append({
                    "speaker": spk, "tier": tier, "path": str(dst),
                    "text": text, "clip_name": f"{spk}_{utt_id}",
                })
                picked += 1
            else:
                dst.unlink(missing_ok=True)

        # Extract 10 parallel100 clips solely for inference-time source-speaker F0 calibration
        cal_list: list[Path] = []
        for idx in range(1, 16):
            if len(cal_list) >= 10:
                break
            utt_id = f"VOICEACTRESS100_{idx:03d}"
            dst = jvs_root / f"calib_{spk}_{utt_id}.wav"
            rel = f"{spk}/parallel100/wav24kHz16bit/{utt_id}.wav"
            if _extract_wav(rel, dst):
                cal_list.append(dst)
        calib_wavs[spk] = cal_list

    if zf is not None:
        zf.close()

    meta_p.write_text(
        json.dumps(
            {"eval_clips": eval_clips, "calib_wavs": {k: [str(x) for x in v] for k, v in calib_wavs.items()}},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Prepared %d strictly EVAL-ONLY JVS male clips across %d speakers.", len(eval_clips), len(JVS_EVAL_SPEAKERS))
    return eval_clips, calib_wavs


# ---------------------------------------------------------------------------
# 6. Stage 0: Data Prep, Extreme Deep-Male-ification & Kotoba Extraction
# ---------------------------------------------------------------------------

def stage_prepare_all(
    data_dir: Path,
    out_dir: Path,
    *,
    resume_ckpt: Path | None = None,
    dry_run: bool = False,
) -> Path:
    """Prepare Genshin training/1-to-1 split + JVS eval-only + multi-view WORLD + Kotoba features."""
    cache_p = out_dir / "exp_v3_cache.pt"
    if cache_p.exists():
        logger.info("Reusing existing cache at %s", cache_p)
        return cache_p

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    fast_resume = resume_ckpt is not None and resume_ckpt.exists()
    res_ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False) if fast_resume else None
    if fast_resume:
        logger.info("Fast-resume mode: reusing mel/f0/speaker stats from %s; downloading ONLY Furina + 1-to-1 males + JVS eval!", resume_ckpt.name)

    # 1) Genshin dataset (holdout_unseen_males=False so Dainsleif & Childe get ~60-80 clips each,
    #    and WE strictly hold them out from Base & Furina-Specialist training!)
    manifest_p = data_dir / "manifest.json"
    if not manifest_p.exists():
        if dry_run:
            # Tiny synthetic Genshin dataset for ultra-fast local dry-run
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "wavs").mkdir(parents=True, exist_ok=True)
            spks = [
                {"speaker_id": 0, "name": "Furina", "gender": "female", "f0_log_mean": math.log(300.0), "f0_log_std": 0.25},
                {"speaker_id": 1, "name": "Klee", "gender": "female", "f0_log_mean": math.log(330.0), "f0_log_std": 0.24},
                {"speaker_id": 2, "name": "Neuvillette", "gender": "male", "f0_log_mean": math.log(125.0), "f0_log_std": 0.20},
                {"speaker_id": 3, "name": "Dainsleif", "gender": "male", "f0_log_mean": math.log(100.0), "f0_log_std": 0.18},
                {"speaker_id": 4, "name": "Childe", "gender": "male", "f0_log_mean": math.log(140.0), "f0_log_std": 0.20},
            ]
            t = np.linspace(0.0, 2.2, int(SR * 2.2), dtype=np.float32)
            tr, va = [], []
            for sp in spks:
                base_f0 = math.exp(sp["f0_log_mean"])
                n_clips = 10 if sp["name"] in ("Furina", "Dainsleif", "Childe") else 6
                for k in range(n_clips):
                    freq = base_f0 * (1.0 + 0.12 * np.sin(2 * np.pi * 1.3 * t + k))
                    w = (0.3 * np.sin(2 * np.pi * np.cumsum(freq) / SR)).astype(np.float32)
                    rel = f"wavs/{sp['name']}_{k:03d}.wav"
                    sf.write(data_dir / rel, w, SR, subtype="PCM_16")
                    rec = {
                        "path": rel, "speaker": sp["name"], "speaker_id": sp["speaker_id"],
                        "is_female": sp["gender"] == "female", "text": "今日はいい天気ですね。",
                    }
                    if k < 2:
                        va.append(rec)
                    else:
                        tr.append(rec)
            manifest_p.write_text(json.dumps({"speakers": spks, "train": tr, "val": va, "unseen_val": []}, indent=2), encoding="utf-8")
        else:
            all_fems = [TARGET_SPEAKER] if fast_resume else list(TRAIN_FEMALES)
            all_males = list(ONE_TO_ONE_MALES) if fast_resume else list(dict.fromkeys(TRAIN_MALES + ONE_TO_ONE_MALES))
            prepare_genshin_dataset(
                data_dir,
                preset="balanced",
                female_speakers=all_fems,
                male_speakers=all_males,
                max_clips_per_speaker=220,
                val_clips_per_speaker=8,
                clean_filter=True,
                holdout_unseen_males=False,
                cleanup_zips=True,
                max_workers=8,
            )

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    all_raw = list(manifest.get("train", [])) + list(manifest.get("val", [])) + list(manifest.get("unseen_val", []))

    # Strictly separate training speakers vs held-out 1-to-1 speakers (Dainsleif, Childe)!
    one2one_set = set(ONE_TO_ONE_MALES)
    if res_ck is not None:
        spk_name_to_id = dict(res_ck["spk_name_to_id"])
        train_spks = [
            {"speaker_id": int(sid), "name": name, "gender": "male" if name in set(TRAIN_MALES) else "female"}
            for name, sid in sorted(spk_name_to_id.items(), key=lambda kv: kv[1])
        ]
    else:
        train_spks = [s for s in manifest["speakers"] if s["name"] not in one2one_set]
        spk_name_to_id = {s["name"]: idx for idx, s in enumerate(train_spks)}
        for idx, s in enumerate(train_spks):
            s["speaker_id"] = idx

    # Organize clips by role
    jobs: list[dict[str, Any]] = []
    cid = 0

    # Group raw Genshin clips by speaker
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for it in all_raw:
        by_spk.setdefault(it["speaker"], []).append(it)

    for spk_name, clips in by_spk.items():
        if spk_name in one2one_set:
            # Split cleanly: first N_test clips = strictly untouched test, next up to 45 clips = unlabelled adapt!
            n_test = 2 if dry_run else 4
            n_adapt = 6 if dry_run else 45
            test_clips = clips[:n_test]
            adapt_clips = clips[n_test : n_test + n_adapt]
            for it in test_clips:
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "one2one_test", "speaker": spk_name, "speaker_id": -1,
                    "is_female": False, "text": it.get("text", ""),
                })
                cid += 1
            for it in adapt_clips:
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "one2one_adapt", "speaker": spk_name, "speaker_id": -1,
                    "is_female": False, "text": "",  # STRICTLY UNLABELLED!
                })
                cid += 1
        elif spk_name in spk_name_to_id:
            sid = spk_name_to_id[spk_name]
            is_fem = bool(clips[0].get("is_female", spk_name in TRAIN_FEMALES))
            n_val = 2 if dry_run else (6 if spk_name == TARGET_SPEAKER else 4)
            # Give Furina all available clips (up to 220); other speakers capped modestly so training stays fast
            max_tr = 8 if dry_run else (220 if spk_name == TARGET_SPEAKER else (140 if is_fem else 100))
            val_c = clips[:n_val]
            tr_c = clips[n_val : n_val + max_tr]
            for it in val_c:
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "val", "speaker": spk_name, "speaker_id": sid,
                    "is_female": is_fem, "text": it.get("text", ""),
                })
                cid += 1
            for it in tr_c:
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "train", "speaker": spk_name, "speaker_id": sid,
                    "is_female": is_fem, "text": it.get("text", ""),
                })
                cid += 1

    # 2) Strictly EVAL-ONLY JVS males (never in train or adapt!)
    jvs_eval_clips, jvs_calib_wavs = prepare_jvs_eval_only(out_dir, dry_run=dry_run)
    for jc in jvs_eval_clips:
        jobs.append({
            "clip_idx": cid, "wav_path": jc["path"],
            "split": "jvs_eval_only", "speaker": jc["speaker"], "speaker_id": -1,
            "is_female": False, "text": jc["text"], "tier": jc["tier"],
        })
        cid += 1

    # 3) Multi-View Extreme Asymmetric Deep-Male-ification (for female training clips) + Pre-Lift (for males)
    views_dir = out_dir / "world_views"
    views_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261221)
    view_tasks: list[tuple[int, str, str, list[dict[str, Any]]]] = []
    for job in jobs:
        specs: list[dict[str, Any]] = []
        if job["split"] == "train" and job["is_female"]:
            n_views = 1 if dry_run else (4 if job["speaker"] == TARGET_SPEAKER else 2)
            for vi in range(n_views):
                # Extreme asymmetric male-ification spanning normal -> ultra-deep male!
                specs.append({
                    "kind": "maleify",
                    "pitch": rng.uniform(-15.0, -6.0),
                    "formant": rng.uniform(0.72, 0.88),
                    "tilt": rng.uniform(3.0, 7.5),
                    "decl": rng.uniform(-3.5, -0.5),
                    "fry": rng.uniform(0.0, 0.18),
                    "snr": rng.uniform(24.0, 36.0) if rng.random() < 0.25 else None,
                    "seed": rng.randint(1, 999_999),
                })
        elif job["split"] in ("jvs_eval_only", "one2one_test", "one2one_adapt"):
            # Heavy WORLD Pre-Lift view (for teacher synthesis & pre-lift comparison)
            specs.append({
                "kind": "prelift",
                "pitch": 9.0 if job["speaker"] == "Dainsleif" else 8.0,
                "formant": 1.21 if job["speaker"] == "Dainsleif" else 1.18,
                "tilt": -4.5,
            })
        if specs:
            view_tasks.append((job["clip_idx"], job["wav_path"], str(views_dir), specs))

    logger.info("Synthesizing WORLD views for %d clips (parallel CPU)...", len(view_tasks))
    views_by_cid: dict[int, list[str]] = {}
    if dry_run:
        for task in view_tasks:
            k, ps = _worker_synth_views(task)
            views_by_cid[k] = ps
    else:
        n_workers = min(24, max(4, (os.cpu_count() or 8) - 2))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker_synth_views, t) for t in view_tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                k, ps = fut.result()
                views_by_cid[k] = ps
                if i % 400 == 0 or i == len(futs):
                    logger.info("  WORLD views: %d / %d", i, len(futs))

    # 4) Extract BigVGAN mel, TorchFCPE F0/UV, RMS, and Kotoba-Whisper-v2 features on GPU
    mel_ext = BigVGANMelSpectrogram().to(device).eval()
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(device))
    if dry_run:
        enc = None
        c_dim = 64
    else:
        enc = UnifiedEncoderAdapter(ENC_NAME, device=device)
        c_dim = 1280

    def _extract_acoustic(wav_path: str) -> tuple[Tensor, Tensor, Tensor, Tensor, np.ndarray]:
        w, sr = sf.read(wav_path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = resample_audio(w, sr, SR)
        wt = torch.from_numpy(w).unsqueeze(0).to(device)
        with torch.no_grad():
            mel = mel_ext(wt)[0].float().cpu()  # (100, T)
            nf = mel.shape[-1]
            # TorchFCPE @ 16kHz -> interpolate to mel frames
            w16 = resample_audio(w, SR, 16_000)
            w16_t = torch.from_numpy(w16).unsqueeze(0).unsqueeze(-1).to(device)
            f0_raw = fcpe.infer(w16_t, sr=16_000, decoder_mode="local_argmax", threshold=0.006, f0_min=45, f0_max=1000)
            f0_t = f0_raw.squeeze(0).squeeze(-1).float()
            f0_t = F.interpolate(f0_t.view(1, 1, -1), size=nf, mode="linear", align_corners=False)[0, 0].cpu()
            uv_t = (f0_t > 40.0).float()
            pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
            yp = F.pad(wt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            fr = yp.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :nf, :]
            rms = ((torch.log(fr.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)[0] + 4.0) / 2.0).float().cpu()
        return mel, f0_t.unsqueeze(0), uv_t.unsqueeze(0), rms, w

    def _extract_kotoba(wav_24k: np.ndarray) -> Tensor:
        if dry_run or enc is None:
            nf50 = max(4, int(len(wav_24k) / SR * 50))
            rng_l = np.random.default_rng(int(abs(wav_24k[:8].sum()) * 1e5) % (2**31))
            return torch.from_numpy(rng_l.standard_normal((c_dim, nf50)).astype(np.float32)).half()
        feat = enc.extract(wav_24k)  # (T_nat, D)
        return torch.from_numpy(feat.T.copy()).half()  # (D, T_nat)

    logger.info("Extracting Mel + TorchFCPE + Kotoba-Whisper-v2 features for %d base clips...", len(jobs))
    items: list[dict[str, Any]] = []
    mel_sum = torch.zeros(BIGVGAN_N_MELS, 1, dtype=torch.float64)
    mel_sq = torch.zeros(BIGVGAN_N_MELS, 1, dtype=torch.float64)
    mel_n = 0
    f0_by_spk: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    for i, job in enumerate(jobs):
        mel, f0, uv, rms, w = _extract_acoustic(job["wav_path"])
        c_raw = _extract_kotoba(w)
        if job["split"] == "train":
            mel_sum += mel.double().sum(dim=-1, keepdim=True)
            mel_sq += (mel.double() ** 2).sum(dim=-1, keepdim=True)
            mel_n += mel.shape[-1]
        if job["split"] in ("train", "one2one_adapt"):
            fl, ul = f0_by_spk.setdefault(job["speaker"], ([], []))
            fl.append(f0[0].numpy())
            ul.append(uv[0].numpy())

        c_views: list[Tensor] = []
        c_prelift: Tensor | None = None
        vpaths = views_by_cid.get(job["clip_idx"], [])
        if job["split"] == "train" and job["is_female"]:
            for vp in vpaths:
                wv, _ = sf.read(vp, dtype="float32")
                c_views.append(_extract_kotoba(wv))
        elif vpaths:
            wv, _ = sf.read(vpaths[0], dtype="float32")
            c_prelift = _extract_kotoba(wv)

        items.append({
            "clip_idx": job["clip_idx"],
            "wav_path": job["wav_path"],
            "split": job["split"],
            "speaker": job["speaker"],
            "speaker_id": job["speaker_id"],
            "is_female": job["is_female"],
            "text": job["text"],
            "tier": job.get("tier", ""),
            "mel": mel.half(),
            "f0": f0.half(),
            "uv": uv.half(),
            "rms": rms.half(),
            "c": c_raw,
            "c_views": c_views,
            "c_prelift": c_prelift,
            "prelift_path": vpaths[0] if (vpaths and job["split"] != "train") else None,
        })
        if (i + 1) % 300 == 0 or (i + 1) == len(jobs):
            logger.info("  Extracted %d / %d clips", i + 1, len(jobs))

    # Inference-time F0 calibration stats for each JVS eval speaker (purely from their own calib clips!)
    for spk, cal_paths in jvs_calib_wavs.items():
        fl, ul = [], []
        for cp in cal_paths:
            _, f0_c, uv_c, _, _ = _extract_acoustic(str(cp))
            fl.append(f0_c[0].numpy())
            ul.append(uv_c[0].numpy())
        f0_by_spk[spk] = (fl, ul)

    f0_stats_by_spk = {spk: compute_f0_speaker_stats(fl, ul) for spk, (fl, ul) in f0_by_spk.items()}
    if res_ck is not None:
        # Preserve exact training-time mel normalization & full speaker F0 stats!
        mel_mean = res_ck["mel_mean"].float()
        mel_std = res_ck["mel_std"].float()
        merged_f0 = dict(res_ck["f0_stats_by_spk"])
        merged_f0.update(f0_stats_by_spk)
        f0_stats_by_spk = merged_f0
    else:
        mel_mean = (mel_sum / max(1, mel_n)).float()
        mel_std = ((mel_sq / max(1, mel_n) - mel_mean.double() ** 2).clamp_min(1e-4).sqrt()).float()

    del mel_ext, fcpe, enc
    free_gpu()

    torch.save(
        {
            "items": items,
            "speakers": train_spks,
            "spk_name_to_id": spk_name_to_id,
            "c_dim": c_dim,
            "mel_mean": mel_mean,
            "mel_std": mel_std,
            "f0_stats_by_spk": f0_stats_by_spk,
        },
        cache_p,
    )
    logger.info("Saved feature cache -> %s (items=%d, c_dim=%d)", cache_p, len(items), c_dim)
    return cache_p


# ---------------------------------------------------------------------------
# 7. Stage 1 & Stage 3: Train Base-DeMasc-168M & Furina-Specialist-168M
# ---------------------------------------------------------------------------

def _update_ema(ema_net: nn.Module, net: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_net.parameters(), net.parameters(), strict=True):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_vc_model(
    pack: dict[str, Any],
    *,
    out_dir: Path,
    run_name: str,
    steps: int,
    target_only: str | None = None,
    init_ckpt_path: Path | None = None,
    use_grl: bool = True,
    inv_weight: float = 0.35,
    lr: float = 1.5e-4,
    batch_size: int = 16,
    seg_frames: int = 256,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v3",
    dry_run: bool = False,
) -> Path:
    """Train 168M DeMascVFlowVC (either multi-speaker Base-DeMasc or Any-Man-to-One Specialist)."""
    ckpt_path = out_dir / "checkpoints" / f"{run_name}.pt"
    if ckpt_path.exists():
        logger.info("Reusing existing checkpoint %s", ckpt_path)
        return ckpt_path

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    items = pack["items"]
    speakers = pack["speakers"]
    c_dim = int(pack["c_dim"])
    mel_mean = pack["mel_mean"].to(device)
    mel_std = pack["mel_std"].to(device)

    train_idx = [
        i for i, it in enumerate(items)
        if it["split"] == "train" and (target_only is None or it["speaker"] == target_only)
    ]
    fem_idx = [i for i in train_idx if items[i]["is_female"]]
    male_idx = [i for i in train_idx if not items[i]["is_female"]]
    by_spk: dict[int, list[int]] = {}
    for i in train_idx:
        by_spk.setdefault(items[i]["speaker_id"], []).append(i)

    dim = 64 if dry_run else 768
    layers = 4 if dry_run else 12
    heads = 4 if dry_run else 12
    net = DeMascVFlowVC(len(speakers), content_dim=c_dim, dim=dim, num_layers=layers, num_heads=heads).to(device)
    if init_ckpt_path is not None and init_ckpt_path.exists():
        loaded = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        sd = loaded.get("ema_state_dict") or loaded["state_dict"]
        net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        logger.info("[%s] Initialized from %s", run_name, init_ckpt_path.name)

    ema_net = copy.deepcopy(net).eval()
    grl_disc = GRLDiscriminators(c_dim, len(speakers)).to(device) if (use_grl and len(male_idx) > 0) else None

    params = list(net.parameters()) + (list(grl_disc.parameters()) if grl_disc is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=1e-2)
    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else batch_size
    eff_seg = 64 if dry_run else seg_frames
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=lr * 0.08)

    n_params = sum(p.numel() for p in net.parameters())
    logger.info(
        "[%s] Training %.1fM params for %d steps (target_only=%s, grl=%s, train_clips=%d)...",
        run_name, n_params / 1e6, eff_steps, target_only, grl_disc is not None, len(train_idx),
    )

    def _sample_batch() -> dict[str, Tensor]:
        mel_b = torch.zeros((eff_bsz, BIGVGAN_N_MELS, eff_seg), dtype=torch.float32)
        ref_b = torch.zeros((eff_bsz, BIGVGAN_N_MELS, eff_seg), dtype=torch.float32)
        f0_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        rms_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        c_in_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
        c_clean_ref_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
        has_pair_b = torch.zeros((eff_bsz,), dtype=torch.bool)
        spk_b = torch.zeros((eff_bsz,), dtype=torch.long)
        is_fem_b = torch.zeros((eff_bsz,), dtype=torch.float32)

        for bi in range(eff_bsz):
            # In multi-speaker mode: 72% female (heavily weighted toward Furina!), 28% real male (for GRL + neg-CFG)
            if target_only is not None or not male_idx:
                idx = random.choice(fem_idx)
            elif random.random() < 0.72:
                idx = random.choice(fem_idx)
            else:
                idx = random.choice(male_idx)

            it = items[idx]
            mel = it["mel"].float()
            t_tot = mel.shape[-1]
            c_orig = norm_kotoba(it["c"], t_tot)
            c_views = it["c_views"]
            # Use extreme male-ified view 78% of the time on females (and 85% in Furina-Specialist)!
            aug_prob = 0.85 if target_only is not None else 0.78
            if c_views and random.random() < aug_prob:
                c_in = norm_kotoba(random.choice(c_views), t_tot)
                has_pair_b[bi] = True
            else:
                c_in = c_orig
                has_pair_b[bi] = False

            if t_tot >= eff_seg:
                st = random.randint(0, t_tot - eff_seg)
                sl = slice(st, st + eff_seg)
                mel_b[bi].copy_(mel[:, sl])
                f0_b[bi].copy_(it["f0"][:, sl].float())
                uv_b[bi].copy_(it["uv"][:, sl].float())
                rms_b[bi].copy_(it["rms"][:, sl].float())
                c_in_b[bi].copy_(c_in[:, sl])
                c_clean_ref_b[bi].copy_(c_orig[:, sl])
            else:
                mel_b[bi, :, :t_tot].copy_(mel)
                f0_b[bi, :, :t_tot].copy_(it["f0"].float())
                uv_b[bi, :, :t_tot].copy_(it["uv"].float())
                rms_b[bi, :, :t_tot].copy_(it["rms"].float())
                c_in_b[bi, :, :t_tot].copy_(c_in)
                c_clean_ref_b[bi, :, :t_tot].copy_(c_orig)

            r_idx = random.choice(by_spk.get(it["speaker_id"], [idx]))
            rm = items[r_idx]["mel"].float()
            rt = rm.shape[-1]
            if rt >= eff_seg:
                rst = random.randint(0, rt - eff_seg)
                ref_b[bi].copy_(rm[:, rst : rst + eff_seg])
            else:
                ref_b[bi, :, :rt].copy_(rm)

            spk_b[bi] = int(it["speaker_id"])
            is_fem_b[bi] = 1.0 if it["is_female"] else 0.0

        return {
            "mel_norm": (mel_b.to(device) - mel_mean) / mel_std,
            "ref_mel_norm": (ref_b.to(device) - mel_mean) / mel_std,
            "f0": f0_b.to(device),
            "uv": uv_b.to(device),
            "rms": rms_b.to(device),
            "c_in": c_in_b.to(device),
            "c_orig": c_clean_ref_b.to(device),
            "has_pair": has_pair_b.to(device),
            "speaker_id": spk_b.to(device),
            "is_female": is_fem_b.to(device),
        }

    net.train()
    t0 = time.perf_counter()
    use_bf16 = device.type == "cuda"
    ema_decay = 0.995 if target_only else 0.998
    mid_step = eff_steps // 2 if (eff_steps >= 15_000 and not dry_run) else -1

    for step in range(1, eff_steps + 1):
        batch = _sample_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            c_clean = net.purify_content(batch["c_in"])
            loss_fm = net.training_loss_with_clean(batch, c_clean)

            # Frame-aligned perturbation invariance loss (exact synthetic-male <-> clean-female!)
            loss_inv = torch.tensor(0.0, device=device)
            if inv_weight > 0.0 and batch["has_pair"].any():
                with torch.no_grad():
                    c_target_clean = net.purify_content(batch["c_orig"][batch["has_pair"]])
                c_pred_clean = c_clean[batch["has_pair"]]
                l1_p = F.l1_loss(c_pred_clean, c_target_clean)
                cos_p = (1.0 - F.cosine_similarity(c_pred_clean, c_target_clean, dim=1)).mean()
                loss_inv = l1_p + cos_p

            # Genshin-only adversarial GRL gender & speaker erasure (zero JVS!)
            loss_grl = torch.tensor(0.0, device=device)
            if grl_disc is not None:
                ramp = min(1.0, step / 4000.0)
                g_log, s_log = grl_disc(c_clean, lam_g=0.45 * ramp, lam_s=0.25 * ramp)
                lg = F.binary_cross_entropy_with_logits(g_log, batch["is_female"])
                ls = F.cross_entropy(s_log, batch["speaker_id"])
                loss_grl = 0.15 * lg + 0.05 * ls

            loss = loss_fm + inv_weight * loss_inv + loss_grl

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        _update_ema(ema_net, net, decay=ema_decay if step > 500 else 0.98)

        if step == 1 or step % (10 if dry_run else 1000) == 0 or step == eff_steps:
            elapsed = time.perf_counter() - t0
            logger.info(
                "[%s] step %d/%d | fm=%.4f inv=%.4f grl=%.4f | %.1f steps/s",
                run_name, step, eff_steps, float(loss_fm.detach()), float(loss_inv.detach()), float(loss_grl.detach()), step / max(elapsed, 1e-3),
            )

        # Mid-run safety checkpoint upload for long base run
        if step == mid_step:
            mid_p = out_dir / "checkpoints" / f"{run_name}_step{step}.pt"
            save_and_push_ckpt(
                mid_p,
                {
                    "run_name": run_name, "step": step, "c_dim": c_dim,
                    "dim": dim, "num_layers": layers, "num_heads": heads,
                    "num_speakers": len(speakers), "spk_name_to_id": pack["spk_name_to_id"],
                    "mel_mean": pack["mel_mean"], "mel_std": pack["mel_std"],
                    "f0_stats_by_spk": pack["f0_stats_by_spk"],
                    "ema_state_dict": _state_to_bf16(ema_net.state_dict()),
                },
                hf_repo=hf_repo,
                hf_rel_path=f"{hf_prefix}/checkpoints/{run_name}_step{step}.pt",
                dry_run=dry_run,
            )

    save_and_push_ckpt(
        ckpt_path,
        {
            "run_name": run_name, "step": eff_steps, "c_dim": c_dim,
            "dim": dim, "num_layers": layers, "num_heads": heads,
            "num_speakers": len(speakers), "spk_name_to_id": pack["spk_name_to_id"],
            "mel_mean": pack["mel_mean"], "mel_std": pack["mel_std"],
            "f0_stats_by_spk": pack["f0_stats_by_spk"],
            "ema_state_dict": _state_to_bf16(ema_net.state_dict()),
        },
        hf_repo=hf_repo,
        hf_rel_path=f"{hf_prefix}/checkpoints/{run_name}.pt",
        dry_run=dry_run,
    )
    del net, ema_net, grl_disc, opt
    free_gpu()
    return ckpt_path


# ---------------------------------------------------------------------------
# 8. Stage 4: LongCtx-DeclinationUndo-F0 (Target-Female-Only, Zero JVS!)
# ---------------------------------------------------------------------------

def train_longctx_f0_refiner(
    pack: dict[str, Any],
    *,
    out_dir: Path,
    steps: int = 8000,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v3",
    dry_run: bool = False,
) -> Path:
    """Train 8-second long-context bounded-residual F0 refiner purely on Genshin female clips."""
    ckpt_path = out_dir / "checkpoints" / "longctx_f0_refiner.pt"
    if ckpt_path.exists():
        logger.info("Reusing existing %s", ckpt_path)
        return ckpt_path

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    items = pack["items"]
    speakers = pack["speakers"]
    c_dim = int(pack["c_dim"])
    f0_stats = pack["f0_stats_by_spk"]

    fem_tr = [i for i, it in enumerate(items) if it["split"] == "train" and it["is_female"]]
    furina_tr = [i for i in fem_tr if items[i]["speaker"] == TARGET_SPEAKER]
    dim = 64 if dry_run else 256
    layers = 2 if dry_run else 6
    refiner = LongCtxF0Refiner(len(speakers), content_dim=c_dim, dim=dim, num_layers=layers).to(device)
    opt = torch.optim.AdamW(refiner.parameters(), lr=3e-4, weight_decay=1e-2)
    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else 16
    eff_seg = 96 if dry_run else 720  # ~7.7 seconds of long breath-group context!
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=2e-5)

    logger.info("[LongCtxF0Refiner] Training on %d Genshin female clips (seg=%d ~%.1fs, ZERO JVS)...", len(fem_tr), eff_seg, eff_seg * BIGVGAN_HOP / SR)

    use_bf16 = device.type == "cuda"
    refiner.train()
    t0 = time.perf_counter()
    for step in range(1, eff_steps + 1):
        f0_z_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        rms_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        c_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
        spk_b = torch.zeros((eff_bsz,), dtype=torch.long)

        for bi in range(eff_bsz):
            # Concatenate 2 random utterances of the same female speaker to guarantee full 7.7s multi-breath context!
            pool = furina_tr if (furina_tr and random.random() < 0.55) else fem_tr
            idx1 = random.choice(pool)
            spk_name = items[idx1]["speaker"]
            same_pool = [i for i in fem_tr if items[i]["speaker"] == spk_name]
            idx2 = random.choice(same_pool)
            st_meta = f0_stats[spk_name]
            lm, ls = float(st_meta["log_mean"]), float(st_meta["log_std"])

            parts_f0, parts_uv, parts_rms, parts_c = [], [], [], []
            for idx in (idx1, idx2):
                it = items[idx]
                t_i = it["mel"].shape[-1]
                f0_i = it["f0"].float()
                uv_i = it["uv"].float()
                v = (f0_i > 40.0) & (uv_i > 0.5)
                z_i = torch.where(v, ((torch.log(f0_i.clamp_min(1.0)) - lm) / max(ls, 0.08)).clamp(-3.0, 3.0), torch.zeros_like(f0_i))
                parts_f0.append(z_i)
                parts_uv.append(uv_i)
                parts_rms.append(it["rms"].float())
                parts_c.append(norm_kotoba(it["c"], t_i))
                # Insert short breath pause (20 frames ~210ms)
                parts_f0.append(torch.zeros((1, 20)))
                parts_uv.append(torch.zeros((1, 20)))
                parts_rms.append(torch.full((1, 20), -2.0))
                parts_c.append(torch.zeros((c_dim, 20)))

            zf = torch.cat(parts_f0, dim=-1)
            uvf = torch.cat(parts_uv, dim=-1)
            rmsf = torch.cat(parts_rms, dim=-1)
            cf = torch.cat(parts_c, dim=-1)
            t_tot = zf.shape[-1]
            if t_tot >= eff_seg:
                st = random.randint(0, t_tot - eff_seg)
                f0_z_b[bi].copy_(zf[:, st : st + eff_seg])
                uv_b[bi].copy_(uvf[:, st : st + eff_seg])
                rms_b[bi].copy_(rmsf[:, st : st + eff_seg])
                c_b[bi].copy_(cf[:, st : st + eff_seg])
            else:
                f0_z_b[bi, :, :t_tot].copy_(zf)
                uv_b[bi, :, :t_tot].copy_(uvf)
                rms_b[bi, :, :t_tot].copy_(rmsf)
                c_b[bi, :, :t_tot].copy_(cf)
            spk_b[bi] = int(items[idx1]["speaker_id"])

        f0_gt = f0_z_b.to(device)
        uv_t = uv_b.to(device)
        rms_t = rms_b.to(device)
        c_t = c_b.to(device)
        spk_t = spk_b.to(device)
        f0_corrupt = corrupt_female_f0_like_male(f0_gt, uv_t)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred = refiner(f0_corrupt, uv_t, rms_t, c_t, spk_t)
            voiced_mask = uv_t > 0.5
            loss_val = F.smooth_l1_loss(pred[voiced_mask], f0_gt[voiced_mask]) if voiced_mask.any() else pred.sum() * 0.0
            # Accent-slope preservation loss on adjacent voiced frames
            both_v = (uv_t[:, :, 1:] > 0.5) & (uv_t[:, :, :-1] > 0.5)
            d_pred = pred[:, :, 1:] - pred[:, :, :-1]
            d_gt = f0_gt[:, :, 1:] - f0_gt[:, :, :-1]
            loss_slope = F.l1_loss(d_pred[both_v], d_gt[both_v]) if both_v.any() else pred.sum() * 0.0
            loss = loss_val + 0.5 * loss_slope

        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % (10 if dry_run else 2000) == 0 or step == eff_steps:
            logger.info("[LongCtxF0] step %d/%d | val=%.4f slope=%.4f | %.1f s", step, eff_steps, float(loss_val.detach()), float(loss_slope.detach()), time.perf_counter() - t0)

    save_and_push_ckpt(
        ckpt_path,
        {
            "dim": dim, "num_layers": layers, "c_dim": c_dim, "num_speakers": len(speakers),
            "state_dict": _state_to_bf16(refiner.state_dict()),
        },
        hf_repo=hf_repo,
        hf_rel_path=f"{hf_prefix}/checkpoints/longctx_f0_refiner.pt",
        dry_run=dry_run,
    )
    del refiner, opt
    free_gpu()
    return ckpt_path


# ---------------------------------------------------------------------------
# 9. Stage 5: Bold One-to-One Input Specialization (CORAL + Cycle-Distilled!)
# ---------------------------------------------------------------------------

def run_one_to_one_specialization(
    pack: dict[str, Any],
    *,
    specialist_ckpt: Path,
    out_dir: Path,
    src_speaker: str,
    steps: int = 2000,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v3",
    dry_run: bool = False,
) -> tuple[Path, Path]:
    """One-to-One Input Specialization for ONE unseen male (`Dainsleif` or `Childe` -> `Furina`).

    Uses ONLY unlabelled `one2one_adapt` clips of `src_speaker` (ZERO parallel data, ZERO JVS!):
    1. Fits <1s zero-backprop CORAL / Optimal-Transport feature map (`coral_<spk>.pt`).
    2. Runs Heavy Pre-Lift + 24-step Furina-Specialist teacher -> quality-filters top 80% ->
       fine-tunes a tiny ~9MB `InputSpeakerAdapter` + LoRA(rank=16) so RAW male audio maps directly
       to clean Furina without pre-lift at inference (`input_adapter_<spk>.pt`).
    """
    coral_p = out_dir / "checkpoints" / f"coral_{src_speaker.lower()}.pt"
    adapter_p = out_dir / "checkpoints" / f"input_adapter_{src_speaker.lower()}.pt"
    if coral_p.exists() and adapter_p.exists():
        logger.info("[1-to-1 %s] Reusing existing CORAL & InputAdapter checkpoints.", src_speaker)
        return coral_p, adapter_p

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    items = pack["items"]
    c_dim = int(pack["c_dim"])
    mel_mean = pack["mel_mean"].to(device)
    mel_std = pack["mel_std"].to(device)
    tgt_sid = int(pack["spk_name_to_id"][TARGET_SPEAKER])
    f0_stats = pack["f0_stats_by_spk"]

    # Load frozen Furina-Specialist teacher
    ck = torch.load(specialist_ckpt, map_location="cpu", weights_only=False)
    teacher = DeMascVFlowVC(
        ck["num_speakers"], content_dim=ck["c_dim"],
        dim=ck["dim"], num_layers=ck["num_layers"], num_heads=ck["num_heads"],
    ).to(device).eval()
    teacher.load_state_dict({k: v.float() for k, v in ck["ema_state_dict"].items()}, strict=True)

    adapt_items = [it for it in items if it["split"] == "one2one_adapt" and it["speaker"] == src_speaker]
    furina_items = [it for it in items if it["split"] == "train" and it["speaker"] == TARGET_SPEAKER]
    assert adapt_items, f"No one2one_adapt clips found for {src_speaker}!"

    # (A) Fit CORAL / Optimal-Transport map in DeMasc feature space (<1s, zero backprop!)
    t_coral = time.perf_counter()
    with torch.no_grad():
        src_clean_list = []
        for it in adapt_items:
            nf = it["mel"].shape[-1]
            c_in = norm_kotoba(it["c"], nf).unsqueeze(0).to(device)
            src_clean_list.append(teacher.purify_content(c_in)[0].cpu())
        tgt_clean_list = []
        for it in furina_items[:60]:
            nf = it["mel"].shape[-1]
            c_in = norm_kotoba(it["c"], nf).unsqueeze(0).to(device)
            tgt_clean_list.append(teacher.purify_content(c_in)[0].cpu())
    coral = fit_coral_transport(src_clean_list, tgt_clean_list, reg=0.08)
    logger.info("[1-to-1 %s] Fitted CORAL Gaussian OT map in %.2fs!", src_speaker, time.perf_counter() - t_coral)
    save_and_push_ckpt(
        coral_p,
        {"src_speaker": src_speaker, "target_speaker": TARGET_SPEAKER, "coral": coral},
        hf_repo=hf_repo,
        hf_rel_path=f"{hf_prefix}/checkpoints/{coral_p.name}",
        dry_run=dry_run,
    )

    # (B) Cycle-Consistent Self-Distillation (Teacher Pseudo-Furina Synthesis -> Quality Filter -> Adapter+LoRA!)
    # Pick reference Furina mel (~3.5s)
    ref_it = min(furina_items[:30], key=lambda x: abs(x["mel"].shape[-1] - 320))
    ref_mel_n = ((ref_it["mel"].float().to(device)[:, : min(ref_it["mel"].shape[-1], 320)] - mel_mean) / mel_std).unsqueeze(0)

    vocoder = None if dry_run else BigVGANv2Vocoder(use_pretrained=True).to(device).eval()
    enc = None if dry_run else UnifiedEncoderAdapter(ENC_NAME, device=device)
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    judge = None if dry_run else FourJudgeEvaluator(device=device)
    if judge is not None:
        judge.register_target_speaker(TARGET_SPEAKER, [Path(x["wav_path"]) for x in furina_items[:12]])

    logger.info("[1-to-1 %s] Synthesizing pseudo-Furina teacher pairs for %d unlabelled adapt clips...", src_speaker, len(adapt_items))
    pseudo_pairs: list[dict[str, Any]] = []
    src_st = f0_stats[src_speaker]
    tgt_st = f0_stats[TARGET_SPEAKER]
    spk_t = torch.tensor([tgt_sid], device=device, dtype=torch.long)

    for idx_a, it in enumerate(adapt_items):
        nf = it["mel"].shape[-1]
        c_pl = it["c_prelift"] if it["c_prelift"] is not None else it["c"]
        c_pl_n = norm_kotoba(c_pl, nf).unsqueeze(0).to(device)
        f0_conv = fujisaki_breath_pitch_convert(it["f0"][0].float().numpy(), it["uv"][0].float().numpy(), src_st, tgt_st, strength=0.5)
        f0_t = torch.from_numpy(f0_conv).view(1, 1, nf).to(device)
        uv_t = it["uv"].float().unsqueeze(0).to(device)
        rms_t = it["rms"].float().unsqueeze(0).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            c_clean_pl = teacher.purify_content(c_pl_n)
            mel_hat_n = teacher.sample_mel_norm(
                c_clean=c_clean_pl, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=spk_t, ref_mel_norm=ref_mel_n,
                steps=4 if dry_run else 24, cfg_scale=1.6, seed=100 + idx_a,
            )
        mel_hat = (mel_hat_n.float() * mel_std + mel_mean)[0]  # (100, nf)

        if dry_run:
            c_teacher_raw = it["c"]
            q_score = 1.0
        else:
            assert vocoder is not None and enc is not None and judge is not None
            wav_hat = vocoder(mel_hat.unsqueeze(0)).squeeze().detach().cpu().numpy().astype(np.float32)
            # Re-encode pseudo-Furina with Kotoba-Whisper -> exact 1:1 cycle-consistent target feature!
            feat_hat = enc.extract(wav_hat)
            c_teacher_raw = torch.from_numpy(feat_hat.T.copy()).half()
            # Quality filter: target similarity minus spectral flatness penalty
            emb_hat = judge.speaker_embedding(wav_hat)
            sim_t = float(np.dot(emb_hat, judge._tgt_emb_cache[TARGET_SPEAKER]))
            foren = band_forensics(wav_hat, mel_ext_cpu)
            q_score = sim_t - 2.5 * float(foren["flat_1_4k"])

        pseudo_pairs.append({
            "c_raw_male": it["c"],                 # RAW male input (NO pre-lift at inference!)
            "c_pseudo_furina": c_teacher_raw,      # Cycle target feature
            "mel_pseudo": mel_hat.detach().cpu().half(),
            "f0_conv": torch.from_numpy(f0_conv).unsqueeze(0).half(),
            "uv": it["uv"],
            "rms": it["rms"],
            "q_score": q_score,
        })

    del vocoder, enc, mel_ext_cpu
    if judge is not None:
        judge.unload_gpu_judges()
    free_gpu()

    # Keep cleanest top 80% of teacher clips (reject any noisy/bad pseudo-Furina!)
    pseudo_pairs.sort(key=lambda d: d["q_score"], reverse=True)
    keep_n = max(2, int(len(pseudo_pairs) * 0.80))
    pseudo_pairs = pseudo_pairs[:keep_n]
    logger.info(
        "[1-to-1 %s] Kept top %d/%d pseudo-Furina pairs (q_score %.3f..%.3f).",
        src_speaker, keep_n, len(adapt_items), pseudo_pairs[0]["q_score"], pseudo_pairs[-1]["q_score"],
    )

    # Fine-tune tiny InputSpeakerAdapter + rank-16 LoRA on frozen Furina-Specialist!
    for p in teacher.parameters():
        p.requires_grad = False
    input_adapter = InputSpeakerAdapter(content_dim=c_dim, bottleneck=min(256, c_dim // 2)).to(device)
    lora_params = inject_lora_into_uvit(teacher, rank=4 if dry_run else 16)
    trainable = list(input_adapter.parameters()) + lora_params
    n_tr = sum(p.numel() for p in trainable)
    logger.info("[1-to-1 %s] Fine-tuning %.2fM params (InputAdapter + LoRA) for %d steps...", src_speaker, n_tr / 1e6, 20 if dry_run else steps)

    opt = torch.optim.AdamW(trainable, lr=2.5e-4, weight_decay=1e-2)
    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else 12
    eff_seg = 64 if dry_run else 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=2e-5)

    teacher.train()
    input_adapter.train()
    use_bf16 = device.type == "cuda"
    t0 = time.perf_counter()

    for step in range(1, eff_steps + 1):
        mel_b = torch.zeros((eff_bsz, BIGVGAN_N_MELS, eff_seg), dtype=torch.float32)
        ref_b = torch.zeros((eff_bsz, BIGVGAN_N_MELS, eff_seg), dtype=torch.float32)
        f0_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        rms_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        c_in_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
        c_tgt_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)

        for bi in range(eff_bsz):
            if random.random() < 0.70:
                # Cycle-distilled RAW male -> pseudo-Furina pair!
                pp = random.choice(pseudo_pairs)
                mel = pp["mel_pseudo"].float()
                t_tot = mel.shape[-1]
                c_in = norm_kotoba(pp["c_raw_male"], t_tot)
                c_tgt = norm_kotoba(pp["c_pseudo_furina"], t_tot)
                f0_cur, uv_cur, rms_cur = pp["f0_conv"].float(), pp["uv"].float(), pp["rms"].float()
            else:
                # Furina anchor replay (prevents any phoneme drift!)
                fi = random.choice(furina_items)
                mel = fi["mel"].float()
                t_tot = mel.shape[-1]
                c_tgt = norm_kotoba(fi["c"], t_tot)
                c_in = norm_kotoba(random.choice(fi["c_views"]), t_tot) if (fi["c_views"] and random.random() < 0.7) else c_tgt
                f0_cur, uv_cur, rms_cur = fi["f0"].float(), fi["uv"].float(), fi["rms"].float()

            if t_tot >= eff_seg:
                st = random.randint(0, t_tot - eff_seg)
                sl = slice(st, st + eff_seg)
                mel_b[bi].copy_(mel[:, sl])
                f0_b[bi].copy_(f0_cur[:, sl])
                uv_b[bi].copy_(uv_cur[:, sl])
                rms_b[bi].copy_(rms_cur[:, sl])
                c_in_b[bi].copy_(c_in[:, sl])
                c_tgt_b[bi].copy_(c_tgt[:, sl])
            else:
                mel_b[bi, :, :t_tot].copy_(mel)
                f0_b[bi, :, :t_tot].copy_(f0_cur)
                uv_b[bi, :, :t_tot].copy_(uv_cur)
                rms_b[bi, :, :t_tot].copy_(rms_cur)
                c_in_b[bi, :, :t_tot].copy_(c_in)
                c_tgt_b[bi, :, :t_tot].copy_(c_tgt)

            r_it = random.choice(furina_items)
            rm = r_it["mel"].float()
            rt = rm.shape[-1]
            if rt >= eff_seg:
                rst = random.randint(0, rt - eff_seg)
                ref_b[bi].copy_(rm[:, rst : rst + eff_seg])
            else:
                ref_b[bi, :, :rt].copy_(rm)

        batch = {
            "mel_norm": (mel_b.to(device) - mel_mean) / mel_std,
            "ref_mel_norm": (ref_b.to(device) - mel_mean) / mel_std,
            "f0": f0_b.to(device),
            "uv": uv_b.to(device),
            "rms": rms_b.to(device),
            "speaker_id": torch.full((eff_bsz,), tgt_sid, device=device, dtype=torch.long),
        }
        c_in_t = c_in_b.to(device)
        c_tgt_t = c_tgt_b.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            c_adapted = input_adapter(c_in_t)
            c_clean = teacher.purify_content(c_adapted)
            with torch.no_grad():
                c_clean_tgt = teacher.purify_content(c_tgt_t)
            loss_fm = teacher.training_loss_with_clean(batch, c_clean)
            loss_cyc = F.l1_loss(c_clean, c_clean_tgt) + (1.0 - F.cosine_similarity(c_clean, c_clean_tgt, dim=1)).mean()
            loss = loss_fm + 0.50 * loss_cyc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % (10 if dry_run else 500) == 0 or step == eff_steps:
            logger.info("[1-to-1 %s] step %d/%d | fm=%.4f cyc=%.4f | %.1f s", src_speaker, step, eff_steps, float(loss_fm.detach()), float(loss_cyc.detach()), time.perf_counter() - t0)

    # Save ONLY the tiny ~9MB adapter + LoRA delta!
    lora_sd = {k: v for k, v in teacher.state_dict().items() if "lora_" in k}
    save_and_push_ckpt(
        adapter_p,
        {
            "src_speaker": src_speaker,
            "target_speaker": TARGET_SPEAKER,
            "c_dim": c_dim,
            "lora_rank": 4 if dry_run else 16,
            "input_adapter": _state_to_bf16(input_adapter.state_dict()),
            "lora_state_dict": _state_to_bf16(lora_sd),
        },
        hf_repo=hf_repo,
        hf_rel_path=f"{hf_prefix}/checkpoints/{adapter_p.name}",
        dry_run=dry_run,
    )
    del teacher, input_adapter, opt
    free_gpu()
    return coral_p, adapter_p


# ---------------------------------------------------------------------------
# 10. Stage 6: Comprehensive Synthesis, 4-Judge Scoring & 4-Tab Blind Gallery
# ---------------------------------------------------------------------------

def build_4tab_blind_gallery(out_dir: Path, records: list[dict[str, Any]]) -> Path:
    """Build clean 4-tab utterance-grouped blind listening HTML gallery."""
    gal_dir = out_dir / "gallery"
    aud_dir = gal_dir / "audio"
    aud_dir.mkdir(parents=True, exist_ok=True)

    src_url_by_key: dict[str, str] = {}
    for r in records:
        pk = r["pair_key"]
        if pk not in src_url_by_key and r.get("src_wav") and Path(r["src_wav"]).exists():
            sid = hashlib.sha256(f"src_{pk}".encode()).hexdigest()[:10]
            dst = aud_dir / f"src_{sid}.wav"
            w, sr = sf.read(r["src_wav"], dtype="float32")
            if sr != SR:
                w = resample_audio(w, sr, SR)
            sf.write(dst, np.clip(w, -0.99, 0.99), SR, subtype="PCM_16")
            src_url_by_key[pk] = f"audio/{dst.name}"

    rng = random.Random(20261221)
    tab_meta = [
        ("pitch_jvs", "Tab 1: Pitch Physics (Untouched JVS Males)"),
        ("anymale_jvs", "Tab 2: Any-Man-to-One & Anti-Male CFG (Untouched JVS Males)"),
        ("one2one", "Tab 3: One-to-One Input Specialization (Dainsleif & Childe)"),
        ("tier0", "Tab 4: Tier 0 Sanity Gate (Furina -> Furina)"),
    ]
    tabs_data: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in tab_meta}

    for tab_key, _ in tab_meta:
        tab_recs = [r for r in records if r.get("tab") == tab_key]
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for r in tab_recs:
            by_pair.setdefault(r["pair_key"], []).append(r)
        for pk, group in sorted(by_pair.items()):
            shuffled = list(group)
            rng.shuffle(shuffled)
            opts = []
            for idx, r in enumerate(shuffled):
                cid = hashlib.sha256(f"{tab_key}_{pk}_{r['system']}".encode()).hexdigest()[:10]
                dst = aud_dir / f"clip_{cid}.wav"
                shutil.copy2(r["wav_path"], dst)
                m = r.get("metrics", {})
                cer_val = m.get("cer", float("nan"))
                cer_s = f"{cer_val * 100:.0f}%" if (isinstance(cer_val, (int, float)) and math.isfinite(cer_val)) else "—"
                opts.append({
                    "id": cid,
                    "letter": chr(ord("A") + idx),
                    "audio": f"audio/{dst.name}",
                    "system": r["system"],
                    "tier": r["tier"],
                    "label": f"{r['tier']} | {r['system']}",
                    "stats": (
                        f"flat14={m.get('flat_1_4k', 0):.3f} | dF={m.get('mel_dF', 0):.3f} | "
                        f"SimT={m.get('sim_tgt', 0):.2f} | AntiM={m.get('anti_male_margin', 0):+.2f} | "
                        f"F0={m.get('conv_med_f0_hz', 0):.0f}Hz (r={m.get('f0_corr', 0):.2f}) | CER={cer_s}"
                    ),
                })
            first = group[0]
            tabs_data[tab_key].append({
                "pair_key": pk,
                "tier": first["tier"],
                "title": f"[{first['tier']}] {first['src_speaker']} -> {first['tgt_speaker']}",
                "text": first.get("gt_text", ""),
                "src_audio": src_url_by_key.get(pk, ""),
                "options": opts,
            })

    tab_btns = "\n".join(
        f'  <button class="tab-btn{" active" if i == 0 else ""}" id="btn-{k}" onclick="switchTab(\'{k}\')">{lbl}</button>'
        for i, (k, lbl) in enumerate(tab_meta)
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>voicepaw2 exp_v3 — Bold Any-Man-to-One, Pitch Physics &amp; 1-to-1 Blind Test</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1080px; margin: 22px auto; padding: 0 16px; background: #0f1117; color: #e6edf3; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #9aa4b2; font-size: 14px; margin-bottom: 16px; }}
  .tabs {{ display: flex; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }}
  .tab-btn {{ background: #161b22; color: #c9d1d9; border: 1px solid #30363d; border-radius: 8px; padding: 10px 16px; cursor: pointer; font-weight: 700; font-size: 14px; }}
  .tab-btn.active {{ background: #1f6feb; color: #fff; border-color: #388bfd; }}
  .bar {{ position: sticky; top: 0; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; z-index: 10; }}
  button.act {{ background: #238636; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }}
  button.act.sec {{ background: #30363d; }}
  .group {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 16px; margin-bottom: 18px; }}
  .ghead {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; border-bottom: 1px solid #262c36; padding-bottom: 10px; margin-bottom: 12px; }}
  .gtitle {{ font-weight: 700; font-size: 16px; color: #79c0ff; }}
  .gtext {{ color: #9aa4b2; font-size: 13px; margin-top: 3px; }}
  .src-box {{ display: flex; align-items: center; gap: 8px; background: #0d1117; padding: 6px 10px; border-radius: 8px; border: 1px solid #30363d; }}
  .src-box span {{ font-size: 12px; color: #f0883e; font-weight: 700; }}
  .opt {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; padding: 8px 10px; border-radius: 8px; background: #0d1117; margin-bottom: 8px; border: 1px solid #21262d; }}
  .letter {{ width: 28px; height: 28px; border-radius: 6px; background: #21262d; color: #e6edf3; display: flex; align-items: center; justify-content: center; font-weight: 800; }}
  .opt audio {{ width: 320px; height: 34px; }}
  .stars {{ display: flex; gap: 4px; }}
  .star {{ background: #21262d; border: 1px solid #30363d; color: #c9d1d9; padding: 5px 10px; border-radius: 6px; cursor: pointer; font-weight: 700; }}
  .star.sel {{ background: #f0883e; color: #000; border-color: #f0883e; }}
  .reveal {{ display: none; width: 100%; font-family: monospace; font-size: 12px; color: #7ee787; padding-left: 40px; }}
  .revealed .reveal {{ display: block; }}
  #summary {{ display: none; background: #161b22; border: 1px solid #238636; border-radius: 10px; padding: 16px; margin-top: 20px; white-space: pre-wrap; font-family: monospace; }}
</style>
</head>
<body>
<h1>voicepaw2 exp_v3 — Fixed Kotoba-168M + BigVGAN-v2 Blind Listening Suite</h1>
<div class="sub"><b>JVS is strictly eval-only.</b> Compare Fujisaki breath-group pitch physics, Any-Man-to-One Furina specialization, Anti-Male Contrastive CFG, CORAL OT whitening, and Cycle-Distilled 1-to-1 Input Adapters side-by-side!</div>
<div class="tabs">
{tab_btns}
</div>
<div class="bar">
  <span id="prog">Rated: 0</span>
  <button class="act" onclick="revealAll()">Reveal &amp; Show Leaderboard</button>
  <button class="act sec" onclick="copySummary()">Copy Leaderboard</button>
  <button class="act sec" onclick="resetRatings()">Reset</button>
</div>
<div id="list"></div>
<div id="summary"></div>
<script>
const TABS = {json.dumps(tabs_data, ensure_ascii=False)};
const STORE = 'voicepaw2_exp_v3_ratings';
let ratings = JSON.parse(localStorage.getItem(STORE) || '{{}}');
let currentTab = 'pitch_jvs';
let isRevealed = false;
function allOpts() {{ const out = []; Object.values(TABS).forEach(gs => gs.forEach(g => g.options.forEach(o => out.push(o)))); return out; }}
function switchTab(t) {{
  currentTab = t;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('btn-' + t).classList.add('active');
  render();
}}
function render() {{
  const root = document.getElementById('list');
  root.innerHTML = '';
  const groups = TABS[currentTab] || [];
  groups.forEach(g => {{
    const div = document.createElement('div');
    div.className = 'group' + (isRevealed ? ' revealed' : '');
    let optsHtml = '';
    g.options.forEach(o => {{
      const cur = ratings[o.id] || 0;
      const btns = [1,2,3,4,5].map(n => `<button class="star ${{cur===n?'sel':''}}" onclick="rate('${{o.id}}',${{n}})">${{n}}</button>`).join('');
      optsHtml += `<div class="opt"><div class="letter">${{o.letter}}</div><audio controls preload="none" src="${{o.audio}}"></audio><div class="stars">${{btns}}</div><div class="reveal"><b>${{o.label}}</b> — ${{o.stats}}</div></div>`;
    }});
    div.innerHTML = `<div class="ghead"><div><div class="gtitle">${{g.title}}</div><div class="gtext">${{g.text || ''}}</div></div><div class="src-box"><span>SOURCE</span><audio controls preload="none" src="${{g.src_audio}}"></audio></div></div>${{optsHtml}}`;
    root.appendChild(div);
  }});
  const tot = allOpts().length;
  const done = Object.keys(ratings).length;
  document.getElementById('prog').textContent = `Rated: ${{done}} / ${{tot}}`;
}}
function rate(id, n) {{ ratings[id] = n; localStorage.setItem(STORE, JSON.stringify(ratings)); render(); if (isRevealed) buildSummary(); }}
function buildSummary() {{
  let txt = '';
  Object.entries(TABS).forEach(([tab, gs]) => {{
    const bySys = {{}}, byTierSys = {{}};
    gs.forEach(g => g.options.forEach(o => {{
      if (!ratings[o.id]) return;
      (bySys[o.system] ||= []).push(ratings[o.id]);
      (byTierSys[o.tier + ' | ' + o.system] ||= []).push(ratings[o.id]);
    }}));
    const keys = Object.keys(bySys);
    if (!keys.length) return;
    txt += `=== TAB: ${{tab.toUpperCase()}} ===\\n`;
    keys.map(k => [k, bySys[k].reduce((a,b)=>a+b,0)/bySys[k].length, bySys[k].length])
      .sort((a,b)=>b[1]-a[1]).forEach(([k,m,n]) => {{ txt += `${{m.toFixed(2)}} / 5  (n=${{n}})  ${{k}}\\n`; }});
    txt += `--- By Tier ---\\n`;
    Object.keys(byTierSys).map(k => [k, byTierSys[k].reduce((a,b)=>a+b,0)/byTierSys[k].length, byTierSys[k].length])
      .sort((a,b)=>b[1]-a[1]).forEach(([k,m,n]) => {{ txt += `${{m.toFixed(2)}} / 5  (n=${{n}})  ${{k}}\\n`; }});
    txt += '\\n';
  }});
  const s = document.getElementById('summary');
  s.style.display = 'block';
  s.textContent = txt || 'No ratings yet.';
}}
function revealAll() {{ isRevealed = true; render(); buildSummary(); }}
function copySummary() {{ navigator.clipboard.writeText(document.getElementById('summary').textContent); }}
function resetRatings() {{ ratings = {{}}; localStorage.removeItem(STORE); isRevealed = false; document.getElementById('summary').style.display = 'none'; render(); }}
render();
</script>
</body>
</html>"""
    html_p = gal_dir / "exp_v3_blind.html"
    html_p.write_text(html_doc, encoding="utf-8")
    return html_p


def stage_evaluate_all(
    pack: dict[str, Any],
    *,
    out_dir: Path,
    base_ckpt: Path,
    spec_ckpt: Path,
    f0_ckpt: Path,
    one2one_ckpts: dict[str, tuple[Path, Path]],
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v3",
    dry_run: bool = False,
) -> Path:
    """Synthesize all 4 evaluation tabs, run FourJudgeEvaluator, build gallery & push everything to HF."""
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    items = pack["items"]
    mel_mean = pack["mel_mean"].to(device)
    mel_std = pack["mel_std"].to(device)
    f0_stats = pack["f0_stats_by_spk"]
    spk_name_to_id = pack["spk_name_to_id"]
    tgt_sid = int(spk_name_to_id[TARGET_SPEAKER])
    tgt_st = f0_stats[TARGET_SPEAKER]
    spk_t = torch.tensor([tgt_sid], device=device, dtype=torch.long)

    furina_tr = [it for it in items if it["split"] == "train" and it["speaker"] == TARGET_SPEAKER]
    ref_it = min(furina_tr[:30], key=lambda x: abs(x["mel"].shape[-1] - 320))
    ref_mel_n = ((ref_it["mel"].float().to(device)[:, : min(ref_it["mel"].shape[-1], 320)] - mel_mean) / mel_std).unsqueeze(0)

    def _load_vc(p: Path) -> DeMascVFlowVC:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = DeMascVFlowVC(ck["num_speakers"], ck["c_dim"], ck["dim"], ck["num_layers"], ck["num_heads"]).to(device).eval()
        m.load_state_dict({k: v.float() for k, v in ck["ema_state_dict"].items()}, strict=True)
        return m

    base_net = _load_vc(base_ckpt)
    spec_net = _load_vc(spec_ckpt)
    # Average male speaker embedding from Base-DeMasc for Contrastive Negative-Male CFG!
    male_sids = [int(s["speaker_id"]) for s in pack["speakers"] if s["gender"] == "male"]
    with torch.no_grad():
        if male_sids:
            neg_male_emb = base_net.spk_emb(torch.tensor(male_sids, device=device, dtype=torch.long)).mean(dim=0, keepdim=True)
        else:
            neg_male_emb = None

    # Load LongCtx-DeclinationUndo-F0 refiner
    f0_ck = torch.load(f0_ckpt, map_location="cpu", weights_only=False)
    f0_refiner = LongCtxF0Refiner(f0_ck["num_speakers"], f0_ck["c_dim"], f0_ck["dim"], f0_ck["num_layers"]).to(device).eval()
    f0_refiner.load_state_dict({k: v.float() for k, v in f0_ck["state_dict"].items()}, strict=True)

    vocoder = None if dry_run else BigVGANv2Vocoder(use_pretrained=True).to(device).eval()
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    eval_steps = 4 if dry_run else 16

    def _synth_to_wav(
        net: DeMascVFlowVC,
        c_raw: Tensor,
        f0_hz_np: np.ndarray,
        uv_t: Tensor,
        rms_t: Tensor,
        out_p: Path,
        *,
        cfg_scale: float = 1.5,
        neg_cfg_scale: float = 0.0,
        neg_emb: Tensor | None = None,
        coral: dict[str, Tensor] | None = None,
        input_adapter: InputSpeakerAdapter | None = None,
        steps: int = eval_steps,
    ) -> float:
        nf = uv_t.shape[-1]
        c_in = norm_kotoba(c_raw, nf).unsqueeze(0).to(device)
        f0_t = torch.from_numpy(f0_hz_np).view(1, 1, nf).to(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if input_adapter is not None:
                c_in = input_adapter(c_in)
            c_clean = net.purify_content(c_in)
            if coral is not None:
                c_clean = apply_coral_transport(c_clean, coral, alpha=0.75)
            mel_hat_n = net.sample_mel_norm(
                c_clean=c_clean, f0=f0_t, uv=uv_t.to(device), rms=rms_t.to(device),
                speaker_id=spk_t, ref_mel_norm=ref_mel_n,
                steps=steps, cfg_scale=cfg_scale, neg_cfg_scale=neg_cfg_scale, neg_spk_emb=neg_emb, seed=42,
            )
            mel_hat = (mel_hat_n.float() * mel_std + mel_mean)
            if dry_run or vocoder is None:
                dur_s = nf * BIGVGAN_HOP / SR
                t_arr = np.linspace(0.0, dur_s, int(dur_s * SR), dtype=np.float32)
                wav = (0.25 * np.sin(2 * np.pi * 300.0 * t_arr)).astype(np.float32)
            else:
                wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        dt = time.perf_counter() - t0
        sf.write(out_p, np.clip(wav, -0.99, 0.99), SR, subtype="PCM_16")
        return dt / max(len(wav) / SR, 1e-3)

    def _f0_longctx_neural(it: dict[str, Any], src_st: dict[str, Any]) -> np.ndarray:
        # Start from Fujisaki 0.5 (clean register + accent preservation), then apply bounded residual refiner!
        f0_mid = fujisaki_breath_pitch_convert(it["f0"][0].float().numpy(), it["uv"][0].float().numpy(), src_st, tgt_st, strength=0.5)
        nf = it["mel"].shape[-1]
        uv_t = it["uv"].float().unsqueeze(0).to(device)
        rms_t = it["rms"].float().unsqueeze(0).to(device)
        c_t = norm_kotoba(it["c"], nf).unsqueeze(0).to(device)
        lm, ls = float(tgt_st["log_mean"]), float(tgt_st["log_std"])
        v = (f0_mid > 40.0) & (it["uv"][0].numpy() > 0.5)
        z_in = np.where(v, np.clip((np.log(np.maximum(f0_mid, 1.0)) - lm) / max(ls, 0.08), -3.0, 3.0), 0.0).astype(np.float32)
        z_t = torch.from_numpy(z_in).view(1, 1, nf).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_out = f0_refiner(z_t, uv_t, rms_t, c_t, spk_t)[0, 0].float().cpu().numpy()
        # Blend 80% neural residual + 20% Fujisaki 0.5
        z_blend = 0.80 * z_out + 0.20 * z_in
        out_hz = np.where(v, np.clip(np.exp(z_blend * ls + lm), 135.0, 760.0), 0.0)
        return out_hz.astype(np.float32)

    records: list[dict[str, Any]] = []

    def _add_rec(tab: str, pk: str, tier: str, sys_name: str, it: dict[str, Any], wav_p: Path, rtf: float) -> None:
        records.append({
            "tab": tab, "pair_key": pk, "tier": tier, "system": sys_name,
            "src_speaker": it["speaker"], "tgt_speaker": TARGET_SPEAKER,
            "src_wav": it["wav_path"], "wav_path": str(wav_p),
            "gt_text": it.get("text", ""), "rtf": rtf,
        })

    # --- TAB 1 & TAB 2: Strictly EVAL-ONLY JVS Males ---
    jvs_items = [it for it in items if it["split"] == "jvs_eval_only"]
    logger.info("Synthesizing Tab 1 (Pitch Physics) & Tab 2 (Any-Man-to-One) on %d untouched JVS males...", len(jvs_items))
    for k, it in enumerate(jvs_items):
        pk = f"jvs_{k:02d}_{it['speaker']}"
        tier = it["tier"] or "jvs_male"
        src_st = f0_stats[it["speaker"]]
        uv_t = it["uv"].float().unsqueeze(0)
        rms_t = it["rms"].float().unsqueeze(0)

        f0_00 = fujisaki_breath_pitch_convert(it["f0"][0].float().numpy(), it["uv"][0].float().numpy(), src_st, tgt_st, strength=0.0)
        f0_05 = fujisaki_breath_pitch_convert(it["f0"][0].float().numpy(), it["uv"][0].float().numpy(), src_st, tgt_st, strength=0.5)
        f0_10 = fujisaki_breath_pitch_convert(it["f0"][0].float().numpy(), it["uv"][0].float().numpy(), src_st, tgt_st, strength=1.0)
        f0_nn = _f0_longctx_neural(it, src_st)

        # Tab 1: Pure Pitch Physics comparison (all using Furina-Specialist-168M so ONLY pitch varies!)
        for sys_n, f0_use in [
            ("pitch_00_linear", f0_00),
            ("pitch_05_fujisaki_balanced", f0_05),
            ("pitch_10_fujisaki_full", f0_10),
            ("pitch_longctx_neural_refiner", f0_nn),
        ]:
            wp = wav_dir / f"t1_{pk}_{sys_n}.wav"
            rtf = _synth_to_wav(spec_net, it["c"], f0_use, uv_t, rms_t, wp)
            _add_rec("pitch_jvs", pk, tier, sys_n, it, wp, rtf)

        # Tab 2: Any-Man-to-One & Anti-Male CFG (all using clean Fujisaki 0.5 pitch so intonation never confounds!)
        c_pl = it["c_prelift"] if it["c_prelift"] is not None else it["c"]
        tab2_specs = [
            ("base_demasc_168m", base_net, it["c"], 1.5, 0.0, None, eval_steps),
            ("base_demasc_antimale_cfg045", base_net, it["c"], 1.5, 0.45, neg_male_emb, eval_steps),
            ("furina_specialist_168m_16step", spec_net, it["c"], 1.5, 0.0, None, eval_steps),
            ("furina_specialist_168m_8step", spec_net, it["c"], 1.5, 0.0, None, 4 if dry_run else 8),
            ("furina_specialist_prelift", spec_net, c_pl, 1.5, 0.0, None, eval_steps),
        ]
        for sys_n, net_u, c_u, cfgs, ncfgs, nemb, nst in tab2_specs:
            wp = wav_dir / f"t2_{pk}_{sys_n}.wav"
            rtf = _synth_to_wav(net_u, c_u, f0_05, uv_t, rms_t, wp, cfg_scale=cfgs, neg_cfg_scale=ncfgs, neg_emb=nemb, steps=nst)
            _add_rec("anymale_jvs", pk, tier, sys_n, it, wp, rtf)

    # --- TAB 3: One-to-One Input Specialization (`Dainsleif` & `Childe` held-out test clips!) ---
    logger.info("Synthesizing Tab 3 (One-to-One Input Specialization) on held-out Dainsleif & Childe...")
    for src_spk in ONE_TO_ONE_MALES:
        test_items = [it for it in items if it["split"] == "one2one_test" and it["speaker"] == src_spk]
        coral_p, adapter_p = one2one_ckpts[src_spk]
        coral = torch.load(coral_p, map_location="cpu", weights_only=False)["coral"]

        # Load specialist + per-speaker LoRA + InputSpeakerAdapter
        ad_ck = torch.load(adapter_p, map_location="cpu", weights_only=False)
        spec_lora = _load_vc(spec_ckpt)
        inject_lora_into_uvit(spec_lora, rank=int(ad_ck["lora_rank"]))
        spec_lora.load_state_dict({k: v.float() for k, v in ad_ck["lora_state_dict"].items()}, strict=False)
        spec_lora.eval()
        in_ad = InputSpeakerAdapter(content_dim=int(ad_ck["c_dim"]), bottleneck=min(256, int(ad_ck["c_dim"]) // 2)).to(device).eval()
        in_ad.load_state_dict({k: v.float() for k, v in ad_ck["input_adapter"].items()}, strict=True)

        src_st = f0_stats[src_spk]
        tier = "one2one_deep" if src_spk == "Dainsleif" else "one2one_normal"
        for k, it in enumerate(test_items[: (1 if dry_run else 3)]):
            pk = f"o2o_{src_spk}_{k:02d}"
            uv_t = it["uv"].float().unsqueeze(0)
            rms_t = it["rms"].float().unsqueeze(0)
            f0_05 = fujisaki_breath_pitch_convert(it["f0"][0].float().numpy(), it["uv"][0].float().numpy(), src_st, tgt_st, strength=0.5)
            c_pl = it["c_prelift"] if it["c_prelift"] is not None else it["c"]

            specs_o2o = [
                ("01_zeroshot_raw", spec_net, it["c"], None, None),
                ("02_zeroshot_prelift", spec_net, c_pl, None, None),
                ("03_coral_ot_1sec_raw", spec_net, it["c"], coral, None),
                ("04_cycle_1to1_adapter_raw", spec_lora, it["c"], None, in_ad),
                ("05_cycle_1to1_plus_coral_raw", spec_lora, it["c"], coral, in_ad),
            ]
            for sys_n, net_u, c_u, cor_u, ad_u in specs_o2o:
                wp = wav_dir / f"t3_{pk}_{sys_n}.wav"
                rtf = _synth_to_wav(net_u, c_u, f0_05, uv_t, rms_t, wp, coral=cor_u, input_adapter=ad_u)
                _add_rec("one2one", pk, tier, sys_n, it, wp, rtf)

        del spec_lora, in_ad
        free_gpu()

    # --- TAB 4: Tier 0 Sanity Gate (`Furina -> Furina`) ---
    furina_val = [it for it in items if it["split"] == "val" and it["speaker"] == TARGET_SPEAKER][: (1 if dry_run else 2)]
    for k, it in enumerate(furina_val):
        pk = f"t0_Furina_{k:02d}"
        uv_t = it["uv"].float().unsqueeze(0)
        rms_t = it["rms"].float().unsqueeze(0)
        f0_gt = it["f0"][0].float().numpy()

        # orig_gt & bigvgan_gt
        w_gt, sr = sf.read(it["wav_path"], dtype="float32")
        if sr != SR:
            w_gt = resample_audio(w_gt, sr, SR)
        wp_orig = wav_dir / f"t4_{pk}_orig_gt.wav"
        sf.write(wp_orig, np.clip(w_gt, -0.99, 0.99), SR, subtype="PCM_16")
        _add_rec("tier0", pk, "tier0_same_fem", "orig_gt", it, wp_orig, 0.0)

        wp_bv = wav_dir / f"t4_{pk}_bigvgan_gt.wav"
        if dry_run or vocoder is None:
            shutil.copy2(wp_orig, wp_bv)
        else:
            with torch.no_grad():
                wb = vocoder(it["mel"].float().unsqueeze(0).to(device)).squeeze().detach().cpu().numpy().astype(np.float32)
            sf.write(wp_bv, np.clip(wb, -0.99, 0.99), SR, subtype="PCM_16")
        _add_rec("tier0", pk, "tier0_same_fem", "bigvgan_gt", it, wp_bv, 0.0)

        for sys_n, net_u in [("base_demasc_168m", base_net), ("furina_specialist_168m", spec_net)]:
            wp = wav_dir / f"t4_{pk}_{sys_n}.wav"
            rtf = _synth_to_wav(net_u, it["c"], f0_gt, uv_t, rms_t, wp)
            _add_rec("tier0", pk, "tier0_same_fem", sys_n, it, wp, rtf)

    del base_net, spec_net, f0_refiner, vocoder
    free_gpu()

    # Push synthesized WAVs immediately to HF!
    if not dry_run and hf_repo:
        hf_push_folder(wav_dir, f"{hf_prefix}/wavs", repo_id=hf_repo, commit_message="exp_v3: upload synthesized eval WAVs")

    # Score all WAVs with FourJudgeEvaluator
    logger.info("Running FourJudgeEvaluator on %d synthesized clips...", len(records))
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    if dry_run:
        for r in records:
            w, _ = sf.read(r["wav_path"], dtype="float32")
            foren = band_forensics(w, mel_ext_cpu)
            r["metrics"] = {
                "flat_1_4k": float(foren["flat_1_4k"]), "mel_dF": float(foren["mel_dF"]),
                "sim_tgt": 0.72, "sim_src": 0.15, "anti_male_margin": 0.57,
                "cer": 0.08, "conv_med_f0_hz": 310.0, "f0_corr": 0.94,
            }
    else:
        judge = FourJudgeEvaluator(device=device)
        judge.register_target_speaker(TARGET_SPEAKER, [Path(x["wav_path"]) for x in furina_tr[:12]])
        for i, r in enumerate(records):
            ws, sr_s = sf.read(r["src_wav"], dtype="float32")
            if sr_s != SR:
                ws = resample_audio(ws, sr_s, SR)
            wc, sr_c = sf.read(r["wav_path"], dtype="float32")
            if sr_c != SR:
                wc = resample_audio(wc, sr_c, SR)
            m = judge.evaluate_pair(src_wav_24k=ws, conv_wav_24k=wc, target_speaker=TARGET_SPEAKER, gt_text=r["gt_text"])
            m.update(band_forensics(wc, mel_ext_cpu))
            r["metrics"] = m
            if (i + 1) % 20 == 0 or (i + 1) == len(records):
                logger.info("  Scored %d / %d clips", i + 1, len(records))
        judge.unload_gpu_judges()

    # Write SUMMARY.md & results.json
    (out_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# voicepaw2 `exp_v3` — Fixed Kotoba-168M + BigVGAN-v2 (Single-GPU Bold Exploration)",
        "- **Legal Boundary:** `jvs_ver1` was strictly **EVAL-ONLY** (zero training/adaptation/GRL).",
        "- **Weights:** All checkpoints uploaded immediately to `437aewuh/voicepaw2-checkpoints/exp_v3/checkpoints/`.",
        "",
    ]
    tab_titles = {
        "pitch_jvs": "## Tab 1: Pitch Physics on Untouched JVS Males (All Furina-Specialist-168M)",
        "anymale_jvs": "## Tab 2: Any-Man-to-One & Anti-Male CFG on Untouched JVS Males (Fujisaki 0.5 Pitch)",
        "one2one": "## Tab 3: One-to-One Input Specialization (`Dainsleif` & `Childe`, Zero Parallel, Zero JVS)",
        "tier0": "## Tab 4: Tier 0 Sanity Gate (`Furina -> Furina`)",
    }
    for tab_k, heading in tab_titles.items():
        lines.append(heading)
        lines.append("| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub = [r for r in records if r["tab"] == tab_k]
        by_sys: dict[str, list[dict[str, Any]]] = {}
        for r in sub:
            by_sys.setdefault(r["system"], []).append(r)
        for sys_n, grp in sorted(by_sys.items()):
            def _avg(key: str) -> float:
                vals = [float(x["metrics"].get(key, float("nan"))) for x in grp]
                vals = [v for v in vals if math.isfinite(v)]
                return float(np.mean(vals)) if vals else float("nan")
            cer_v = _avg("cer")
            cer_s = f"{cer_v * 100:.1f}%" if math.isfinite(cer_v) else "—"
            rtf_v = float(np.mean([x["rtf"] for x in grp]))
            lines.append(
                f"| `{sys_n}` | **{_avg('flat_1_4k'):.3f}** | {_avg('mel_dF'):.3f} | "
                f"{_avg('anti_male_margin'):+.3f} | {_avg('sim_tgt'):.3f} | {_avg('sim_src'):.3f} | "
                f"{cer_s} | {_avg('conv_med_f0_hz'):.0f} ({_avg('f0_corr'):.2f}) | {rtf_v:.3f} |"
            )
        lines.append("")

    summary_p = out_dir / "SUMMARY.md"
    summary_p.write_text("\n".join(lines), encoding="utf-8")
    gal_html = build_4tab_blind_gallery(out_dir, records)
    logger.info("Built 4-tab blind gallery -> %s", gal_html)

    if not dry_run and hf_repo:
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)
    return summary_p


# ---------------------------------------------------------------------------
# 11. Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="voicepaw2 exp_v3 single-GPU bold experiment suite")
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/exp_v3_genshin"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/exp_v3_out"))
    ap.add_argument("--base-steps", type=int, default=20_000)
    ap.add_argument("--spec-steps", type=int, default=8_000)
    ap.add_argument("--f0-steps", type=int, default=8_000)
    ap.add_argument("--o2o-steps", type=int, default=2_000)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default="exp_v3")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    setup_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    verify_hf_write_access(args.hf_repo, args.hf_prefix, args.out_dir, dry_run=args.dry_run)

    # Pull any already-uploaded checkpoints from HF Hub so restarts never redo finished stages!
    if not args.dry_run and args.hf_repo:
        hf_pull_state(args.out_dir, repo_id=args.hf_repo, prefix=args.hf_prefix)
    ck_dir = args.out_dir / "checkpoints"
    resume_ck = (
        ck_dir / "furina_specialist_168m.pt"
        if (
            (ck_dir / "base_demasc_168m.pt").exists()
            and (ck_dir / "furina_specialist_168m.pt").exists()
            and (ck_dir / "longctx_f0_refiner.pt").exists()
        )
        else None
    )

    # Stage 0: Prep Genshin + Strictly Eval-Only JVS + Extreme Male-ification + Kotoba-v2
    cache_p = stage_prepare_all(args.data_dir, args.out_dir, resume_ckpt=resume_ck, dry_run=args.dry_run)
    pack = torch.load(cache_p, weights_only=False)

    # Stage 1: Base-DeMasc-168M (Multi-Speaker + DeMascAdapter + Frame-Aligned Invariance + Genshin GRL)
    base_ckpt = train_vc_model(
        pack,
        out_dir=args.out_dir,
        run_name="base_demasc_168m",
        steps=args.base_steps,
        target_only=None,
        use_grl=True,
        inv_weight=0.35,
        lr=1.5e-4,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        dry_run=args.dry_run,
    )

    # Stage 3: Furina-Specialist-168M (True Any-Man-to-One Target Specialization!)
    spec_ckpt = train_vc_model(
        pack,
        out_dir=args.out_dir,
        run_name="furina_specialist_168m",
        steps=args.spec_steps,
        target_only=TARGET_SPEAKER,
        init_ckpt_path=base_ckpt,
        use_grl=False,
        inv_weight=0.45,
        lr=8e-5,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        dry_run=args.dry_run,
    )

    # Stage 4: LongCtx-DeclinationUndo-F0 (Target-Female-Only, Zero JVS!)
    f0_ckpt = train_longctx_f0_refiner(
        pack,
        out_dir=args.out_dir,
        steps=args.f0_steps,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        dry_run=args.dry_run,
    )

    # Stage 5: Bold One-to-One Input Specialization (`Dainsleif -> Furina` & `Childe -> Furina`)
    one2one_ckpts: dict[str, tuple[Path, Path]] = {}
    for spk in ONE_TO_ONE_MALES:
        one2one_ckpts[spk] = run_one_to_one_specialization(
            pack,
            specialist_ckpt=spec_ckpt,
            out_dir=args.out_dir,
            src_speaker=spk,
            steps=args.o2o_steps,
            hf_repo=args.hf_repo,
            hf_prefix=args.hf_prefix,
            dry_run=args.dry_run,
        )

    # Stage 6: Synthesize 4 Tabs + FourJudgeEvaluator + Blind Gallery + Full HF Push
    summary_p = stage_evaluate_all(
        pack,
        out_dir=args.out_dir,
        base_ckpt=base_ckpt,
        spec_ckpt=spec_ckpt,
        f0_ckpt=f0_ckpt,
        one2one_ckpts=one2one_ckpts,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        dry_run=args.dry_run,
    )
    logger.info("ALL STAGES COMPLETED in %.1f min! Summary: %s", (time.perf_counter() - t_all) / 60.0, summary_p)


if __name__ == "__main__":
    main()
