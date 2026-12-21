"""qgate_v2: Multi-GPU Parallel Strong Anime Prosody + Clean-Generator 5-Encoder Shootout + Step Speed Test.

Key features:
1. Replaces Kansai-accented JVNV with CSS10 Japanese professional Tokyo-standard male narration
   (`davidguzmanr/CSS10-Multilingual-LJSpeech`, CC0 LibriVox, 132-139 Hz calm studio male + official JA text).
2. Strong, Unmistakable, Controllable Mode C (`StrongAnimeProsodyNet`):
   - Pitch-blind `beatrice_v4_ctc_logits` (48-d JA phonemes, Gender LOSO 54.4%) + smooth macro RMS
     + explicit 2-channel 1.2s macro trend `[coarse_z * keep_cz, keep_cz_flag]` (60% dropout in training).
   - Female-only 10k-step training on 12 cute anime females; joint `[smooth_interp_log_f0_z, clean_uv]`.
   - Verified prosody progression: freedom=0.0 (r~0.997) -> 0.5 (r~0.86) -> 1.0 (r~0.49, zero src F0).
3. Clean-Generator 5-Encoder Shootout (`CleanVFlowVCV2`, 78.4M, 20k steps each, 15% CFG-only F0 dropout):
   `kotoba_whisper_v2_last`, `beatrice_v4_last_ctc`, `beatrice_v4_ctc_logits`,
   `omniasr_ctc_1b_last`, `hubert_xlarge_ll60k_last`.
4. Native Multi-GPU Stages (`--stage prep_data|prep_shard|prep_merge|prosody|extract|train_one|score_shard|finalize`)
   so 5x/6x RTX 4090 finishes everything in ~40 minutes with per-encoder HF WAV persistence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import logging
import math
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchfcpe
from huggingface_hub import hf_hub_download
from torch import Tensor, nn

from voicepaw2.data.genshin import prepare_genshin_dataset
from voicepaw2.dsp import map_pitch_to_target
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
    hf_push_file,
    hf_push_folder,
    resample_audio,
    retry_hf,
    setup_logging,
    world_formant_pitch_shift,
)
from .encoders import UnifiedEncoderAdapter
from .phase3_4_vc import SinusoidalEmb
from .qgate import (
    TIER1_GENSHIN_MALES,
    TIER2_EXTREME_MALES,
    TRAIN_FEMALES,
    TRAIN_MALES,
    UViTBlock,
    band_forensics,
    sample_sway_t,
    sway_time_schedule,
)

logger = logging.getLogger("vast_bench.qgate_v2")

ENCODERS_TO_TEST = [
    "kotoba_whisper_v2_last",
    "beatrice_v4_last_ctc",
    "beatrice_v4_ctc_logits",
    "omniasr_ctc_1b_last",
    "hubert_xlarge_ll60k_last",
]

# Clean professional Tokyo-standard male narration clips from CSS10 Japanese (CC0 LibriVox)
CSS10_REPO = "davidguzmanr/CSS10-Multilingual-LJSpeech"
CSS10_PARQUET = "Japanese/test-00000-of-00001.parquet"
CSS10_ROW_INDICES = [1, 2, 5]


# ---------------------------------------------------------------------------
# 1. Encoder-Aware Normalization
# ---------------------------------------------------------------------------

def norm_content_frames(c_nat: Tensor, nf: int, enc_name: str) -> Tensor:
    """Interpolate (D, T_nat) -> (D, nf) and normalize appropriately per encoder family."""
    c = F.interpolate(c_nat.float().unsqueeze(0), size=nf, mode="linear", align_corners=False)[0]
    if enc_name == "beatrice_v4_ctc_logits":
        return (c.clamp(-12.0, 0.0) + 6.0) / 4.0
    if enc_name == "beatrice_v4_last_ctc":
        h = c[:768]
        p = c[768:]
        h = (h - h.mean(dim=-1, keepdim=True)) / h.std(dim=-1, keepdim=True).clamp_min(1e-4)
        p = (p - 0.02) * 5.0
        return torch.cat([h, p], dim=0)
    return (c - c.mean(dim=-1, keepdim=True)) / c.std(dim=-1, keepdim=True).clamp_min(1e-4)


# ---------------------------------------------------------------------------
# 2. Clean Direct-v U-ViT Flow Matching Generator (15% CFG-Only F0 Dropout)
# ---------------------------------------------------------------------------

class CleanVFlowVCV2(nn.Module):
    """Exact textbook Direct-v U-ViT CFM (78.4M at 512x12) with 15% CFG-only F0 dropout."""

    def __init__(self, num_speakers: int, content_dim: int, dim: int = 512, num_layers: int = 12, num_heads: int = 8) -> None:
        """Initialize CleanVFlowVCV2 U-ViT generator."""
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.sigma_min = 1e-4

        self.c_norm = RMSNorm(content_dim)
        self.c_proj = nn.Sequential(
            nn.Conv1d(content_dim, dim, 1), nn.SiLU(), nn.Conv1d(dim, dim, 3, padding=1),
        )
        self.f0_proj = nn.Sequential(nn.Conv1d(2, dim // 2, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))
        self.rms_proj = nn.Sequential(nn.Conv1d(1, dim // 4, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 4, dim, 1))

        self.spk_emb = nn.Embedding(num_speakers, 256)
        self.null_spk = nn.Parameter(torch.zeros(1, 256))
        self.spk_proj = nn.Linear(256, dim)

        self.ref_enc = nn.Sequential(
            nn.Conv1d(BIGVGAN_N_MELS, dim, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv1d(dim, dim, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv1d(dim, dim, 3, stride=2, padding=1),
        )
        self.null_ref = nn.Parameter(torch.zeros(1, 8, dim))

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

    def _encode_cond(
        self,
        *,
        content: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        speaker_id: Tensor,
        ref_mel_norm: Tensor | None,
        force_uncond: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz, _, t_len = content.shape
        c_in = self.c_norm(content.transpose(1, 2)).transpose(1, 2)
        c_feat = self.c_proj(c_in)

        log_f0 = torch.where(
            f0 > 1.0,
            (torch.log(f0.clamp_min(1.0)) - math.log(240.0)) / 0.65,
            torch.zeros_like(f0),
        )

        spk = self.spk_emb(speaker_id)
        if force_uncond:
            keep_f0 = torch.zeros(bsz, 1, 1, device=f0.device, dtype=f0.dtype)
            spk = self.null_spk.expand(bsz, -1)
            ref_kv = self.null_ref.expand(bsz, -1, -1)
        elif self.training:
            uncond_m = torch.rand(bsz, 1, device=spk.device) < 0.15
            keep_f0 = (~uncond_m).unsqueeze(-1).to(f0.dtype)
            spk_drop = uncond_m | (torch.rand(bsz, 1, device=spk.device) < 0.35)
            spk = torch.where(spk_drop, self.null_spk.expand(bsz, -1), spk)
            if ref_mel_norm is not None:
                rk = self.ref_enc(ref_mel_norm).transpose(1, 2)
                ref_kv = torch.where(uncond_m.unsqueeze(-1), torch.zeros_like(rk), rk)
            else:
                ref_kv = self.null_ref.expand(bsz, -1, -1)
        else:
            keep_f0 = torch.ones(bsz, 1, 1, device=f0.device, dtype=f0.dtype)
            ref_kv = (
                self.ref_enc(ref_mel_norm).transpose(1, 2)
                if ref_mel_norm is not None
                else self.null_ref.expand(bsz, -1, -1)
            )

        p_feat = self.f0_proj(torch.cat([log_f0 * keep_f0, uv * keep_f0], dim=1))
        rms_smooth = F.avg_pool1d(rms, kernel_size=11, stride=1, padding=5)
        e_feat = self.rms_proj(rms_smooth)

        frame_cond = (c_feat + p_feat + e_feat).transpose(1, 2)
        spk_cond = self.spk_proj(spk).unsqueeze(1).expand(bsz, t_len, self.dim)
        return frame_cond, spk_cond, ref_kv

    def forward_v(self, x_t: Tensor, t: Tensor, frame_cond: Tensor, spk_cond: Tensor, ref_kv: Tensor) -> Tensor:
        """Predict flow-matching velocity field v(x_t, t)."""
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

    def training_loss(self, batch: dict[str, Tensor]) -> Tensor:
        """Compute direct-v MSE conditional flow matching loss."""
        x1 = batch["mel_norm"]
        bsz = x1.shape[0]
        device = x1.device
        fc, sc, rk = self._encode_cond(
            content=batch["content"], f0=batch["f0"], uv=batch["uv"], rms=batch["rms"],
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
        content: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        speaker_id: Tensor,
        ref_mel_norm: Tensor | None,
        steps: int = 32,
        cfg_scale: float = 1.5,
        seed: int = 42,
    ) -> Tensor:
        """Integrate Midpoint ODE cleanly from t=0 to t=1 with Sway sampling."""
        bsz, _, t_len = content.shape
        device = content.device
        fc_c, sc_c, rk_c = self._encode_cond(
            content=content, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=ref_mel_norm, force_uncond=False,
        )
        fc_u, sc_u, rk_u = self._encode_cond(
            content=content, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=None, force_uncond=True,
        )
        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((bsz, BIGVGAN_N_MELS, t_len), device=device, generator=g, dtype=torch.float32)
        ts = sway_time_schedule(steps=steps, s=-1.0)

        def _vel(cur_x: Tensor, t_val: float) -> Tensor:
            tv = torch.full((bsz,), t_val, device=device)
            vc = self.forward_v(cur_x, tv, fc_c, sc_c, rk_c)
            if abs(cfg_scale - 1.0) < 1e-3:
                return vc
            vu = self.forward_v(cur_x, tv, fc_u, sc_u, rk_u)
            return vu + cfg_scale * (vc - vu)

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v1 = _vel(x, t0)
            v2 = _vel(x + 0.5 * dt * v1, t0 + 0.5 * dt)
            x = x + dt * v2
        return x


# ---------------------------------------------------------------------------
# 3. Strong Female-Only Pitch-Blind Anime Prosody Predictor (F0 + Cleaned UV)
# ---------------------------------------------------------------------------

def smooth_interp_f0_z(f0_1d: np.ndarray, uv_1d: np.ndarray, log_mean: float, log_std: float) -> np.ndarray:
    """Linearly interpolate normalized log-F0 z-score across unvoiced gaps."""
    t_len = len(f0_1d)
    voiced = (f0_1d > 1.0) & (uv_1d > 0.5)
    if not np.any(voiced):
        return np.zeros(t_len, dtype=np.float32)
    idx = np.arange(t_len, dtype=np.float64)
    v_idx = idx[voiced]
    v_z = (np.log(np.maximum(f0_1d[voiced], 1.0)) - log_mean) / max(log_std, 0.08)
    v_z = np.clip(v_z, -3.0, 3.0)
    return np.interp(idx, v_idx, v_z).astype(np.float32)


def extract_ultra_coarse_trend(f0: Tensor, uv: Tensor, log_mean: Tensor, log_std: Tensor, k: int = 113) -> Tensor:
    """Extract ONLY ultra-slow (~1.2s) emotional macro pitch arc."""
    bsz = f0.shape[0]
    voiced = (f0 > 1.0) & (uv > 0.5)
    z = torch.where(
        voiced,
        (torch.log(f0.clamp_min(1.0)) - log_mean.view(bsz, 1, 1)) / log_std.view(bsz, 1, 1).clamp_min(0.08),
        torch.zeros_like(f0),
    ).clamp(-3.0, 3.0)
    num = F.avg_pool1d(z * voiced.float(), kernel_size=k, stride=1, padding=k // 2)
    den = F.avg_pool1d(voiced.float(), kernel_size=k, stride=1, padding=k // 2).clamp_min(0.05)
    return (num / den).clamp(-2.0, 2.0)


class StrongAnimeProsodyNet(nn.Module):
    """Female-only, pitch-blind Flow-Matching Prosody Predictor -> joint [smooth_log_f0_z, clean_uv]."""

    def __init__(self, num_speakers: int, ctc_dim: int = 48, dim: int = 256, num_layers: int = 6) -> None:
        """Initialize female-only pitch-blind prosody predictor."""
        super().__init__()
        self.c_norm = RMSNorm(ctc_dim)
        self.c_proj = nn.Sequential(
            nn.Conv1d(ctc_dim, 128, 3, padding=1), nn.SiLU(), nn.Conv1d(128, dim, 5, padding=2),
        )
        self.aux_proj = nn.Sequential(nn.Conv1d(3, dim // 2, 5, padding=2), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))
        self.spk_emb = nn.Embedding(num_speakers, 128)
        self.null_spk = nn.Parameter(torch.zeros(1, 128))
        self.spk_proj = nn.Linear(128, dim)
        self.x_in = nn.Linear(2, dim)
        self.t_emb = SinusoidalEmb(dim)
        self.blocks = nn.ModuleList([UViTBlock(dim, num_heads=4) for _ in range(num_layers)])
        self.norm = RMSNorm(dim)
        self.out = nn.Linear(dim, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _cond(
        self,
        ctc_norm: Tensor,
        coarse_z: Tensor,
        rms: Tensor,
        speaker_id: Tensor,
        *,
        use_coarse: bool = True,
        force_uncond: bool = False,
    ) -> tuple[Tensor, Tensor]:
        bsz, _, t_len = ctc_norm.shape
        c_f = self.c_proj(self.c_norm(ctc_norm.transpose(1, 2)).transpose(1, 2))
        rms_s = F.avg_pool1d(rms, 11, stride=1, padding=5)
        if force_uncond or not use_coarse:
            keep_cz = torch.zeros(bsz, 1, t_len, device=ctc_norm.device, dtype=ctc_norm.dtype)
        elif self.training:
            keep_m = (torch.rand(bsz, 1, 1, device=ctc_norm.device) >= 0.60).to(ctc_norm.dtype)
            keep_cz = keep_m.expand(bsz, 1, t_len)
        else:
            keep_cz = torch.ones(bsz, 1, t_len, device=ctc_norm.device, dtype=ctc_norm.dtype)

        cz_in = coarse_z * keep_cz
        a_f = self.aux_proj(torch.cat([cz_in, keep_cz, rms_s], dim=1))
        spk = self.null_spk.expand(bsz, -1) if force_uncond else self.spk_emb(speaker_id)
        if self.training and not force_uncond:
            keep_s = (torch.rand(bsz, 1, device=spk.device) >= 0.15).to(spk.dtype)
            spk = keep_s * spk + (1.0 - keep_s) * self.null_spk
        return (c_f + a_f).transpose(1, 2), self.spk_proj(spk).unsqueeze(1).expand(bsz, t_len, -1)

    def forward_v(self, x_t: Tensor, t: Tensor, fc: Tensor, sc: Tensor) -> Tensor:
        """Predict 2-channel velocity for [smooth_log_f0_z, uv_target]."""
        h = self.x_in(x_t.transpose(1, 2)) + fc
        c = sc + self.t_emb(t).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(self.norm(h)).transpose(1, 2)

    def training_loss(self, batch: dict[str, Tensor]) -> Tensor:
        """Compute weighted 2-channel flow-matching loss for F0 + UV."""
        f0 = batch["f0"]
        uv = batch["uv"]
        f0_z_smooth = batch["f0_z_smooth"]
        voiced = (f0 > 1.0) & (uv > 0.5)
        uv_tgt = torch.where(voiced, torch.ones_like(f0), -torch.ones_like(f0))
        x1 = torch.cat([f0_z_smooth, uv_tgt], dim=1)

        coarse_z = extract_ultra_coarse_trend(f0, uv, batch["f0_log_mean"], batch["f0_log_std"])
        fc, sc = self._cond(batch["ctc"], coarse_z, batch["rms"], batch["speaker_id"])
        bsz = f0.shape[0]
        t = sample_sway_t(bsz, f0.device, s=-0.5)
        x0 = torch.randn_like(x1)
        tv = t.view(bsz, 1, 1)
        x_t = (1.0 - tv) * x0 + tv * x1
        v_pred = self.forward_v(x_t, t, fc, sc)
        err2 = (v_pred - (x1 - x0)).pow(2)
        w_f0 = torch.where(voiced, torch.full_like(f0, 5.0), torch.full_like(f0, 0.5))
        w_uv = torch.full_like(f0, 1.5)
        return (w_f0 * err2[:, 0:1, :] + w_uv * err2[:, 1:2, :]).mean()

    @torch.inference_mode()
    def predict_f0_uv(
        self,
        *,
        ctc_norm: Tensor,
        src_f0: Tensor,
        src_uv: Tensor,
        rms: Tensor,
        src_log_mean: Tensor,
        src_log_std: Tensor,
        tgt_speaker_id: Tensor,
        tgt_log_mean: Tensor,
        tgt_log_std: Tensor,
        freedom: float = 1.0,
        std_scale: float = 1.25,
        steps: int = 16,
        cfg_scale: float = 2.5,
        seed: int = 42,
    ) -> tuple[Tensor, Tensor]:
        """Predict cute female (f0_hz, clean_uv) for freedom in [0.0, 1.0]."""
        if freedom <= 1e-3:
            f0_lin, _ = map_pitch_to_target(
                src_f0, src_uv, src_log_mean=src_log_mean, src_log_std=src_log_std,
                tgt_log_mean=tgt_log_mean, tgt_log_std=tgt_log_std,
            )
            return f0_lin, src_uv

        bsz, _, t_len = ctc_norm.shape
        device = ctc_norm.device
        use_coarse = freedom < 0.75
        coarse_z = (
            extract_ultra_coarse_trend(src_f0, src_uv, src_log_mean, src_log_std)
            if use_coarse
            else torch.zeros_like(src_f0)
        )
        fc_c, sc_c = self._cond(ctc_norm, coarse_z, rms, tgt_speaker_id, use_coarse=use_coarse, force_uncond=False)
        fc_u, sc_u = self._cond(ctc_norm, torch.zeros_like(coarse_z), rms, tgt_speaker_id, use_coarse=False, force_uncond=True)

        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((bsz, 2, t_len), device=device, generator=g, dtype=torch.float32)
        ts = sway_time_schedule(steps=steps, s=-0.5)
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            tv = torch.full((bsz,), t0, device=device)
            vc = self.forward_v(x, tv, fc_c, sc_c)
            vu = self.forward_v(x, tv, fc_u, sc_u)
            v1 = vu + cfg_scale * (vc - vu)
            tv_m = torch.full((bsz,), t0 + 0.5 * dt, device=device)
            vc2 = self.forward_v(x + 0.5 * dt * v1, tv_m, fc_c, sc_c)
            vu2 = self.forward_v(x + 0.5 * dt * v1, tv_m, fc_u, sc_u)
            v2 = vu2 + cfg_scale * (vc2 - vu2)
            x = x + dt * v2

        z_pred = x[:, 0:1, :].clamp(-2.6, 2.8) * float(std_scale)
        uv_clean = ((x[:, 1:2, :] > 0.0) & (rms > -1.0)).float()
        log_f0 = z_pred * tgt_log_std.view(bsz, 1, 1) + tgt_log_mean.view(bsz, 1, 1)
        f0_hz = torch.exp(log_f0).clamp(130.0, 950.0)
        return torch.where(uv_clean > 0.5, f0_hz, torch.zeros_like(f0_hz)), uv_clean


# ---------------------------------------------------------------------------
# 4. Multi-GPU Stage Functions
# ---------------------------------------------------------------------------

def _pair_f0_corr(pred_f0: Tensor, src_f0: Tensor, src_uv: Tensor) -> float:
    p = pred_f0.reshape(-1).detach().cpu().numpy()
    s = src_f0.reshape(-1).detach().cpu().numpy()
    m = (p > 20.0) & (s > 20.0) & (src_uv.reshape(-1).detach().cpu().numpy() > 0.5)
    if np.sum(m) < 8:
        return 0.0
    lp, ls = np.log(p[m]), np.log(s[m])
    if np.std(lp) < 1e-5 or np.std(ls) < 1e-5:
        return 0.0
    return float(np.corrcoef(lp, ls)[0, 1])


def stage_prep_data(data_dir: Path, out_dir: Path, *, dry_run: bool = False) -> None:
    """Download 25 Genshin JA speakers + CSS10 Tokyo male narration and write prep_jobs.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_p = out_dir / "prep_jobs.json"
    if jobs_p.exists() and not dry_run:
        logger.info("prep_jobs.json already exists; skipping download.")
        return

    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        if dry_run:
            raise FileNotFoundError(f"dry_run requires {manifest_path}")
        logger.info("Preparing 25-speaker Genshin JA clean studio corpus into %s...", data_dir)
        prepare_genshin_dataset(
            output_dir=data_dir,
            preset="compact",
            female_speakers=TRAIN_FEMALES,
            male_speakers=TRAIN_MALES + TIER1_GENSHIN_MALES + TIER2_EXTREME_MALES,
            max_clips_per_speaker=220,
            val_clips_per_speaker=10,
            clean_filter=True,
            holdout_unseen_males=True,
            cleanup_zips=True,
            max_workers=8,
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    held_names = set(TIER1_GENSHIN_MALES + TIER2_EXTREME_MALES)
    train_raw = [it for it in manifest.get("train", []) if it["speaker"] not in held_names]
    val_raw = [it for it in manifest.get("val", []) if it["speaker"] not in held_names]
    unseen_raw = list(manifest.get("unseen_val", [])) + [
        it for it in manifest.get("val", []) + manifest.get("train", [])
        if it["speaker"] in set(TIER1_GENSHIN_MALES)
    ]

    # Download clean professional Tokyo-standard male narration from CSS10 Japanese (CC0 LibriVox!)
    css_dir = out_dir / "css10_tier1"
    css_dir.mkdir(parents=True, exist_ok=True)
    css_items: list[dict[str, Any]] = []
    if not dry_run:
        try:
            import pyarrow.parquet as pq

            pq_path = retry_hf(hf_hub_download, CSS10_REPO, CSS10_PARQUET, repo_type="dataset")
            tbl = pq.read_table(pq_path)
            for k, row_idx in enumerate(CSS10_ROW_INDICES):
                aud = tbl["audio"][row_idx].as_py()
                txt = str(tbl["text"][row_idx].as_py()).strip()
                w, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                w = resample_audio(w, sr, SR)
                peak = float(np.max(np.abs(w)) + 1e-8)
                w = (w / peak) * 0.89
                dst_p = css_dir / f"css10_tokyo_m_{k:02d}.wav"
                sf.write(dst_p, w, SR, subtype="PCM_16")
                css_items.append({
                    "speaker": f"CSS10_TokyoM_{k + 1}",
                    "path": str(dst_p),
                    "text": txt,
                })
                logger.info("Prepared CSS10 Tokyo narration [%d]: %s", row_idx, txt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("CSS10 download failed (%s); continuing with Genshin Tier 1 males.", exc)

    def _cap_list(lst: list[dict[str, Any]], cap_per_spk: int) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        out = []
        for it in lst:
            s = it["speaker"]
            if counts.get(s, 0) < cap_per_spk:
                out.append(it)
                counts[s] = counts.get(s, 0) + 1
        return out

    tr_list = _cap_list(train_raw, 4 if dry_run else 220)
    va_list = _cap_list(val_raw, 2 if dry_run else 6)
    un_list = _cap_list(unseen_raw, 2 if dry_run else 8)
    spk_map = {s["name"]: s for s in manifest["speakers"]}

    jobs: list[dict[str, Any]] = []
    cid = 0
    for split_name, raw_l in (("train", tr_list), ("val", va_list), ("unseen_val", un_list)):
        for idx, it in enumerate(raw_l):
            smeta = spk_map[it["speaker"]]
            jobs.append({
                "clip_idx": cid,
                "wav_path": str(data_dir / it["path"]),
                "split": split_name,
                "speaker": it["speaker"],
                "speaker_id": int(smeta["speaker_id"]),
                "is_female": bool(smeta["gender"] == "female"),
                "text": it.get("text", ""),
                "lm": float(smeta["f0_log_mean"]),
                "ls": float(smeta["f0_log_std"]),
                "do_aug": bool(split_name == "train" and (idx % 2 == 0)),
                "do_prelift": bool(split_name == "unseen_val"),
            })
            cid += 1

    for cit in css_items:
        jobs.append({
            "clip_idx": cid,
            "wav_path": cit["path"],
            "split": "css10_tier1",
            "speaker": cit["speaker"],
            "speaker_id": -1,
            "is_female": False,
            "text": cit["text"],
            "lm": None,
            "ls": None,
            "do_aug": False,
            "do_prelift": True,
        })
        cid += 1

    jobs_p.write_text(json.dumps({"speakers": manifest["speakers"], "jobs": jobs}, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote prep_jobs.json with %d clips (%d CSS10 Tokyo narration).", len(jobs), len(css_items))


def stage_prep_shard(out_dir: Path, *, shard_rank: int, num_shards: int, dry_run: bool = False) -> None:
    """Process 1/N shard of base features (BigVGAN mel, TorchFCPE, WORLD aug/prelift, Beatrice-v4 CTC)."""
    shard_p = out_dir / f"base_shard_{shard_rank}.pt"
    if shard_p.exists() and not dry_run:
        logger.info("Shard %d/%d already exists; skipping.", shard_rank, num_shards)
        return

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = json.loads((out_dir / "prep_jobs.json").read_text(encoding="utf-8"))
    all_jobs: list[dict[str, Any]] = meta["jobs"]
    my_jobs = all_jobs[shard_rank::num_shards]

    aug_dir = out_dir / "aug_wavs"
    aug_dir.mkdir(parents=True, exist_ok=True)
    mel_ext = BigVGANMelSpectrogram().to(device)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(device))
    ctc_enc = UnifiedEncoderAdapter("beatrice_v4_ctc_logits", device=device)

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    for job in my_jobs:
        cid = int(job["clip_idx"])
        rng = random.Random(42 + cid)
        wav_path = Path(job["wav_path"])
        w, sr = sf.read(wav_path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = resample_audio(w, sr, SR)
        if len(w) < HOP * 20:
            continue
        wt = torch.from_numpy(w).unsqueeze(0).to(device)
        with torch.no_grad():
            mel = mel_ext(wt)[0]
            nf = mel.shape[-1]
            w16 = torch.from_numpy(resample_audio(w, SR, 16_000)).unsqueeze(0).unsqueeze(-1).to(device)
            f0 = fcpe.infer(
                w16, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                f0_min=55.0, f0_max=1000.0, interp_uv=False, output_interp_target_length=nf,
            ).squeeze(-1).cpu()
            uv = (f0 > 20.0).float()
            pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
            yp = F.pad(wt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            fr = yp.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :nf, :]
            rms = (torch.log(fr.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)[0] + 4.0) / 2.0

        f0_np = f0.squeeze(0).numpy().astype(np.float32)
        uv_np = uv.squeeze(0).numpy().astype(np.float32)
        lm, ls = job["lm"], job["ls"]
        if lm is None or ls is None:
            voiced_f0 = f0_np[f0_np > 20.0]
            lm = float(np.mean(np.log(voiced_f0))) if len(voiced_f0) > 5 else math.log(135.0)
            ls = float(np.std(np.log(voiced_f0))) if len(voiced_f0) > 5 else 0.22
            ls = max(0.12, ls)
        f0_z_smooth = torch.from_numpy(smooth_interp_f0_z(f0_np, uv_np, float(lm), float(ls))).unsqueeze(0).half()

        aug_path: str | None = None
        if job["do_aug"]:
            w_a = world_formant_pitch_shift(w, SR, pitch_semitones=rng.uniform(-5.5, 5.5), formant_ratio=rng.uniform(0.84, 1.22))
            if rng.random() < 0.30:
                w_a = add_mic_noise_reverb(w_a, SR, rng.uniform(24.0, 36.0), seed=rng.randint(1, 999999))
            ap = aug_dir / f"aug_{cid:05d}.wav"
            sf.write(ap, np.clip(w_a, -0.99, 0.99), SR, subtype="PCM_16")
            aug_path = str(ap)

        prelift_path: str | None = None
        if job["do_prelift"]:
            w_l = world_formant_pitch_shift(w, SR, pitch_semitones=5.0, formant_ratio=1.16)
            lp = aug_dir / f"prelift_{cid:05d}.wav"
            sf.write(lp, np.clip(w_l, -0.99, 0.99), SR, subtype="PCM_16")
            prelift_path = str(lp)

        ctc = torch.from_numpy(ctc_enc.extract(w).T).half()
        ctc_aug = None
        if aug_path is not None:
            wa_loaded, _ = sf.read(aug_path, dtype="float32")
            ctc_aug = torch.from_numpy(ctc_enc.extract(wa_loaded).T).half()
        ctc_prelift = None
        if prelift_path is not None:
            wl_loaded, _ = sf.read(prelift_path, dtype="float32")
            ctc_prelift = torch.from_numpy(ctc_enc.extract(wl_loaded).T).half()

        results.append({
            "clip_idx": cid,
            "mel": mel.half().cpu(),
            "f0": f0.half().cpu(),
            "uv": uv.half().cpu(),
            "f0_z_smooth": f0_z_smooth,
            "rms": rms.half().cpu(),
            "ctc": ctc,
            "ctc_aug": ctc_aug,
            "ctc_prelift": ctc_prelift,
            "aug_path": aug_path,
            "prelift_path": prelift_path,
            "split": job["split"],
            "speaker": job["speaker"],
            "speaker_id": int(job["speaker_id"]),
            "is_female": bool(job["is_female"]),
            "path": str(wav_path),
            "text": job["text"],
            "f0_log_mean": float(lm),
            "f0_log_std": float(ls),
        })

    ctc_enc.close()
    del mel_ext, fcpe
    free_gpu()
    torch.save(results, shard_p)
    logger.info("[prep_shard %d/%d] Extracted %d clips in %.1fs -> %s", shard_rank, num_shards, len(results), time.perf_counter() - t0, shard_p)


def stage_prep_merge(out_dir: Path, *, num_shards: int, dry_run: bool = False) -> None:
    """Merge all base_shard_*.pt -> base_cache.pt, build eval_pairs.json, & synthesize Tier 0 GT WAVs."""
    meta = json.loads((out_dir / "prep_jobs.json").read_text(encoding="utf-8"))
    speakers = meta["speakers"]
    items: list[dict[str, Any]] = []
    for r in range(num_shards):
        sp = out_dir / f"base_shard_{r}.pt"
        items.extend(torch.load(sp, weights_only=False))
    items.sort(key=lambda x: int(x["clip_idx"]))

    mel_sum = torch.zeros(BIGVGAN_N_MELS, dtype=torch.float64)
    mel_sq = torch.zeros(BIGVGAN_N_MELS, dtype=torch.float64)
    n_fr = 0
    for it in items:
        if it["split"] != "train":
            continue
        m = it["mel"].double()
        mel_sum += m.sum(dim=-1)
        mel_sq += (m * m).sum(dim=-1)
        n_fr += m.shape[-1]
    mel_mean = (mel_sum / max(1, n_fr)).float().view(BIGVGAN_N_MELS, 1)
    mel_std = torch.sqrt((mel_sq / max(1, n_fr) - mel_mean.view(-1).double().pow(2)).clamp_min(1e-4)).float().view(BIGVGAN_N_MELS, 1)

    pack = {"speakers": speakers, "items": items, "mel_mean": mel_mean, "mel_std": mel_std}
    torch.save(pack, out_dir / "base_cache.pt")
    for r in range(num_shards):
        (out_dir / f"base_shard_{r}.pt").unlink(missing_ok=True)

    # Build deterministic eval_pairs.json (Tier 0 + Tier 1 CSS10 Tokyo + Tier 1 Genshin + Tier 2 Extreme)
    fem_cycle = ["Furina", "Klee", "Nahida", "Sigewinne"]
    if dry_run:
        fem_cycle = [s["name"] for s in speakers if s["gender"] == "female"][:2] or [speakers[0]["name"]]

    eval_pairs: list[dict[str, Any]] = []
    for spk_name in fem_cycle[:2]:
        val_cands = [i for i, it in enumerate(items) if it["split"] == "val" and it["speaker"] == spk_name]
        for ci, idx in enumerate(val_cands[:1]):
            eval_pairs.append({
                "tier": "tier0_same_fem",
                "pair_key": f"t0_{spk_name}_{ci}",
                "src_idx": idx,
                "src_speaker": spk_name,
                "tgt_speaker": spk_name,
                "src_path": items[idx]["path"],
                "gt_text": items[idx]["text"],
            })

    css_idxs = [i for i, it in enumerate(items) if it["split"] == "css10_tier1"]
    for k, idx in enumerate(css_idxs[:3]):
        tgt = fem_cycle[k % len(fem_cycle)]
        eval_pairs.append({
            "tier": "tier1_normal_male",
            "pair_key": f"t1_{items[idx]['speaker']}_to_{tgt}",
            "src_idx": idx,
            "src_speaker": items[idx]["speaker"],
            "tgt_speaker": tgt,
            "src_path": items[idx]["path"],
            "gt_text": items[idx]["text"],
        })

    for k, mname in enumerate(TIER1_GENSHIN_MALES):
        cands = [i for i, it in enumerate(items) if it["split"] == "unseen_val" and it["speaker"] == mname]
        if cands:
            idx = cands[0]
            tgt = fem_cycle[(k + 1) % len(fem_cycle)]
            eval_pairs.append({
                "tier": "tier1_normal_male",
                "pair_key": f"t1_{mname}_to_{tgt}",
                "src_idx": idx,
                "src_speaker": mname,
                "tgt_speaker": tgt,
                "src_path": items[idx]["path"],
                "gt_text": items[idx]["text"],
            })

    for k, mname in enumerate(TIER2_EXTREME_MALES):
        cands = [i for i, it in enumerate(items) if it["split"] == "unseen_val" and it["speaker"] == mname]
        cands_sorted = sorted(cands, key=lambda idx: (items[idx]["text"].startswith("くくっ"), idx))
        for ci, idx in enumerate(cands_sorted[:2]):
            tgt = fem_cycle[(k * 2 + ci) % len(fem_cycle)]
            eval_pairs.append({
                "tier": "tier2_extreme_male",
                "pair_key": f"t2_{mname}_{ci}_to_{tgt}",
                "src_idx": idx,
                "src_speaker": mname,
                "tgt_speaker": tgt,
                "src_path": items[idx]["path"],
                "gt_text": items[idx]["text"],
            })

    (out_dir / "eval_pairs.json").write_text(json.dumps({"fem_cycle": fem_cycle, "eval_pairs": eval_pairs}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Synthesize Tier 0 orig_gt & bigvgan_gt WAVs once
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    vocoder = BigVGANv2Vocoder(use_pretrained=not dry_run).to(device).eval()
    gt_records: list[dict[str, Any]] = []
    for p in eval_pairs:
        if p["tier"] != "tier0_same_fem":
            continue
        src_it = items[p["src_idx"]]
        sw, sr0 = sf.read(p["src_path"], dtype="float32")
        if sr0 != SR:
            sw = resample_audio(sw, sr0, SR)
        gt_p = wav_dir / f"orig_gt__{p['pair_key']}.wav"
        sf.write(gt_p, np.clip(sw, -0.99, 0.99), SR, subtype="PCM_16")
        with torch.inference_mode():
            bv_w = vocoder(src_it["mel"].float().unsqueeze(0).to(device)).squeeze().cpu().numpy()
        bv_p = wav_dir / f"bigvgan_gt__{p['pair_key']}.wav"
        sf.write(bv_p, np.clip(bv_w, -0.99, 0.99), SR, subtype="PCM_16")
        gt_records.extend([
            {**p, "tab": "prosody", "system": "orig_gt", "wav_path": str(gt_p), "rtf": 0.0},
            {**p, "tab": "prosody", "system": "bigvgan_gt", "wav_path": str(bv_p), "rtf": 0.0},
        ])
    del vocoder
    free_gpu()
    (out_dir / "records_gt.json").write_text(json.dumps(gt_records, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Merged base_cache.pt (%d clips) & wrote %d eval pairs + %d GT records.", len(items), len(eval_pairs), len(gt_records))


def stage_prosody(
    out_dir: Path,
    *,
    f0_steps: int = 10_000,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "qgate_v2",
    dry_run: bool = False,
) -> None:
    """Train female-only pitch-blind StrongAnimeProsodyNet and save f0_contours.pt."""
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    pack = torch.load(out_dir / "base_cache.pt", weights_only=False)
    items = pack["items"]
    speakers = pack["speakers"]
    spk_by_name = {s["name"]: s for s in speakers}
    eval_pairs = json.loads((out_dir / "eval_pairs.json").read_text(encoding="utf-8"))["eval_pairs"]

    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    fem_tr = [i for i in train_idx if items[i]["is_female"]]
    pool = fem_tr or train_idx

    # Pre-normalize CTC for female train clips once (makes 10k steps super fast!)
    ctc_map: dict[int, Tensor] = {}
    ctc_aug_map: dict[int, Tensor] = {}
    with torch.inference_mode():
        for idx in pool:
            nf_i = int(items[idx]["mel"].shape[-1])
            ctc_map[idx] = norm_content_frames(items[idx]["ctc"].to(device), nf_i, "beatrice_v4_ctc_logits").half().cpu()
            if items[idx]["ctc_aug"] is not None:
                ctc_aug_map[idx] = norm_content_frames(items[idx]["ctc_aug"].to(device), nf_i, "beatrice_v4_ctc_logits").half().cpu()

    f0_ckpt = out_dir / "strong_anime_prosody.pt"
    ctc_dim = int(items[0]["ctc"].shape[0])
    f0_net = StrongAnimeProsodyNet(
        len(speakers), ctc_dim=ctc_dim, dim=256 if not dry_run else 64, num_layers=6 if not dry_run else 2,
    ).to(device)

    def _sample_f0_batch(bsz: int, seg: int) -> dict[str, Tensor]:
        f0s, uvs, f0zs, rmss, ctcs, sids, lms, lss = [], [], [], [], [], [], [], []
        for _ in range(bsz):
            idx = random.choice(pool)
            it = items[idx]
            t_tot = it["mel"].shape[-1]
            ctc_full = ctc_aug_map[idx] if (idx in ctc_aug_map and random.random() < 0.50) else ctc_map[idx]
            if t_tot >= seg:
                st = random.randint(0, t_tot - seg)
                sl = slice(st, st + seg)
                f0_s, uv_s, f0z_s, rms_s, c_s = (
                    it["f0"][:, sl].float(), it["uv"][:, sl].float(), it["f0_z_smooth"][:, sl].float(),
                    it["rms"][:, sl].float(), ctc_full[:, sl].float(),
                )
            else:
                pad = seg - t_tot
                f0_s = F.pad(it["f0"].float(), (0, pad))
                uv_s = F.pad(it["uv"].float(), (0, pad))
                f0z_s = F.pad(it["f0_z_smooth"].float(), (0, pad))
                rms_s = F.pad(it["rms"].float(), (0, pad))
                c_s = F.pad(ctc_full.float(), (0, pad))
            f0s.append(f0_s)
            uvs.append(uv_s)
            f0zs.append(f0z_s)
            rmss.append(rms_s)
            ctcs.append(c_s)
            sids.append(it["speaker_id"])
            lms.append(it["f0_log_mean"])
            lss.append(it["f0_log_std"])
        return {
            "f0": torch.stack(f0s).to(device, non_blocking=True),
            "uv": torch.stack(uvs).to(device, non_blocking=True),
            "f0_z_smooth": torch.stack(f0zs).to(device, non_blocking=True),
            "rms": torch.stack(rmss).to(device, non_blocking=True),
            "ctc": torch.stack(ctcs).to(device, non_blocking=True),
            "speaker_id": torch.tensor(sids, dtype=torch.long, device=device),
            "f0_log_mean": torch.tensor(lms, dtype=torch.float32, device=device),
            "f0_log_std": torch.tensor(lss, dtype=torch.float32, device=device),
        }

    if f0_ckpt.exists() and not dry_run:
        f0_net.load_state_dict(torch.load(f0_ckpt, map_location=device, weights_only=True))
    else:
        n_f0_steps = 10 if dry_run else f0_steps
        opt_f0 = torch.optim.AdamW(f0_net.parameters(), lr=3e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
        f0_net.train()
        t0 = time.perf_counter()
        for st in range(1, n_f0_steps + 1):
            batch = _sample_f0_batch(4 if dry_run else 32, 64 if dry_run else 192)
            opt_f0.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = f0_net.training_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(f0_net.parameters(), 1.0)
            opt_f0.step()
            if st % max(1, n_f0_steps // 5) == 0:
                logger.info("[StrongAnimeProsody] step %d/%d | loss=%.4f | %.1f it/s", st, n_f0_steps, float(loss.item()), st / max(1e-3, time.perf_counter() - t0))
        torch.save(f0_net.state_dict(), f0_ckpt)
    f0_net.eval()

    f0_contours: dict[tuple[str, str], tuple[Tensor, Tensor]] = {}
    corr_stats: dict[str, list[float]] = {"0.0": [], "0.5": [], "1.0": []}
    for p in eval_pairs:
        src_it = items[p["src_idx"]]
        nf = src_it["mel"].shape[-1]
        tgt_meta = spk_by_name[p["tgt_speaker"]]
        tgt_sid_t = torch.tensor([int(tgt_meta["speaker_id"])], dtype=torch.long, device=device)
        src_f0 = src_it["f0"].float().unsqueeze(0).to(device)
        src_uv = src_it["uv"].float().unsqueeze(0).to(device)
        src_rms = src_it["rms"].float().unsqueeze(0).to(device)
        src_lm = torch.tensor([src_it["f0_log_mean"]], device=device)
        src_ls = torch.tensor([src_it["f0_log_std"]], device=device)
        tgt_lm = torch.tensor([float(tgt_meta["f0_log_mean"])], device=device)
        tgt_ls = torch.tensor([float(tgt_meta["f0_log_std"])], device=device)
        ctc_in = norm_content_frames(src_it["ctc"], nf, "beatrice_v4_ctc_logits").unsqueeze(0).to(device)

        for tag, freedom, cfg, std_s in (("0.0", 0.0, 1.0, 1.0), ("0.5", 0.5, 2.0, 1.15), ("1.0", 1.0, 2.5, 1.25)):
            if p["tier"] == "tier0_same_fem" and tag == "0.0":
                pf0, puv = src_f0, src_uv
            else:
                pf0, puv = f0_net.predict_f0_uv(
                    ctc_norm=ctc_in, src_f0=src_f0, src_uv=src_uv, rms=src_rms,
                    src_log_mean=src_lm, src_log_std=src_ls,
                    tgt_speaker_id=tgt_sid_t, tgt_log_mean=tgt_lm, tgt_log_std=tgt_ls,
                    freedom=freedom, std_scale=std_s, steps=4 if dry_run else 16, cfg_scale=cfg, seed=42,
                )
            f0_contours[p["pair_key"], tag] = (pf0.cpu(), puv.cpu())
            if p["tier"] != "tier0_same_fem":
                corr_stats[tag].append(_pair_f0_corr(pf0, src_f0, src_uv))

    logger.info(
        "[Prosody Verification] Mean F0-corr vs source male -> freedom=0.0: %.3f | freedom=0.5: %.3f | freedom=1.0: %.3f",
        float(np.mean(corr_stats["0.0"])) if corr_stats["0.0"] else 0.0,
        float(np.mean(corr_stats["0.5"])) if corr_stats["0.5"] else 0.0,
        float(np.mean(corr_stats["1.0"])) if corr_stats["1.0"] else 0.0,
    )
    torch.save(f0_contours, out_dir / "f0_contours.pt")
    (out_dir / "corr_stats.json").write_text(json.dumps(corr_stats, indent=2), encoding="utf-8")

    if hf_repo and not dry_run:
        hf_push_file(f0_ckpt, f"{hf_prefix}/strong_anime_prosody.pt", repo_id=hf_repo)
        hf_push_file(out_dir / "corr_stats.json", f"{hf_prefix}/corr_stats.json", repo_id=hf_repo)


def stage_extract_encoder(out_dir: Path, *, enc_name: str, dry_run: bool = False) -> None:
    """Extract & cache features for a single encoder (run in parallel across GPUs!)."""
    if enc_name == "beatrice_v4_ctc_logits":
        logger.info("[%s] Already stored in base_cache.pt; nothing to extract.", enc_name)
        return
    cache_p = out_dir / f"enc_cache_{enc_name}.pt"
    if cache_p.exists() and not dry_run:
        logger.info("[%s] Cache already exists at %s.", enc_name, cache_p)
        return

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    items = torch.load(out_dir / "base_cache.pt", weights_only=False)["items"]
    logger.info("Extracting features for encoder '%s' across %d clips on %s...", enc_name, len(items), device)
    t0 = time.perf_counter()
    enc = UnifiedEncoderAdapter(enc_name, device=device)
    feats: list[dict[str, Tensor | None]] = []
    for it in items:
        w, sr = sf.read(it["path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = resample_audio(w, sr, SR)
        c = torch.from_numpy(enc.extract(w).T).half()

        c_aug = None
        if it["aug_path"] is not None:
            wa, _ = sf.read(it["aug_path"], dtype="float32")
            c_aug = torch.from_numpy(enc.extract(wa).T).half()

        c_prelift = None
        if it["prelift_path"] is not None:
            wl, _ = sf.read(it["prelift_path"], dtype="float32")
            c_prelift = torch.from_numpy(enc.extract(wl).T).half()

        feats.append({"c": c, "c_aug": c_aug, "c_prelift": c_prelift})

    dim = int(feats[0]["c"].shape[0])  # type: ignore[union-attr]
    enc.close()
    free_gpu()
    torch.save({"feats": feats, "dim": dim}, cache_p)
    logger.info("Extracted & cached '%s' (dim=%d) in %.1fs", enc_name, dim, time.perf_counter() - t0)


def stage_train_one(
    out_dir: Path,
    *,
    enc_name: str,
    steps: int = 20_000,
    dim: int = 512,
    num_heads: int = 8,
    run_tag: str = "",
    is_prosody_anchor: bool = False,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "qgate_v2",
    dry_run: bool = False,
) -> None:
    """Train CleanVFlowVCV2 for ONE encoder, synthesize all its WAVs, & immediately push WAVs to HF."""
    tag = run_tag.strip() or enc_name
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    pack = torch.load(out_dir / "base_cache.pt", weights_only=False)
    items = pack["items"]
    speakers = pack["speakers"]
    spk_by_name = {s["name"]: s for s in speakers}
    mel_mean = pack["mel_mean"].to(device)
    mel_std = pack["mel_std"].to(device)
    ep_meta = json.loads((out_dir / "eval_pairs.json").read_text(encoding="utf-8"))
    eval_pairs = ep_meta["eval_pairs"]
    fem_cycle = ep_meta["fem_cycle"]
    f0_contours: dict[tuple[str, str], tuple[Tensor, Tensor]] = torch.load(out_dir / "f0_contours.pt", weights_only=False)

    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    fem_tr = [i for i in train_idx if items[i]["is_female"]]
    male_tr = [i for i in train_idx if not items[i]["is_female"]]
    by_spk_train: dict[int, list[int]] = {}
    for i in train_idx:
        by_spk_train.setdefault(items[i]["speaker_id"], []).append(i)

    if enc_name == "beatrice_v4_ctc_logits":
        enc_feats = [{"c": it["ctc"], "c_aug": it["ctc_aug"], "c_prelift": it["ctc_prelift"]} for it in items]
        c_dim = int(items[0]["ctc"].shape[0])
    else:
        cache_p = out_dir / f"enc_cache_{enc_name}.pt"
        if not cache_p.exists():
            stage_extract_encoder(out_dir, enc_name=enc_name, dry_run=dry_run)
        obj = torch.load(cache_p, weights_only=False)
        enc_feats, c_dim = obj["feats"], int(obj["dim"])

    ref_mel_by_fem: dict[str, Tensor] = {}
    for fem in fem_cycle:
        if fem not in spk_by_name:
            continue
        sid = int(spk_by_name[fem]["speaker_id"])
        pool = by_spk_train.get(sid, [])
        if pool:
            best_i = min(pool[:30], key=lambda i: abs(items[i]["mel"].shape[-1] - 330))
            rm = items[best_i]["mel"].float().to(device)
            ref_mel_by_fem[fem] = ((rm[:, : min(rm.shape[-1], 320)] - mel_mean) / mel_std).unsqueeze(0)

    vc_ckpt = out_dir / f"vc_{tag}.pt"
    vc_net = CleanVFlowVCV2(
        len(speakers), c_dim, dim=dim if not dry_run else 64, num_layers=12 if not dry_run else 4, num_heads=num_heads if not dry_run else 4,
    ).to(device)
    n_params = sum(p.numel() for p in vc_net.parameters())

    if vc_ckpt.exists() and not dry_run:
        vc_net.load_state_dict(torch.load(vc_ckpt, map_location=device, weights_only=True))
        logger.info("Restored CleanVFlowVCV2 (%s, %.1fM) from %s", tag, n_params / 1e6, vc_ckpt)
    else:
        t_pre = time.perf_counter()
        train_c_norm: dict[int, Tensor] = {}
        train_c_aug_norm: dict[int, Tensor] = {}
        with torch.inference_mode():
            for idx in train_idx:
                nf_i = int(items[idx]["mel"].shape[-1])
                ef = enc_feats[idx]
                c_raw = ef["c"]
                if c_raw is not None:
                    train_c_norm[idx] = norm_content_frames(c_raw.to(device), nf_i, enc_name).transpose(0, 1).contiguous().half().cpu()
                c_aug_raw = ef["c_aug"]
                if c_aug_raw is not None:
                    train_c_aug_norm[idx] = norm_content_frames(c_aug_raw.to(device), nf_i, enc_name).transpose(0, 1).contiguous().half().cpu()
        logger.info("[%s] Pre-normalized %d train clips in %.1fs", tag, len(train_c_norm), time.perf_counter() - t_pre)

        def _sample_vc_batch_cpu(bsz: int, seg: int) -> dict[str, Tensor]:
            mel_b = torch.full((bsz, BIGVGAN_N_MELS, seg), -11.5, dtype=torch.float16)
            ref_b = torch.full((bsz, BIGVGAN_N_MELS, seg), -11.5, dtype=torch.float16)
            f0_b = torch.zeros((bsz, 1, seg), dtype=torch.float16)
            uv_b = torch.zeros((bsz, 1, seg), dtype=torch.float16)
            rms_b = torch.zeros((bsz, 1, seg), dtype=torch.float16)
            c_b = torch.zeros((bsz, seg, c_dim), dtype=torch.float16)
            sids = torch.empty((bsz,), dtype=torch.long)
            for bi in range(bsz):
                pool = fem_tr if (fem_tr and (not male_tr or random.random() < 0.78)) else male_tr
                idx = random.choice(pool)
                it = items[idx]
                mel = it["mel"]
                t_tot = mel.shape[-1]
                c_full = train_c_aug_norm[idx] if (idx in train_c_aug_norm and random.random() < 0.65) else train_c_norm[idx]
                if t_tot >= seg:
                    st = random.randint(0, t_tot - seg)
                    sl = slice(st, st + seg)
                    mel_b[bi].copy_(mel[:, sl])
                    f0_b[bi].copy_(it["f0"][:, sl])
                    uv_b[bi].copy_(it["uv"][:, sl])
                    rms_b[bi].copy_(it["rms"][:, sl])
                    c_b[bi].copy_(c_full[sl])
                else:
                    mel_b[bi, :, :t_tot].copy_(mel)
                    f0_b[bi, :, :t_tot].copy_(it["f0"])
                    uv_b[bi, :, :t_tot].copy_(it["uv"])
                    rms_b[bi, :, :t_tot].copy_(it["rms"])
                    c_b[bi, :t_tot, :].copy_(c_full)
                r_idx = random.choice(by_spk_train.get(it["speaker_id"], [idx]))
                rm = items[r_idx]["mel"]
                rt = rm.shape[-1]
                if rt >= seg:
                    rst = random.randint(0, rt - seg)
                    ref_b[bi].copy_(rm[:, rst : rst + seg])
                else:
                    ref_b[bi, :, :rt].copy_(rm)
                sids[bi] = it["speaker_id"]
            return {
                "mel": mel_b,
                "ref": ref_b,
                "f0": f0_b,
                "uv": uv_b,
                "rms": rms_b,
                "content": c_b,
                "speaker_id": sids,
            }

        n_vc_steps = 12 if dry_run else steps
        bsz_tr = 4 if dry_run else 32
        seg_tr = 64 if dry_run else 192
        logger.info("Training CleanVFlowVCV2 [%s] (%.1fM params, %d steps)...", tag, n_params / 1e6, n_vc_steps)
        opt = torch.optim.AdamW(
            vc_net.parameters(), lr=2.5e-4, weight_decay=1e-2, betas=(0.9, 0.98), fused=(device.type == "cuda"),
        )
        ema_net = copy.deepcopy(vc_net).eval()
        for pm in ema_net.parameters():
            pm.requires_grad_(requires_grad=False)
        ema_params = list(ema_net.parameters())
        mod_params = list(vc_net.parameters())
        vc_net.train()
        t0 = time.perf_counter()
        loss_acc = 0.0
        with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
            fut = prefetch_ex.submit(_sample_vc_batch_cpu, bsz_tr, seg_tr)
            for st in range(1, n_vc_steps + 1):
                cpu_b = fut.result()
                if st < n_vc_steps:
                    fut = prefetch_ex.submit(_sample_vc_batch_cpu, bsz_tr, seg_tr)
                mel_t = cpu_b["mel"].to(device, non_blocking=True).float()
                ref_t = cpu_b["ref"].to(device, non_blocking=True).float()
                batch = {
                    "mel_norm": (mel_t - mel_mean.unsqueeze(0)) / mel_std.unsqueeze(0),
                    "ref_mel_norm": (ref_t - mel_mean.unsqueeze(0)) / mel_std.unsqueeze(0),
                    "f0": cpu_b["f0"].to(device, non_blocking=True).float(),
                    "uv": cpu_b["uv"].to(device, non_blocking=True).float(),
                    "rms": cpu_b["rms"].to(device, non_blocking=True).float(),
                    "content": cpu_b["content"].to(device, non_blocking=True).transpose(1, 2).float(),
                    "speaker_id": cpu_b["speaker_id"].to(device, non_blocking=True),
                }
                if st <= 500:
                    lr = 2.5e-4 * (st / 500.0)
                else:
                    prog = (st - 500) / max(1, n_vc_steps - 500)
                    lr = 2.5e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = vc_net.training_loss(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vc_net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, mod_params, 0.001)
                loss_acc += float(loss.item())
                if st % max(1, n_vc_steps // 10) == 0:
                    dt_s = max(1e-3, time.perf_counter() - t0)
                    logger.info("[%s] step %d/%d | v_mse=%.4f | lr=%.2e | %.1f it/s", tag, st, n_vc_steps, loss_acc / max(1, n_vc_steps // 10), lr, st / dt_s)
                    loss_acc = 0.0
        vc_net.load_state_dict(ema_net.state_dict())
        del ema_net, opt, ema_params, mod_params, train_c_norm, train_c_aug_norm
        torch.save(vc_net.state_dict(), vc_ckpt)

    vc_net.eval()
    vocoder = BigVGANv2Vocoder(use_pretrained=not dry_run).to(device).eval()
    wav_dir = out_dir / "wavs" / tag
    wav_dir.mkdir(parents=True, exist_ok=True)
    enc_records: list[dict[str, Any]] = []

    def _synth(
        pair: dict[str, Any], f0_tag: str,
        *,
        use_prelift: bool, ode_steps: int,
        _ef_list: list[dict[str, Tensor | None]] = enc_feats,
        _vc: CleanVFlowVCV2 = vc_net,
        _voc: BigVGANv2Vocoder = vocoder,
    ) -> tuple[Path, float]:
        src_it = items[pair["src_idx"]]
        ef = _ef_list[pair["src_idx"]]
        nf = src_it["mel"].shape[-1]
        c_nat = ef["c_prelift"] if (use_prelift and ef["c_prelift"] is not None) else ef["c"]
        if c_nat is None:
            raise RuntimeError(f"Missing eval features for {enc_name}")
        c_in = norm_content_frames(c_nat, nf, enc_name).unsqueeze(0).to(device)
        f0_u, uv_u = f0_contours[pair["pair_key"], f0_tag]
        f0_u = f0_u.to(device)
        uv_u = uv_u.to(device)
        rms_u = src_it["rms"].float().unsqueeze(0).to(device)
        tgt_sid_t = torch.tensor([int(spk_by_name[pair["tgt_speaker"]]["speaker_id"])], dtype=torch.long, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        mel_n = _vc.sample_mel_norm(
            content=c_in, f0=f0_u, uv=uv_u, rms=rms_u,
            speaker_id=tgt_sid_t, ref_mel_norm=ref_mel_by_fem.get(pair["tgt_speaker"]),
            steps=4 if dry_run else ode_steps, cfg_scale=1.5, seed=42,
        )
        mel_denorm = (mel_n * mel_std.unsqueeze(0) + mel_mean.unsqueeze(0)).clamp(-11.52, 2.0)
        with torch.inference_mode():
            wav_out = _voc(mel_denorm).squeeze().cpu().numpy().astype(np.float32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - ts0
        rtf = elapsed / max(0.1, len(wav_out) / SR)
        tag_s = f"{tag}_f{f0_tag}_s{ode_steps}{'_pre' if use_prelift else ''}"
        out_p = wav_dir / f"{tag_s}__{pair['pair_key']}.wav"
        sf.write(out_p, np.clip(wav_out, -0.99, 0.99), SR, subtype="PCM_16")
        return out_p, float(rtf)

    if is_prosody_anchor:
        prosody_cfgs = [
            ("prosody_00_linear_singing", "0.0", False, 32),
            ("prosody_05_anime_balanced", "0.5", False, 32),
            ("prosody_10_anime_full", "1.0", False, 32),
            ("prosody_10_anime_full_prelift", "1.0", True, 32),
        ]
        for p in eval_pairs:
            for sys_name, f0_tag, use_pre, n_st in prosody_cfgs:
                if p["tier"] == "tier0_same_fem" and use_pre:
                    continue
                wp, rtf = _synth(p, f0_tag, use_prelift=use_pre, ode_steps=n_st)
                enc_records.append({**p, "tab": "prosody", "system": sys_name, "wav_path": str(wp), "rtf": rtf})

    use_pre_main = enc_name in {"kotoba_whisper_v2_last", "omniasr_ctc_1b_last", "hubert_xlarge_ll60k_last"}
    for p in eval_pairs:
        if p["tier"] == "tier0_same_fem":
            wp, rtf = _synth(p, "0.0", use_prelift=False, ode_steps=32)
            enc_records.append({**p, "tab": "encoders", "system": f"enc_{tag}_32step", "wav_path": str(wp), "rtf": rtf})
            continue
        wp_main, rtf_main = _synth(p, "1.0", use_prelift=use_pre_main, ode_steps=32)
        enc_records.append({
            **p, "tab": "encoders",
            "system": f"enc_{tag}{'_prelift' if use_pre_main else ''}_32step",
            "wav_path": str(wp_main), "rtf": rtf_main,
        })
        if use_pre_main:
            wp_raw, rtf_raw = _synth(p, "1.0", use_prelift=False, ode_steps=32)
            enc_records.append({**p, "tab": "extra_obj", "system": f"enc_{tag}_raw_32step", "wav_path": str(wp_raw), "rtf": rtf_raw})
        if not run_tag.strip() and enc_name in {"kotoba_whisper_v2_last", "beatrice_v4_last_ctc"}:
            enc_records.append({**p, "tab": "speed", "system": f"speed_{enc_name}_32step", "wav_path": str(wp_main), "rtf": rtf_main})
            wp8, rtf8 = _synth(p, "1.0", use_prelift=use_pre_main, ode_steps=8)
            enc_records.append({**p, "tab": "speed", "system": f"speed_{enc_name}_8step", "wav_path": str(wp8), "rtf": rtf8})
            wp16, rtf16 = _synth(p, "1.0", use_prelift=use_pre_main, ode_steps=16)
            enc_records.append({**p, "tab": "extra_obj", "system": f"speed_{enc_name}_16step", "wav_path": str(wp16), "rtf": rtf16})

    rec_p = out_dir / f"records_{tag}.json"
    rec_p.write_text(json.dumps(enc_records, indent=2, ensure_ascii=False), encoding="utf-8")
    del vc_net, vocoder, enc_feats
    free_gpu()

    # Immediately persist this encoder's WAVs + records JSON to HF so ZERO work can ever be lost!
    if hf_repo and not dry_run:
        hf_push_folder(wav_dir, f"{hf_prefix}/wavs/{tag}", repo_id=hf_repo)
        hf_push_file(rec_p, f"{hf_prefix}/records_{tag}.json", repo_id=hf_repo)
    logger.info("[%s] DONE! Generated %d records & pushed WAVs to HF.", tag, len(enc_records))


def stage_score_shard(out_dir: Path, *, shard_rank: int, num_shards: int, dry_run: bool = False) -> None:
    """Score 1/N shard of unique WAVs using EXACT FourJudgeEvaluator methods + band_forensics."""
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    pack = torch.load(out_dir / "base_cache.pt", weights_only=False)
    items = pack["items"]
    speakers = pack["speakers"]
    spk_by_name = {s["name"]: s for s in speakers}
    fem_cycle = json.loads((out_dir / "eval_pairs.json").read_text(encoding="utf-8"))["fem_cycle"]

    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    by_spk_train: dict[int, list[int]] = {}
    for i in train_idx:
        by_spk_train.setdefault(items[i]["speaker_id"], []).append(i)

    all_records: list[dict[str, Any]] = []
    for rp in sorted(out_dir.glob("records_*.json")):
        all_records.extend(json.loads(rp.read_text(encoding="utf-8")))

    # Deduplicate unique WAVs deterministically
    unique_by_wav: dict[str, dict[str, Any]] = {}
    for r in all_records:
        unique_by_wav.setdefault(r["wav_path"], r)
    sorted_wavs = sorted(unique_by_wav.keys())
    my_wavs = sorted_wavs[shard_rank::num_shards]

    mel_ext_cpu = BigVGANMelSpectrogram()
    scores: dict[str, dict[str, Any]] = {}

    if not dry_run:
        judges = FourJudgeEvaluator(device=device)
        for fem in fem_cycle:
            if fem not in spk_by_name:
                continue
            sid = int(spk_by_name[fem]["speaker_id"])
            judges.register_target_speaker(fem, [Path(items[i]["path"]) for i in by_spk_train.get(sid, [])[:12]])

        t0 = time.perf_counter()
        for wp in my_wavs:
            r = unique_by_wav[wp]
            sw, sr0 = sf.read(r["src_path"], dtype="float32")
            if sr0 != SR:
                sw = resample_audio(sw, sr0, SR)
            cw, _ = sf.read(wp, dtype="float32")
            sc = judges.evaluate_pair(
                src_wav_24k=sw,
                conv_wav_24k=cw,
                target_speaker=r["tgt_speaker"],
                gt_text=r.get("gt_text", ""),
            )
            bf = band_forensics(cw, mel_ext_cpu)
            scores[wp] = {**sc, **bf}
        judges.unload_gpu_judges()
        logger.info("[score_shard %d/%d] Scored %d unique WAVs in %.1fs", shard_rank, num_shards, len(my_wavs), time.perf_counter() - t0)
    else:
        # Even in dry_run, explicitly assert FourJudgeEvaluator's exact API exists!
        for meth in ("register_target_speaker", "evaluate_pair", "unload_gpu_judges"):
            if not hasattr(FourJudgeEvaluator, meth):
                raise RuntimeError(f"FourJudgeEvaluator missing required method: {meth}")
        for wp in my_wavs:
            cw, _ = sf.read(wp, dtype="float32")
            scores[wp] = {
                **band_forensics(cw, mel_ext_cpu),
                "sim_tgt": 0.75, "sim_src": 0.2, "anti_male_margin": 0.4,
                "cer": 0.1, "dnsmos_ovr": 3.0, "dnsmos_bak": 3.9,
                "f0_corr": 0.5, "conv_med_f0_hz": 330.0,
            }

    (out_dir / f"scores_shard_{shard_rank}.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Upgraded 3-Tab Utterance-Grouped Blind Gallery (`qgate_v2_blind.html`)
# ---------------------------------------------------------------------------

def build_grouped_blind_gallery(records: list[dict[str, Any]], out_dir: Path) -> Path:
    """Build 3-tab utterance-grouped blind listening test HTML gallery."""
    gal_dir = out_dir / "gallery"
    aud_dir = gal_dir / "audio"
    aud_dir.mkdir(parents=True, exist_ok=True)

    src_url_by_key: dict[str, str] = {}
    for r in records:
        pk = r["pair_key"]
        if pk not in src_url_by_key and r.get("src_path") and Path(r["src_path"]).exists():
            shash = hashlib.sha256(f"src_{pk}".encode()).hexdigest()[:10]
            dst = aud_dir / f"src_{shash}.wav"
            w, sr = sf.read(r["src_path"], dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != SR:
                w = resample_audio(w, sr, SR)
            sf.write(dst, np.clip(w, -0.99, 0.99), SR, subtype="PCM_16")
            src_url_by_key[pk] = f"audio/{dst.name}"

    rng = random.Random(20261220)
    tab_keys = ("prosody", "encoders", "speed")
    tabs_data: dict[str, list[dict[str, Any]]] = {k: [] for k in tab_keys}

    for tab_name in tab_keys:
        tab_recs = [r for r in records if r.get("tab") == tab_name]
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for r in tab_recs:
            by_pair.setdefault(r["pair_key"], []).append(r)

        tier_order = {"tier0_same_fem": 0, "tier1_normal_male": 1, "tier2_extreme_male": 2}
        sorted_pairs = sorted(by_pair.items(), key=lambda kv: (tier_order.get(kv[1][0]["tier"], 9), kv[0]))
        for pk, group in sorted_pairs:
            shuffled = list(group)
            rng.shuffle(shuffled)
            opts = []
            for idx, r in enumerate(shuffled):
                cid = hashlib.sha256(f"{tab_name}_{pk}_{r['system']}".encode()).hexdigest()[:10]
                dst = aud_dir / f"clip_{cid}.wav"
                shutil.copy2(r["wav_path"], dst)
                letter = chr(ord("A") + idx)
                m = r.get("metrics", {})
                cer_val = m.get("cer", float("nan"))
                cer_s = f"{cer_val * 100:.0f}%" if (isinstance(cer_val, (int, float)) and math.isfinite(cer_val)) else "—"
                opts.append({
                    "id": cid,
                    "letter": letter,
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
            tabs_data[tab_name].append({
                "pair_key": pk,
                "tier": first["tier"],
                "title": f"[{first['tier']}] {first['src_speaker']} -> {first['tgt_speaker']}",
                "text": first.get("gt_text", ""),
                "src_audio": src_url_by_key.get(pk, ""),
                "options": opts,
            })

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>voicepaw2 qgate_v2 — 3-Tab Grouped Blind Listening Test</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1060px; margin: 22px auto; padding: 0 16px; background: #0f1117; color: #e6edf3; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #9aa4b2; font-size: 14px; margin-bottom: 16px; }}
  .tabs {{ display: flex; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }}
  .tab-btn {{ background: #161b22; color: #c9d1d9; border: 1px solid #30363d; border-radius: 8px; padding: 10px 18px; cursor: pointer; font-weight: 700; font-size: 15px; }}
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
<h1>voicepaw2 qgate_v2 — Utterance-Grouped Blind Test</h1>
<div class="sub">Tier 1 uses <b>CSS10 professional Tokyo-standard male narration</b> + normal Genshin males. Clips are grouped by <b>identical source utterance</b> with shuffled blind letters (A/B/C/D/E) so you can compare instantly!</div>

<div class="tabs">
  <button class="tab-btn active" id="btn-prosody" onclick="switchTab('prosody')">Tab 1: Anime Prosody (0.0 vs 0.5 vs 1.0)</button>
  <button class="tab-btn" id="btn-encoders" onclick="switchTab('encoders')">Tab 2: 5-Encoder Shootout</button>
  <button class="tab-btn" id="btn-speed" onclick="switchTab('speed')">Tab 3: 8-Step vs 32-Step Speed</button>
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
const STORAGE_KEY = "voicepaw2_qgate_v2_ratings";
let currentTab = "prosody";
let ratings = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");

function switchTab(t) {{
  currentTab = t;
  for (const k of ["prosody", "encoders", "speed"]) {{
    document.getElementById("btn-" + k).classList.toggle("active", t === k);
  }}
  render();
}}

function allOptions() {{
  const out = [];
  for (const t of Object.keys(TABS)) {{
    for (const g of TABS[t]) {{
      for (const o of g.options) out.push({{...o, tab: t}});
    }}
  }}
  return out;
}}

function render() {{
  const el = document.getElementById("list");
  el.innerHTML = "";
  const groups = TABS[currentTab] || [];
  for (const g of groups) {{
    const card = document.createElement("div");
    card.className = "group";
    const srcHtml = g.src_audio ? `<div class="src-box"><span>ORIG SRC</span><audio controls preload="none" src="${{g.src_audio}}"></audio></div>` : "";
    let optsHtml = "";
    for (const o of g.options) {{
      const cur = ratings[o.id] || 0;
      optsHtml += `
        <div class="opt">
          <div class="letter">${{o.letter}}</div>
          <audio controls preload="none" src="${{o.audio}}"></audio>
          <div class="stars">
            ${{[1,2,3,4,5].map(v => `<button class="star ${{cur===v?'sel':''}}" onclick="rate('${{o.id}}',${{v}})">${{v}}</button>`).join("")}}
          </div>
          <div class="reveal">${{o.label}} &nbsp;|&nbsp; ${{o.stats}}</div>
        </div>`;
    }}
    card.innerHTML = `
      <div class="ghead">
        <div>
          <div class="gtitle">${{g.title}}</div>
          <div class="gtext">${{g.text}}</div>
        </div>
        ${{srcHtml}}
      </div>
      ${{optsHtml}}`;
    el.appendChild(card);
  }}
  updateProg();
}}

function rate(id, v) {{
  ratings[id] = v;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(ratings));
  render();
}}

function updateProg() {{
  const all = allOptions();
  const n = all.filter(o => ratings[o.id]).length;
  document.getElementById("prog").textContent = `Rated: ${{n}} / ${{all.length}} (Tab: ${{currentTab}})`;
}}

function buildSummaryText() {{
  const all = allOptions();
  let txt = "";
  for (const tab of ["prosody", "encoders", "speed"]) {{
    const bySys = {{}};
    const byTierSys = {{}};
    for (const o of all.filter(x => x.tab === tab)) {{
      const r = ratings[o.id];
      if (!r) continue;
      (bySys[o.system] = bySys[o.system] || []).push(r);
      (byTierSys[o.label] = byTierSys[o.label] || []).push(r);
    }}
    const rowsSys = Object.entries(bySys).map(([k, arr]) => [k, arr.reduce((a,b)=>a+b,0)/arr.length, arr.length]).sort((a,b)=>b[1]-a[1]);
    const rowsTier = Object.entries(byTierSys).map(([k, arr]) => [k, arr.reduce((a,b)=>a+b,0)/arr.length, arr.length]).sort((a,b)=>b[1]-a[1]);
    if (rowsSys.length) {{
      txt += `=== TAB: ${{tab.toUpperCase()}} (Overall by System) ===\\n`;
      for (const [k, avg, n] of rowsSys) txt += `${{avg.toFixed(2)}} / 5  (n=${{n}})  ${{k}}\\n`;
      txt += `--- By Tier ---\\n`;
      for (const [k, avg, n] of rowsTier) txt += `${{avg.toFixed(2)}} / 5  (n=${{n}})  ${{k}}\\n`;
      txt += "\\n";
    }}
  }}
  return txt || "No ratings yet.";
}}

function revealAll() {{
  document.body.classList.add("revealed");
  const s = document.getElementById("summary");
  s.textContent = buildSummaryText();
  s.style.display = "block";
}}

function copySummary() {{
  navigator.clipboard.writeText(buildSummaryText());
  alert("Leaderboard copied to clipboard!");
}}

function resetRatings() {{
  ratings = {{}};
  localStorage.removeItem(STORAGE_KEY);
  document.body.classList.remove("revealed");
  document.getElementById("summary").style.display = "none";
  render();
}}

render();
</script>
</body>
</html>
"""
    html_path = gal_dir / "qgate_v2_blind.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path


def stage_finalize(
    out_dir: Path,
    *,
    num_shards: int,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "qgate_v2",
    dry_run: bool = False,
) -> None:
    """Merge scored shards, write SUMMARY.md + results.json + 3-tab gallery, and push to HF."""
    all_records: list[dict[str, Any]] = []
    for rp in sorted(out_dir.glob("records_*.json")):
        all_records.extend(json.loads(rp.read_text(encoding="utf-8")))

    score_map: dict[str, dict[str, Any]] = {}
    for r in range(num_shards):
        sp = out_dir / f"scores_shard_{r}.json"
        if sp.exists():
            score_map.update(json.loads(sp.read_text(encoding="utf-8")))

    for rec in all_records:
        m = dict(score_map.get(rec["wav_path"], {}))
        m["rtf"] = float(rec.get("rtf", 0.0))
        rec["metrics"] = m

    corr_p = out_dir / "corr_stats.json"
    corr_stats = json.loads(corr_p.read_text(encoding="utf-8")) if corr_p.exists() else {"0.0": [], "0.5": [], "1.0": []}

    (out_dir / "results.json").write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path = build_grouped_blind_gallery(all_records, out_dir)

    lines = [
        "# voicepaw2 qgate_v2: Strong Anime Prosody + Clean-Generator 5-Encoder Shootout (CSS10 Tokyo Narration)",
        (
            f"- Prosody Verification (`f0_corr` vs source male): "
            f"`freedom=0.0`: **{np.mean(corr_stats['0.0']) if corr_stats['0.0'] else 0:.3f}** | "
            f"`freedom=0.5`: **{np.mean(corr_stats['0.5']) if corr_stats['0.5'] else 0:.3f}** | "
            f"`freedom=1.0`: **{np.mean(corr_stats['1.0']) if corr_stats['1.0'] else 0:.3f}**"
        ),
        "",
    ]

    for tab_title, tab_key in (
        ("## Tab 1: Anime Prosody Strength (0.0 Linear vs 0.5 Balanced vs 1.0 Full Native Anime)", "prosody"),
        ("## Tab 2: Clean-Generator 5-Encoder Shootout (32-step, Strong Anime F0)", "encoders"),
        ("## Tab 3: Fast Inference Speed Shootout (8-step vs 32-step)", "speed"),
        ("## Additional Objective Controls (Raw No-Prelift & 16-step)", "extra_obj"),
    ):
        lines.extend([
            tab_title,
            "| Tier | System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        by_ts: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for rec in all_records:
            if rec.get("tab") == tab_key:
                by_ts.setdefault((rec["tier"], rec["system"]), []).append(rec["metrics"])
        for (tier, sys_name), ms in sorted(by_ts.items()):
            def _avg(k: str, _ms: list[dict[str, Any]] = ms) -> float:
                vals = [float(x[k]) for x in _ms if isinstance(x.get(k), (int, float)) and math.isfinite(float(x[k]))]
                return float(np.mean(vals)) if vals else float("nan")

            cer_v = _avg("cer")
            cer_s = f"{cer_v * 100:.1f}%" if math.isfinite(cer_v) else "—"
            lines.append(
                f"| `{tier}` | `{sys_name}` | **{_avg('flat_1_4k'):.3f}** | {_avg('mel_dF'):.3f} | "
                f"{_avg('anti_male_margin'):.3f} | {_avg('sim_tgt'):.3f} | {_avg('sim_src'):.3f} | "
                f"{cer_s} | {_avg('conv_med_f0_hz'):.0f} ({_avg('f0_corr'):.2f}) | {_avg('rtf'):.3f} |"
            )
        lines.append("")

    summary_p = out_dir / "SUMMARY.md"
    summary_p.write_text("\n".join(lines), encoding="utf-8")
    logger.info("qgate_v2 FINALIZED! Summary -> %s | Gallery -> %s", summary_p, html_path)

    if hf_repo and not dry_run:
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)


def main() -> None:
    """Multi-GPU stage CLI entrypoint for qgate_v2."""
    torch.set_num_threads(1)
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["prep_data", "prep_shard", "prep_merge", "prosody", "extract", "train_one", "score_shard", "finalize"],
    )
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/qgate_ja"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/qgate_v2_out"))
    ap.add_argument("--shard-rank", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=5)
    ap.add_argument("--encoder", type=str, default="kotoba_whisper_v2_last")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--run-tag", type=str, default="")
    ap.add_argument("--f0-steps", type=int, default=10_000)
    ap.add_argument("--is-prosody-anchor", action="store_true")
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default="qgate_v2")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    hf_repo = None if args.dry_run else args.hf_repo

    if args.stage == "prep_data":
        stage_prep_data(args.data_dir, args.out_dir, dry_run=args.dry_run)
    elif args.stage == "prep_shard":
        stage_prep_shard(args.out_dir, shard_rank=args.shard_rank, num_shards=args.num_shards, dry_run=args.dry_run)
    elif args.stage == "prep_merge":
        stage_prep_merge(args.out_dir, num_shards=args.num_shards, dry_run=args.dry_run)
    elif args.stage == "prosody":
        stage_prosody(args.out_dir, f0_steps=args.f0_steps, hf_repo=hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    elif args.stage == "extract":
        stage_extract_encoder(args.out_dir, enc_name=args.encoder, dry_run=args.dry_run)
    elif args.stage == "train_one":
        stage_train_one(
            args.out_dir, enc_name=args.encoder, steps=args.steps,
            dim=args.dim, num_heads=args.num_heads, run_tag=args.run_tag,
            is_prosody_anchor=args.is_prosody_anchor, hf_repo=hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
    elif args.stage == "score_shard":
        stage_score_shard(args.out_dir, shard_rank=args.shard_rank, num_shards=args.num_shards, dry_run=args.dry_run)
    elif args.stage == "finalize":
        stage_finalize(args.out_dir, num_shards=args.num_shards, hf_repo=hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
