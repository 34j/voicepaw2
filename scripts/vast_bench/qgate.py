"""Clean Quality-Gate + Nonlinear Anime F0 Validation Experiment (`qgate_v1`).

Fixes all 3 bugs found in P3/P4:
1. Exact textbook Conditional Flow Matching: direct `v`-prediction (`v_target = x1 - (1-sigma)*x0`),
   per-bin 100-channel mel standardization, and 32-step Sway-Sampling Midpoint ODE integrated
   cleanly from `t = 0.0 -> 1.0` (ZERO `t=0.98` noise bug, ZERO `x1/(1-t)` blur/fuzz!).
2. U-ViT long skip connections (~65M `512x12`) + 50% F0 dropout + ZERO raw male HNR/creak
   conditioning so ONE model cleanly supports:
   - Mode A (`linear_f0`): Exact affine-shifted source F0 (Singing / Musical Instrument Mode)
   - Mode B (`f0_free`): F0 dropped out (Seed-VC Speech Mode — pure anime talking prosody!)
   - Mode C (`nonlinear_neural_f0`): Dedicated Flow-Matching Nonlinear Anime F0 Predictor
     conditioned on `(content, target_speaker, coarse 0.45s smoothed macro-trend + energy)`!
3. Honest 3-tier evaluation + optional pretrained Seed-VC SOTA ear yardstick:
   - Tier 0 (Sanity Gate): Held-out same-speaker female (`Furina -> Furina`, `Klee -> Klee`)
   - Tier 1 (Normal Realistic Japanese Males): JVNV (`M1`, `M2`) + `Childe`, `Tighnari`, `Kazuha`
   - Tier 2 (Extreme Boss Deep Males): `Dainsleif` (93 Hz), `Zhongli` (128 Hz)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchfcpe
from huggingface_hub import hf_hub_download
from torch import Tensor

from voicepaw2.data.genshin import prepare_genshin_dataset
from voicepaw2.dsp import map_pitch_to_target
from voicepaw2.models.blocks import AdaLNZeroMod, RMSNorm, SwiGLUFFN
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
from .orchestrator import self_destroy_vast_instance
from .phase3_4_vc import CrossAttention, RoPEAttention, SinusoidalEmb

logger = logging.getLogger("vast_bench.qgate")

TRAIN_FEMALES = [
    "Furina", "Klee", "Nahida", "Sigewinne", "Hu_Tao", "Barbara",
    "Diona", "Yoimiya", "Citlali", "Sayu", "Nilou", "Kamisato_Ayaka",
]
TRAIN_MALES = [
    "Neuvillette", "Kaeya", "Arataki_Itto", "Diluc", "Kaveh", "Cyno", "Albedo", "Xiao",
]
TIER1_GENSHIN_MALES = ["Childe", "Tighnari", "Kaedehara_Kazuha"]
TIER2_EXTREME_MALES = ["Dainsleif", "Zhongli"]
JVNV_MALE_FILES = [
    ("JVNV_M1", "M1/M1_happy_regular_01.wav", "やったー、ついに合格したよ！"),
    ("JVNV_M1", "M1/M1_surprise_regular_02.wav", "えっ、本当にそれ君が作ったの？"),
    ("JVNV_M2", "M2/M2_happy_regular_03.wav", "今日は天気が良くて気持ちがいいね。"),
    ("JVNV_M2", "M2/M2_sad_regular_01.wav", "もう二度と会えないなんて信じられないよ。"),
]


# ---------------------------------------------------------------------------
# 1. Exact Textbook SOTA U-ViT Conditional Flow Matching (Direct v-prediction)
# ---------------------------------------------------------------------------

def sway_time_schedule(steps: int, s: float = -1.0) -> list[float]:
    """F5-TTS / Seed-VC Sway Sampling schedule cleanly from exact 0.0 to exact 1.0."""
    u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
    t = u + s * (np.cos(0.5 * np.pi * u) - 1.0 + u)
    t[0] = 0.0
    t[-1] = 1.0
    return [float(x) for x in t]


def sample_sway_t(bsz: int, device: torch.device, s: float = -0.8) -> Tensor:
    u = torch.rand(bsz, device=device)
    t = u + s * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
    return t.clamp(0.0, 1.0)


class ConvBlock1d(nn.Module):
    def __init__(self, dim: int, k: int = 5) -> None:
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.pw2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        h = x.transpose(1, 2)
        h = F.glu(self.pw1(h), dim=1)
        h = self.pw2(F.silu(self.dw(h)))
        return h.transpose(1, 2)


class UViTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, *, use_skip: bool = False, use_cross: bool = False) -> None:
        super().__init__()
        self.skip_proj = nn.Linear(dim * 2, dim) if use_skip else None
        self.norm1 = RMSNorm(dim)
        self.attn = RoPEAttention(dim, num_heads=num_heads)
        self.conv = ConvBlock1d(dim, k=5)
        self.norm_cross = RMSNorm(dim) if use_cross else None
        self.cross = CrossAttention(dim, num_heads=num_heads) if use_cross else None
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, mult=8 / 3)
        self.adaln = AdaLNZeroMod(dim, dim)

    def forward(self, x: Tensor, c: Tensor, *, skip: Tensor | None = None, ref_kv: Tensor | None = None) -> Tensor:
        if self.skip_proj is not None and skip is not None:
            x = self.skip_proj(torch.cat([x, skip], dim=-1))
        sh1, sc1, g1, sh2, sc2, g2 = self.adaln(c)
        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        x = x + g1 * (self.attn(h1) + self.conv(h1))
        if self.cross is not None and self.norm_cross is not None and ref_kv is not None:
            x = self.cross(self.norm_cross(x), ref_kv)
        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        x = x + g2 * self.ffn(h2)
        return x


class CleanVFlowVC(nn.Module):
    """Textbook Direct-v Conditional Flow Matching U-ViT (~65M at 512x12) with 50% F0 dropout."""

    def __init__(
        self,
        num_speakers: int,
        content_dim: int,
        *,
        dim: int = 512,
        num_layers: int = 12,
        num_heads: int = 8,
        sigma_min: float = 1e-4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.sigma_min = sigma_min

        # Clean content bottleneck (128-d Tanh, strips residual speaker cues while keeping Japanese precision)
        self.c_norm = RMSNorm(content_dim)
        self.c_proj = nn.Sequential(
            nn.Conv1d(content_dim, 256, 1),
            nn.SiLU(),
            nn.Conv1d(256, 128, 1),
            nn.Tanh(),
            nn.Conv1d(128, dim, 3, padding=1),
        )

        # Clean swappable F0 + Energy conditioning (NO raw male HNR/creak!)
        self.f0_proj = nn.Sequential(nn.Conv1d(2, dim // 2, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))
        self.rms_proj = nn.Sequential(nn.Conv1d(1, dim // 4, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 4, dim, 1))

        # Speaker embedding + In-Context Target Reference Mel encoder
        self.spk_emb = nn.Embedding(num_speakers, 192)
        self.null_spk = nn.Parameter(torch.zeros(1, 192))
        self.spk_proj = nn.Linear(192, dim)
        self.ref_enc = nn.Sequential(
            nn.Conv1d(BIGVGAN_N_MELS, dim, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(dim, dim, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(dim, dim, 3, padding=1),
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
        use_f0: bool = True,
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
        if force_uncond or not use_f0:
            keep_f0 = torch.zeros(bsz, 1, 1, device=f0.device, dtype=f0.dtype)
        elif self.training:
            # 50% F0 dropout so ONE model masters BOTH F0-free talking AND F0-tracked singing!
            keep_f0 = (torch.rand(bsz, 1, 1, device=f0.device) >= 0.50).to(f0.dtype)
        else:
            keep_f0 = torch.ones(bsz, 1, 1, device=f0.device, dtype=f0.dtype)

        p_feat = self.f0_proj(torch.cat([log_f0 * keep_f0, uv * keep_f0], dim=1))
        # Smooth macro RMS (kernel=11 ~115ms) so fine male glottal ripple doesn't leak!
        rms_smooth = F.avg_pool1d(rms, kernel_size=11, stride=1, padding=5)
        e_feat = self.rms_proj(rms_smooth)

        spk = self.spk_emb(speaker_id)
        if force_uncond:
            spk = self.null_spk.expand(bsz, -1)
            ref_kv = self.null_ref.expand(bsz, -1, -1)
        else:
            if self.training:
                # 15% full CFG uncond dropout; additional 35% speaker-ID-only dropout so ref_mel carries timbre!
                uncond_m = (torch.rand(bsz, 1, device=spk.device) < 0.15)
                spk_drop = uncond_m | (torch.rand(bsz, 1, device=spk.device) < 0.35)
                spk = torch.where(spk_drop, self.null_spk.expand(bsz, -1), spk)
                if ref_mel_norm is not None:
                    rk = self.ref_enc(ref_mel_norm).transpose(1, 2)
                    ref_kv = torch.where(uncond_m.unsqueeze(-1), torch.zeros_like(rk), rk)
                else:
                    ref_kv = self.null_ref.expand(bsz, -1, -1)
            else:
                ref_kv = (
                    self.ref_enc(ref_mel_norm).transpose(1, 2)
                    if ref_mel_norm is not None
                    else self.null_ref.expand(bsz, -1, -1)
                )

        frame_cond = (c_feat + p_feat + e_feat).transpose(1, 2)  # (B, T, D)
        spk_cond = self.spk_proj(spk).unsqueeze(1).expand(bsz, t_len, self.dim)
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

    def training_loss(self, batch: dict[str, Tensor]) -> Tensor:
        x1 = batch["mel_norm"]  # Exact per-bin standardized (B, 100, T)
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
        use_f0: bool = True,
        steps: int = 32,
        cfg_scale: float = 1.5,
        seed: int = 42,
    ) -> Tensor:
        bsz, _, t_len = content.shape
        device = content.device
        fc_c, sc_c, rk_c = self._encode_cond(
            content=content, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=ref_mel_norm, use_f0=use_f0, force_uncond=False,
        )
        fc_u, sc_u, rk_u = self._encode_cond(
            content=content, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=None, use_f0=False, force_uncond=True,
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

        # Clean 2nd-order Midpoint ODE integration all the way to exact t = 1.0!
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v1 = _vel(x, t0)
            v2 = _vel(x + 0.5 * dt * v1, t0 + 0.5 * dt)
            x = x + dt * v2
        return x


# ---------------------------------------------------------------------------
# 2. Dedicated Nonlinear Anime F0 Flow-Matching Predictor (~6M)
# ---------------------------------------------------------------------------

def extract_coarse_f0_trend(f0: Tensor, uv: Tensor, log_mean: Tensor, log_std: Tensor) -> Tensor:
    """Extract ONLY macro pitch emphasis (~0.45s smoothed z-score), stripping male vocal fry/micro-cadence!"""
    # f0, uv: (B, 1, T)
    bsz, _, t_len = f0.shape
    voiced = (f0 > 1.0) & (uv > 0.5)
    z = torch.where(
        voiced,
        (torch.log(f0.clamp_min(1.0)) - log_mean.view(bsz, 1, 1)) / log_std.view(bsz, 1, 1).clamp_min(0.08),
        torch.zeros_like(f0),
    ).clamp(-3.0, 3.0)
    # 43-frame (~0.46s) box smoothing weighted by voicing!
    k = 43
    num = F.avg_pool1d(z * voiced.float(), kernel_size=k, stride=1, padding=k // 2)
    den = F.avg_pool1d(voiced.float(), kernel_size=k, stride=1, padding=k // 2).clamp_min(0.05)
    return (num / den).clamp(-2.5, 2.5)


class NeuralAnimeF0Predictor(nn.Module):
    """Flow-Matching Nonlinear F0 Predictor: (content, target_spk, coarse_trend, rms, uv) -> cute anime F0!"""

    def __init__(self, num_speakers: int, content_dim: int, dim: int = 256, num_layers: int = 6) -> None:
        super().__init__()
        self.c_norm = RMSNorm(content_dim)
        self.c_proj = nn.Sequential(
            nn.Conv1d(content_dim, 128, 1), nn.SiLU(), nn.Conv1d(128, dim, 3, padding=1)
        )
        self.aux_proj = nn.Sequential(nn.Conv1d(3, dim // 2, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))
        self.spk_emb = nn.Embedding(num_speakers, 128)
        self.null_spk = nn.Parameter(torch.zeros(1, 128))
        self.spk_proj = nn.Linear(128, dim)
        self.x_in = nn.Linear(1, dim)
        self.t_emb = SinusoidalEmb(dim)
        self.blocks = nn.ModuleList([UViTBlock(dim, num_heads=4) for _ in range(num_layers)])
        self.norm = RMSNorm(dim)
        self.out = nn.Linear(dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _cond(self, content: Tensor, coarse_z: Tensor, rms: Tensor, uv: Tensor, speaker_id: Tensor, force_uncond: bool = False) -> tuple[Tensor, Tensor]:
        bsz, _, t_len = content.shape
        c_f = self.c_proj(self.c_norm(content.transpose(1, 2)).transpose(1, 2))
        rms_s = F.avg_pool1d(rms, 11, stride=1, padding=5)
        if self.training:
            # 35% drop coarse_z so predictor learns native anime phrasing from content+speaker alone too!
            keep_cz = (torch.rand(bsz, 1, 1, device=content.device) >= 0.35).to(content.dtype)
            cz_in = coarse_z * keep_cz
        else:
            cz_in = coarse_z
        a_f = self.aux_proj(torch.cat([cz_in, rms_s, uv], dim=1))
        spk = self.null_spk.expand(bsz, -1) if force_uncond else self.spk_emb(speaker_id)
        if self.training and not force_uncond:
            keep_s = (torch.rand(bsz, 1, device=spk.device) >= 0.15).to(spk.dtype)
            spk = keep_s * spk + (1.0 - keep_s) * self.null_spk
        return (c_f + a_f).transpose(1, 2), self.spk_proj(spk).unsqueeze(1).expand(bsz, t_len, -1)

    def forward_v(self, x_t: Tensor, t: Tensor, fc: Tensor, sc: Tensor) -> Tensor:
        h = self.x_in(x_t.transpose(1, 2)) + fc
        c = sc + self.t_emb(t).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(self.norm(h)).transpose(1, 2)

    def training_loss(self, batch: dict[str, Tensor]) -> Tensor:
        # Predict normalized target log-F0 z-score on voiced frames (smoothly interpolated across unvoiced!)
        f0 = batch["f0"]
        uv = batch["uv"]
        lm = batch["f0_log_mean"]
        ls = batch["f0_log_std"]
        bsz, _, t_len = f0.shape
        voiced = (f0 > 1.0) & (uv > 0.5)
        x1 = torch.where(
            voiced,
            (torch.log(f0.clamp_min(1.0)) - lm.view(bsz, 1, 1)) / ls.view(bsz, 1, 1).clamp_min(0.08),
            torch.zeros_like(f0),
        ).clamp(-3.0, 3.0)
        coarse_z = extract_coarse_f0_trend(f0, uv, lm, ls)
        fc, sc = self._cond(batch["content"], coarse_z, batch["rms"], uv, batch["speaker_id"])
        t = sample_sway_t(bsz, f0.device, s=-0.5)
        x0 = torch.randn_like(x1)
        tv = t.view(bsz, 1, 1)
        x_t = (1.0 - tv) * x0 + tv * x1
        v_pred = self.forward_v(x_t, t, fc, sc)
        # Weight voiced frames 5x higher so pitch contour is razor-sharp!
        w = torch.where(voiced, torch.full_like(x1, 5.0), torch.full_like(x1, 0.25))
        return (w * (v_pred - (x1 - x0)).pow(2)).mean()

    @torch.inference_mode()
    def predict_f0_hz(
        self,
        *,
        content: Tensor,
        src_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        src_log_mean: Tensor,
        src_log_std: Tensor,
        tgt_speaker_id: Tensor,
        tgt_log_mean: Tensor,
        tgt_log_std: Tensor,
        steps: int = 16,
        cfg_scale: float = 1.6,
        seed: int = 42,
    ) -> Tensor:
        bsz, _, t_len = content.shape
        device = content.device
        coarse_z = extract_coarse_f0_trend(src_f0, uv, src_log_mean, src_log_std)
        fc_c, sc_c = self._cond(content, coarse_z, rms, uv, tgt_speaker_id, force_uncond=False)
        fc_u, sc_u = self._cond(content, torch.zeros_like(coarse_z), rms, uv, tgt_speaker_id, force_uncond=True)
        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((bsz, 1, t_len), device=device, generator=g, dtype=torch.float32)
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
        log_f0 = x.clamp(-2.5, 2.8) * tgt_log_std.view(bsz, 1, 1) + tgt_log_mean.view(bsz, 1, 1)
        f0_hz = torch.exp(log_f0).clamp(110.0, 950.0)
        return torch.where(uv > 0.5, f0_hz, torch.zeros_like(f0_hz))


# ---------------------------------------------------------------------------
# 3. Acoustic Band-Flatness Forensics (the metric that actually matched ears!)
# ---------------------------------------------------------------------------

def band_forensics(wav: np.ndarray, mel_ext: BigVGANMelSpectrogram) -> dict[str, float]:
    n_fft, hop = 1024, 256
    if len(wav) < n_fft + hop:
        return {"flat_1_4k": 0.5, "flat_4_10k": 0.5, "mel_dF": 0.0}
    frames = np.lib.stride_tricks.sliding_window_view(wav, n_fft)[::hop]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-8)
    act = rms_db > np.percentile(rms_db, 40)

    def _flat(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        s = spec[act][:, m]
        return float(np.median(np.exp(np.mean(np.log(s), axis=1)) / np.mean(s, axis=1)))

    mel = mel_ext(torch.from_numpy(wav).unsqueeze(0))[0].numpy()
    dF = float(np.mean(np.abs(mel[1:, :] - mel[:-1, :])))
    return {"flat_1_4k": _flat(1000, 4000), "flat_4_10k": _flat(4000, 10000), "mel_dF": dF}


# ---------------------------------------------------------------------------
# 4. External SOTA Ear Yardstick (Official Pretrained Seed-VC — Offline Only!)
# ---------------------------------------------------------------------------

def run_seedvc_yardstick(
    pairs: list[dict[str, Any]],
    out_wav_dir: Path,
    ref_wav_by_fem: dict[str, Path],
) -> dict[str, Path]:
    """Run pretrained Seed-VC v1 speech model strictly as an offline SOTA ear reference."""
    results: dict[str, Path] = {}
    repo_dir = Path("/workspace/seed_vc_ref")
    try:
        if not repo_dir.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/Plachtaa/seed-vc.git", str(repo_dir)],
                check=True, timeout=180,
            )
            subprocess.run(
                [
                    "uv", "pip", "install", "--python", "/workspace/.venv/bin/python",
                    "munch", "pyyaml", "descript-audio-codec", "torchaudio", "hf_transfer",
                ],
                check=False, timeout=240,
            )
        out_seed = out_wav_dir / "_seedvc_raw"
        out_seed.mkdir(parents=True, exist_ok=True)
        for p in pairs:
            if p["tier"] == "tier0_same_fem":
                continue
            ref_p = ref_wav_by_fem.get(p["tgt_speaker"])
            if ref_p is None:
                continue
            key = p["pair_key"]
            dst_wav = out_wav_dir / f"seedvc_ref__{key}.wav"
            if dst_wav.exists():
                results[key] = dst_wav
                continue
            sub_out = out_seed / key
            sub_out.mkdir(parents=True, exist_ok=True)
            cmd = [
                "/workspace/.venv/bin/python", str(repo_dir / "inference.py"),
                "--source", str(p["src_path"]),
                "--target", str(ref_p),
                "--output", str(sub_out),
                "--diffusion-steps", "30",
                "--length-adjust", "1.0",
                "--inference-cfg-rate", "0.7",
                "--f0-condition", "False",
            ]
            proc = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True, timeout=300, check=False)
            wavs = sorted(sub_out.glob("*.wav"))
            if proc.returncode == 0 and wavs:
                w, sr = sf.read(wavs[0], dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr != SR:
                    w = resample_audio(w, sr, SR)
                sf.write(dst_wav, np.clip(w, -0.99, 0.99), SR, subtype="PCM_16")
                results[key] = dst_wav
                logger.info("Seed-VC reference generated for %s", key)
            else:
                logger.warning("Seed-VC inference failed for %s (rc=%d): %s", key, proc.returncode, (proc.stderr or "")[-300:])
                break
    except Exception as exc:
        logger.warning("Seed-VC yardstick skipped (%s); continuing with our models.", exc)
    return results


# ---------------------------------------------------------------------------
# 5. Main Quality-Gate Experiment Runner
# ---------------------------------------------------------------------------

def run_qgate(
    data_dir: Path,
    out_dir: Path,
    *,
    steps: int = 25_000,
    f0_steps: int = 5_000,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "qgate_v1",
    run_seedvc: bool = True,
    dry_run: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")

    # --- 1) Prepare 25-speaker Genshin JA dataset (12 females + 8 seen males + 5 held-out Tier1/Tier2 males) ---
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
            max_workers=6,
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Explicitly move TIER1_GENSHIN_MALES out of train into unseen_val so they are 100% strictly unseen!
    held_names = set(TIER1_GENSHIN_MALES + TIER2_EXTREME_MALES)
    train_raw = [it for it in manifest.get("train", []) if it["speaker"] not in held_names]
    val_raw = [it for it in manifest.get("val", []) if it["speaker"] not in held_names]
    unseen_raw = list(manifest.get("unseen_val", [])) + [
        it for it in manifest.get("val", []) + manifest.get("train", [])
        if it["speaker"] in set(TIER1_GENSHIN_MALES)
    ]

    # Download real everyday Japanese male speech from JVNV (`M1`, `M2`) for Tier 1!
    jvnv_dir = out_dir / "jvnv_tier1"
    jvnv_dir.mkdir(parents=True, exist_ok=True)
    jvnv_items: list[dict[str, Any]] = []
    if not dry_run:
        for spk_tag, rel_f, txt in JVNV_MALE_FILES:
            try:
                src_p = Path(retry_hf(hf_hub_download, "litagin/jvnv_corpus_v1_no_nv", rel_f, repo_type="dataset"))
                w, sr = sf.read(src_p, dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                w = resample_audio(w, sr, SR)
                peak = float(np.max(np.abs(w)) + 1e-8)
                w = (w / peak) * 0.89
                dst_p = jvnv_dir / f"{Path(rel_f).name}"
                sf.write(dst_p, w, SR, subtype="PCM_16")
                jvnv_items.append({"speaker": spk_tag, "path": str(dst_p), "text": txt, "tier": "tier1_jvnv"})
            except Exception as exc:
                logger.warning("JVNV download %s failed (%s)", rel_f, exc)

    # --- 2) Cache features (BigVGAN mel, TorchFCPE F0, rms, kotoba-whisper-v2.0 + WORLD VTLP aug) ---
    cache_file = out_dir / ("qgate_cache_dry.pt" if dry_run else "qgate_cache.pt")
    if not cache_file.exists():
        logger.info("Caching BigVGAN mel, TorchFCPE F0, and Kotoba-Whisper-v2 features...")
        mel_ext = BigVGANMelSpectrogram().to(device)
        fcpe = torchfcpe.spawn_bundled_infer_model(device=str(device))
        enc_name = "beatrice_v4_ctc_probs" if dry_run else "kotoba_whisper_v2_last"
        enc = UnifiedEncoderAdapter(enc_name, device=device)

        spk_map = {s["name"]: s for s in manifest["speakers"]}
        rng = random.Random(42)

        def _extract_clip(wav_path: Path, *, do_aug: bool = False) -> dict[str, Any] | None:
            w, sr = sf.read(wav_path, dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != SR:
                w = resample_audio(w, sr, SR)
            if len(w) < HOP * 20:
                return None
            wt = torch.from_numpy(w).unsqueeze(0).to(device)
            with torch.no_grad():
                mel = mel_ext(wt)[0]  # (100, T)
                nf = mel.shape[-1]
                w16 = torch.from_numpy(resample_audio(w, SR, 16_000)).unsqueeze(0).unsqueeze(-1).to(device)
                f0 = fcpe.infer(
                    w16, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                    f0_min=55.0, f0_max=1000.0, interp_uv=False, output_interp_target_length=nf,
                ).squeeze(-1).cpu()  # (1, nf)
                uv = (f0 > 20.0).float()
                pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
                yp = F.pad(wt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
                fr = yp.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :nf, :]
                rms = (torch.log(fr.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)[0] + 4.0) / 2.0
            c = torch.from_numpy(enc.extract(w).T).half()  # (D, T_nat)
            c_aug = None
            if do_aug:
                w_a = world_formant_pitch_shift(w, SR, pitch_semitones=rng.uniform(-5.5, 5.5), formant_ratio=rng.uniform(0.84, 1.22))
                if rng.random() < 0.30:
                    w_a = add_mic_noise_reverb(w_a, SR, rng.uniform(24.0, 36.0), seed=rng.randint(1, 999999))
                c_aug = torch.from_numpy(enc.extract(w_a).T).half()
            return {
                "mel": mel.half().cpu(), "f0": f0.half().cpu(), "uv": uv.half().cpu(),
                "rms": rms.half().cpu(), "c": c, "c_aug": c_aug,
            }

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

        cached_items: list[dict[str, Any]] = []
        for split_name, raw_l in (("train", tr_list), ("val", va_list), ("unseen_val", un_list)):
            for idx, it in enumerate(raw_l):
                p = data_dir / it["path"]
                res = _extract_clip(p, do_aug=(split_name == "train" and (idx % 2 == 0)))
                if res is None:
                    continue
                smeta = spk_map[it["speaker"]]
                # Also pre-extract pre-lifted content for unseen males!
                c_prelift = None
                if split_name == "unseen_val":
                    w0, sr0 = sf.read(p, dtype="float32")
                    if sr0 != SR:
                        w0 = resample_audio(w0, sr0, SR)
                    wl = world_formant_pitch_shift(w0, SR, pitch_semitones=5.0, formant_ratio=1.16)
                    c_prelift = torch.from_numpy(enc.extract(wl).T).half()
                cached_items.append({
                    **res,
                    "c_prelift": c_prelift,
                    "split": split_name,
                    "speaker": it["speaker"],
                    "speaker_id": int(smeta["speaker_id"]),
                    "is_female": bool(smeta["gender"] == "female"),
                    "path": str(p),
                    "text": it.get("text", ""),
                    "f0_log_mean": float(smeta["f0_log_mean"]),
                    "f0_log_std": float(smeta["f0_log_std"]),
                })

        # Extract JVNV Tier-1 clips too
        for jit in jvnv_items:
            p = Path(jit["path"])
            res = _extract_clip(p, do_aug=False)
            if res is None:
                continue
            w0, _ = sf.read(p, dtype="float32")
            wl = world_formant_pitch_shift(w0, SR, pitch_semitones=5.0, formant_ratio=1.16)
            c_prelift = torch.from_numpy(enc.extract(wl).T).half()
            f0v = res["f0"].float()
            voiced_f0 = f0v[f0v > 20.0]
            lm = float(torch.log(voiced_f0).mean().item()) if len(voiced_f0) > 5 else math.log(125.0)
            ls = float(torch.log(voiced_f0).std().item()) if len(voiced_f0) > 5 else 0.22
            cached_items.append({
                **res,
                "c_prelift": c_prelift,
                "split": "jvnv_tier1",
                "speaker": jit["speaker"],
                "speaker_id": -1,
                "is_female": False,
                "path": str(p),
                "text": jit["text"],
                "f0_log_mean": lm,
                "f0_log_std": max(0.12, ls),
            })

        # Compute EXACT per-bin 100-channel mel mean & std on train split!
        mel_sum = torch.zeros(BIGVGAN_N_MELS, dtype=torch.float64)
        mel_sq = torch.zeros(BIGVGAN_N_MELS, dtype=torch.float64)
        n_fr = 0
        for it in cached_items:
            if it["split"] != "train":
                continue
            m = it["mel"].double()
            mel_sum += m.sum(dim=-1)
            mel_sq += (m * m).sum(dim=-1)
            n_fr += m.shape[-1]
        mel_mean = (mel_sum / max(1, n_fr)).float().view(BIGVGAN_N_MELS, 1)
        mel_std = torch.sqrt((mel_sq / max(1, n_fr) - mel_mean.view(-1).double().pow(2)).clamp_min(1e-4)).float().view(BIGVGAN_N_MELS, 1)

        c_dim = int(cached_items[0]["c"].shape[0])
        enc.close()
        del mel_ext, fcpe
        free_gpu()
        torch.save(
            {"speakers": manifest["speakers"], "items": cached_items, "mel_mean": mel_mean, "mel_std": mel_std, "content_dim": c_dim},
            cache_file,
        )
        logger.info("Cached %d clips (content_dim=%d) with exact 100-bin mel stats -> %s", len(cached_items), c_dim, cache_file)

    pack = torch.load(cache_file, weights_only=False)
    items = pack["items"]
    speakers = pack["speakers"]
    spk_by_name = {s["name"]: s for s in speakers}
    num_speakers = len(speakers)
    content_dim = int(pack["content_dim"])
    mel_mean = pack["mel_mean"].to(device)  # (100, 1)
    mel_std = pack["mel_std"].to(device)    # (100, 1)

    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    fem_tr = [i for i in train_idx if it["is_female"]]
    male_tr = [i for i in train_idx if not it["is_female"]]
    by_spk_train: dict[int, list[int]] = {}
    for i in train_idx:
        by_spk_train.setdefault(items[i]["speaker_id"], []).append(i)

    def _interp_c(c_nat: Tensor, nf: int) -> Tensor:
        c = F.interpolate(c_nat.float().unsqueeze(0), size=nf, mode="linear", align_corners=False)[0]
        return (c - c.mean(dim=-1, keepdim=True)) / c.std(dim=-1, keepdim=True).clamp_min(1e-4)

    def _sample_batch(bsz: int, seg: int, *, female_only: bool = False) -> dict[str, Tensor]:
        mels, f0s, uvs, rmss, cs, sids, refs, lms, lss = [], [], [], [], [], [], [], [], []
        for _ in range(bsz):
            if female_only and fem_tr:
                pool = fem_tr
            else:
                pool = fem_tr if (fem_tr and (not male_tr or random.random() < 0.78)) else male_tr
            idx = random.choice(pool)
            it = items[idx]
            mel = it["mel"].float()
            t_tot = mel.shape[-1]
            c_src = it["c_aug"] if (it["c_aug"] is not None and random.random() < 0.65) else it["c"]
            c_full = _interp_c(c_src, t_tot)
            if t_tot >= seg:
                st = random.randint(0, t_tot - seg)
                sl = slice(st, st + seg)
                mel_s, f0_s, uv_s, rms_s, c_s = mel[:, sl], it["f0"][:, sl].float(), it["uv"][:, sl].float(), it["rms"][:, sl].float(), c_full[:, sl]
            else:
                pad = seg - t_tot
                mel_s = F.pad(mel, (0, pad), value=-11.5)
                f0_s = F.pad(it["f0"].float(), (0, pad))
                uv_s = F.pad(it["uv"].float(), (0, pad))
                rms_s = F.pad(it["rms"].float(), (0, pad))
                c_s = F.pad(c_full, (0, pad))

            # Reference mel from a DIFFERENT utterance of the SAME speaker!
            r_idx = random.choice(by_spk_train.get(it["speaker_id"], [idx]))
            rm = items[r_idx]["mel"].float()
            r_len = seg
            if rm.shape[-1] >= r_len:
                rst = random.randint(0, rm.shape[-1] - r_len)
                rm = rm[:, rst : rst + r_len]
            else:
                rm = F.pad(rm, (0, r_len - rm.shape[-1]), value=-11.5)

            mels.append(mel_s)
            f0s.append(f0_s)
            uvs.append(uv_s)
            rmss.append(rms_s)
            cs.append(c_s)
            sids.append(it["speaker_id"])
            refs.append(rm)
            lms.append(it["f0_log_mean"])
            lss.append(it["f0_log_std"])

        mel_t = torch.stack(mels).to(device, non_blocking=True)
        ref_t = torch.stack(refs).to(device, non_blocking=True)
        return {
            "mel_norm": (mel_t - mel_mean.unsqueeze(0)) / mel_std.unsqueeze(0),
            "ref_mel_norm": (ref_t - mel_mean.unsqueeze(0)) / mel_std.unsqueeze(0),
            "f0": torch.stack(f0s).to(device, non_blocking=True),
            "uv": torch.stack(uvs).to(device, non_blocking=True),
            "rms": torch.stack(rmss).to(device, non_blocking=True),
            "content": torch.stack(cs).to(device, non_blocking=True),
            "speaker_id": torch.tensor(sids, dtype=torch.long, device=device),
            "f0_log_mean": torch.tensor(lms, dtype=torch.float32, device=device),
            "f0_log_std": torch.tensor(lss, dtype=torch.float32, device=device),
        }

    # --- 3) Train Dedicated Nonlinear Anime F0 Predictor (~3 min on 4090) ---
    f0_ckpt = out_dir / "anime_f0_pred.pt"
    f0_net = NeuralAnimeF0Predictor(num_speakers, content_dim, dim=256 if not dry_run else 64, num_layers=6 if not dry_run else 2).to(device)
    if f0_ckpt.exists() and not dry_run:
        f0_net.load_state_dict(torch.load(f0_ckpt, map_location=device, weights_only=True))
        logger.info("Restored Nonlinear Anime F0 Predictor from %s", f0_ckpt)
    else:
        n_f0_steps = 8 if dry_run else f0_steps
        opt_f = torch.optim.AdamW(f0_net.parameters(), lr=3e-4, weight_decay=0.01)
        f0_ema = copy.deepcopy(f0_net).eval()
        t0 = time.perf_counter()
        f0_net.train()
        for st in range(1, n_f0_steps + 1):
            batch = _sample_batch(4 if dry_run else 32, 64 if dry_run else 256, female_only=True)
            opt_f.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = f0_net.training_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(f0_net.parameters(), 1.0)
            opt_f.step()
            with torch.no_grad():
                for pe, pm in zip(f0_ema.parameters(), f0_net.parameters(), strict=True):
                    pe.lerp_(pm, 0.002)
            if st % max(1, n_f0_steps // 5) == 0:
                logger.info("[AnimeF0] step %d/%d | loss=%.4f | %.1f it/s", st, n_f0_steps, float(loss.item()), st / max(1e-3, time.perf_counter() - t0))
        f0_net = f0_ema.eval()
        if not dry_run:
            torch.save(f0_net.state_dict(), f0_ckpt)

    # --- 4) Train Clean Textbook 32-Step Direct-v Flow Matching Model (~65M 512x12, 25k steps) ---
    vc_ckpt = out_dir / "clean_vflow_vc.pt"
    vc_net = CleanVFlowVC(
        num_speakers, content_dim,
        dim=512 if not dry_run else 64,
        num_layers=12 if not dry_run else 4,
        num_heads=8 if not dry_run else 4,
    ).to(device)
    n_vc_params = sum(p.numel() for p in vc_net.parameters())
    logger.info("CleanVFlowVC params: %.2fM", n_vc_params / 1e6)

    if vc_ckpt.exists() and not dry_run:
        vc_net.load_state_dict(torch.load(vc_ckpt, map_location=device, weights_only=True))
        logger.info("Restored CleanVFlowVC from %s", vc_ckpt)
    else:
        n_vc_steps = 8 if dry_run else steps
        opt_v = torch.optim.AdamW(vc_net.parameters(), lr=3e-4, weight_decay=0.01, betas=(0.9, 0.98))
        vc_ema = copy.deepcopy(vc_net).eval()
        t0 = time.perf_counter()
        vc_net.train()
        for st in range(1, n_vc_steps + 1):
            warmup = min(1000, max(2, n_vc_steps // 10))
            lr_now = 3e-4 * (st / warmup) if st <= warmup else 3e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, n_vc_steps - warmup))))
            for pg in opt_v.param_groups:
                pg["lr"] = lr_now
            batch = _sample_batch(4 if dry_run else 32, 64 if dry_run else 224)
            opt_v.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = vc_net.training_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vc_net.parameters(), 1.0)
            opt_v.step()
            ema_d = 0.995 if st < 2000 else 0.999
            with torch.no_grad():
                for pe, pm in zip(vc_ema.parameters(), vc_net.parameters(), strict=True):
                    pe.lerp_(pm, 1.0 - ema_d)
            if st % max(1, n_vc_steps // 10) == 0:
                logger.info("[CleanVFlow] step %d/%d | v_mse=%.4f | %.1f it/s", st, n_vc_steps, float(loss.item()), st / max(1e-3, time.perf_counter() - t0))
        vc_net = vc_ema.eval()
        if not dry_run:
            torch.save(vc_net.state_dict(), vc_ckpt)

    # --- 5) Build Clean 3-Tier Evaluation Pairs ---
    val_by_spk: dict[str, list[int]] = {}
    unseen_by_spk: dict[str, list[int]] = {}
    jvnv_idx_list: list[int] = []
    for i, it in enumerate(items):
        if it["split"] == "val":
            val_by_spk.setdefault(it["speaker"], []).append(i)
        elif it["split"] == "unseen_val":
            unseen_by_spk.setdefault(it["speaker"], []).append(i)
        elif it["split"] == "jvnv_tier1":
            jvnv_idx_list.append(i)

    eval_pairs: list[dict[str, Any]] = []
    # Tier 0: Same-Speaker Held-Out Sanity Gate (Furina -> Furina, Klee -> Klee)
    for fem in ("Furina", "Klee"):
        for k_i, idx in enumerate(val_by_spk.get(fem, [])[:2]):
            eval_pairs.append({
                "tier": "tier0_same_fem", "pair_key": f"t0_{fem}_{k_i}",
                "src_idx": idx, "src_speaker": fem, "tgt_speaker": fem,
                "src_path": items[idx]["path"], "gt_text": items[idx]["text"],
            })
    # Tier 1A: JVNV Everyday Japanese Males -> Furina / Klee / Nahida / Sigewinne
    fem_cycle = ["Furina", "Klee", "Nahida", "Sigewinne"]
    for j_i, idx in enumerate(jvnv_idx_list[:4]):
        tgt = fem_cycle[j_i % len(fem_cycle)]
        if tgt in spk_by_name:
            eval_pairs.append({
                "tier": "tier1_normal_male", "pair_key": f"t1_jvnv_{j_i}_{items[idx]['speaker']}_to_{tgt}",
                "src_idx": idx, "src_speaker": items[idx]["speaker"], "tgt_speaker": tgt,
                "src_path": items[idx]["path"], "gt_text": items[idx]["text"],
            })
    # Tier 1B: Normal Mid-Register Genshin Males -> Furina / Klee / Nahida
    for m_i, m_name in enumerate(TIER1_GENSHIN_MALES):
        m_list = unseen_by_spk.get(m_name, [])
        if m_list:
            tgt = fem_cycle[m_i % len(fem_cycle)]
            if tgt in spk_by_name:
                idx = m_list[0]
                eval_pairs.append({
                    "tier": "tier1_normal_male", "pair_key": f"t1_genshin_{m_name}_to_{tgt}",
                    "src_idx": idx, "src_speaker": m_name, "tgt_speaker": tgt,
                    "src_path": items[idx]["path"], "gt_text": items[idx]["text"],
                })
    # Tier 2: Extreme Boss Deep Males (Dainsleif 93Hz, Zhongli 128Hz) -> Furina / Klee / Sigewinne
    for m_i, m_name in enumerate(TIER2_EXTREME_MALES):
        m_list = unseen_by_spk.get(m_name, [])
        for k_i, idx in enumerate(m_list[:2]):
            tgt = fem_cycle[(m_i * 2 + k_i) % len(fem_cycle)]
            if tgt in spk_by_name:
                eval_pairs.append({
                    "tier": "tier2_extreme_male", "pair_key": f"t2_{m_name}_{k_i}_to_{tgt}",
                    "src_idx": idx, "src_speaker": m_name, "tgt_speaker": tgt,
                    "src_path": items[idx]["path"], "gt_text": items[idx]["text"],
                })
    if dry_run:
        eval_pairs = eval_pairs[:2]

    # Pick 1 clean reference WAV & mel per target female
    ref_mel_by_fem: dict[str, Tensor] = {}
    ref_wav_by_fem: dict[str, Path] = {}
    for fem in fem_cycle:
        if fem not in spk_by_name:
            continue
        sid = int(spk_by_name[fem]["speaker_id"])
        pool = by_spk_train.get(sid, [])
        if pool:
            # Pick ~3.5s clean clip as reference
            best_i = min(pool[:30], key=lambda i: abs(items[i]["mel"].shape[-1] - 330))
            rm = items[best_i]["mel"].float().to(device)
            ref_mel_by_fem[fem] = ((rm[:, : min(rm.shape[-1], 320)] - mel_mean) / mel_std).unsqueeze(0)
            ref_wav_by_fem[fem] = Path(items[best_i]["path"])

    # --- 6) Synthesize All Modes (32-step Sway Midpoint t: 0 -> 1.0!) ---
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    vocoder = BigVGANv2Vocoder(use_pretrained=not dry_run).to(device).eval()
    mel_ext_cpu = BigVGANMelSpectrogram()

    modes = [
        ("modeA_linear_f0_singing", True, False, False),
        ("modeB_f0_free_talking", False, False, False),
        ("modeC_neural_anime_f0", True, True, False),
        ("modeC_neural_f0_prelift", True, True, True),
    ]
    if dry_run:
        modes = modes[:2]

    records: list[dict[str, Any]] = []
    vc_net.eval()
    f0_net.eval()

    # Also write Tier 0 BigVGAN-v2 GT reference & Orig GT for immediate ear comparison!
    for p in eval_pairs:
        src_it = items[p["src_idx"]]
        if p["tier"] == "tier0_same_fem":
            sw, sr0 = sf.read(p["src_path"], dtype="float32")
            if sr0 != SR:
                sw = resample_audio(sw, sr0, SR)
            gt_p = wav_dir / f"orig_gt__{p['pair_key']}.wav"
            sf.write(gt_p, np.clip(sw, -0.99, 0.99), SR, subtype="PCM_16")
            records.append({**p, "system": "orig_gt", "wav_path": str(gt_p)})
            with torch.inference_mode():
                bv_w = vocoder(src_it["mel"].float().unsqueeze(0).to(device)).squeeze().cpu().numpy()
            bv_p = wav_dir / f"bigvgan_gt__{p['pair_key']}.wav"
            sf.write(bv_p, np.clip(bv_w, -0.99, 0.99), SR, subtype="PCM_16")
            records.append({**p, "system": "bigvgan_gt", "wav_path": str(bv_p)})

        tgt_meta = spk_by_name[p["tgt_speaker"]]
        tgt_sid = int(tgt_meta["speaker_id"])
        nf = src_it["mel"].shape[-1]
        src_f0 = src_it["f0"].float().unsqueeze(0).to(device)
        src_uv = src_it["uv"].float().unsqueeze(0).to(device)
        src_rms = src_it["rms"].float().unsqueeze(0).to(device)
        src_lm = torch.tensor([src_it["f0_log_mean"]], device=device)
        src_ls = torch.tensor([src_it["f0_log_std"]], device=device)
        tgt_lm = torch.tensor([float(tgt_meta["f0_log_mean"])], device=device)
        tgt_ls = torch.tensor([float(tgt_meta["f0_log_std"])], device=device)
        tgt_sid_t = torch.tensor([tgt_sid], dtype=torch.long, device=device)

        for sys_name, use_f0, use_neural_f0, use_prelift in modes:
            if p["tier"] == "tier0_same_fem" and use_prelift:
                continue
            c_nat = src_it["c_prelift"] if (use_prelift and src_it["c_prelift"] is not None) else src_it["c"]
            c_in = _interp_c(c_nat, nf).unsqueeze(0).to(device)

            if p["tier"] == "tier0_same_fem":
                f0_use = src_f0
            elif use_neural_f0:
                f0_use = f0_net.predict_f0_hz(
                    content=c_in, src_f0=src_f0, uv=src_uv, rms=src_rms,
                    src_log_mean=src_lm, src_log_std=src_ls,
                    tgt_speaker_id=tgt_sid_t, tgt_log_mean=tgt_lm, tgt_log_std=tgt_ls,
                    steps=16, cfg_scale=1.6, seed=42,
                )
            else:
                f0_use, _ = map_pitch_to_target(
                    src_f0, src_uv, src_log_mean=src_lm, src_log_std=src_ls, tgt_log_mean=tgt_lm, tgt_log_std=tgt_ls
                )

            mel_n = vc_net.sample_mel_norm(
                content=c_in, f0=f0_use, uv=src_uv, rms=src_rms,
                speaker_id=tgt_sid_t, ref_mel_norm=ref_mel_by_fem.get(p["tgt_speaker"]),
                use_f0=use_f0, steps=4 if dry_run else 32, cfg_scale=1.5, seed=42,
            )
            mel_denorm = (mel_n * mel_std.unsqueeze(0) + mel_mean.unsqueeze(0)).clamp(-11.52, 2.0)
            with torch.inference_mode():
                wav_out = vocoder(mel_denorm).squeeze().cpu().numpy().astype(np.float32)
            out_p = wav_dir / f"{sys_name}__{p['pair_key']}.wav"
            sf.write(out_p, np.clip(wav_out, -0.99, 0.99), SR, subtype="PCM_16")
            records.append({**p, "system": sys_name, "wav_path": str(out_p)})

    del vc_net, f0_net, vocoder
    free_gpu()

    # Optional Seed-VC SOTA ear yardstick on Tier 1 & Tier 2!
    if run_seedvc and not dry_run:
        seed_map = run_seedvc_yardstick(eval_pairs, wav_dir, ref_wav_by_fem)
        for p in eval_pairs:
            if p["pair_key"] in seed_map:
                records.append({**p, "system": "seedvc_sota_ref", "wav_path": str(seed_map[p["pair_key"]])})

    # --- 7) Score All Records (4 Judges + Band Flatness + Mel dF!) ---
    if not dry_run:
        judges = FourJudgeEvaluator(device=device)
        for fem in fem_cycle:
            if fem not in spk_by_name:
                continue
            sid = int(spk_by_name[fem]["speaker_id"])
            judges.register_target_speaker(fem, [Path(items[i]["path"]) for i in by_spk_train.get(sid, [])[:12]])
        for r in records:
            sw, sr0 = sf.read(r["src_path"], dtype="float32")
            if sr0 != SR:
                sw = resample_audio(sw, sr0, SR)
            cw, _ = sf.read(r["wav_path"], dtype="float32")
            sc = judges.evaluate_pair(src_wav_24k=sw, conv_wav_24k=cw, target_speaker=r["tgt_speaker"], gt_text=r["gt_text"])
            bf = band_forensics(cw, mel_ext_cpu)
            r["metrics"] = {**sc, **bf}
        judges.unload_gpu_judges()
    else:
        for r in records:
            cw, _ = sf.read(r["wav_path"], dtype="float32")
            r["metrics"] = {**band_forensics(cw, mel_ext_cpu), "vc_score": 0.0}

    # --- 8) Build Summary Table + Focused Randomized Blind Test HTML ---
    by_tier_sys: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        by_tier_sys.setdefault((r["tier"], r["system"]), []).append(r["metrics"])

    md = [
        "# voicepaw2 Quality-Gate + Nonlinear Anime F0 Validation (`qgate_v1`)",
        f"- Model: Clean Textbook 32-step Direct-v U-ViT CFM (`{n_vc_params/1e6:.1f}M`, 100-bin per-channel mel norm, `t: 0.0 -> 1.0` exact, `kotoba-whisper-v2.0` + `TorchFCPE` + `BigVGAN-v2 24k`)",
        "",
        "| Tier | System | flat 1-4k ↓ | flat 4-10k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | DNSMOS (Bak) | F0r |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _avg(lst: list[dict[str, Any]], k: str) -> float:
        vals = [x[k] for x in lst if isinstance(x.get(k), (int, float)) and np.isfinite(x[k])]
        return float(np.mean(vals)) if vals else float("nan")
    def _f(v: float, d: int = 3, pct: bool = False) -> str:
        if not np.isfinite(v):
            return "—"
        return f"{v*100:.1f}%" if pct else f"{v:.{d}f}"

    for (tier, sys_n) in sorted(by_tier_sys):
        ms = by_tier_sys[(tier, sys_n)]
        md.append(
            f"| `{tier}` | `{sys_n}` | **{_f(_avg(ms, 'flat_1_4k'))}** | {_f(_avg(ms, 'flat_4_10k'))} | "
            f"{_f(_avg(ms, 'mel_dF'))} | {_f(_avg(ms, 'anti_male_margin'))} | {_f(_avg(ms, 'sim_tgt'))} | "
            f"{_f(_avg(ms, 'sim_src'))} | {_f(_avg(ms, 'cer'), pct=True)} | "
            f"{_f(_avg(ms, 'dnsmos_ovr'), 2)} ({_f(_avg(ms, 'dnsmos_bak'), 2)}) | {_f(_avg(ms, 'f0_corr'), 2)} |"
        )
    summary_p = out_dir / "SUMMARY.md"
    summary_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build compact randomized blind test HTML!
    gal_dir = out_dir / "gallery"
    gal_aud = gal_dir / "audio"
    gal_aud.mkdir(parents=True, exist_ok=True)
    blind_items: list[dict[str, Any]] = []
    copied_src: dict[str, str] = {}
    for r in records:
        sk = f"src_{r['pair_key']}.wav"
        if sk not in copied_src and Path(r["src_path"]).exists():
            shutil.copy2(r["src_path"], gal_aud / sk)
            copied_src[sk] = f"audio/{sk}"
        tok = hashlib.sha256(f"{r['pair_key']}|{r['system']}|qg1".encode()).hexdigest()[:10]
        dst_n = f"clip_{tok}.wav"
        shutil.copy2(r["wav_path"], gal_aud / dst_n)
        blind_items.append({
            "id": tok,
            "tier": r["tier"],
            "group": f"[{r['tier']}] {r['src_speaker']} -> {r['tgt_speaker']} ({r['pair_key']})",
            "gt_text": r["gt_text"],
            "src_audio": copied_src.get(sk, ""),
            "audio": f"audio/{dst_n}",
            "label": r["system"],
            "metrics": r["metrics"],
        })
    random.Random(2026).shuffle(blind_items)
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><title>voicepaw2 Quality-Gate Blind Test</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;background:#11141a;color:#e8ecf1}}
.controls{{display:flex;gap:12px;flex-wrap:wrap;position:sticky;top:0;background:#11141a;padding:12px 0;border-bottom:1px solid #2b3240;z-index:10}}
button{{background:#2b6cb0;color:#fff;border:0;padding:8px 14px;border-radius:6px;cursor:pointer;font-weight:600}}
button.sec{{background:#2d3748}}
.group{{background:#1a202c;border:1px solid #2d3748;border-radius:10px;padding:16px;margin-bottom:20px}}
.card{{display:grid;grid-template-columns:140px 1fr 200px;gap:12px;align-items:center;padding:10px;border-top:1px solid #2d3748}}
audio{{width:100%;height:36px}} .reveal{{display:none;font-size:12px;color:#90cdf4}} .revealed .reveal{{display:block}}
pre{{background:#0d1016;padding:14px;border-radius:8px;white-space:pre-wrap}} .meta{{font-size:13px;color:#a0aec0;margin-bottom:8px}}
</style></head><body>
<h1>voicepaw2 Quality-Gate & Nonlinear Pitch Blind Test</h1>
<div class="controls">
  <select id="tf"><option value="all">All Tiers</option><option value="tier0_same_fem">Tier 0 (Same-Speaker Female Sanity Gate)</option><option value="tier1_normal_male">Tier 1 (Normal JVNV / Genshin Males)</option><option value="tier2_extreme_male">Tier 2 (Extreme Deep Males)</option></select>
  <button onclick="showBoard()">Leaderboard</button>
  <button class="sec" onclick="REVEALED=!REVEALED;render()">Toggle Reveal</button>
  <button class="sec" onclick="navigator.clipboard?.writeText(boardTxt());showBoard()">Copy Ratings</button>
</div>
<div id="board"></div><div id="app"></div>
<script>
const ITEMS={json.dumps(blind_items, ensure_ascii=False)};
const R=JSON.parse(localStorage.getItem('vp2_qgate_v1')||'{{}}'); let REVEALED=false;
function setR(id,v){{R[id]=Number(v);localStorage.setItem('vp2_qgate_v1',JSON.stringify(R));document.getElementById('v_'+id).textContent=v;}}
function render(){{
  const tf=document.getElementById('tf').value, app=document.getElementById('app');
  app.className=REVEALED?'revealed':''; app.innerHTML='';
  const gs={{}}; for(const it of ITEMS) if(tf==='all'||it.tier===tf) (gs[it.group]||=[]).push(it);
  for(const [gn,list] of Object.entries(gs)){{
    const d=document.createElement('div'); d.className='group'; const r0=list[0];
    d.innerHTML=`<h2>${{gn}}</h2><div class="meta">GT: ${{r0.gt_text||''}}</div>${{r0.src_audio?`<div class="meta">Source: <audio controls preload="none" src="${{r0.src_audio}}"></audio></div>`:''}}`;
    list.forEach((it,i)=>{{
      const cur=R[it.id]??3, m=it.metrics||{{}};
      const ms=`flat1-4k=${{(m.flat_1_4k??0).toFixed(3)}} dF=${{(m.mel_dF??0).toFixed(2)}} cer=${{((m.cer??0)*100).toFixed(0)}}% anti=${{(m.anti_male_margin??0).toFixed(2)}}`;
      const c=document.createElement('div'); c.className='card';
      c.innerHTML=`<div><strong>Sample #${{i+1}}</strong><div class="reveal">${{it.label}}<br/>${{ms}}</div></div><div><audio controls preload="none" src="${{it.audio}}"></audio></div><div><input type="range" min="1" max="5" step="0.5" value="${{cur}}" oninput="setR('${{it.id}}',this.value)"/> <span id="v_${{it.id}}">${{cur}}</span>/5</div>`;
      d.appendChild(c);
    }}); app.appendChild(d);
  }}
}}
function boardTxt(){{
  const by={{}}; for(const it of ITEMS) if(R[it.id]!==undefined) (by[it.tier+' | '+it.label]||=[]).push(R[it.id]);
  const rows=Object.entries(by).map(([k,v])=>({{k,n:v.length,a:v.reduce((x,y)=>x+y,0)/v.length}})).sort((x,y)=>y.a-x.a);
  return '=== Quality-Gate Blind Ratings ===\\n'+rows.map(r=>`${{r.a.toFixed(2)}} / 5  (n=${{r.n}})  ${{r.k}}`).join('\\n');
}}
function showBoard(){{document.getElementById('board').innerHTML='<pre>'+boardTxt()+'</pre>';}}
document.getElementById('tf').addEventListener('change',render); render();
</script></body></html>"""
    (gal_dir / "qgate_blind.html").write_text(html_doc, encoding="utf-8")

    if hf_repo and not dry_run:
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        hf_push_folder(gal_dir, f"{hf_prefix}/gallery", repo_id=hf_repo)
    logger.info("QGATE COMPLETE!\n%s", summary_p.read_text(encoding="utf-8"))


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=25_000)
    ap.add_argument("--f0-steps", type=int, default=5_000)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default="qgate_v1")
    ap.add_argument("--no-seedvc", action="store_true")
    ap.add_argument("--auto-destroy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    try:
        run_qgate(
            args.data_dir, args.out_dir, steps=args.steps, f0_steps=args.f0_steps,
            hf_repo=None if args.dry_run else args.hf_repo, hf_prefix=args.hf_prefix,
            run_seedvc=not args.no_seedvc, dry_run=args.dry_run,
        )
    finally:
        if args.auto_destroy and not args.dry_run:
            time.sleep(5.0)
            self_destroy_vast_instance()


if __name__ == "__main__":
    main()
