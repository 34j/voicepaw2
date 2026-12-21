"""Phase 3 & 4: Controlled Downstream Mini-VC Shootout & Unified Swappability Ablations.

Runs a single isolated trial (`--trial <name>`), caches shared prosody + per-encoder features,
trains a clean modular Flow-Matching / Shortcut / MeanFlow VC model, evaluates on 16 strictly
unseen deep-male -> cute-anime-female pairs with all 4 permissive judges (Kotoba-Whisper CER,
WeSpeaker CAM++ Anti-Manliness Margin, UTMOS22, DNSMOS, SwiftF0 expr, HF hiss), saves WAVs,
and pushes results immediately to Hugging Face Hub for crash-proof durability.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from voicepaw2.config import AudioConfig
from voicepaw2.dsp import InstrumentFeatureExtractor, SwiftF0Extractor, map_pitch_to_target
from voicepaw2.models.blocks import AdaLNZeroMod, DoubleSwishFFN, RMSNorm
from voicepaw2.vocoder import (
    BIGVGAN_HOP,
    BIGVGAN_N_FFT,
    BIGVGAN_N_MELS,
    BIGVGAN_WIN,
    BigVGANMelSpectrogram,
    BigVGANv2Vocoder,
    denormalize_mel,
    normalize_mel,
)

from .common import (
    HOP,
    SR,
    FourJudgeEvaluator,
    add_mic_noise_reverb,
    free_gpu,
    hf_push_folder,
    resample_audio,
    setup_logging,
    world_formant_pitch_shift,
)
from .encoders import UnifiedEncoderAdapter

logger = logging.getLogger("vast_bench.vc")

FEMALE_TARGETS = ["Furina", "Klee", "Nahida", "Sigewinne"]
UNSEEN_MALES = ["Dainsleif", "Alhaitham", "Wriothesley", "Zhongli"]


@dataclass
class TrialSpec:
    name: str
    phase: str  # "phase3" or "phase4"
    encoder: str
    description: str
    steps: int = 6000
    batch_size: int = 32
    segment_frames: int = 192
    model_dim: int = 384
    num_layers: int = 8
    num_heads: int = 8
    lr: float = 3e-4
    objective: str = "rf"  # "rf" | "shortcut" | "meanflow"
    dynamic_chunk: bool = False
    in_context_ref: bool = False
    anti_male_mode: bool = False
    multi_encoder_student: bool = False
    layer_drop: float = 0.0
    f0_backend: str = "swiftf0"  # "swiftf0" | "torchfcpe"
    seed: int = 42


# ---------------------------------------------------------------------------
# Modular Swappable Backbone (Dynamic Chunk Attention + Dynamic Masked Conv)
# ---------------------------------------------------------------------------

def build_dynamic_chunk_mask(
    t_len: int, chunk_size: int | None, device: torch.device
) -> Tensor | None:
    """Boolean attention mask (T, T) where True = ALLOWED (DualVC 2 dynamic chunk)."""
    if chunk_size is None or chunk_size >= t_len:
        return None
    idx = torch.arange(t_len, device=device)
    q_chunk = idx // chunk_size
    k_chunk = idx // chunk_size
    # Each frame attends to all past chunks + all frames within its own active chunk
    # (Optional left context window capped at 128 frames for streaming O(1) KV cache!)
    allowed = (k_chunk[:, None].T <= q_chunk[:, None]) & ((idx[:, None] - idx[None, :]) <= 128)
    return allowed


class CausalOrDynamicConv1d(nn.Module):
    """Depthwise Conv1d supporting both full-context symmetric and causal/chunk streaming."""

    def __init__(self, dim: int, kernel_size: int = 7) -> None:
        super().__init__()
        self.k = kernel_size
        self.dw = nn.Conv1d(dim, dim, kernel_size, groups=dim, padding=0)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.pw2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x: Tensor, *, causal: bool = False) -> Tensor:
        # x: (B, T, D)
        h = x.transpose(1, 2)
        h = F.glu(self.pw1(h), dim=1)
        if causal:
            h = F.pad(h, (self.k - 1, 0))
        else:
            pad_l = (self.k - 1) // 2
            pad_r = self.k - 1 - pad_l
            h = F.pad(h, (pad_l, pad_r))
        h = F.silu(self.dw(h))
        h = self.pw2(h)
        return h.transpose(1, 2)


class RoPEAttention(nn.Module):
    """Multi-head RoPE attention with optional DualVC-2 dynamic chunk mask."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    @staticmethod
    def _apply_rope(x: Tensor) -> Tensor:
        bsz, nh, t_len, hd = x.shape
        half = hd // 2
        pos = torch.arange(t_len, device=x.device, dtype=torch.float32)
        inv = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
        ang = pos[:, None] * inv[None, :]
        c = torch.cos(ang)[None, None, :, :].to(x.dtype)
        s = torch.sin(ang)[None, None, :, :].to(x.dtype)
        x1, x2 = x[..., :half], x[..., half : half * 2]
        out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
        if hd > half * 2:
            out = torch.cat([out, x[..., half * 2 :]], dim=-1)
        return out

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        bsz, t_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, t_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self._apply_rope(q.transpose(1, 2))
        k = self._apply_rope(k.transpose(1, 2))
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(bsz, t_len, dim))


class CrossAttention(nn.Module):
    """In-context target reference mel cross-attention for zero-shot/few-shot timbre."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor, ref: Tensor) -> Tensor:
        bsz, t_len, dim = x.shape
        r_len = ref.shape[1]
        q = self.q_proj(x).view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(ref).view(bsz, r_len, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = self.out_proj(out.transpose(1, 2).reshape(bsz, t_len, dim))
        return x + torch.tanh(self.gate) * out


class SwappableBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, *, use_cross_attn: bool = False) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = RoPEAttention(dim, num_heads=num_heads)
        self.conv = CausalOrDynamicConv1d(dim, kernel_size=7)
        self.norm_cross = RMSNorm(dim) if use_cross_attn else None
        self.cross_attn = CrossAttention(dim, num_heads=num_heads) if use_cross_attn else None
        self.norm2 = RMSNorm(dim)
        self.ffn = DoubleSwishFFN(dim, mult=3.0)
        self.adaln = AdaLNZeroMod(dim, dim)

    def forward(
        self,
        x: Tensor,
        c: Tensor,
        *,
        attn_mask: Tensor | None = None,
        causal_conv: bool = False,
        ref_kv: Tensor | None = None,
    ) -> Tensor:
        sh1, sc1, g1, sh2, sc2, g2 = self.adaln(c)
        h1_in = self.norm1(x) * (1.0 + sc1) + sh1
        x = x + g1 * (self.attn(h1_in, attn_mask=attn_mask) + self.conv(h1_in, causal=causal_conv))
        if self.cross_attn is not None and self.norm_cross is not None and ref_kv is not None:
            x = self.cross_attn(self.norm_cross(x), ref_kv)
        h2_in = self.norm2(x) * (1.0 + sc2) + sh2
        x = x + g2 * self.ffn(h2_in)
        return x


class CausalConvNeXtStudent(nn.Module):
    """Tiny ~3.5M strictly causal streaming content encoder distilled online from Teacher."""

    def __init__(self, in_mels: int = 100, hid_dim: int = 256, out_dim: int = 64, layers: int = 6) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_mels, hid_dim, kernel_size=1)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "dw": nn.Conv1d(hid_dim, hid_dim, kernel_size=5, groups=hid_dim),
                "norm": RMSNorm(hid_dim),
                "pw1": nn.Linear(hid_dim, hid_dim * 2),
                "pw2": nn.Linear(hid_dim * 2, hid_dim),
            })
            for _ in range(layers)
        ])
        self.head = nn.Sequential(nn.Conv1d(hid_dim, out_dim, 1), nn.Tanh())

    def forward(self, mel_norm: Tensor) -> Tensor:
        # mel_norm: (B, 100, T) -> (B, out_dim, T) strictly causal!
        h = self.stem(mel_norm)
        for blk in self.blocks:
            res = h
            h = blk["dw"](F.pad(h, (4, 0)))
            ht = blk["norm"](h.transpose(1, 2))
            ht = blk["pw2"](F.gelu(blk["pw1"](ht)))
            h = res + ht.transpose(1, 2)
        return self.head(h)


class SinusoidalEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: Tensor) -> Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1).to(self.mlp[0].weight.dtype)
        return self.mlp(emb)


class SwappableFlowVC(nn.Module):
    """Unified Swappable VC supporting RF / Shortcut / MeanFlow, Dynamic Chunk, In-Context, Causal Student."""

    def __init__(self, spec: TrialSpec, num_speakers: int, content_dim: int) -> None:
        super().__init__()
        self.spec = spec
        dim = spec.model_dim
        self.content_dim = content_dim
        self.bn_dim = 64

        # Content bottleneck (shared canonical space for Teacher AND optional Causal Student!)
        self.content_norm = RMSNorm(content_dim)
        self.content_bn = nn.Sequential(
            nn.Conv1d(content_dim, 192, 1),
            nn.SiLU(),
            nn.Conv1d(192, self.bn_dim, 1),
            nn.Tanh(),
        )
        self.content_out = nn.Conv1d(self.bn_dim, dim, 3, padding=0)

        self.causal_student = (
            CausalConvNeXtStudent(in_mels=BIGVGAN_N_MELS, hid_dim=256, out_dim=self.bn_dim, layers=6)
            if spec.multi_encoder_student
            else None
        )

        # Orthogonal Prosody buses (pitch + expression)
        self.pitch_proj = nn.Sequential(nn.Conv1d(2, dim // 2, 1), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))
        self.expr_proj = nn.Sequential(nn.Conv1d(3, dim // 2, 1), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))

        # Speaker embedding + F0-aware timbre adaptor
        spk_dim = 128
        self.spk_emb = nn.Embedding(num_speakers, spk_dim)
        self.null_spk = nn.Parameter(torch.zeros(1, spk_dim))
        self.spk_proj = nn.Linear(spk_dim, dim)
        self.f0_timbre = nn.Sequential(
            nn.Conv1d(spk_dim + 4, dim, 1), nn.SiLU(), nn.Conv1d(dim, dim, 1)
        )
        self.f0_timbre_alpha = nn.Parameter(torch.tensor(0.25))

        # Optional In-Context Target Reference Mel Encoder (Zero-Shot / Few-Shot!)
        if spec.in_context_ref:
            self.ref_enc = nn.Sequential(
                nn.Conv1d(BIGVGAN_N_MELS, dim, kernel_size=5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv1d(dim, dim, kernel_size=5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            )
            self.null_ref = nn.Parameter(torch.zeros(1, 8, dim))
        else:
            self.ref_enc = None
            self.null_ref = None

        # Auxiliary base mel predictor (warmup anchor)
        self.base_head = nn.Sequential(
            nn.Conv1d(dim * 2, dim, 1), nn.SiLU(), nn.Conv1d(dim, BIGVGAN_N_MELS, 1)
        )

        # Flow backbone
        self.x_in = nn.Linear(BIGVGAN_N_MELS, dim)
        self.t_emb = SinusoidalEmb(dim)
        self.d_emb = SinusoidalEmb(dim)
        self.blocks = nn.ModuleList([
            SwappableBlock(dim, spec.num_heads, use_cross_attn=(spec.in_context_ref and (i % 2 == 1)))
            for i in range(spec.num_layers)
        ])
        self.final_norm = RMSNorm(dim)
        self.out_proj = nn.Linear(dim, BIGVGAN_N_MELS)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def encode_conditions(
        self,
        *,
        content: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
        ref_mel_norm: Tensor | None = None,
        src_mel_norm: Tensor | None = None,
        use_student: bool = False,
        force_uncond: bool = False,
        causal: bool = False,
        pitch_adherence: float = 1.0,
        breathiness_adherence: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
        bsz, _, t_len = content.shape
        c_norm = self.content_norm(content.transpose(1, 2)).transpose(1, 2)
        bn_teacher = self.content_bn(c_norm)

        distill_loss: Tensor | None = None
        if self.causal_student is not None and src_mel_norm is not None:
            bn_student = self.causal_student(src_mel_norm)
            if self.training:
                distill_loss = F.mse_loss(bn_student, bn_teacher.detach()) + (
                    1.0 - F.cosine_similarity(bn_student, bn_teacher.detach(), dim=1).mean()
                )
            if use_student:
                bn = bn_student
            elif self.training and random.random() < 0.40:
                bn = bn_student
            else:
                bn = bn_teacher
        else:
            bn = bn_teacher

        if self.training:
            bn = bn + torch.randn_like(bn) * 0.06
            mask = (torch.rand(bsz, bn.shape[1], 1, device=bn.device) > 0.10).to(bn.dtype)
            bn = bn * mask

        bn_pad = F.pad(bn, (2, 0)) if causal else F.pad(bn, (1, 1))
        c_feat = self.content_out(bn_pad)

        log_f0 = torch.where(
            f0 > 1.0,
            (torch.log(f0.clamp_min(1.0)) - math.log(260.0)) / 0.6,
            torch.zeros_like(f0),
        )
        if self.training:
            keep_f0 = (torch.rand(bsz, 1, 1, device=f0.device) >= 0.12).to(f0.dtype)
            p_in = torch.cat([log_f0 * keep_f0, uv * keep_f0], dim=1)
            br_drop = 0.50 if self.spec.anti_male_mode else 0.15
            keep_br = (torch.rand(bsz, 1, 1, device=hnr.device) >= br_drop).to(hnr.dtype)
            hnr_in = hnr * keep_br
            flux_in = flux * keep_br
        else:
            p_in = torch.cat([log_f0 * pitch_adherence, uv * pitch_adherence], dim=1)
            hnr_in = hnr * breathiness_adherence
            flux_in = flux * breathiness_adherence

        p_feat = self.pitch_proj(p_in)
        e_feat = self.expr_proj(torch.cat([rms, hnr_in, flux_in], dim=1))

        spk = self.spk_emb(speaker_id)
        if force_uncond:
            spk = self.null_spk.expand(bsz, -1)
        elif self.training:
            drop_p = 0.45 if self.spec.in_context_ref else 0.15
            keep_s = (torch.rand(bsz, 1, device=spk.device) >= drop_p).to(spk.dtype)
            spk = keep_s * spk + (1.0 - keep_s) * self.null_spk

        reg_g = self.spk_proj(spk).unsqueeze(-1).expand(bsz, -1, t_len)
        spk_t = spk.unsqueeze(-1).expand(bsz, -1, t_len)
        reg = reg_g + self.f0_timbre_alpha * self.f0_timbre(
            torch.cat([spk_t, log_f0, uv, rms, hnr_in], dim=1)
        )

        ref_kv: Tensor | None = None
        if self.ref_enc is not None and self.null_ref is not None:
            if force_uncond or ref_mel_norm is None:
                ref_kv = self.null_ref.expand(bsz, -1, -1)
            else:
                rk = self.ref_enc(ref_mel_norm).transpose(1, 2)
                if self.training:
                    keep_r = (torch.rand(bsz, 1, 1, device=rk.device) >= 0.15).to(rk.dtype)
                    rk = keep_r * rk
                ref_kv = rk

        fused = c_feat + p_feat + e_feat
        mel_base = self.base_head(torch.cat([fused, reg], dim=1))
        return fused.transpose(1, 2), reg.transpose(1, 2), mel_base, ref_kv, distill_loss

    def predict_x1(
        self,
        x_t: Tensor,
        t: Tensor,
        d: Tensor,
        frame_cond: Tensor,
        reg_cond: Tensor,
        *,
        chunk_size: int | None = None,
        ref_kv: Tensor | None = None,
        active_layers: int | None = None,
    ) -> Tensor:
        # x_t: (B, 100, T) -> clean x1 prediction (B, 100, T)
        t_len = x_t.shape[-1]
        h = self.x_in(x_t.transpose(1, 2)) + frame_cond
        c = reg_cond + (self.t_emb(t) + self.d_emb(d)).unsqueeze(1)
        causal_conv = chunk_size is not None
        attn_mask = build_dynamic_chunk_mask(t_len, chunk_size, x_t.device)

        n_use = active_layers if active_layers is not None else len(self.blocks)
        for i, blk in enumerate(self.blocks[:n_use]):
            if self.training and self.spec.layer_drop > 0.0 and i >= 2 and random.random() < self.spec.layer_drop:
                continue
            h = blk(h, c, attn_mask=attn_mask, causal_conv=causal_conv, ref_kv=ref_kv)
        return self.out_proj(self.final_norm(h)).transpose(1, 2)

    def velocity_from_x1(self, x_t: Tensor, x1_pred: Tensor, t: Tensor) -> Tensor:
        denom = (1.0 - t).clamp_min(0.05).view(-1, 1, 1)
        return (x1_pred - x_t) / denom

    def training_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        mel_gt = batch["mel"]
        x1 = normalize_mel(mel_gt)
        bsz, _, t_len = x1.shape
        device = x1.device

        chunk_size: int | None = None
        if self.spec.dynamic_chunk:
            r = random.random()
            if r < 0.30:
                chunk_size = 4   # ~42ms low-latency streaming
            elif r < 0.50:
                chunk_size = 8   # ~85ms streaming
            elif r < 0.65:
                chunk_size = 16  # ~170ms streaming
            else:
                chunk_size = None  # full-utterance studio!

        frame_cond, reg_cond, mel_base, ref_kv, distill_loss = self.encode_conditions(
            content=batch["content"],
            f0=batch["f0"],
            uv=batch["uv"],
            rms=batch["rms"],
            hnr=batch["hnr"],
            flux=batch["flux"],
            speaker_id=batch["speaker_id"],
            ref_mel_norm=normalize_mel(batch["ref_mel"]) if "ref_mel" in batch else None,
            src_mel_norm=normalize_mel(batch["src_mel"]) if "src_mel" in batch else None,
            causal=(chunk_size is not None),
        )

        # Logit-Normal timestep sampling (SD3 / F5-TTS / Seed-VC proven schedule)
        t = torch.sigmoid(torch.randn(bsz, device=device) * 1.0)
        t = t.clamp(0.02, 0.98)
        x0 = torch.randn_like(x1)
        tv = t.view(bsz, 1, 1)
        x_t = (1.0 - tv) * x0 + tv * x1
        d_zero = torch.zeros_like(t)

        x1_pred = self.predict_x1(x_t, t, d_zero, frame_cond, reg_cond, chunk_size=chunk_size, ref_kv=ref_kv)
        loss_x1 = F.l1_loss(x1_pred, x1) + 0.5 * F.mse_loss(x1_pred, x1)
        # Temporal & spectral continuity differential losses (suppresses hiss!)
        loss_dt = F.l1_loss(x1_pred[:, :, 1:] - x1_pred[:, :, :-1], x1[:, :, 1:] - x1[:, :, :-1])
        loss_df = F.l1_loss(x1_pred[:, 1:, :] - x1_pred[:, :-1, :], x1[:, 1:, :] - x1[:, :-1, :])
        loss_base = F.l1_loss(mel_base, x1)

        loss_extra = torch.tensor(0.0, device=device)
        obj = self.spec.objective
        if obj == "shortcut":
            # No-JVP Shortcut Flow Matching self-consistency on 1/4 of batch!
            k = max(2, bsz // 4)
            d_choices = torch.tensor([0.125, 0.25, 0.5], device=device)
            d_half = d_choices[torch.randint(0, len(d_choices), (k,), device=device)]
            t_sc = (torch.rand(k, device=device) * (1.0 - 2.0 * d_half)).clamp(0.02, 0.90)
            x0_sc = torch.randn_like(x1[:k])
            x_t_sc = (1.0 - t_sc.view(k, 1, 1)) * x0_sc + t_sc.view(k, 1, 1) * x1[:k]
            fc_k, rc_k = frame_cond[:k], reg_cond[:k]
            rk_k = ref_kv[:k] if ref_kv is not None else None
            with torch.no_grad():
                x1_a = self.predict_x1(x_t_sc, t_sc, d_half, fc_k, rc_k, chunk_size=chunk_size, ref_kv=rk_k)
                v_a = self.velocity_from_x1(x_t_sc, x1_a, t_sc)
                x_mid = x_t_sc + d_half.view(k, 1, 1) * v_a
                t_mid = (t_sc + d_half).clamp(0.02, 0.98)
                x1_b = self.predict_x1(x_mid, t_mid, d_half, fc_k, rc_k, chunk_size=chunk_size, ref_kv=rk_k)
                v_b = self.velocity_from_x1(x_mid, x1_b, t_mid)
                v_tgt = 0.5 * (v_a + v_b)
            x1_2d = self.predict_x1(x_t_sc, t_sc, 2.0 * d_half, fc_k, rc_k, chunk_size=chunk_size, ref_kv=rk_k)
            v_2d = self.velocity_from_x1(x_t_sc, x1_2d, t_sc)
            loss_extra = 0.4 * F.mse_loss(v_2d, v_tgt.detach())

        elif obj == "meanflow":
            # Finite-difference MeanFlow JVP consistency (as in our previous trainer)
            k = max(2, bsz // 4)
            t_mf = torch.rand(k, device=device).clamp(0.05, 0.85)
            d_mf = (torch.rand(k, device=device) * (1.0 - t_mf)).clamp(0.05, 0.90)
            x_t_mf = (1.0 - t_mf.view(k, 1, 1)) * x0[:k] + t_mf.view(k, 1, 1) * x1[:k]
            v_true = x1[:k] - x0[:k]
            fc_k, rc_k = frame_cond[:k], reg_cond[:k]
            rk_k = ref_kv[:k] if ref_kv is not None else None
            eps = 1e-2
            with torch.no_grad():
                u_p = self.velocity_from_x1(
                    x_t_mf + eps * v_true,
                    self.predict_x1(x_t_mf + eps * v_true, (t_mf + eps).clamp_max(0.99), d_mf, fc_k, rc_k, chunk_size=chunk_size, ref_kv=rk_k),
                    (t_mf + eps).clamp_max(0.99),
                )
                u_m = self.velocity_from_x1(
                    x_t_mf - eps * v_true,
                    self.predict_x1(x_t_mf - eps * v_true, (t_mf - eps).clamp_min(0.01), d_mf, fc_k, rc_k, chunk_size=chunk_size, ref_kv=rk_k),
                    (t_mf - eps).clamp_min(0.01),
                )
                dudt = (u_p - u_m) / (2.0 * eps)
                u_tgt = v_true - d_mf.view(k, 1, 1) * dudt
            u_pred = self.velocity_from_x1(
                x_t_mf,
                self.predict_x1(x_t_mf, t_mf, d_mf, fc_k, rc_k, chunk_size=chunk_size, ref_kv=rk_k),
                t_mf,
            )
            loss_extra = 0.25 * F.mse_loss(u_pred, u_tgt.detach())

        total = loss_x1 + 0.25 * loss_dt + 0.15 * loss_df + 0.20 * loss_base + loss_extra
        if distill_loss is not None:
            total = total + 0.5 * distill_loss

        return total, {
            "total": float(total.item()),
            "x1": float(loss_x1.item()),
            "extra": float(loss_extra.item()),
            "distill": float(distill_loss.item()) if distill_loss is not None else 0.0,
        }

    @torch.inference_mode()
    def sample_mel(
        self,
        *,
        content: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
        ref_mel_norm: Tensor | None = None,
        src_mel_norm: Tensor | None = None,
        steps: int = 4,
        cfg_scale: float = 1.4,
        chunk_size: int | None = None,
        use_student: bool = False,
        active_layers: int | None = None,
        breathiness_adherence: float = 1.0,
        seed: int = 42,
    ) -> Tensor:
        bsz, _, t_len = content.shape
        device = content.device
        causal = chunk_size is not None

        fc_c, rc_c, _, rk_c, _ = self.encode_conditions(
            content=content, f0=f0, uv=uv, rms=rms, hnr=hnr, flux=flux,
            speaker_id=speaker_id, ref_mel_norm=ref_mel_norm, src_mel_norm=src_mel_norm,
            use_student=use_student, force_uncond=False, causal=causal,
            breathiness_adherence=breathiness_adherence,
        )
        fc_u, rc_u, _, rk_u, _ = self.encode_conditions(
            content=content, f0=f0, uv=uv, rms=rms, hnr=hnr, flux=flux,
            speaker_id=speaker_id, ref_mel_norm=None, src_mel_norm=src_mel_norm,
            use_student=use_student, force_uncond=True, causal=causal,
            breathiness_adherence=breathiness_adherence,
        )

        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((bsz, BIGVGAN_N_MELS, t_len), device=device, generator=g, dtype=torch.float32)

        def _vel(cur_x: Tensor, t_val: float, d_val: float) -> Tensor:
            t_vec = torch.full((bsz,), t_val, device=device)
            d_vec = torch.full((bsz,), d_val, device=device)
            vc = self.velocity_from_x1(
                cur_x,
                self.predict_x1(cur_x, t_vec, d_vec, fc_c, rc_c, chunk_size=chunk_size, ref_kv=rk_c, active_layers=active_layers),
                t_vec,
            )
            if abs(cfg_scale - 1.0) < 1e-3:
                return vc
            vu = self.velocity_from_x1(
                cur_x,
                self.predict_x1(cur_x, t_vec, d_vec, fc_u, rc_u, chunk_size=chunk_size, ref_kv=rk_u, active_layers=active_layers),
                t_vec,
            )
            # CFG-Zero* projection scaling
            dot = (vc * vu).sum(dim=(1, 2), keepdim=True)
            norm_u = (vu * vu).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            s_star = (dot / norm_u).clamp(0.0, 2.0)
            return s_star * vu + cfg_scale * (vc - s_star * vu)

        if steps == 1:
            d_step = 1.0 if self.spec.objective in ("shortcut", "meanflow") else 0.0
            v = _vel(x, 0.02, d_step)
            x = x + 0.98 * v
            return denormalize_mel(x)

        dt = 1.0 / steps
        d_cond = dt if self.spec.objective in ("shortcut", "meanflow") else 0.0
        for s_i in range(steps):
            t0 = max(0.02, s_i * dt)
            t1 = min(0.98, (s_i + 1) * dt)
            step_h = t1 - t0
            v1 = _vel(x, t0, d_cond)
            if s_i < steps - 1:
                # 2nd-order Midpoint/Heun ODE integration
                x_mid = x + 0.5 * step_h * v1
                v2 = _vel(x_mid, min(0.98, t0 + 0.5 * step_h), d_cond)
                x = x + step_h * v2
            else:
                x = x + step_h * v1
        return denormalize_mel(x)


# ---------------------------------------------------------------------------
# Fast Shared Prosody + Per-Encoder Feature Caching
# ---------------------------------------------------------------------------

def ensure_shared_prosody_cache(
    data_dir: Path, cache_root: Path, *, f0_backend: str = "swiftf0", dry_run: bool = False
) -> Path:
    """Compute & cache BigVGAN mel, F0 (SwiftF0 or TorchFCPE), uv, rms, hnr, flux ONCE."""
    tag = "" if f0_backend == "swiftf0" else f"_{f0_backend}"
    p_file = cache_root / (f"shared_prosody{tag}_dry.pt" if dry_run else f"shared_prosody{tag}.pt")
    if p_file.exists():
        return p_file
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    mel_ext = BigVGANMelSpectrogram().to(device)
    dsp_ext = InstrumentFeatureExtractor(
        AudioConfig(sample_rate=SR, n_fft=BIGVGAN_N_FFT, hop_length=BIGVGAN_HOP, win_length=BIGVGAN_WIN)
    ).to(device)
    swift = SwiftF0Extractor(fmin=55.0, fmax=1000.0)
    fcpe_model = None
    if f0_backend == "torchfcpe":
        import torchfcpe

        fcpe_model = torchfcpe.spawn_bundled_infer_model(device=str(device))

    spk_map = {s["name"]: s for s in manifest["speakers"]}
    items = []
    for split in ("train", "val", "unseen_val"):
        raw_list = manifest.get(split, [])
        if dry_run:
            per_s: dict[str, int] = {}
            picked = []
            for it in raw_list:
                cnt = per_s.get(it["speaker"], 0)
                if cnt < 4:
                    picked.append(it)
                    per_s[it["speaker"]] = cnt + 1
            raw_list = picked
        for it in raw_list:
            w, sr = sf.read(data_dir / it["path"], dtype="float32")
            if sr != SR:
                w = resample_audio(w, sr, SR)
            if len(w) < HOP * 16:
                continue
            wt = torch.from_numpy(w).unsqueeze(0).to(device)
            with torch.no_grad():
                mel = mel_ext(wt)[0]  # (100, T)
                nf = mel.shape[-1]
                _, _, _, hnr = dsp_ext.extract_yingram_and_f0(wt)
                hnr = F.interpolate(hnr, size=nf, mode="linear", align_corners=False)[0]
                if fcpe_model is not None:
                    w16 = torch.from_numpy(resample_audio(w, SR, 16_000)).unsqueeze(0).unsqueeze(-1).to(device)
                    f0_raw = fcpe_model.infer(
                        w16, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                        f0_min=55.0, f0_max=1000.0, interp_uv=False, output_interp_target_length=nf,
                    ).squeeze(-1).cpu()  # (1, nf)
                    f0 = f0_raw
                    uv = (f0_raw > 20.0).float()
                else:
                    f0, uv = swift.extract(wt.cpu(), sample_rate=SR, target_frames=nf)
                    f0, uv = f0[0], uv[0]
                pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
                yp = F.pad(wt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
                fr = yp.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :nf, :]
                rms = (torch.log(fr.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)[0] + 4.0) / 2.0
                md = F.relu(mel[:, 1:] - mel[:, :-1]).mean(dim=0, keepdim=True)
                flux = F.pad(md, (1, 0), value=0.0)
                flux = flux / flux.amax().clamp_min(1e-3)

            smeta = spk_map[it["speaker"]]
            items.append({
                "split": split,
                "speaker": it["speaker"],
                "speaker_id": int(smeta["speaker_id"]),
                "is_female": bool(smeta["gender"] == "female"),
                "path": it["path"],
                "text": it.get("text", ""),
                "f0_log_mean": float(smeta["f0_log_mean"]),
                "f0_log_std": float(smeta["f0_log_std"]),
                "mel": mel.half().cpu(),
                "f0": f0.half().cpu(),
                "uv": uv.half().cpu(),
                "rms": rms.half().cpu(),
                "hnr": hnr.half().cpu(),
                "flux": flux.half().cpu(),
            })
    torch.save({"speakers": manifest["speakers"], "items": items}, p_file)
    logger.info("Cached shared prosody for %d clips -> %s", len(items), p_file)
    free_gpu()
    return p_file


def ensure_encoder_feature_cache(
    enc_name: str,
    data_dir: Path,
    prosody_path: Path,
    cache_root: Path,
    *,
    with_aug: bool = False,
    dry_run: bool = False,
) -> Path:
    """Cache native-rate fp16 content features (+ optional WORLD-warped aug) for one encoder."""
    suffix = "_aug" if with_aug else ""
    d_suffix = "_dry" if dry_run else ""
    c_file = cache_root / f"enc_{enc_name}{suffix}{d_suffix}.pt"
    if c_file.exists():
        return c_file

    pack = torch.load(prosody_path, weights_only=False)
    items = pack["items"]
    device = "cpu" if dry_run else "cuda"
    enc = UnifiedEncoderAdapter(enc_name, device=device)
    feats: list[Tensor] = []
    feats_aug: list[Tensor] = []
    feats_prelift: dict[int, Tensor] = {}

    rng = random.Random(42)
    t0 = time.perf_counter()
    for idx, it in enumerate(items):
        w, sr = sf.read(data_dir / it["path"], dtype="float32")
        if sr != SR:
            w = resample_audio(w, sr, SR)
        f = enc.extract(w)  # (T_nat, D)
        feats.append(torch.from_numpy(f.T).half())  # (D, T_nat)

        if with_aug and it["split"] == "train":
            # Strong WORLD vocal-tract + pitch destruction + optional 24dB mic noise on input ONLY!
            p_st = rng.uniform(-5.5, 5.5)
            f_rat = rng.uniform(0.84, 1.22)
            w_a = world_formant_pitch_shift(w, SR, pitch_semitones=p_st, formant_ratio=f_rat)
            if rng.random() < 0.35:
                w_a = add_mic_noise_reverb(w_a, SR, rng.uniform(22.0, 34.0), seed=9000 + idx)
            fa = enc.extract(w_a)
            feats_aug.append(torch.from_numpy(fa.T).half())
        elif with_aug:
            feats_aug.append(feats[-1])

        if it["split"] == "unseen_val":
            # Pre-encoder male formant lift (+5st, 1.16x VTL) for anti-manliness ablation!
            w_l = world_formant_pitch_shift(w, SR, pitch_semitones=5.0, formant_ratio=1.16)
            fl = enc.extract(w_l)
            feats_prelift[idx] = torch.from_numpy(fl.T).half()

    dim = int(feats[0].shape[0])
    enc.close()
    torch.save(
        {"dim": dim, "feats": feats, "feats_aug": feats_aug if with_aug else None, "feats_prelift": feats_prelift},
        c_file,
    )
    logger.info("Cached %s features (dim=%d, aug=%s) for %d clips in %.1fs -> %s", enc_name, dim, with_aug, len(feats), time.perf_counter() - t0, c_file)
    return c_file


def _interp_content(c_nat: Tensor, target_frames: int) -> Tensor:
    # c_nat: (D, T_nat) -> (D, target_frames) float32
    return F.interpolate(
        c_nat.float().unsqueeze(0), size=target_frames, mode="linear", align_corners=False
    )[0]


def _knn_blend(src_c: Tensor, bank: Tensor, rate: float = 0.30, k: int = 4) -> Tensor:
    """Fast cosine kNN-VC target-bank content blending: src_c (D, T), bank (N, D)."""
    if rate <= 0.0 or bank.numel() == 0:
        return src_c
    q = F.normalize(src_c.T.float(), dim=-1)  # (T, D)
    b_norm = F.normalize(bank.float(), dim=-1)  # (N, D)
    sims = q @ b_norm.T  # (T, N)
    topv, topi = sims.topk(min(k, bank.shape[0]), dim=-1)
    w = F.softmax(topv * 10.0, dim=-1).unsqueeze(-1)
    retrieved = (bank[topi].float() * w).sum(dim=1).T  # (D, T)
    return (1.0 - rate) * src_c.float() + rate * retrieved


def run_trial(
    spec: TrialSpec,
    data_dir: Path,
    out_dir: Path,
    *,
    hf_repo: str | None = None,
    hf_prefix: str = "vast_bench_v1",
    dry_run: bool = False,
) -> Path:
    trial_dir = out_dir / spec.phase / spec.name
    trial_dir.mkdir(parents=True, exist_ok=True)
    done_file = trial_dir / "result.done.json"
    if done_file.exists() and not dry_run:
        logger.info("Trial %s already finished (%s); skipping.", spec.name, done_file)
        return done_file

    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")

    cache_root = out_dir / "_feature_cache"
    prosody_path = ensure_shared_prosody_cache(data_dir, cache_root, f0_backend=spec.f0_backend, dry_run=dry_run)
    enc_cache_path = ensure_encoder_feature_cache(
        spec.encoder, data_dir, prosody_path, cache_root,
        with_aug=spec.anti_male_mode, dry_run=dry_run,
    )

    pdata = torch.load(prosody_path, weights_only=False)
    edata = torch.load(enc_cache_path, weights_only=False)
    items = pdata["items"]
    speakers = pdata["speakers"]
    spk_by_name = {s["name"]: s for s in speakers}
    num_speakers = len(speakers)
    content_dim = int(edata["dim"])
    feats = edata["feats"]
    feats_aug = edata["feats_aug"]
    feats_prelift = edata["feats_prelift"]

    # Build train indices (female priority 75%) and per-speaker train pools (for in-context ref + kNN bank!)
    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    unseen_idx = [i for i, it in enumerate(items) if it["split"] == "unseen_val"]
    by_spk_train: dict[int, list[int]] = {}
    for i in train_idx:
        by_spk_train.setdefault(items[i]["speaker_id"], []).append(i)

    fem_tr = [i for i in train_idx if items[i]["is_female"]]
    male_tr = [i for i in train_idx if not items[i]["is_female"]]

    # Build target speaker kNN content banks (up to 4,000 frames per cute female target)
    knn_banks: dict[int, Tensor] = {}
    if spec.anti_male_mode:
        for fname in FEMALE_TARGETS:
            if fname not in spk_by_name:
                continue
            sid = int(spk_by_name[fname]["speaker_id"])
            chunks = []
            for idx in by_spk_train.get(sid, [])[:80]:
                c = feats[idx].float().T  # (T, D)
                chunks.append(c[::2])
            if chunks:
                all_c = torch.cat(chunks, dim=0)
                if len(all_c) > 4000:
                    perm = torch.randperm(len(all_c))[:4000]
                    all_c = all_c[perm]
                knn_banks[sid] = all_c.to(device)

    # Build model + EMA
    model = SwappableFlowVC(spec, num_speakers=num_speakers, content_dim=content_dim).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Trial %s (%s) | params=%.2fM | enc=%s (dim=%d) | steps=%d", spec.name, spec.description, n_params / 1e6, spec.encoder, content_dim, spec.steps)

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=0.01, betas=(0.9, 0.98))
    total_steps = 8 if dry_run else spec.steps
    bsz = 4 if dry_run else spec.batch_size
    seg = 64 if dry_run else spec.segment_frames

    def _sample_batch() -> dict[str, Tensor]:
        mels, f0s, uvs, rmss, hnrs, fluxs, cs, sids, refs, src_mels = [], [], [], [], [], [], [], [], [], []
        for _ in range(bsz):
            pool = fem_tr if (fem_tr and (not male_tr or random.random() < 0.75)) else male_tr
            idx = random.choice(pool)
            it = items[idx]
            mel = it["mel"].float()
            t_tot = mel.shape[-1]
            c_raw = (
                feats_aug[idx]
                if (feats_aug is not None and random.random() < 0.55)
                else feats[idx]
            )
            c_full = _interp_content(c_raw, t_tot)

            if t_tot >= seg:
                st = random.randint(0, t_tot - seg)
                sl = slice(st, st + seg)
                mel_s = mel[:, sl]
                f0_s = it["f0"][:, sl].float()
                uv_s = it["uv"][:, sl].float()
                rms_s = it["rms"][:, sl].float()
                hnr_s = it["hnr"][:, sl].float()
                flux_s = it["flux"][:, sl].float()
                c_s = c_full[:, sl]
            else:
                pad = seg - t_tot
                mel_s = F.pad(mel, (0, pad), value=-11.5)
                f0_s = F.pad(it["f0"].float(), (0, pad))
                uv_s = F.pad(it["uv"].float(), (0, pad))
                rms_s = F.pad(it["rms"].float(), (0, pad))
                hnr_s = F.pad(it["hnr"].float(), (0, pad))
                flux_s = F.pad(it["flux"].float(), (0, pad))
                c_s = F.pad(c_full, (0, pad))

            # Per-utterance content normalization (strips global DC speaker mean!)
            c_s = (c_s - c_s.mean(dim=-1, keepdim=True)) / (c_s.std(dim=-1, keepdim=True).clamp_min(1e-4))
            mels.append(mel_s)
            f0s.append(f0_s)
            uvs.append(uv_s)
            rmss.append(rms_s)
            hnrs.append(hnr_s)
            fluxs.append(flux_s)
            cs.append(c_s)
            sids.append(it["speaker_id"])

            if spec.in_context_ref:
                # Sample a DIFFERENT utterance of the same speaker as target reference prompt!
                same_pool = by_spk_train.get(it["speaker_id"], [idx])
                r_idx = random.choice(same_pool)
                rm = items[r_idx]["mel"].float()
                r_len = 192 if not dry_run else 64
                if rm.shape[-1] >= r_len:
                    rst = random.randint(0, rm.shape[-1] - r_len)
                    rm = rm[:, rst : rst + r_len]
                else:
                    rm = F.pad(rm, (0, r_len - rm.shape[-1]), value=-11.5)
                refs.append(rm)

            if spec.multi_encoder_student:
                # Apply random Mel-axis VTLP formant warp (0.84x..1.20x) + spectral tilt + mic noise
                # to Causal Student input ONLY so the 3.5M causal student becomes truly male->female invariant!
                warp = random.uniform(0.84, 1.20)
                n_m = mel_s.shape[0]
                m_grid = torch.linspace(-1.0, 1.0, n_m)
                w_grid = (m_grid / warp).clamp(-1.0, 1.0)
                t_grid = torch.linspace(-1.0, 1.0, mel_s.shape[1])
                gy, gx = torch.meshgrid(w_grid, t_grid, indexing="ij")
                grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
                sm = F.grid_sample(
                    mel_s.unsqueeze(0).unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True
                )[0, 0]
                tilt = torch.linspace(-1.0, 1.0, n_m).unsqueeze(1) * random.uniform(-0.8, 0.8)
                sm = sm + tilt + torch.randn_like(sm) * 0.15
                src_mels.append(sm)

        out = {
            "mel": torch.stack(mels).to(device, non_blocking=True),
            "f0": torch.stack(f0s).to(device, non_blocking=True),
            "uv": torch.stack(uvs).to(device, non_blocking=True),
            "rms": torch.stack(rmss).to(device, non_blocking=True),
            "hnr": torch.stack(hnrs).to(device, non_blocking=True),
            "flux": torch.stack(fluxs).to(device, non_blocking=True),
            "content": torch.stack(cs).to(device, non_blocking=True),
            "speaker_id": torch.tensor(sids, dtype=torch.long, device=device),
        }
        if refs:
            out["ref_mel"] = torch.stack(refs).to(device, non_blocking=True)
        if src_mels:
            out["src_mel"] = torch.stack(src_mels).to(device, non_blocking=True)
        return out

    # Training loop
    t_train0 = time.perf_counter()
    use_amp = device.type == "cuda"
    last_losses: dict[str, float] = {}
    model.train()
    for step in range(1, total_steps + 1):
        # Cosine LR with 400-step warmup
        warmup = min(400, max(2, total_steps // 10))
        if step <= warmup:
            lr_now = spec.lr * step / warmup
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            lr_now = spec.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = _sample_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, ld = model.training_loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # EMA update
        ema_d = 0.995 if step < 1000 else 0.999
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters(), strict=True):
                pe.lerp_(pm, 1.0 - ema_d)
        last_losses = ld
        if step % max(1, total_steps // 6) == 0 or step == total_steps:
            el = time.perf_counter() - t_train0
            logger.info(
                "[%s] step %d/%d | loss=%.4f (x1=%.4f, extra=%.4f, dist=%.4f) | %.1f it/s",
                spec.name, step, total_steps, ld["total"], ld["x1"], ld["extra"], ld["distill"], step / max(1e-3, el),
            )
    train_sec = time.perf_counter() - t_train0

    # --- Evaluation on 16 unseen deep-male -> cute-anime-female pairs! ---
    # 4 unseen deep males (Dainsleif, Alhaitham, Wriothesley, Zhongli) x 4 targets (Furina, Klee, Nahida, Sigewinne)
    unseen_by_spk: dict[str, list[int]] = {}
    for i in unseen_idx:
        unseen_by_spk.setdefault(items[i]["speaker"], []).append(i)

    eval_pairs: list[tuple[int, str]] = []
    for male_name in UNSEEN_MALES:
        m_list = unseen_by_spk.get(male_name, [])
        if not m_list:
            continue
        for t_i, fem_name in enumerate(FEMALE_TARGETS):
            if fem_name not in spk_by_name:
                continue
            clip_i = m_list[t_i % len(m_list)]
            eval_pairs.append((clip_i, fem_name))
    if dry_run:
        eval_pairs = eval_pairs[:2]

    # Define evaluation modes for this trial (allows comparing 1-step vs 4-step, streaming vs studio, teacher vs student!)
    eval_modes: list[dict[str, Any]] = [
        {"tag": "studio_4step", "steps": 4, "chunk_size": None, "use_student": False, "active_layers": None}
    ]
    if spec.model_dim >= 768 and not dry_run:
        eval_modes.append({"tag": "studio_8step", "steps": 8, "chunk_size": None, "use_student": False, "active_layers": None})
    if spec.objective in ("shortcut", "meanflow") and not dry_run:
        eval_modes.append({"tag": "realtime_1step", "steps": 1, "chunk_size": None, "use_student": False, "active_layers": None})
    if spec.dynamic_chunk and not dry_run:
        eval_modes.append({"tag": "stream_42ms_4step", "steps": 4, "chunk_size": 4, "use_student": False, "active_layers": None})
    if spec.multi_encoder_student and not dry_run:
        eval_modes.append({"tag": "causal_student_42ms", "steps": 4, "chunk_size": 4 if spec.dynamic_chunk else None, "use_student": True, "active_layers": None})
    if spec.layer_drop > 0.0 and spec.num_layers >= 12 and not dry_run:
        eval_modes.append({"tag": "elastic_8of12_layers", "steps": 4, "chunk_size": None, "use_student": False, "active_layers": 8})

    # Load BigVGAN-v2 24k vocoder once
    vocoder = BigVGANv2Vocoder(use_pretrained=not dry_run).to(device).eval()

    # Pre-build target reference mel per female target (for in-context trials)
    ref_mel_by_fem: dict[str, Tensor] = {}
    for fem_name in FEMALE_TARGETS:
        if fem_name not in spk_by_name:
            continue
        sid = int(spk_by_name[fem_name]["speaker_id"])
        cand = by_spk_train.get(sid, [])
        if cand:
            rm = items[cand[0]]["mel"].float()
            ref_mel_by_fem[fem_name] = normalize_mel(rm[:, : min(rm.shape[-1], 256)]).unsqueeze(0).to(device)

    wav_root = trial_dir / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)
    generated_records: dict[str, list[dict[str, Any]]] = {}

    ema_model.eval()
    for mode in eval_modes:
        tag = mode["tag"]
        recs = []
        for p_idx, (src_i, fem_name) in enumerate(eval_pairs):
            src_it = items[src_i]
            tgt_meta = spk_by_name[fem_name]
            tgt_sid = int(tgt_meta["speaker_id"])
            nf = src_it["mel"].shape[-1]

            # Use Pre-Encoder Male Formant Lift when anti_male_mode is ON!
            c_nat = feats_prelift[src_i] if (spec.anti_male_mode and src_i in feats_prelift) else feats[src_i]
            c = _interp_content(c_nat, nf).to(device)
            if spec.anti_male_mode and tgt_sid in knn_banks:
                c = _knn_blend(c, knn_banks[tgt_sid], rate=0.30, k=4)
            c = (c - c.mean(dim=-1, keepdim=True)) / (c.std(dim=-1, keepdim=True).clamp_min(1e-4))

            src_f0 = src_it["f0"].float().unsqueeze(0).to(device)
            src_uv = src_it["uv"].float().unsqueeze(0).to(device)
            tgt_f0, _ = map_pitch_to_target(
                src_f0, src_uv,
                src_log_mean=torch.tensor([src_it["f0_log_mean"]], device=device),
                src_log_std=torch.tensor([src_it["f0_log_std"]], device=device),
                tgt_log_mean=torch.tensor([float(tgt_meta["f0_log_mean"])], device=device),
                tgt_log_std=torch.tensor([float(tgt_meta["f0_log_std"])], device=device),
            )
            br_adh = 0.35 if spec.anti_male_mode else 0.85

            mel_pred = ema_model.sample_mel(
                content=c.unsqueeze(0),
                f0=tgt_f0,
                uv=src_uv,
                rms=src_it["rms"].float().unsqueeze(0).to(device),
                hnr=src_it["hnr"].float().unsqueeze(0).to(device),
                flux=src_it["flux"].float().unsqueeze(0).to(device),
                speaker_id=torch.tensor([tgt_sid], dtype=torch.long, device=device),
                ref_mel_norm=ref_mel_by_fem.get(fem_name) if spec.in_context_ref else None,
                src_mel_norm=normalize_mel(src_it["mel"].float().unsqueeze(0).to(device)) if spec.multi_encoder_student else None,
                steps=mode["steps"],
                cfg_scale=1.40,
                chunk_size=mode["chunk_size"],
                use_student=mode["use_student"],
                active_layers=mode["active_layers"],
                breathiness_adherence=br_adh,
                seed=spec.seed + p_idx,
            )
            with torch.no_grad():
                wav_out = vocoder(mel_pred).squeeze().cpu().numpy().astype(np.float32)
            wav_out = np.clip(wav_out, -0.99, 0.99)
            w_name = f"{tag}__{p_idx:02d}_{src_it['speaker']}_to_{fem_name}.wav"
            w_path = wav_root / w_name
            sf.write(w_path, wav_out, SR, subtype="PCM_16")
            recs.append({
                "pair_idx": p_idx,
                "src_speaker": src_it["speaker"],
                "tgt_speaker": fem_name,
                "src_path": str(data_dir / src_it["path"]),
                "gt_text": src_it.get("text", ""),
                "conv_wav": str(w_path),
                "conv_wav_rel": f"wavs/{w_name}",
            })
        generated_records[tag] = recs

    # Unload training model & vocoder BEFORE loading the 4 judges (zero VRAM spikes!)
    del model, ema_model, vocoder
    free_gpu()

    # Run all 4 permissive judges on every generated WAV!
    mode_summaries: dict[str, dict[str, Any]] = {}
    if not dry_run:
        judges = FourJudgeEvaluator(device=device)
        for fem_name in FEMALE_TARGETS:
            if fem_name not in spk_by_name:
                continue
            sid = int(spk_by_name[fem_name]["speaker_id"])
            f_paths = [data_dir / items[i]["path"] for i in by_spk_train.get(sid, [])[:12]]
            judges.register_target_speaker(fem_name, f_paths)

        for tag, recs in generated_records.items():
            scored = []
            for r in recs:
                sw, sr1 = sf.read(r["src_path"], dtype="float32")
                if sr1 != SR:
                    sw = resample_audio(sw, sr1, SR)
                cw, _ = sf.read(r["conv_wav"], dtype="float32")
                sc = judges.evaluate_pair(
                    src_wav_24k=sw, conv_wav_24k=cw, target_speaker=r["tgt_speaker"], gt_text=r["gt_text"]
                )
                r["metrics"] = sc
                scored.append(sc)

            def _m(k: str, _scored: list[dict[str, Any]] = scored) -> float:
                vals = [x[k] for x in _scored if isinstance(x.get(k), (int, float)) and np.isfinite(x[k])]
                return float(np.mean(vals)) if vals else float("nan")

            mode_summaries[tag] = {
                "vc_score": _m("vc_score"),
                "anti_male_margin": _m("anti_male_margin"),
                "sim_tgt": _m("sim_tgt"),
                "sim_src": _m("sim_src"),
                "cer": _m("cer"),
                "utmos22": _m("utmos22"),
                "dnsmos_ovr": _m("dnsmos_ovr"),
                "dnsmos_sig": _m("dnsmos_sig"),
                "dnsmos_bak": _m("dnsmos_bak"),
                "f0_corr": _m("f0_corr"),
                "vuv_f1": _m("vuv_f1"),
                "conv_med_f0_hz": _m("conv_med_f0_hz"),
                "flatness_2_10k": _m("flatness_2_10k"),
                "hf_lf_db": _m("hf_lf_db"),
                "quiet_hf_db": _m("quiet_hf_db"),
                "n_pairs": len(scored),
            }
            logger.info(
                "[%s:%s] vc_score=%.1f | anti_male=%.3f (tgt=%.3f src=%.3f) | CER=%.1f%% | UTMOS=%.2f | DNSMOS=%.2f (bak=%.2f) | F0r=%.2f",
                spec.name, tag,
                mode_summaries[tag]["vc_score"],
                mode_summaries[tag]["anti_male_margin"],
                mode_summaries[tag]["sim_tgt"],
                mode_summaries[tag]["sim_src"],
                mode_summaries[tag]["cer"] * 100.0,
                mode_summaries[tag]["utmos22"],
                mode_summaries[tag]["dnsmos_ovr"],
                mode_summaries[tag]["dnsmos_bak"],
                mode_summaries[tag]["f0_corr"],
            )
        judges.unload_gpu_judges()
    else:
        mode_summaries["studio_4step"] = {"vc_score": 0.0, "dry_run": True}

    result_payload = {
        "spec": asdict(spec),
        "n_params": n_params,
        "content_dim": content_dim,
        "train_sec": round(train_sec, 1),
        "last_losses": last_losses,
        "modes": mode_summaries,
        "samples": generated_records,
    }
    done_file.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Immediately push trial JSON + WAVs to HF Hub so zero work is lost if instance crashes!
    if hf_repo and not dry_run:
        hf_push_folder(
            trial_dir,
            f"{hf_prefix}/{spec.phase}/{spec.name}",
            repo_id=hf_repo,
            commit_message=f"vast_bench: complete {spec.phase}/{spec.name}",
        )
    return done_file


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--spec-json", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default=None)
    ap.add_argument("--hf-prefix", type=str, default="vast_bench_v1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    raw = json.loads(args.spec_json.read_text(encoding="utf-8"))
    spec = TrialSpec(**raw)
    run_trial(
        spec,
        args.data_dir,
        args.out_dir,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
