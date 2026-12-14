"""2026 Zero-GAN Residual MeanFlow / Shortcut Flow Matching VC Architectures.

All three models operate in exact BigVGAN-v2 100-band 24 kHz normalized log-mel space
and combine:
1. Tight anti-manliness Content Bottleneck (utterance InstanceNorm + 64-d Tanh + noise)
2. Register-aware target anime speaker conditioning with 12% CFG dropout
3. Deterministic Base Mel Head (L1-anchored — intelligible anime voice by ~2,000 steps!)
4. Residual Shortcut / MeanFlow Velocity Estimator (1-step realtime OR 4-step studio!)

Distinct 2026 Backbones:
- ``deltanet_meanflow``: 3:1 Hybrid Gated DeltaNet + Local RoPE Attention + SwiGLU + AdaLN-Zero
- ``rwkv7_resflow``: RWKV-7 ("Goose") Generalized Delta + xIELU + DyT + AdaLN-Zero
- ``convnext_snake_cfm``: Multi-scale ConvNeXt-v2 (GRN) U-Net + SnakeBeta + AdaLN-Zero
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from voicepaw2.content import WAVLM_DIM
from voicepaw2.vocoder import BIGVGAN_N_MELS, denormalize_mel, normalize_mel

from .blocks import (
    XIELUFFN,
    AdaLNZeroMod,
    ChunkedGatedDeltaNet,
    ConvNeXtV2SnakeBlock,
    DyT,
    LocalRoPEAttention,
    RMSNorm,
    RWKV7TimeMix,
    SwiGLUFFN,
)

V2ArchName = Literal["deltanet_meanflow", "rwkv7_resflow", "convnext_snake_cfm"]
ALL_V2_ARCHS: tuple[V2ArchName, ...] = (
    "deltanet_meanflow",
    "rwkv7_resflow",
    "convnext_snake_cfm",
)


class SinusoidalScalarEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time ``t`` or shortcut step size ``d``."""

    def __init__(self, dim: int) -> None:
        """Initialize two-layer MLP over Fourier time features."""
        super().__init__()
        self.dim = dim
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, t: Tensor) -> Tensor:
        """Embed scalar tensor ``t (B,)`` into ``(B, dim)``."""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1).to(self.fc1.weight.dtype)
        return self.fc2(F.silu(self.fc1(emb)))


class ConditionEncoderV2(nn.Module):
    """Zero-timbre-leakage Content + Prosody + Register-Aware Anime Speaker Conditioner.

    - Utterance-level Channel InstanceNorm + 64-dim Tanh bottleneck strips static male
      timbre from WavLM features while preserving frame-level Japanese phonetics & breaths.
    - Expressive prosody bus ``[log_f0, uv, rms, hnr, flux]`` preserves pitch bends,
      whispers, vibrato, and attack dynamics.
    - Register-aware speaker embedding supports 12% Classifier-Free Guidance dropout.
    """

    def __init__(
        self,
        num_speakers: int,
        model_dim: int,
        *,
        content_in_dim: int = WAVLM_DIM,
        bottleneck_dim: int = 64,
        speaker_dim: int = 128,
        cfg_drop_prob: float = 0.12,
        content_noise_std: float = 0.06,
    ) -> None:
        """Initialize bottleneck projections, speaker register MLP, and CFG null token."""
        super().__init__()
        self.cfg_drop_prob = cfg_drop_prob
        self.content_noise_std = content_noise_std

        self.content_in_norm = nn.InstanceNorm1d(content_in_dim, affine=False)
        self.content_bn = nn.Sequential(
            nn.Conv1d(content_in_dim, 192, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(192, bottleneck_dim, kernel_size=1),
            nn.Tanh(),
        )
        self.content_out = nn.Conv1d(bottleneck_dim, model_dim, kernel_size=3, padding=1)

        # Prosody bus: [log_f0_norm, uv, rms, hnr, flux] -> model_dim
        self.prosody_proj = nn.Sequential(
            nn.Conv1d(5, model_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(model_dim // 2, model_dim, kernel_size=1),
        )

        # Register-aware anime speaker embedding: (speaker_emb + prosody) -> model_dim
        self.spk_emb = nn.Embedding(num_speakers, speaker_dim)
        self.null_spk = nn.Parameter(torch.zeros(1, speaker_dim))
        self.register_mlp = nn.Sequential(
            nn.Conv1d(speaker_dim + 5, model_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=1),
        )

        # Fast deterministic base mel predictor (warm-starts the residual flow!)
        self.base_head = nn.Sequential(
            nn.Conv1d(model_dim * 2, model_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(model_dim, BIGVGAN_N_MELS, kernel_size=1),
        )

    def forward(
        self,
        *,
        content: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
        force_uncond: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(frame_cond (B,T,D), register_cond (B,T,D), mel_base_norm (B,100,T))``."""
        bsz, _, n_frames = content.shape

        # 1) Anti-manliness content bottleneck
        c_norm = self.content_in_norm(content.float()).to(content.dtype)
        bn = self.content_bn(c_norm)
        if self.training and self.content_noise_std > 0.0:
            bn = bn + torch.randn_like(bn) * self.content_noise_std
            # Random channel dropout (10%) discourages overfitting to residual speaker dims
            ch_mask = (torch.rand(bsz, bn.shape[1], 1, device=bn.device) > 0.10).to(bn.dtype)
            bn = bn * ch_mask
        c_feat = self.content_out(bn)  # (B, D, T)

        # 2) Clean expressive prosody bus
        log_f0 = torch.where(
            target_f0 > 1.0,
            (torch.log(target_f0.clamp_min(1.0)) - math.log(260.0)) / 0.6,
            torch.zeros_like(target_f0),
        )
        prosody = torch.cat([log_f0, uv, rms, hnr, flux], dim=1)  # (B, 5, T)
        p_feat = self.prosody_proj(prosody)

        # 3) Register-aware target anime speaker conditioning with CFG dropout
        spk = self.spk_emb(speaker_id)  # (B, S)
        if force_uncond:
            spk = self.null_spk.expand(bsz, -1)
        elif self.training and self.cfg_drop_prob > 0.0:
            keep = (torch.rand(bsz, 1, device=spk.device) >= self.cfg_drop_prob).to(spk.dtype)
            spk = keep * spk + (1.0 - keep) * self.null_spk

        spk_t = spk.unsqueeze(-1).expand(bsz, -1, n_frames)
        reg = self.register_mlp(torch.cat([spk_t, prosody], dim=1))  # (B, D, T)

        # 4) Deterministic base mel in normalized space
        base_in = torch.cat([c_feat + p_feat, reg], dim=1)
        mel_base_norm = self.base_head(base_in)  # (B, 100, T)

        frame_cond = (c_feat + p_feat).transpose(1, 2)  # (B, T, D)
        reg_cond = reg.transpose(1, 2)  # (B, T, D)
        return frame_cond, reg_cond, mel_base_norm


class _DeltaNetHybridBlock(nn.Module):
    """Single block in the 3:1 Gated DeltaNet + Local RoPE Attention hybrid backbone."""

    def __init__(self, dim: int, num_heads: int, *, use_attn: bool) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.mixer: nn.Module = (
            LocalRoPEAttention(dim, num_heads=num_heads, window=64)
            if use_attn
            else ChunkedGatedDeltaNet(dim, num_heads=num_heads, chunk_size=32, bidirectional=True)
        )
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, mult=2.67)
        self.adaln = AdaLNZeroMod(dim, dim)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        sh1, sc1, g1, sh2, sc2, g2 = self.adaln(c)
        x = x + g1 * self.mixer(self.norm1(x) * (1.0 + sc1) + sh1)
        return x + g2 * self.ffn(self.norm2(x) * (1.0 + sc2) + sh2)


class DeltaNetHybridBackbone(nn.Module):
    """2026 Flagship: 3:1 Hybrid Gated DeltaNet + Local RoPE Attention + SwiGLU + AdaLN-Zero."""

    def __init__(self, dim: int = 384, num_layers: int = 8, num_heads: int = 8) -> None:
        """Initialize 8 layers with 3:1 DeltaNet-to-LocalAttention interleaving."""
        super().__init__()
        self.layers = nn.ModuleList([
            _DeltaNetHybridBlock(dim, num_heads, use_attn=(i % 4 == 3)) for i in range(num_layers)
        ])
        self.final_norm = RMSNorm(dim)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """Process ``x (B, T, D)`` conditioned on ``c (B, T, D)``."""
        for layer in self.layers:
            x = layer(x, c)
        return self.final_norm(x)


class _RWKV7Block(nn.Module):
    """RWKV-7 ('Goose') Generalized Delta Time-Mix + xIELU Channel-Mix + DyT + AdaLN-Zero."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = DyT(dim)
        self.time_mix = RWKV7TimeMix(dim, num_heads=num_heads, chunk_size=32)
        self.norm2 = DyT(dim)
        self.chan_mix = XIELUFFN(dim, mult=3.0)
        self.adaln = AdaLNZeroMod(dim, dim)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        sh1, sc1, g1, sh2, sc2, g2 = self.adaln(c)
        x = x + g1 * self.time_mix(self.norm1(x) * (1.0 + sc1) + sh1)
        return x + g2 * self.chan_mix(self.norm2(x) * (1.0 + sc2) + sh2)


class RWKV7Backbone(nn.Module):
    """2026 O(1) Streaming Backbone: RWKV-7 ('Goose') + xIELU + DyT."""

    def __init__(self, dim: int = 384, num_layers: int = 8, num_heads: int = 8) -> None:
        """Initialize stacked RWKV-7 + xIELU + DyT layers."""
        super().__init__()
        self.layers = nn.ModuleList([_RWKV7Block(dim, num_heads) for _ in range(num_layers)])
        self.final_norm = DyT(dim)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """Process ``x (B, T, D)`` with O(1) state-compatible RWKV-7 stack."""
        for layer in self.layers:
            x = layer(x, c)
        return self.final_norm(x)


class ConvNeXtSnakeUNetBackbone(nn.Module):
    """Multi-scale ConvNeXt-v2 (GRN) + SnakeBeta U-Net with long skip connections."""

    def __init__(self, dim: int = 384, num_layers: int = 8) -> None:
        """Initialize dilated multi-scale ConvNeXt-v2 SnakeBeta encoder-decoder with skips."""
        super().__init__()
        half = num_layers // 2
        dilations = [1, 2, 4, 1]
        self.enc_blocks = nn.ModuleList([
            ConvNeXtV2SnakeBlock(dim, dim, kernel_size=7, dilation=dilations[i % len(dilations)])
            for i in range(half)
        ])
        self.dec_blocks = nn.ModuleList([
            ConvNeXtV2SnakeBlock(dim, dim, kernel_size=7, dilation=dilations[i % len(dilations)])
            for i in range(half)
        ])
        self.skip_projs = nn.ModuleList([nn.Linear(dim * 2, dim, bias=False) for _ in range(half)])
        self.final_norm = RMSNorm(dim)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """Run U-Net skip-connected ConvNeXt-v2 SnakeBeta stack on ``(B, T, D)``."""
        skips: list[Tensor] = []
        for blk in self.enc_blocks:
            x = blk(x, c)
            skips.append(x)
        for blk, proj, sk in zip(self.dec_blocks, self.skip_projs, reversed(skips), strict=True):
            x = proj(torch.cat([x, sk], dim=-1))
            x = blk(x, c)
        return self.final_norm(x)


@dataclass
class V2TrainLoss:
    """Structured loss breakdown returned by ``ResidualMeanFlowVC.compute_loss``."""

    total: Tensor
    base_l1: Tensor
    flow_l1: Tensor
    shortcut_l1: Tensor


class ResidualMeanFlowVC(nn.Module):
    """Unified 2026 Zero-GAN Residual Shortcut / MeanFlow Mel Voice Conversion model.

    Learns:
    1. Deterministic base mel ``mel_base_norm`` (fast convergence to crisp speech).
    2. Residual average velocity ``u_theta(z_t, t, d, cond)`` mapping noise ``z_0 ~ N(0, I)``
       to residual ``x_1 = mel_gt_norm - mel_base_norm.detach()`` in 1..4 steps with CFG!
    """

    mel_weights: Tensor

    def __init__(
        self,
        arch: V2ArchName,
        num_speakers: int,
        *,
        model_dim: int = 384,
        num_layers: int = 8,
        num_heads: int = 8,
        content_dim: int = WAVLM_DIM,
    ) -> None:
        """Build selected 2026 backbone + ConditionEncoderV2 + Shortcut MeanFlow heads."""
        super().__init__()
        self.arch = arch
        self.model_dim = model_dim
        self.cond_enc = ConditionEncoderV2(
            num_speakers=num_speakers,
            model_dim=model_dim,
            content_in_dim=content_dim,
        )
        self.t_emb = SinusoidalScalarEmbedding(model_dim)
        self.d_emb = SinusoidalScalarEmbedding(model_dim)

        # Input projection fuses noisy residual z_t + base mel + content/prosody condition
        self.mel_in = nn.Linear(BIGVGAN_N_MELS * 2 + model_dim, model_dim)

        if arch == "deltanet_meanflow":
            self.backbone: nn.Module = DeltaNetHybridBackbone(model_dim, num_layers, num_heads)
        elif arch == "rwkv7_resflow":
            self.backbone = RWKV7Backbone(model_dim, num_layers, num_heads)
        elif arch == "convnext_snake_cfm":
            self.backbone = ConvNeXtSnakeUNetBackbone(model_dim, num_layers)
        else:
            msg = f"Unknown v2 architecture: {arch}"
            raise ValueError(msg)

        self.out_proj = nn.Linear(model_dim, BIGVGAN_N_MELS)
        # Anime-clarity frequency weighting emphasizing 2-10 kHz sparkle bands
        w = torch.ones(BIGVGAN_N_MELS, dtype=torch.float32)
        w[int(BIGVGAN_N_MELS * 0.42) : int(BIGVGAN_N_MELS * 0.92)] = 1.4
        w /= w.mean()
        self.register_buffer("mel_weights", w.view(1, BIGVGAN_N_MELS, 1), persistent=False)

    def predict_velocity(
        self,
        z_t: Tensor,
        t: Tensor,
        d: Tensor,
        *,
        frame_cond: Tensor,
        reg_cond: Tensor,
        mel_base_norm: Tensor,
    ) -> Tensor:
        """Predict average velocity ``u(z_t, t, d, cond)`` in ``(B, 100, T)``."""
        z_t_last = z_t.transpose(1, 2)  # (B, T, 100)
        base_last = mel_base_norm.detach().transpose(1, 2)  # (B, T, 100)
        x = self.mel_in(torch.cat([z_t_last, base_last, frame_cond], dim=-1))
        td = (self.t_emb(t) + self.d_emb(d)).unsqueeze(1)  # (B, 1, D)
        c = reg_cond + td
        h = self.backbone(x, c)
        return self.out_proj(h).transpose(1, 2)  # (B, 100, T)

    def compute_loss(
        self,
        *,
        mel_gt: Tensor,
        content: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
        ema_model: ResidualMeanFlowVC | None = None,
        shortcut_frac: float = 0.25,
    ) -> V2TrainLoss:
        """Compute pure Zero-GAN Residual Shortcut / MeanFlow training loss."""
        bsz = mel_gt.shape[0]
        device = mel_gt.device
        mel_gt_norm = normalize_mel(mel_gt.float())

        frame_cond, reg_cond, mel_base_norm = self.cond_enc(
            content=content,
            target_f0=target_f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            flux=flux,
            speaker_id=speaker_id,
        )

        # 1) Deterministic base mel loss (clarity-weighted L1 — fast convergence!)
        mel_w = self.mel_weights.to(device=device, dtype=torch.float32)
        base_l1 = (torch.abs(mel_base_norm.float() - mel_gt_norm) * mel_w).mean()

        # Target residual x_1 = clean mel - detached base mel
        x1 = (mel_gt_norm - mel_base_norm.detach().float()).to(mel_base_norm.dtype)
        x0 = torch.randn_like(x1)

        # Split batch into 75% exact Rectified Flow (d=0) + 25% Shortcut MeanFlow consistency (d>0)
        n_short = int(bsz * shortcut_frac) if (ema_model is not None and bsz >= 4) else 0
        n_flow = bsz - n_short

        # --- Flow Matching slice (Logit-Normal t sampling for faster formant convergence) ---
        u_norm = torch.randn(n_flow, device=device)
        t_flow = torch.sigmoid(u_norm).clamp(1e-3, 1.0 - 1e-3)
        d_flow = torch.zeros(n_flow, device=device)
        t_b = t_flow.view(n_flow, 1, 1).to(x1.dtype)
        z_t_flow = (1.0 - t_b) * x0[:n_flow] + t_b * x1[:n_flow]
        v_target = (x1[:n_flow] - x0[:n_flow]).float()

        v_pred = self.predict_velocity(
            z_t_flow,
            t_flow,
            d_flow,
            frame_cond=frame_cond[:n_flow],
            reg_cond=reg_cond[:n_flow],
            mel_base_norm=mel_base_norm[:n_flow],
        )
        flow_l1 = (
            F.smooth_l1_loss(v_pred.float(), v_target, reduction="none", beta=0.5) * mel_w
        ).mean()

        # --- Shortcut / MeanFlow self-consistency slice (enables 1-NFE & 4-NFE!) ---
        shortcut_l1 = flow_l1.new_zeros(())
        if n_short > 0 and ema_model is not None:
            # Sample dyadic step sizes d in {1/8, 1/4, 1/2, 1.0}
            d_choices = torch.tensor([0.125, 0.25, 0.5, 1.0], device=device)
            d_idx = torch.randint(0, len(d_choices), (n_short,), device=device)
            d_short = d_choices[d_idx]
            half_d = 0.5 * d_short
            # Sample valid t in [0, 1 - d]
            t_short = torch.rand(n_short, device=device) * (1.0 - d_short).clamp_min(1e-4)

            t_sb = t_short.view(n_short, 1, 1).to(x1.dtype)
            z_t_s = (1.0 - t_sb) * x0[n_flow:] + t_sb * x1[n_flow:]

            with torch.no_grad():
                fc_s = frame_cond[n_flow:].detach()
                rc_s = reg_cond[n_flow:].detach()
                mb_s = mel_base_norm[n_flow:].detach()
                u1 = ema_model.predict_velocity(
                    z_t_s, t_short, half_d, frame_cond=fc_s, reg_cond=rc_s, mel_base_norm=mb_s
                )
                z_mid = z_t_s + half_d.view(n_short, 1, 1).to(z_t_s.dtype) * u1
                u2 = ema_model.predict_velocity(
                    z_mid,
                    (t_short + half_d).clamp_max(1.0),
                    half_d,
                    frame_cond=fc_s,
                    reg_cond=rc_s,
                    mel_base_norm=mb_s,
                )
                u_target = 0.5 * (u1.float() + u2.float())

            u_pred = self.predict_velocity(
                z_t_s,
                t_short,
                d_short,
                frame_cond=frame_cond[n_flow:],
                reg_cond=reg_cond[n_flow:],
                mel_base_norm=mel_base_norm[n_flow:],
            )
            shortcut_l1 = (
                F.smooth_l1_loss(u_pred.float(), u_target, reduction="none", beta=0.5) * mel_w
            ).mean()

        total = 1.5 * base_l1 + flow_l1 + 0.5 * shortcut_l1
        return V2TrainLoss(
            total=total,
            base_l1=base_l1,
            flow_l1=flow_l1,
            shortcut_l1=shortcut_l1,
        )

    @torch.no_grad()
    def sample_mel(
        self,
        *,
        content: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
        steps: int = 4,
        cfg_scale: float = 1.75,
        seed: int | None = None,
    ) -> Tensor:
        """Generate target BigVGAN-v2 log-mel ``(B, 100, T)`` in 1..N Shortcut/MeanFlow steps."""
        bsz, _, n_frames = content.shape
        device = content.device
        fc_cond, rc_cond, base_cond = self.cond_enc(
            content=content,
            target_f0=target_f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            flux=flux,
            speaker_id=speaker_id,
            force_uncond=False,
        )

        use_cfg = cfg_scale > 1.001
        if use_cfg:
            fc_uncond, rc_uncond, base_uncond = self.cond_enc(
                content=content,
                target_f0=target_f0,
                uv=uv,
                rms=rms,
                hnr=hnr,
                flux=flux,
                speaker_id=speaker_id,
                force_uncond=True,
            )
        else:
            fc_uncond, rc_uncond, base_uncond = fc_cond, rc_cond, base_cond

        if steps <= 0:
            return denormalize_mel(base_cond.float())

        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        z = torch.randn(
            (bsz, BIGVGAN_N_MELS, n_frames), device=device, dtype=base_cond.dtype, generator=gen
        )
        dt = 1.0 / float(steps)
        d_tensor = torch.full((bsz,), dt, device=device)

        for i in range(steps):
            t_val = i * dt
            t_tensor = torch.full((bsz,), t_val, device=device)
            u_c = self.predict_velocity(
                z, t_tensor, d_tensor, frame_cond=fc_cond, reg_cond=rc_cond, mel_base_norm=base_cond
            )
            if use_cfg:
                u_u = self.predict_velocity(
                    z,
                    t_tensor,
                    d_tensor,
                    frame_cond=fc_uncond,
                    reg_cond=rc_uncond,
                    mel_base_norm=base_uncond,
                )
                u = u_u + cfg_scale * (u_c - u_u)
            else:
                u = u_c
            z = z + dt * u

        mel_norm = base_cond.float() + z.float()
        return denormalize_mel(mel_norm)
