"""Architecture 2: FlowInstrument — 1-Step MeanFlow / Rectified Flow Matching DiT + NSF-iSTFT.

Models the full cute-anime acoustic distribution via Flow Matching with an optional
1-step consistency shortcut (supports 1-step real-time or multi-step studio quality):
- Optional Condition Bus + GRL Anti-Manliness Bottleneck
- F0-Aware Register-Conditioned AdaLN-Zero DiT operating on target mel latents
- Differentiable NSF-iSTFT neural mel-to-wave vocoder head
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import AudioConfig, FeatureConfig, ModelConfig
from .common import (
    F0AwareRegisterConditioner,
    GenderSpeakerAdversarialHead,
    MatryoshkaConvNeXtBlock,
    ModelOutput,
    NSFiSTFTHead,
    OptionalConditionBus,
)


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous sinusoidal timestep embedding for flow matching times ``(t, dt)``."""

    def __init__(self, dim: int) -> None:
        """Initialize projection MLP."""
        super().__init__()
        self.dim = dim
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, t: Tensor) -> Tensor:
        """Embed scalar timesteps ``(B,)`` into ``(B, dim)``."""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        h = F.silu(self.fc1(emb.to(dtype=self.fc1.weight.dtype)))
        return self.fc2(h)


class AdaLNDiTBlock(nn.Module):
    """Chunk/local-compatible Diffusion Transformer block with AdaLN-Zero modulation."""

    def __init__(self, dim: int, num_heads: int, causal: bool = False) -> None:
        """Initialize attention, SwiGLU-like FFN, and AdaLN modulation."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 3),
            nn.GELU(),
            nn.Linear(dim * 3, dim),
        )
        ada_lin = nn.Linear(dim, dim * 6)
        nn.init.zeros_(ada_lin.weight)
        nn.init.zeros_(ada_lin.bias)
        self.ada = nn.Sequential(nn.SiLU(), ada_lin)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """Transform ``x (B, T, D)`` conditioned on frame-level ``cond (B, T, D)``."""
        bsz, seq_len, dim = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1) + shift1
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + gate1 * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        return x + gate2 * self.ffn(h2)


class FlowInstrumentModel(nn.Module):
    """MeanFlow / Rectified Flow Matching DiT acoustic generator + NSF-iSTFT vocoder."""

    def __init__(
        self,
        audio_cfg: AudioConfig,
        feat_cfg: FeatureConfig,
        model_cfg: ModelConfig,
    ) -> None:
        """Build condition bus, GRL head, Flow DiT backbone, and NSF-iSTFT vocoder."""
        super().__init__()
        self.audio_cfg = audio_cfg
        self.feat_cfg = feat_cfg
        self.model_cfg = model_cfg
        self.n_mels = audio_cfg.n_mels
        dim = model_cfg.flow_dim

        self.condition_bus = OptionalConditionBus(
            audio_cfg=audio_cfg,
            feat_cfg=feat_cfg,
            bottleneck_dim=model_cfg.bottleneck_dim,
        )
        self.grl_head = (
            GenderSpeakerAdversarialHead(
                bottleneck_dim=model_cfg.bottleneck_dim,
                num_speakers=model_cfg.num_speakers,
                grl_lambda=model_cfg.grl_lambda,
            )
            if model_cfg.use_grl_disentangle
            else None
        )
        self.register_cond = F0AwareRegisterConditioner(
            num_speakers=model_cfg.num_speakers,
            speaker_dim=model_cfg.speaker_dim,
            out_dim=dim,
        )
        self.time_emb = SinusoidalTimeEmbedding(dim)
        self.dt_emb = SinusoidalTimeEmbedding(dim)
        self.mel_in = nn.Linear(self.n_mels + model_cfg.bottleneck_dim, dim)
        self.dit_blocks = nn.ModuleList(
            [
                AdaLNDiTBlock(dim=dim, num_heads=model_cfg.flow_heads, causal=model_cfg.causal)
                for _ in range(model_cfg.flow_layers)
            ]
        )
        self.mel_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, self.n_mels))

        # Lightweight ConvNeXt + NSF-iSTFT vocoder mapping generated mel -> waveform
        voc_dim = min(model_cfg.hidden_dim, 320)
        self.voc_dim = voc_dim
        self.voc_in = nn.Conv1d(self.n_mels, voc_dim, kernel_size=3, padding=1)
        self.voc_cond_proj = nn.Conv1d(dim, voc_dim, kernel_size=1)
        self.voc_blocks = nn.ModuleList(
            [
                MatryoshkaConvNeXtBlock(
                    dim=voc_dim,
                    cond_dim=voc_dim,
                    kernel_size=7,
                    dilation=1 if i % 2 == 0 else 2,
                    causal=model_cfg.causal,
                    lookahead_frames=model_cfg.lookahead_frames if i == 0 else 0,
                )
                for i in range(4)
            ]
        )
        self.head = NSFiSTFTHead(
            in_dim=voc_dim,
            audio_cfg=audio_cfg,
            n_harmonics=model_cfg.nsf_harmonics,
        )

    def predict_velocity(
        self,
        x_t: Tensor,
        bottleneck: Tensor,
        reg_cond: Tensor,
        t: Tensor,
        dt: Tensor,
        active_layers: int | None = None,
    ) -> Tensor:
        """Predict average/instantaneous flow velocity ``v(x_t, t, dt)`` of shape ``(B, M, T)``."""
        inp = torch.cat([x_t, bottleneck], dim=1).transpose(1, 2)  # (B, T, M + D_b)
        h = self.mel_in(inp)
        t_c = (self.time_emb(t) + self.dt_emb(dt)).unsqueeze(1)  # (B, 1, D)
        cond = reg_cond.transpose(1, 2) + t_c
        n_blk = len(self.dit_blocks) if active_layers is None else active_layers
        for i in range(n_blk):
            h = self.dit_blocks[i](h, cond)
        return self.mel_out(h).transpose(1, 2)

    def sample_mel(
        self,
        bottleneck: Tensor,
        reg_cond: Tensor,
        num_steps: int | None = None,
        active_layers: int | None = None,
    ) -> Tensor:
        """Generate target log-mel in 1 step (MeanFlow shortcut) or ``num_steps`` Euler steps."""
        steps = self.model_cfg.flow_default_steps if num_steps is None else max(1, num_steps)
        bsz, _, n_frames = bottleneck.shape
        x = torch.randn(
            bsz, self.n_mels, n_frames, device=bottleneck.device, dtype=bottleneck.dtype
        )
        dt_val = 1.0 / steps
        dt = torch.full((bsz,), dt_val, device=bottleneck.device, dtype=torch.float32)
        for i in range(steps):
            t = torch.full((bsz,), i * dt_val, device=bottleneck.device, dtype=torch.float32)
            v = self.predict_velocity(x, bottleneck, reg_cond, t, dt, active_layers=active_layers)
            x = x + dt_val * v
        return x

    def forward(
        self,
        *,
        whitened: Tensor,
        yingram: Tensor | None,
        log_mag: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
        ssl_feat: Tensor | None = None,
        target_mel: Tensor | None = None,
        width_scale: float = 1.0,
        pitch_lock: float = 0.85,
        force_drop_ssl: bool = False,
        force_drop_f0: bool = False,
        grl_lambda: float | None = None,
        num_steps: int | None = None,
    ) -> ModelOutput:
        """Run Flow Matching + MeanFlow training loss and NSF-iSTFT synthesis."""
        del log_mag
        bottleneck = self.condition_bus(
            whitened=whitened,
            yingram=yingram,
            target_f0=target_f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            flux=flux,
            ssl_feat=ssl_feat,
            force_drop_ssl=force_drop_ssl,
            force_drop_f0=force_drop_f0,
        )

        adv_spk: Tensor | None = None
        adv_gen: Tensor | None = None
        if self.grl_head is not None:
            adv_spk, adv_gen = self.grl_head(bottleneck, lambd=grl_lambda)

        reg_cond = self.register_cond(
            speaker_id=speaker_id,
            target_f0=target_f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            pitch_lock=pitch_lock,
        )

        # Elastic depth slicing for Matryoshka scale
        active_layers = max(2, int(round(len(self.dit_blocks) * width_scale)))
        active_layers = min(active_layers, len(self.dit_blocks))

        flow_loss: Tensor | None = None
        if self.training and target_mel is not None:
            bsz = target_mel.shape[0]
            dev = target_mel.device
            # Normalize mel roughly into O(1) range for clean flow matching trajectories
            mel_norm = (target_mel.to(bottleneck.dtype) + 5.0) / 5.0
            noise = torch.randn_like(mel_norm)
            t = torch.rand(bsz, device=dev, dtype=torch.float32)
            t_view = t.view(bsz, 1, 1).to(mel_norm.dtype)
            x_t = (1.0 - t_view) * noise + t_view * mel_norm
            target_v = mel_norm - noise

            # Instantaneous flow-matching loss (dt = 0)
            dt_zero = torch.zeros_like(t)
            pred_v = self.predict_velocity(
                x_t, bottleneck, reg_cond, t, dt_zero, active_layers=active_layers
            )
            fm_loss = F.mse_loss(pred_v.float(), target_v.float())

            # 1-step MeanFlow shortcut loss (t = 0, dt = 1 -> direct jump from noise to target_mel)
            t_zero = torch.zeros_like(t)
            dt_one = torch.ones_like(t)
            pred_one_step_v = self.predict_velocity(
                noise, bottleneck, reg_cond, t_zero, dt_one, active_layers=active_layers
            )
            pred_mel_norm = noise + pred_one_step_v
            one_step_loss = F.l1_loss(pred_mel_norm.float(), mel_norm.float())
            flow_loss = fm_loss + 0.5 * one_step_loss

            # Feed predicted 1-step mel into vocoder (aligned training — zero train/test mismatch!)
            pred_mel = pred_mel_norm * 5.0 - 5.0
        else:
            pred_mel_norm = self.sample_mel(
                bottleneck, reg_cond, num_steps=num_steps, active_layers=active_layers
            )
            pred_mel = pred_mel_norm * 5.0 - 5.0

        voc_cond = self.voc_cond_proj(reg_cond)
        h = self.voc_in(pred_mel.to(self.voc_in.weight.dtype))
        for blk in self.voc_blocks:
            h = blk(h, voc_cond, width_scale=1.0)

        wav, pred_log_mag = self.head(
            h,
            target_f0=target_f0,
            uv=uv,
            pitch_lock=pitch_lock,
            width_scale=1.0,
        )
        return ModelOutput(
            wav=wav,
            log_mag=pred_log_mag,
            bottleneck=bottleneck,
            adv_speaker_logits=adv_spk,
            adv_gender_logits=adv_gen,
            flow_loss=flow_loss,
        )
