"""Zero-GAN Improved MeanFlow VC Architectures with Clean-x1 Manifold Prediction & CFG-Zero*.

All three models operate in exact BigVGAN-v2 100-band 24 kHz normalized log-mel space
and combine:
1. Orthogonal anti-manliness Content + Prosody + F0-Aware Timbre Adaptor (YingMusic-SVC)
   with independent condition dropout for live user adherence sliders:
   ``pitch_adherence``, ``breathiness_adherence``, ``timbre_strength``, ``formant_cuteness``.
2. Unified Full-Mel Flow Coordinate Space (``residual_mode=False`` default): both conditional
   and unconditional CFG-Zero* branches share the exact same target origin ``x1 = norm(mel_gt)``,
   eliminating CFG coordinate-origin hiss while retaining ``base_head`` as a fast warmup
   conditioning anchor & ``steps=0`` preview.
3. Clean-x1 Manifold Parameterization (``flow_param="x1"`` default, optional ``"v"``):
   predicts clean mel endpoints directly on the speech manifold with ``d=0``-anchored dyadic
   MeanFlow consistency (1-step realtime + 2nd-order Midpoint/Heun studio ODE integration).
4. Gentle Clamped Variance Weighting (``hf_boost=0.0`` default) + Temporal & Spectral-Continuity
   Differential-Mel loss + Dispersive Loss.

Three Genuinely Distinct Backbones:
- ``zipformer_mhc``: Multi-scale U-Net Zipformer (DoubleSwish + ConvModule + RoPE Value-Residual
  Attention) + DeepSeek mHC (Manifold-Constrained Hyper-Connections)
- ``deltaproduct_mhc``: 3:1 Hybrid DeltaProduct (n_h=2 Householder Gated DeltaNet) + Local RoPE
  Value-Residual Attention + DeepSeek mHC + SwiGLU
- ``rwkv7_convnext_snake``: O(1) Streaming RWKV-7 ("Goose") + ConvNeXt-v2 (GRN) SnakeBeta
  + DyT + xIELU
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from voicepaw2.content import DEFAULT_CONTENT_DIM
from voicepaw2.vocoder import BIGVGAN_N_MELS, denormalize_mel, normalize_mel

from .blocks import (
    XIELUFFN,
    AdaLNZeroMod,
    ConvNeXtV2SnakeBlock,
    DeltaProductLayer,
    DoubleSwishFFN,
    DyT,
    FSQBottleneck,
    LocalRoPEAttention,
    ManifoldHyperConnection,
    RMSNorm,
    RWKV7TimeMix,
    SwiGLUFFN,
    ZipformerConvModule,
)

if TYPE_CHECKING:
    from voicepaw2.config import ArchName, BottleneckType, FlowParam, OdeSolver

ALL_ARCHS: tuple[ArchName, ...] = (
    "zipformer_mhc",
    "deltaproduct_mhc",
    "rwkv7_convnext_snake",
)


class SinusoidalScalarEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time ``t`` or interval size ``d``."""

    def __init__(self, dim: int) -> None:
        """Initialize two-layer MLP over Fourier scalar features."""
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


class OrthogonalConditionEncoder(nn.Module):
    """Orthogonal Anti-Manliness Content + Prosody + F0-Aware Anime Timbre Conditioner."""

    def __init__(
        self,
        num_speakers: int,
        model_dim: int,
        *,
        content_in_dim: int = DEFAULT_CONTENT_DIM,
        bottleneck_dim: int = 64,
        bottleneck_type: BottleneckType = "tanh",
        speaker_dim: int = 128,
        drop_spk_prob: float = 0.12,
        drop_f0_prob: float = 0.12,
        drop_breath_prob: float = 0.12,
        content_noise_std: float = 0.06,
    ) -> None:
        """Initialize anti-manliness bottleneck, F0-aware timbre adaptor & base mel head."""
        super().__init__()
        self.drop_spk_prob = drop_spk_prob
        self.drop_f0_prob = drop_f0_prob
        self.drop_breath_prob = drop_breath_prob
        self.content_noise_std = content_noise_std
        self.bottleneck_type = bottleneck_type

        self.content_in_norm = RMSNorm(content_in_dim)
        self.content_bn = nn.Sequential(
            nn.Conv1d(content_in_dim, 192, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(192, bottleneck_dim, kernel_size=1),
            nn.Tanh(),
        )
        self.fsq: FSQBottleneck | None = (
            FSQBottleneck(bottleneck_dim) if bottleneck_type == "fsq" else None
        )
        self.content_out = nn.Conv1d(bottleneck_dim, model_dim, kernel_size=3, padding=1)

        # Orthogonal prosody projections: pitch [log_f0, uv] and expression [rms, hnr, flux]
        self.pitch_proj = nn.Sequential(
            nn.Conv1d(2, model_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(model_dim // 2, model_dim, kernel_size=1),
        )
        self.expr_proj = nn.Sequential(
            nn.Conv1d(3, model_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(model_dim // 2, model_dim, kernel_size=1),
        )

        # Global speaker embedding + F0-Aware Timbre Adaptor
        self.spk_emb = nn.Embedding(num_speakers, speaker_dim)
        self.null_spk = nn.Parameter(torch.zeros(1, speaker_dim))
        self.global_spk_proj = nn.Linear(speaker_dim, model_dim)
        self.f0_timbre_adaptor = nn.Sequential(
            nn.Conv1d(speaker_dim + 4, model_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(model_dim, model_dim, kernel_size=1),
        )
        self.f0_timbre_alpha = nn.Parameter(torch.tensor(0.25))

        # Auxiliary deterministic base mel predictor (conditioning anchor & steps=0 preview)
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
        force_uncond_spk: bool = False,
        pitch_adherence: float = 1.0,
        breathiness_adherence: float = 1.0,
        formant_cuteness: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(frame_cond (B,T,D), reg_cond (B,T,D), mel_base_norm (B,100,T))``."""
        bsz, _, n_frames = content.shape

        # 1) Anti-manliness content bottleneck
        c_norm = self.content_in_norm(content.transpose(1, 2)).transpose(1, 2)
        bn = self.content_bn(c_norm)
        if self.fsq is not None:
            bn = self.fsq(bn)
        if self.training and self.content_noise_std > 0.0:
            bn = bn + torch.randn_like(bn) * self.content_noise_std
            ch_mask = (torch.rand(bsz, bn.shape[1], 1, device=bn.device) > 0.10).to(bn.dtype)
            bn = bn * ch_mask
        c_feat = self.content_out(bn)  # (B, D, T)

        # 2) Orthogonal pitch & breathiness/expression buses with independent dropout
        log_f0 = torch.where(
            target_f0 > 1.0,
            (torch.log(target_f0.clamp_min(1.0)) - math.log(260.0)) / 0.6,
            torch.zeros_like(target_f0),
        )
        if self.training and self.drop_f0_prob > 0.0:
            keep_f0 = (torch.rand(bsz, 1, 1, device=log_f0.device) >= self.drop_f0_prob).to(
                log_f0.dtype
            )
            pitch_in = torch.cat([log_f0 * keep_f0, uv * keep_f0], dim=1)
        else:
            p_scale = max(0.0, min(1.0, float(pitch_adherence)))
            pitch_in = torch.cat([log_f0 * p_scale, uv * p_scale], dim=1)

        if self.training and self.drop_breath_prob > 0.0:
            keep_br = (torch.rand(bsz, 1, 1, device=hnr.device) >= self.drop_breath_prob).to(
                hnr.dtype
            )
            hnr_in = hnr * keep_br
            flux_in = flux * keep_br
        else:
            b_scale = max(0.0, min(1.0, float(breathiness_adherence)))
            hnr_in = hnr * b_scale
            flux_in = flux * b_scale

        p_feat = self.pitch_proj(pitch_in)
        e_feat = self.expr_proj(torch.cat([rms, hnr_in, flux_in], dim=1))

        # 3) Global speaker + F0-Aware Timbre Adaptor with CFG dropout
        spk = self.spk_emb(speaker_id)  # (B, S)
        if force_uncond_spk:
            spk = self.null_spk.expand(bsz, -1)
        elif self.training and self.drop_spk_prob > 0.0:
            keep_spk = (torch.rand(bsz, 1, device=spk.device) >= self.drop_spk_prob).to(spk.dtype)
            spk = keep_spk * spk + (1.0 - keep_spk) * self.null_spk

        reg_global = self.global_spk_proj(spk).unsqueeze(-1).expand(bsz, -1, n_frames)
        cute_bias = torch.full_like(log_f0, float(formant_cuteness) * 0.25)
        spk_t = spk.unsqueeze(-1).expand(bsz, -1, n_frames)
        adapt_in = torch.cat([spk_t, log_f0 + cute_bias, uv, rms, hnr_in], dim=1)
        reg_delta = self.f0_timbre_adaptor(adapt_in)
        reg = reg_global + self.f0_timbre_alpha * reg_delta

        # 4) Auxiliary deterministic base mel in normalized space
        frame_fused = c_feat + p_feat + e_feat
        mel_base_norm = self.base_head(torch.cat([frame_fused, reg], dim=1))
        return frame_fused.transpose(1, 2), reg.transpose(1, 2), mel_base_norm


class _ZipformerMHCBlock(nn.Module):
    """Zipformer block with RoPE Value-Residual Attention + ConvModule + DoubleSwish + mHC."""

    def __init__(self, dim: int, num_heads: int, num_streams: int = 4) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = LocalRoPEAttention(dim, num_heads=num_heads, window=64)
        self.conv = ZipformerConvModule(dim, kernel_size=7)
        self.norm2 = RMSNorm(dim)
        self.ffn = DoubleSwishFFN(dim, mult=3.0)
        self.adaln = AdaLNZeroMod(dim, dim)
        self.mhc1 = ManifoldHyperConnection(num_streams=num_streams)
        self.mhc2 = ManifoldHyperConnection(num_streams=num_streams)

    def forward(
        self, streams: Tensor, c: Tensor, v_first: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        sh1, sc1, g1, sh2, sc2, g2 = self.adaln(c)
        x1 = self.mhc1.read_stream(streams)
        h1_in = self.norm1(x1) * (1.0 + sc1) + sh1
        attn_out, v = self.attn(h1_in, v_first=v_first)
        conv_out = self.conv(h1_in)
        streams = self.mhc1.write_stream(streams, g1 * (attn_out + conv_out))

        x2 = self.mhc2.read_stream(streams)
        h2 = self.ffn(self.norm2(x2) * (1.0 + sc2) + sh2)
        streams = self.mhc2.write_stream(streams, g2 * h2)
        return streams, v


class ZipformerMHCBackbone(nn.Module):
    """Multi-Scale U-Net Zipformer + DeepSeek mHC + ResFormer Value-Residual Attention."""

    def __init__(
        self, dim: int = 384, num_layers: int = 8, num_heads: int = 8, num_streams: int = 4
    ) -> None:
        """Initialize 3-stage (1x -> 2x -> 1x) U-Net Zipformer with 4-stream mHC routing."""
        super().__init__()
        self.num_streams = num_streams
        n_fine = max(1, num_layers // 4)
        n_mid = max(2, num_layers - 2 * n_fine)
        self.enc_layers = nn.ModuleList([
            _ZipformerMHCBlock(dim, num_heads, num_streams=num_streams) for _ in range(n_fine)
        ])
        self.mid_layers = nn.ModuleList([
            _ZipformerMHCBlock(dim, num_heads, num_streams=num_streams) for _ in range(n_mid)
        ])
        self.dec_layers = nn.ModuleList([
            _ZipformerMHCBlock(dim, num_heads, num_streams=num_streams) for _ in range(n_fine)
        ])
        self.skip_fuse = nn.Linear(dim * 2, dim, bias=False)
        self.final_norm = RMSNorm(dim)

    def _downsample(self, x: Tensor) -> Tensor:
        if x.ndim == 3:
            t_new = max(1, (x.shape[1] + 1) // 2)
            return F.interpolate(
                x.transpose(1, 2), size=t_new, mode="linear", align_corners=False
            ).transpose(1, 2)
        bsz, t_len, n_s, dim = x.shape
        t_new = max(1, (t_len + 1) // 2)
        flat = x.reshape(bsz, t_len, n_s * dim).transpose(1, 2)
        pooled = F.interpolate(flat, size=t_new, mode="linear", align_corners=False).transpose(1, 2)
        return pooled.reshape(bsz, t_new, n_s, dim)

    def _upsample(self, x: Tensor, target_t: int) -> Tensor:
        bsz, t_len, n_s, dim = x.shape
        flat = x.reshape(bsz, t_len, n_s * dim).transpose(1, 2)
        up = F.interpolate(flat, size=target_t, mode="linear", align_corners=False).transpose(1, 2)
        return up.reshape(bsz, target_t, n_s, dim)

    def forward(self, x: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
        """Run multi-scale Zipformer-mHC stack, returning ``(output, mid_hidden)``."""
        t_orig = x.shape[1]
        streams = x.unsqueeze(2).expand(-1, -1, self.num_streams, -1).contiguous()

        v_fine: Tensor | None = None
        for lay in self.enc_layers:
            streams, v = lay(streams, c, v_first=v_fine)
            if v_fine is None:
                v_fine = v

        skip = streams.mean(dim=2)
        streams_mid = self._downsample(streams)
        c_mid = self._downsample(c)

        v_mid: Tensor | None = None
        for lay in self.mid_layers:
            streams_mid, v = lay(streams_mid, c_mid, v_first=v_mid)
            if v_mid is None:
                v_mid = v
        mid_hidden = streams_mid.mean(dim=2)

        streams_up = self._upsample(streams_mid, t_orig)
        fused = self.skip_fuse(torch.cat([streams_up.mean(dim=2), skip], dim=-1))
        streams = streams_up + (fused - streams_up.mean(dim=2)).unsqueeze(2)

        for lay in self.dec_layers:
            streams, _ = lay(streams, c, v_first=v_fine)

        return self.final_norm(streams.mean(dim=2)), mid_hidden


class _DeltaProductMHCBlock(nn.Module):
    """DeltaProduct (n_h=2) or Local RoPE Value-Residual Attention + SwiGLU + DeepSeek mHC."""

    def __init__(self, dim: int, num_heads: int, *, use_attn: bool, num_streams: int = 4) -> None:
        super().__init__()
        self.use_attn = use_attn
        self.norm1 = RMSNorm(dim)
        self.mixer: nn.Module = (
            LocalRoPEAttention(dim, num_heads=num_heads, window=64)
            if use_attn
            else DeltaProductLayer(
                dim, num_heads=num_heads, chunk_size=32, num_householder=2, bidirectional=True
            )
        )
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, mult=2.67)
        self.adaln = AdaLNZeroMod(dim, dim)
        self.mhc1 = ManifoldHyperConnection(num_streams=num_streams)
        self.mhc2 = ManifoldHyperConnection(num_streams=num_streams)

    def forward(
        self, streams: Tensor, c: Tensor, v_first: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        sh1, sc1, g1, sh2, sc2, g2 = self.adaln(c)
        x1 = self.mhc1.read_stream(streams)
        h1_in = self.norm1(x1) * (1.0 + sc1) + sh1
        v_out: Tensor | None = None
        if isinstance(self.mixer, LocalRoPEAttention):
            m_out, v_out = self.mixer(h1_in, v_first=v_first)
        else:
            m_out = self.mixer(h1_in)
        streams = self.mhc1.write_stream(streams, g1 * m_out)

        x2 = self.mhc2.read_stream(streams)
        h2 = self.ffn(self.norm2(x2) * (1.0 + sc2) + sh2)
        streams = self.mhc2.write_stream(streams, g2 * h2)
        return streams, v_out


class DeltaProductMHCBackbone(nn.Module):
    """Linear-Memory Backbone: 3:1 DeltaProduct (n_h=2) + Local RoPE Attn + DeepSeek mHC."""

    def __init__(
        self, dim: int = 384, num_layers: int = 8, num_heads: int = 8, num_streams: int = 4
    ) -> None:
        """Initialize 3:1 interleaved DeltaProduct + Local Attention layers with 4-stream mHC."""
        super().__init__()
        self.num_streams = num_streams
        self.layers = nn.ModuleList([
            _DeltaProductMHCBlock(dim, num_heads, use_attn=(i % 4 == 3), num_streams=num_streams)
            for i in range(num_layers)
        ])
        self.final_norm = RMSNorm(dim)

    def forward(self, x: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
        """Run DeltaProduct-mHC stack, returning ``(output, mid_hidden)``."""
        streams = x.unsqueeze(2).expand(-1, -1, self.num_streams, -1).contiguous()
        mid_idx = len(self.layers) // 2 - 1
        mid_hidden = x
        v_first: Tensor | None = None
        for idx, lay in enumerate(self.layers):
            streams, v = lay(streams, c, v_first=v_first)
            if v is not None and v_first is None:
                v_first = v
            if idx == mid_idx:
                mid_hidden = streams.mean(dim=2)
        return self.final_norm(streams.mean(dim=2)), mid_hidden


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


class RWKV7ConvNeXtSnakeBackbone(nn.Module):
    """Streaming + Periodic Backbone: RWKV-7 ('Goose') + ConvNeXt-v2 SnakeBeta + DyT + xIELU."""

    def __init__(self, dim: int = 384, num_layers: int = 8, num_heads: int = 8) -> None:
        """Initialize interleaved RWKV-7 (global streaming state) + ConvNeXt-v2 SnakeBeta."""
        super().__init__()
        dilations = [1, 2, 4, 1]
        blocks: list[nn.Module] = []
        for i in range(num_layers):
            if i % 2 == 0:
                blocks.append(_RWKV7Block(dim, num_heads))
            else:
                d = dilations[(i // 2) % len(dilations)]
                blocks.append(ConvNeXtV2SnakeBlock(dim, dim, kernel_size=7, dilation=d))
        self.layers = nn.ModuleList(blocks)
        self.final_norm = DyT(dim)

    def forward(self, x: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
        """Run interleaved RWKV-7 + ConvNeXt-v2 SnakeBeta stack."""
        mid_idx = len(self.layers) // 2 - 1
        mid_hidden = x
        for idx, lay in enumerate(self.layers):
            x = lay(x, c)
            if idx == mid_idx:
                mid_hidden = x
        return self.final_norm(x), mid_hidden


@dataclass
class TrainLoss:
    """Structured loss breakdown returned by ``ImprovedMeanFlowVC.compute_loss``."""

    total: Tensor
    base_l1: Tensor
    flow_l1: Tensor
    imf_l1: Tensor
    diff_mel: Tensor
    freq_diff: Tensor
    dispersive: Tensor


class ImprovedMeanFlowVC(nn.Module):
    """Zero-GAN Improved MeanFlow VC model with unified full-mel CFG & clean-x1 prediction."""

    mel_weights: Tensor

    def __init__(
        self,
        arch: ArchName,
        num_speakers: int,
        *,
        model_dim: int = 384,
        num_layers: int = 8,
        num_heads: int = 8,
        content_dim: int = DEFAULT_CONTENT_DIM,
        bottleneck_type: BottleneckType = "tanh",
        flow_param: FlowParam = "x1",
        residual_mode: bool = False,
        use_imf_jvp: bool = True,
        energy_balanced_loss: bool = True,
        hf_boost: float = 0.0,
        dispersive_weight: float = 0.05,
        diff_mel_weight: float = 0.25,
        freq_diff_weight: float = 0.15,
    ) -> None:
        """Build selected backbone + OrthogonalConditionEncoder + clean-x1/v MeanFlow head."""
        super().__init__()
        self.arch = arch
        self.model_dim = model_dim
        self.flow_param: FlowParam = flow_param
        self.residual_mode = residual_mode
        self.use_imf_jvp = use_imf_jvp
        self.energy_balanced_loss = energy_balanced_loss
        self.hf_boost = float(hf_boost)
        self.dispersive_weight = dispersive_weight
        self.diff_mel_weight = diff_mel_weight
        self.freq_diff_weight = freq_diff_weight

        self.cond_enc = OrthogonalConditionEncoder(
            num_speakers=num_speakers,
            model_dim=model_dim,
            content_in_dim=content_dim,
            bottleneck_type=bottleneck_type,
        )
        self.t_emb = SinusoidalScalarEmbedding(model_dim)
        self.d_emb = SinusoidalScalarEmbedding(model_dim)
        self.mel_in = nn.Linear(BIGVGAN_N_MELS * 2 + model_dim, model_dim)

        if arch == "zipformer_mhc":
            self.backbone: nn.Module = ZipformerMHCBackbone(model_dim, num_layers, num_heads)
        elif arch == "deltaproduct_mhc":
            self.backbone = DeltaProductMHCBackbone(model_dim, num_layers, num_heads)
        elif arch == "rwkv7_convnext_snake":
            self.backbone = RWKV7ConvNeXtSnakeBackbone(model_dim, num_layers, num_heads)
        else:
            msg = f"Unknown architecture: {arch}"
            raise ValueError(msg)

        self.out_proj = nn.Linear(model_dim, BIGVGAN_N_MELS)

        w = torch.ones(BIGVGAN_N_MELS, dtype=torch.float32)
        if self.hf_boost > 0.0:
            g_hi = torch.linspace(0.0, 1.0, BIGVGAN_N_MELS)
            w = w * (1.0 + self.hf_boost * g_hi.pow(1.5))
            w /= w.mean()
        self.register_buffer("mel_weights", w.view(1, BIGVGAN_N_MELS, 1), persistent=False)

    def set_mel_channel_std(self, mel_std: Tensor) -> None:
        """Configure gently clamped frequency weights ``clamp(1/sigma^0.5, 0.75, 1.35)``."""
        if not self.energy_balanced_loss:
            return
        sigma = mel_std.detach().float().to(self.mel_weights.device).clamp(0.5, 6.0)
        inv_s = sigma.rsqrt()
        inv_s = (inv_s / inv_s.mean()).clamp(0.75, 1.35)
        if self.hf_boost > 0.0:
            g_hi = torch.linspace(0.0, 1.0, BIGVGAN_N_MELS, device=sigma.device)
            w = inv_s * (1.0 + self.hf_boost * g_hi.pow(1.5))
        else:
            w = inv_s
        w /= w.mean()
        self.mel_weights.copy_(w.view(1, BIGVGAN_N_MELS, 1))

    def enable_compile(self) -> None:
        """Compile the hot velocity backbone without mutating ``state_dict`` module keys."""
        if self.__dict__.get("_compiled_backbone") is None:
            self.__dict__["_compiled_backbone"] = torch.compile(self.backbone, dynamic=True)

    def _predict_raw_with_hidden(
        self,
        z_t: Tensor,
        t: Tensor,
        d: Tensor,
        *,
        frame_cond: Tensor,
        reg_cond: Tensor,
        mel_base_norm: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run backbone returning raw head output (clean ``x1_hat`` or velocity ``u``) & mid-h."""
        z_t_last = z_t.transpose(1, 2)  # (B, T, 100)
        base_last = mel_base_norm.detach().transpose(1, 2)  # (B, T, 100)
        x = self.mel_in(torch.cat([z_t_last, base_last, frame_cond], dim=-1))
        td = (self.t_emb(t) + self.d_emb(d)).unsqueeze(1)  # (B, 1, D)
        c = reg_cond + td
        compiled = self.__dict__.get("_compiled_backbone")
        backbone_fn = compiled if compiled is not None else self.backbone
        h, mid_h = backbone_fn(x, c)
        return self.out_proj(h).transpose(1, 2), mid_h

    def predict_velocity_with_hidden(
        self,
        z_t: Tensor,
        t: Tensor,
        d: Tensor,
        *,
        frame_cond: Tensor,
        reg_cond: Tensor,
        mel_base_norm: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(velocity_u, clean_x1_hat, mid_hidden)`` for both ``x1`` and ``v`` modes."""
        raw, mid_h = self._predict_raw_with_hidden(
            z_t, t, d, frame_cond=frame_cond, reg_cond=reg_cond, mel_base_norm=mel_base_norm
        )
        one_minus_t = (1.0 - t.float()).clamp_min(0.02).view(-1, 1, 1)
        if self.flow_param == "x1":
            x1_hat = raw.float()
            u = ((x1_hat - z_t.float()) / one_minus_t).to(raw.dtype)
            return u, x1_hat, mid_h
        u = raw
        x1_hat = z_t.float() + one_minus_t * u.float()
        return u, x1_hat, mid_h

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
        u, _, _ = self.predict_velocity_with_hidden(
            z_t, t, d, frame_cond=frame_cond, reg_cond=reg_cond, mel_base_norm=mel_base_norm
        )
        return u

    @staticmethod
    def _dispersive_loss(mid_h: Tensor, temp: float = 0.5) -> Tensor:
        """Zero-parameter Dispersive Loss on pooled hidden representations."""
        bsz = mid_h.shape[0]
        if bsz < 2:
            return mid_h.new_zeros((), dtype=torch.float32)
        pooled = F.normalize(mid_h.float().mean(dim=1), dim=-1)
        dist_sq = torch.cdist(pooled, pooled, p=2).pow(2)
        return torch.log(torch.exp(-dist_sq / temp).mean().clamp_min(1e-8)) + math.log(float(bsz))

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
        ema_model: ImprovedMeanFlowVC | None = None,
        imf_frac: float = 0.35,
    ) -> TrainLoss:
        """Compute Zero-GAN Improved MeanFlow + Clean-x1 + Temporal/Spectral Diff + Dispersive."""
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

        mel_w = self.mel_weights.to(device=device, dtype=torch.float32)
        base_l1 = (torch.abs(mel_base_norm.float() - mel_gt_norm) * mel_w).mean()

        # Unified full-mel target (std ~ 1.0, exact shared CFG origin!) vs optional legacy residual
        if self.residual_mode:
            x1 = (mel_gt_norm - mel_base_norm.detach().float()).to(mel_base_norm.dtype)
        else:
            x1 = mel_gt_norm.to(mel_base_norm.dtype)
        x0 = torch.randn_like(x1)
        v_gt_all = (x1 - x0).float()

        use_imf = self.use_imf_jvp and ema_model is not None and bsz >= 4
        n_imf = int(bsz * imf_frac) if use_imf else 0
        n_flow = bsz - n_imf

        # --- Slice A: Instantaneous Rectified Flow (d=0, Logit-Normal t in [0.001, 0.95]) ---
        t_max = 0.95 if self.flow_param == "x1" else 0.999
        t_flow = torch.sigmoid(torch.randn(n_flow, device=device)).clamp(1e-3, t_max)
        d_flow = torch.zeros(n_flow, device=device)
        t_fb = t_flow.view(n_flow, 1, 1).to(x1.dtype)
        z_flow = (1.0 - t_fb) * x0[:n_flow] + t_fb * x1[:n_flow]

        v_pred, x1_hat, mid_h = self.predict_velocity_with_hidden(
            z_flow,
            t_flow,
            d_flow,
            frame_cond=frame_cond[:n_flow],
            reg_cond=reg_cond[:n_flow],
            mel_base_norm=mel_base_norm[:n_flow],
        )
        x1_true = x1[:n_flow].float()

        if self.flow_param == "x1":
            # Direct clean-x1 manifold supervision + (1-t)-damped velocity loss (zero t->1 spike!)
            t_snr = (0.35 + 0.65 * t_flow).view(n_flow, 1, 1)
            x1_loss = (
                F.smooth_l1_loss(x1_hat, x1_true, reduction="none", beta=0.3) * mel_w * t_snr
            ).mean()
            one_m_t_f = (1.0 - t_flow).view(n_flow, 1, 1)
            v_loss = (
                F.smooth_l1_loss(v_pred.float(), v_gt_all[:n_flow], reduction="none", beta=0.5)
                * mel_w
                * one_m_t_f
            ).mean()
            flow_l1 = x1_loss + 0.50 * v_loss
        else:
            flow_l1 = (
                F.smooth_l1_loss(v_pred.float(), v_gt_all[:n_flow], reduction="none", beta=0.5)
                * mel_w
            ).mean()

        # Temporal delta & delta-delta differential-mel loss on recovered clean x1_hat
        t_w = (
            t_flow.view(n_flow, 1, 1).pow(2)
            if self.flow_param == "v"
            else (0.25 + 0.75 * t_flow.view(n_flow, 1, 1))
        )
        diff_mel = flow_l1.new_zeros(())
        if self.diff_mel_weight > 0.0 and mel_gt_norm.shape[-1] >= 4:
            d1_hat = x1_hat[..., 1:] - x1_hat[..., :-1]
            d1_true = x1_true[..., 1:] - x1_true[..., :-1]
            d2_hat = d1_hat[..., 1:] - d1_hat[..., :-1]
            d2_true = d1_true[..., 1:] - d1_true[..., :-1]
            loss_d1 = (torch.abs(d1_hat - d1_true) * mel_w * t_w).mean()
            loss_d2 = (torch.abs(d2_hat - d2_true) * mel_w * t_w).mean()
            diff_mel = loss_d1 + 0.5 * loss_d2

        # Spectral-continuity delta_f loss: penalizes checkerboard/hiss oscillation across mel bins!
        freq_diff = flow_l1.new_zeros(())
        if self.freq_diff_weight > 0.0:
            df_hat = x1_hat[:, 1:, :] - x1_hat[:, :-1, :]
            df_true = x1_true[:, 1:, :] - x1_true[:, :-1, :]
            freq_diff = (torch.abs(df_hat - df_true) * mel_w[:, 1:, :] * t_w).mean()

        dispersive = (
            self._dispersive_loss(mid_h) if self.dispersive_weight > 0.0 else flow_l1.new_zeros(())
        )

        # --- Slice B: d=0-Anchored Dyadic MeanFlow / Shortcut Consistency ---
        imf_l1 = flow_l1.new_zeros(())
        if n_imf > 0 and ema_model is not None:
            d_grid = torch.tensor([0.125, 0.25, 0.5, 1.0], device=device)
            d_idx = torch.randint(0, len(d_grid), (n_imf,), device=device)
            d_imf = d_grid[d_idx]
            half_d = 0.5 * d_imf
            query_d = torch.where(d_imf <= 0.125 + 1e-6, torch.zeros_like(d_imf), half_d)
            t_imf = torch.rand(n_imf, device=device) * (1.0 - d_imf).clamp_min(0.0)
            t_imf = torch.where(d_imf >= 0.999, torch.zeros_like(t_imf), t_imf)

            t_ib = t_imf.view(n_imf, 1, 1).to(x1.dtype)
            z_imf = (1.0 - t_ib) * x0[n_flow:] + t_ib * x1[n_flow:]

            fc_s = frame_cond[n_flow:]
            rc_s = reg_cond[n_flow:]
            mb_s = mel_base_norm[n_flow:]

            u_pred, x1_imf_hat, _ = self.predict_velocity_with_hidden(
                z_imf, t_imf, d_imf, frame_cond=fc_s, reg_cond=rc_s, mel_base_norm=mb_s
            )

            with torch.no_grad():
                fc_d = fc_s.detach()
                rc_d = rc_s.detach()
                mb_d = mb_s.detach()
                u1 = ema_model.predict_velocity(
                    z_imf, t_imf, query_d, frame_cond=fc_d, reg_cond=rc_d, mel_base_norm=mb_d
                ).float()
                z_mid = z_imf + (half_d.view(n_imf, 1, 1) * u1).to(z_imf.dtype)
                u2 = ema_model.predict_velocity(
                    z_mid,
                    (t_imf + half_d).clamp_max(0.95),
                    query_d,
                    frame_cond=fc_d,
                    reg_cond=rc_d,
                    mel_base_norm=mb_d,
                ).float()
                u_target = 0.5 * (u1 + u2)

            if self.flow_param == "x1":
                one_m_t = (1.0 - t_imf.float()).clamp_min(0.05).view(n_imf, 1, 1)
                x1_target = z_imf.float() + one_m_t * u_target
                imf_l1 = (
                    F.smooth_l1_loss(x1_imf_hat, x1_target, reduction="none", beta=0.3) * mel_w
                ).mean()
            else:
                imf_l1 = (
                    F.smooth_l1_loss(u_pred.float(), u_target, reduction="none", beta=0.5) * mel_w
                ).mean()

        base_w = 0.75 if not self.residual_mode else 1.5
        total = (
            base_w * base_l1
            + flow_l1
            + 0.75 * imf_l1
            + self.diff_mel_weight * diff_mel
            + self.freq_diff_weight * freq_diff
            + self.dispersive_weight * dispersive
        )
        return TrainLoss(
            total=total,
            base_l1=base_l1,
            flow_l1=flow_l1,
            imf_l1=imf_l1,
            diff_mel=diff_mel,
            freq_diff=freq_diff,
            dispersive=dispersive,
        )

    def _guided_velocity(
        self,
        z: Tensor,
        t_tensor: Tensor,
        d_tensor: Tensor,
        *,
        fc_cond: Tensor,
        rc_cond: Tensor,
        base_cond: Tensor,
        fc_uncond: Tensor,
        rc_uncond: Tensor,
        base_uncond: Tensor,
        use_cfg: bool,
        cfg_scale: float,
        cfg_zero_star: bool,
        suppress_first: bool,
    ) -> Tensor:
        bsz = z.shape[0]
        u_c = self.predict_velocity(
            z, t_tensor, d_tensor, frame_cond=fc_cond, reg_cond=rc_cond, mel_base_norm=base_cond
        )
        if not use_cfg:
            return u_c
        u_u = self.predict_velocity(
            z,
            t_tensor,
            d_tensor,
            frame_cond=fc_uncond,
            reg_cond=rc_uncond,
            mel_base_norm=base_uncond,
        )
        if cfg_zero_star:
            uc_f = u_c.float().reshape(bsz, -1)
            uu_f = u_u.float().reshape(bsz, -1)
            dot = (uc_f * uu_f).sum(dim=-1, keepdim=True)
            denom = (uu_f * uu_f).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            s_star = (dot / denom).clamp(0.5, 1.5).view(bsz, 1, 1).to(u_c.dtype)
            eff_w = 1.0 if suppress_first else cfg_scale
            return (1.0 - eff_w) * (s_star * u_u) + eff_w * u_c
        return u_u + cfg_scale * (u_c - u_u)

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
        ode_solver: OdeSolver = "heun",
        cfg_scale: float = 1.35,
        pitch_adherence: float = 1.0,
        breathiness_adherence: float = 1.0,
        formant_cuteness: float = 0.0,
        cfg_zero_star: bool = True,
        seed: int | None = None,
    ) -> Tensor:
        """Generate target BigVGAN-v2 log-mel ``(B, 100, T)`` with CFG-Zero* & Heun/Euler ODE."""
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
            force_uncond_spk=False,
            pitch_adherence=pitch_adherence,
            breathiness_adherence=breathiness_adherence,
            formant_cuteness=formant_cuteness,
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
                force_uncond_spk=True,
                pitch_adherence=pitch_adherence,
                breathiness_adherence=breathiness_adherence,
                formant_cuteness=formant_cuteness,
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

        if steps == 1 or ode_solver == "euler":
            d_tensor = torch.full((bsz,), dt, device=device)
            for i in range(steps):
                t_tensor = torch.full((bsz,), i * dt, device=device)
                u = self._guided_velocity(
                    z,
                    t_tensor,
                    d_tensor,
                    fc_cond=fc_cond,
                    rc_cond=rc_cond,
                    base_cond=base_cond,
                    fc_uncond=fc_uncond,
                    rc_uncond=rc_uncond,
                    base_uncond=base_uncond,
                    use_cfg=use_cfg,
                    cfg_scale=cfg_scale,
                    cfg_zero_star=cfg_zero_star,
                    suppress_first=(i == 0 and steps >= 4),
                )
                z = z + dt * u
        else:
            # 2nd-order Midpoint/Heun RK2 using instantaneous velocity d=0 (never hits t=1.0!)
            d_zero = torch.zeros((bsz,), device=device)
            for i in range(steps):
                t_val = i * dt
                t_tensor = torch.full((bsz,), t_val, device=device)
                u1 = self._guided_velocity(
                    z,
                    t_tensor,
                    d_zero,
                    fc_cond=fc_cond,
                    rc_cond=rc_cond,
                    base_cond=base_cond,
                    fc_uncond=fc_uncond,
                    rc_uncond=rc_uncond,
                    base_uncond=base_uncond,
                    use_cfg=use_cfg,
                    cfg_scale=cfg_scale,
                    cfg_zero_star=cfg_zero_star,
                    suppress_first=(i == 0 and steps >= 4),
                )
                t_mid = min(0.98, t_val + 0.5 * dt)
                z_mid = z + (0.5 * dt) * u1
                t_mid_tensor = torch.full((bsz,), t_mid, device=device)
                u_mid = self._guided_velocity(
                    z_mid,
                    t_mid_tensor,
                    d_zero,
                    fc_cond=fc_cond,
                    rc_cond=rc_cond,
                    base_cond=base_cond,
                    fc_uncond=fc_uncond,
                    rc_uncond=rc_uncond,
                    base_uncond=base_uncond,
                    use_cfg=use_cfg,
                    cfg_scale=cfg_scale,
                    cfg_zero_star=cfg_zero_star,
                    suppress_first=(i == 0 and steps >= 4),
                )
                z = z + dt * u_mid

        mel_norm = base_cond.float() + z.float() if self.residual_mode else z.float()
        return denormalize_mel(mel_norm)


# Clean aliases
ConditionEncoder = OrthogonalConditionEncoder
