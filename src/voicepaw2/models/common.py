"""Shared neural building blocks for all voicepaw2 architectures.

Includes:
- Gradient Reversal Layer (GRL) & Speaker/Gender Adversarial Head (anti-manliness)
- Elastic Matryoshka ConvNeXt blocks with optional causal / lookahead padding
- F0-Aware Register Conditioning (target anime timbre adapts across pitch & breathiness)
- Optional Condition Bus (always-on DSP core + toggleable Yingram, F0, SSL with dropout)
- Differentiable Harmonic-plus-Noise NSF + Vocos-style iSTFT waveform head
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import AudioConfig, FeatureConfig, ModelConfig


@dataclass
class ModelOutput:
    """Unified output structure returned by every voicepaw2 architecture."""

    wav: Tensor
    log_mag: Tensor
    bottleneck: Tensor
    adv_speaker_logits: Tensor | None = None
    adv_gender_logits: Tensor | None = None
    aux_loss: Tensor | None = None
    flow_loss: Tensor | None = None
    warped_log_mag: Tensor | None = None


class _GradReverse(torch.autograd.Function):
    """Identity forward pass; negates and scales gradients on backward pass."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, lambd: float) -> Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, None]:
        grad_output = grad_outputs[0]
        assert isinstance(grad_output, Tensor)
        lambd = float(ctx.lambd)
        return grad_output.mul(-lambd), None


def grad_reverse(x: Tensor, lambd: float = 0.5) -> Tensor:
    """Apply Gradient Reversal Layer to ``x``."""
    out = _GradReverse.apply(x, lambd)
    assert isinstance(out, Tensor)
    return out


class GenderSpeakerAdversarialHead(nn.Module):
    """Adversarial classifier via GRL that strips speaker identity & manliness from latents."""

    def __init__(self, bottleneck_dim: int, num_speakers: int, grl_lambda: float = 0.5) -> None:
        """Initialize speaker and binary gender (male vs. female) classifiers."""
        super().__init__()
        self.grl_lambda = grl_lambda
        self.net = nn.Sequential(
            nn.Conv1d(bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.speaker_head = nn.Linear(bottleneck_dim, num_speakers)
        self.gender_head = nn.Linear(bottleneck_dim, 2)

    def forward(self, bottleneck: Tensor, lambd: float | None = None) -> tuple[Tensor, Tensor]:
        """Predict utterance-level speaker and gender logits through GRL."""
        scale = self.grl_lambda if lambd is None else lambd
        rev = grad_reverse(bottleneck, scale)
        h = self.net(rev).mean(dim=-1)  # (B, C)
        return self.speaker_head(h), self.gender_head(h)


class ElasticConv1d(nn.Module):
    """1D convolution supporting both causal/elastic-lookahead streaming and Matryoshka slicing."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        causal: bool = False,
        lookahead_frames: int = 0,
    ) -> None:
        """Initialize convolution parameters and padding strategy."""
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.groups = groups
        self.causal = causal
        self.lookahead_frames = lookahead_frames
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=groups,
        )

    def _compute_padding(self) -> tuple[int, int]:
        total_pad = (self.kernel_size - 1) * self.dilation
        if not self.causal:
            left = total_pad // 2
            right = total_pad - left
            return left, right
        right = min(self.lookahead_frames, total_pad)
        left = total_pad - right
        return left, right

    def forward(self, x: Tensor, width_scale: float = 1.0) -> Tensor:
        """Apply elastic convolution, optionally slicing channels to ``width_scale``."""
        left, right = self._compute_padding()
        x_pad = F.pad(x, (left, right))
        if width_scale >= 0.999:
            return self.conv(x_pad)

        c_in = x.shape[1]
        c_out = max(16, int(round(self.out_channels * width_scale)))
        c_out = min(c_out, self.out_channels)
        if self.groups == self.in_channels and self.in_channels == self.out_channels:
            # Depthwise convolution slicing
            w = self.conv.weight[:c_in]
            b = self.conv.bias[:c_in] if self.conv.bias is not None else None
            return F.conv1d(x_pad, w, b, dilation=self.dilation, groups=c_in)

        w = self.conv.weight[:c_out, :c_in]
        b = self.conv.bias[:c_out] if self.conv.bias is not None else None
        return F.conv1d(x_pad, w, b, dilation=self.dilation, groups=1)


class MatryoshkaConvNeXtBlock(nn.Module):
    """ConvNeXt-1D block supporting nested Matryoshka channel slicing and FiLM conditioning."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        causal: bool = False,
        lookahead_frames: int = 0,
        ffn_mult: int = 3,
    ) -> None:
        """Initialize depthwise conv, gated pointwise FFN, and FiLM projection."""
        super().__init__()
        self.dim = dim
        self.dwconv = ElasticConv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=dim,
            causal=causal,
            lookahead_frames=lookahead_frames,
        )
        self.pw1 = nn.Linear(dim, dim * ffn_mult)
        self.pw2 = nn.Linear(dim * ffn_mult, dim)
        self.film = nn.Linear(cond_dim, dim * 2)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: Tensor, cond: Tensor, width_scale: float = 1.0) -> Tensor:
        """Apply FiLM-modulated ConvNeXt block at active width ``c``."""
        c = x.shape[1]
        residual = x
        h = self.dwconv(x, width_scale=width_scale)
        h_t = h.transpose(1, 2)  # (B, T, C)
        h_t = F.layer_norm(h_t, (c,))

        # FiLM modulation from F0-aware register conditioning
        film_w = self.film.weight[: 2 * c]
        film_b = self.film.bias[: 2 * c]
        gamma_beta = F.linear(cond.transpose(1, 2), film_w, film_b)  # (B, T, 2C)
        scale, shift = gamma_beta.chunk(2, dim=-1)
        h_t = h_t * (1.0 + scale) + shift

        mid_c = max(32, int(round(self.pw1.out_features * (c / self.dim))))
        h_t = F.linear(h_t, self.pw1.weight[:mid_c, :c], self.pw1.bias[:mid_c])
        h_t = F.gelu(h_t)
        h_t = F.linear(h_t, self.pw2.weight[:c, :mid_c], self.pw2.bias[:c])
        h_t = h_t * self.gamma[:c]
        return residual + h_t.transpose(1, 2)


class F0AwareRegisterConditioner(nn.Module):
    """Condition target anime timbre on ``(speaker_id, target_f0, rms, hnr)``.

    A cute anime voice's timbre changes substantially across vocal registers
    (whisper vs. calm chest vs. bright excited high notes). This module models
    a speaker-specific continuous timbre manifold rather than a static vector.
    """

    def __init__(self, num_speakers: int, speaker_dim: int, out_dim: int) -> None:
        """Initialize speaker table and register-dependent FiLM MLP."""
        super().__init__()
        self.spk_emb = nn.Embedding(num_speakers, speaker_dim)
        # Takes speaker_dim + [log_f0_norm, uv, rms, hnr, pitch_lock]
        self.register_mlp = nn.Sequential(
            nn.Conv1d(speaker_dim + 5, out_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(out_dim, out_dim, kernel_size=1),
        )

    def forward(
        self,
        speaker_id: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        pitch_lock: float = 0.85,
    ) -> Tensor:
        """Produce frame-varying target timbre conditioning ``(B, out_dim, T)``."""
        bsz, _, n_frames = target_f0.shape
        spk = self.spk_emb(speaker_id).unsqueeze(-1).expand(bsz, -1, n_frames)
        log_f0 = torch.where(
            target_f0 > 1.0,
            (torch.log(target_f0.clamp_min(1.0)) - math.log(260.0)) / 0.6,
            torch.zeros_like(target_f0),
        )
        lock_t = torch.full_like(uv, pitch_lock)
        inp = torch.cat([spk, log_f0, uv, rms, hnr, lock_t], dim=1)
        return self.register_mlp(inp)


class OptionalConditionBus(nn.Module):
    """Modular musical-instrument input bus with Condition-Dropout for optional plug-ins.

    - Always ON: Whitened articulation (optional flag) + Expression bus (RMS, HNR, flux, UV)
    - Optional Plug-in 1: Shift-equivariant Yingram
    - Optional Plug-in 2: Target-mapped continuous log-F0 (with dropout during training)
    - Optional Plug-in 3: Pretrained SSL features (with dropout & in-place distillation support)
    """

    def __init__(
        self,
        audio_cfg: AudioConfig,
        feat_cfg: FeatureConfig,
        bottleneck_dim: int,
    ) -> None:
        """Initialize per-modality linear encoders and learned null tokens."""
        super().__init__()
        self.audio_cfg = audio_cfg
        self.feat_cfg = feat_cfg
        self.bottleneck_dim = bottleneck_dim

        # Always-on expression dynamics (rms, hnr, flux, uv)
        self.expr_proj = nn.Conv1d(4, bottleneck_dim, kernel_size=1)
        self.whitened_proj = nn.Conv1d(feat_cfg.whitened_ceps_bins, bottleneck_dim, kernel_size=1)
        self.yingram_proj = nn.Conv1d(audio_cfg.yingram_bins, bottleneck_dim, kernel_size=1)
        self.f0_proj = nn.Conv1d(2, bottleneck_dim, kernel_size=1)
        self.ssl_proj = nn.Conv1d(feat_cfg.ssl_dim, bottleneck_dim, kernel_size=1)

        # Learned null embeddings used whenever an optional modality is disabled or dropped
        self.null_f0 = nn.Parameter(torch.zeros(1, bottleneck_dim, 1))
        self.null_ssl = nn.Parameter(torch.zeros(1, bottleneck_dim, 1))
        self.null_yingram = nn.Parameter(torch.zeros(1, bottleneck_dim, 1))

        self.fuse = nn.Sequential(
            nn.Conv1d(bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(bottleneck_dim, bottleneck_dim, kernel_size=1),
        )

    def forward(
        self,
        *,
        whitened: Tensor,
        yingram: Tensor | None,
        target_f0: Tensor | None,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        ssl_feat: Tensor | None = None,
        force_drop_ssl: bool = False,
        force_drop_f0: bool = False,
    ) -> Tensor:
        """Fuse active modalities into a timbre-free content+expression latent ``(B, D, T)``."""
        bsz, _, n_frames = uv.shape
        expr = torch.cat([rms, hnr, flux, uv], dim=1)
        h = self.expr_proj(expr)

        if self.feat_cfg.use_whitened_articulation:
            h = h + self.whitened_proj(whitened)

        # Optional Yingram plug-in
        if self.feat_cfg.use_yingram and yingram is not None:
            h = h + self.yingram_proj(yingram)
        else:
            h = h + self.null_yingram.expand(bsz, -1, n_frames)

        # Optional F0 plug-in with condition dropout during training
        use_f0_now = self.feat_cfg.use_f0 and (target_f0 is not None) and (not force_drop_f0)
        if use_f0_now and target_f0 is not None:
            log_f0 = torch.where(
                target_f0 > 1.0,
                (torch.log(target_f0.clamp_min(1.0)) - math.log(260.0)) / 0.6,
                torch.zeros_like(target_f0),
            )
            f0_emb = self.f0_proj(torch.cat([log_f0, uv], dim=1))
            if self.training and self.feat_cfg.f0_dropout_prob > 0.0:
                keep = (
                    torch.rand(bsz, 1, 1, device=h.device) >= self.feat_cfg.f0_dropout_prob
                ).to(h.dtype)
                f0_emb = keep * f0_emb + (1.0 - keep) * self.null_f0
            h = h + f0_emb
        else:
            h = h + self.null_f0.expand(bsz, -1, n_frames)

        # Optional SSL semantic anchor with condition dropout during training
        use_ssl_now = (ssl_feat is not None) and (not force_drop_ssl)
        if use_ssl_now and ssl_feat is not None:
            ssl_emb = self.ssl_proj(ssl_feat)
            if self.training and self.feat_cfg.ssl_dropout_prob > 0.0:
                keep = (
                    torch.rand(bsz, 1, 1, device=h.device) >= self.feat_cfg.ssl_dropout_prob
                ).to(h.dtype)
                ssl_emb = keep * ssl_emb + (1.0 - keep) * self.null_ssl
            h = h + ssl_emb
        else:
            h = h + self.null_ssl.expand(bsz, -1, n_frames)

        return self.fuse(h)


class HarmonicPlusNoiseNSF(nn.Module):
    """Differentiable multi-harmonic sine + noise excitation generator (float32 phase-safe)."""

    harmonic_multipliers: Tensor

    def __init__(self, audio_cfg: AudioConfig, n_harmonics: int = 12) -> None:
        """Initialize harmonic weights and noise scale."""
        super().__init__()
        self.audio_cfg = audio_cfg
        self.n_harmonics = n_harmonics
        mults = torch.arange(1, n_harmonics + 1, dtype=torch.float32)
        self.register_buffer("harmonic_multipliers", mults, persistent=False)
        self.harmonic_weights = nn.Linear(n_harmonics, 1)
        nn.init.constant_(self.harmonic_weights.weight, 1.0 / n_harmonics)
        nn.init.zeros_(self.harmonic_weights.bias)

    def forward(
        self,
        f0_hz: Tensor,
        uv: Tensor,
        pitch_lock: float = 0.85,
    ) -> Tensor:
        """Synthesize harmonic-plus-noise excitation waveform ``(B, T_wav)``."""
        with torch.amp.autocast("cuda", enabled=False):
            bsz, _, n_frames = f0_hz.shape
            hop = self.audio_cfg.hop_length
            sr = float(self.audio_cfg.sample_rate)
            n_samples = n_frames * hop

            f0_up = F.interpolate(
                f0_hz.float(), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)
            uv_up = F.interpolate(
                uv.float(), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)

            # Nyquist-safe harmonic frequencies: (B, T_wav, H)
            freqs = f0_up.unsqueeze(-1) * self.harmonic_multipliers.view(1, 1, -1)
            nyq_mask = ((freqs > 20.0) & (freqs < 0.45 * sr)).float()
            phase_inc = 2.0 * math.pi * (freqs / sr)
            phase = torch.cumsum(phase_inc, dim=1)
            if self.training:
                init_phase = torch.rand(bsz, 1, self.n_harmonics, device=f0_hz.device) * (
                    2.0 * math.pi
                )
                phase = phase + init_phase

            sines = torch.sin(phase) * nyq_mask
            harmonic = self.harmonic_weights(sines).squeeze(-1) * uv_up * pitch_lock
            noise_scale = (1.0 - uv_up) * 0.08 + uv_up * 0.015
            noise = torch.randn_like(harmonic) * noise_scale
            return torch.tanh(harmonic + noise)


class NSFiSTFTHead(nn.Module):
    """Vocos-style iSTFT waveform head fused with differentiable NSF harmonic excitation."""

    window: Tensor

    def __init__(
        self,
        in_dim: int,
        audio_cfg: AudioConfig,
        n_harmonics: int = 12,
    ) -> None:
        """Initialize harmonic source branch and complex iSTFT magnitude/phase projections."""
        super().__init__()
        self.audio_cfg = audio_cfg
        self.n_freqs = audio_cfg.n_fft // 2 + 1
        self.nsf = HarmonicPlusNoiseNSF(audio_cfg, n_harmonics=n_harmonics)
        self.register_buffer("window", torch.hann_window(audio_cfg.win_length), persistent=False)

        # Project harmonic excitation STFT magnitude into decoder latent space
        self.nsf_proj = nn.Sequential(
            nn.Conv1d(self.n_freqs, in_dim, kernel_size=1),
            nn.SiLU(),
        )
        self.mag_head = nn.Conv1d(in_dim, self.n_freqs, kernel_size=1)
        self.phase_cos_head = nn.Conv1d(in_dim, self.n_freqs, kernel_size=1)
        self.phase_sin_head = nn.Conv1d(in_dim, self.n_freqs, kernel_size=1)
        self.nsf_gate = nn.Parameter(torch.tensor(0.3))

    def forward(
        self,
        h: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        pitch_lock: float = 0.85,
        width_scale: float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Synthesize waveform ``(B, T_wav)`` and predicted ``log_mag (B, F, T)``."""
        c = h.shape[1]
        bsz, _, n_frames = h.shape
        n_samples = n_frames * self.audio_cfg.hop_length

        # Synthesize F0-driven harmonic-plus-noise excitation & convert to STFT
        exc_wav = self.nsf(target_f0, uv, pitch_lock=pitch_lock)
        with torch.amp.autocast("cuda", enabled=False):
            exc_spec = torch.stft(
                exc_wav.float(),
                n_fft=self.audio_cfg.n_fft,
                hop_length=self.audio_cfg.hop_length,
                win_length=self.audio_cfg.win_length,
                window=self.window.float(),
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )[..., :n_frames]
            exc_log_mag = torch.log(exc_spec.abs().clamp_min(1e-5))

        # Slice-compatible projection of harmonic source features
        proj_conv = self.nsf_proj[0]
        assert isinstance(proj_conv, nn.Conv1d)
        nsf_feat = F.silu(
            F.conv1d(
                exc_log_mag.to(h.dtype),
                proj_conv.weight[:c],
                proj_conv.bias[:c] if proj_conv.bias is not None else None,
            )
        )
        fused = h + self.nsf_gate * nsf_feat

        # Slice-compatible magnitude and phase projections
        log_mag = F.conv1d(fused, self.mag_head.weight[:, :c], self.mag_head.bias)
        log_mag = log_mag.clamp(-11.5, 5.0)
        p_cos = F.conv1d(fused, self.phase_cos_head.weight[:, :c], self.phase_cos_head.bias)
        p_sin = F.conv1d(fused, self.phase_sin_head.weight[:, :c], self.phase_sin_head.bias)

        with torch.amp.autocast("cuda", enabled=False):
            mag = torch.exp(log_mag.float())
            norm = torch.sqrt(p_cos.float().pow(2) + p_sin.float().pow(2) + 1e-7)
            real = mag * (p_cos.float() / norm)
            imag = mag * (p_sin.float() / norm)
            spec = torch.complex(real, imag)
            # Pad 1 extra frame so center=True iSTFT matches exact n_samples cleanly
            spec_pad = F.pad(spec, (0, 1), mode="replicate")
            wav = torch.istft(
                spec_pad,
                n_fft=self.audio_cfg.n_fft,
                hop_length=self.audio_cfg.hop_length,
                win_length=self.audio_cfg.win_length,
                window=self.window.float(),
                center=True,
                length=n_samples,
            )
            return wav.clamp(-1.0, 1.0), log_mag.float()
