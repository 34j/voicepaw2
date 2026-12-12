"""Architecture 3: DualStreamFormantNet — Differentiable Vocal-Tract Warper + Residual Synth.

A unique physics-meets-neural architecture tailored specifically for low-male -> cute-anime VC:
- Stream A (Physical Vocal-Tract Warper): Predicts a time-varying, strictly monotonic
  frequency warping field w(f, t) that stretches male vocal-tract formants directly into
  cute anime female formant space, plus a learned spectral-tilt / chest-boom removal EQ
  filter H(f, t). Structurally incapable of hallucinating words or dropping laughs/whispers!
- Stream B (Neural Anime Residual + Harmonic Resynthesis): Matryoshka ConvNeXt predicting
  cute-anime glottal softness, high-frequency air/sparkle, and harmonic phase detail,
  fused with Stream A via a learned time-frequency gate G(f, t) and synthesized via NSF-iSTFT.
"""

from __future__ import annotations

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


class DifferentiableFormantWarper(nn.Module):
    """Time-varying strictly monotonic vocal-tract frequency warper + spectral tilt EQ."""

    def __init__(self, cond_dim: int, n_freqs: int, n_control_points: int = 16) -> None:
        """Initialize control-point predictor for monotonic frequency warp and EQ."""
        super().__init__()
        self.n_freqs = n_freqs
        self.n_ctrl = n_control_points
        # Predicts positive increments for monotonic frequency warp + EQ curve
        out_conv = nn.Conv1d(cond_dim // 2, n_control_points * 2, kernel_size=1)
        nn.init.zeros_(out_conv.weight)
        if out_conv.bias is not None:
            nn.init.zeros_(out_conv.bias)
        self.warp_head = nn.Sequential(
            nn.Conv1d(cond_dim, cond_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            out_conv,
        )

    def forward(self, log_mag: Tensor, cond: Tensor) -> Tensor:
        """Warp input ``log_mag (B, F, T)`` monotonically into target anime formant space."""
        bsz, n_freqs, n_frames = log_mag.shape
        raw = self.warp_head(cond)  # (B, 2*K, T)
        delta_logits, eq_ctrl = raw.chunk(2, dim=1)

        with torch.amp.autocast("cuda", enabled=False):
            # Strict monotonic CDF in [0, 1] via softplus + cumulative sum
            deltas = F.softplus(delta_logits.float() + 0.5) + 1e-3  # (B, K, T)
            cdf = torch.cumsum(deltas, dim=1)
            cdf = cdf / cdf[:, -1:, :].clamp_min(1e-5)
            # Prepend 0 so frequency 0 maps cleanly to 0
            cdf = F.pad(cdf, (0, 0, 1, 0), value=0.0)  # (B, K+1, T)

            # Upsample warp map smoothly across all n_freqs bins: (B, F, T)
            warp_f = F.interpolate(
                cdf.transpose(1, 2),
                size=n_freqs,
                mode="linear",
                align_corners=True,
            ).transpose(1, 2)

            # Sample input log_mag along frequency axis at warp_f(f, t)
            t_lin = torch.linspace(-1.0, 1.0, n_frames, device=log_mag.device)
            grid_t = t_lin.view(1, 1, n_frames).expand(bsz, n_freqs, n_frames)
            grid_f = warp_f * 2.0 - 1.0
            grid = torch.stack([grid_t, grid_f], dim=-1)  # (B, F, T, 2)

            warped = F.grid_sample(
                log_mag.float().unsqueeze(1),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(1)

            # Smooth spectral-tilt / chest-boom removal / anime sparkle EQ curve
            eq_full = F.interpolate(
                eq_ctrl.float().transpose(1, 2),
                size=n_freqs,
                mode="linear",
                align_corners=True,
            ).transpose(1, 2)
            eq_full = torch.tanh(eq_full) * 3.0  # bounded +/- 3.0 log-mag shift
            return (warped + eq_full).clamp(-11.5, 5.0)


class DualStreamFormantModel(nn.Module):
    """Dual-Stream Formant Warper + Neural Anime Residual NSF-iSTFT VC model."""

    def __init__(
        self,
        audio_cfg: AudioConfig,
        feat_cfg: FeatureConfig,
        model_cfg: ModelConfig,
    ) -> None:
        """Build Stream A physical warper, Stream B elastic ConvNeXt residual, and gated fusion."""
        super().__init__()
        self.audio_cfg = audio_cfg
        self.feat_cfg = feat_cfg
        self.model_cfg = model_cfg
        self.n_freqs = audio_cfg.n_fft // 2 + 1
        dim = model_cfg.hidden_dim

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

        # Stream A: Differentiable monotonic formant warper + EQ
        self.formant_warper = DifferentiableFormantWarper(
            cond_dim=dim + model_cfg.bottleneck_dim,
            n_freqs=self.n_freqs,
            n_control_points=model_cfg.formant_control_points,
        )
        self.warped_encoder = nn.Sequential(
            nn.Conv1d(self.n_freqs, dim, kernel_size=1),
            nn.SiLU(),
        )

        # Stream B: Neural anime timbre residual + harmonic synthesis
        self.in_proj = nn.Conv1d(model_cfg.bottleneck_dim, dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                MatryoshkaConvNeXtBlock(
                    dim=dim,
                    cond_dim=dim,
                    kernel_size=model_cfg.conv_kernel_size,
                    dilation=1 if i % 2 == 0 else 2,
                    causal=model_cfg.causal,
                    lookahead_frames=model_cfg.lookahead_frames if i < 2 else 0,
                )
                for i in range(max(4, model_cfg.num_layers - 2))
            ]
        )

        # Learned time-frequency gate fusing Stream A warped formants & Stream B anime synthesis
        self.tf_gate = nn.Conv1d(dim, self.n_freqs, kernel_size=1)
        self.head = NSFiSTFTHead(
            in_dim=dim,
            audio_cfg=audio_cfg,
            n_harmonics=model_cfg.nsf_harmonics,
        )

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
    ) -> ModelOutput:
        """Fuse physical vocal-tract formant warping with neural anime harmonic synthesis."""
        del target_mel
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

        # Stream A: Physical vocal-tract formant warp on input log_mag
        warp_cond = torch.cat([reg_cond, bottleneck], dim=1)
        warped_log_mag = self.formant_warper(log_mag, warp_cond)

        # Stream B: Elastic ConvNeXt combining bottleneck + warped formant guide
        c_active = (
            self.model_cfg.hidden_dim
            if width_scale >= 0.999
            else max(32, int(round(self.model_cfg.hidden_dim * width_scale)))
        )
        c_active = min(c_active, self.model_cfg.hidden_dim)

        h_b = F.conv1d(
            bottleneck,
            self.in_proj.weight[:c_active],
            self.in_proj.bias[:c_active] if self.in_proj.bias is not None else None,
        )
        w_conv = self.warped_encoder[0]
        assert isinstance(w_conv, nn.Conv1d)
        h_a = F.silu(
            F.conv1d(
                warped_log_mag.to(h_b.dtype),
                w_conv.weight[:c_active],
                w_conv.bias[:c_active] if w_conv.bias is not None else None,
            )
        )
        h = h_b + 0.5 * h_a

        for blk in self.blocks:
            h = blk(h, reg_cond, width_scale=width_scale)

        # Predict neural waveform + log_mag and blend with Stream A warped magnitude via TF gate
        wav_neural, neural_log_mag = self.head(
            h,
            target_f0=target_f0,
            uv=uv,
            pitch_lock=pitch_lock,
            width_scale=width_scale,
        )
        gate = torch.sigmoid(
            F.conv1d(h, self.tf_gate.weight[:, :c_active], self.tf_gate.bias)
        ).float()
        fused_log_mag = gate * neural_log_mag + (1.0 - gate) * warped_log_mag

        # Re-impose fused magnitude onto neural phase via fast float32 iSTFT
        with torch.amp.autocast("cuda", enabled=False):
            n_frames = h.shape[-1]
            n_samples = n_frames * self.audio_cfg.hop_length
            spec_n = torch.stft(
                wav_neural.float(),
                n_fft=self.audio_cfg.n_fft,
                hop_length=self.audio_cfg.hop_length,
                win_length=self.audio_cfg.win_length,
                window=self.head.window.float(),
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )[..., :n_frames]
            phase = torch.angle(spec_n)
            mag = torch.exp(fused_log_mag.clamp(-11.5, 5.0))
            fused_spec = torch.polar(mag, phase)
            fused_spec_pad = F.pad(fused_spec, (0, 1), mode="replicate")
            wav_out = torch.istft(
                fused_spec_pad,
                n_fft=self.audio_cfg.n_fft,
                hop_length=self.audio_cfg.hop_length,
                win_length=self.audio_cfg.win_length,
                window=self.head.window.float(),
                center=True,
                length=n_samples,
            ).clamp(-1.0, 1.0)

        return ModelOutput(
            wav=wav_out,
            log_mag=fused_log_mag,
            bottleneck=bottleneck,
            adv_speaker_logits=adv_spk,
            adv_gender_logits=adv_gen,
            warped_log_mag=warped_log_mag,
        )
