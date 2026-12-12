"""Asymmetric masculinizing source perturbation engine.

Directly breaks self-reconstruction timbre leakage by transforming clean cute-anime
target utterances into simulated low-male inputs during training:
1. Downward vocal-tract formant warping (elongates virtual vocal tract from female -> male)
2. Downward pitch transposition (-5 to -14 semitones) while preserving frame timing
3. Male chest-resonance EQ (+100..350 Hz boom, -3.5..9 kHz female air cut)
4. Subtle glottal harshness / low-frequency saturation + random microphone EQ & noise
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import AudioConfig, FeatureConfig


class MasculinizingPerturber(nn.Module):
    """GPU-vectorized online source perturbation tailored for low-male -> cute-anime VC."""

    window: Tensor
    freqs_hz: Tensor

    def __init__(self, audio_cfg: AudioConfig, feat_cfg: FeatureConfig) -> None:
        """Initialize STFT window and frequency grid buffers."""
        super().__init__()
        self.audio_cfg = audio_cfg
        self.feat_cfg = feat_cfg
        self.register_buffer("window", torch.hann_window(audio_cfg.win_length), persistent=False)
        freqs = torch.linspace(0.0, audio_cfg.sample_rate / 2.0, audio_cfg.n_fft // 2 + 1)
        self.register_buffer("freqs_hz", freqs, persistent=False)

    def _warp_spectrum(
        self,
        spec: Tensor,
        formant_alpha: Tensor,
        pitch_ratio: Tensor,
    ) -> Tensor:
        """Apply independent pitch + formant frequency warping in STFT domain.

        Separates coarse spectral envelope (formants) from fine harmonic structure
        via cepstral liftering, warps the formant envelope by ``formant_alpha``
        (``< 1`` lowers formants toward a longer male vocal tract) and warps fine
        harmonics by ``pitch_ratio`` (``< 1`` lowers pitch toward deep male F0).
        """
        bsz, n_freqs, n_frames = spec.shape
        mag = spec.abs().clamp_min(1e-6)
        phase = torch.angle(spec)
        log_mag = torch.log(mag)

        # Cepstral separation: low quefrencies = vocal tract envelope, high = harmonic fine detail
        ceps = torch.fft.rfft(log_mag, dim=1)
        cutoff = 28  # ~2.3 ms quefrency separates vocal tract formants from pitch harmonics
        env_ceps = ceps.clone()
        env_ceps[:, cutoff:, :] = 0.0
        log_env = torch.fft.irfft(env_ceps, n=n_freqs, dim=1)
        log_fine = log_mag - log_env

        f_lin = torch.linspace(-1.0, 1.0, n_freqs, device=spec.device)
        t_lin = torch.linspace(-1.0, 1.0, n_frames, device=spec.device)
        grid_t = t_lin.view(1, 1, n_frames).expand(bsz, n_freqs, n_frames)

        # Warp formant envelope: alpha < 1 stretches male formants downward (samples higher source f)
        f_01 = torch.linspace(0.0, 1.0, n_freqs, device=spec.device).view(1, n_freqs, 1)
        src_env_f = (f_01 / formant_alpha.view(bsz, 1, 1).clamp_min(0.5)).clamp(0.0, 1.0)
        grid_env = torch.stack([grid_t, src_env_f.expand(bsz, n_freqs, n_frames) * 2.0 - 1.0], -1)
        warped_env = F.grid_sample(
            log_env.unsqueeze(1),
            grid_env,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1)

        # Warp fine harmonic structure by pitch_ratio (< 1 lowers pitch)
        src_fine_f = (f_01 / pitch_ratio.view(bsz, 1, 1).clamp_min(0.35)).clamp(0.0, 1.0)
        grid_fine = torch.stack([grid_t, src_fine_f.expand(bsz, n_freqs, n_frames) * 2.0 - 1.0], -1)
        warped_fine = F.grid_sample(
            log_fine.unsqueeze(1),
            grid_fine,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1)

        # Reconstruct approximate warped phase (scale unwrapped phase rate by pitch_ratio)
        # Uses complex phasor interpolation for artifact-free phase continuity
        cos_p = torch.cos(phase)
        sin_p = torch.sin(phase)
        w_cos = F.grid_sample(
            cos_p.unsqueeze(1),
            grid_fine,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1)
        w_sin = F.grid_sample(
            sin_p.unsqueeze(1),
            grid_fine,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1)
        warped_phase = torch.atan2(w_sin, w_cos + 1e-7)

        # Slight roll-off above warped Nyquist to avoid aliased buzz
        nyq_mask = (f_01 <= pitch_ratio.view(bsz, 1, 1).clamp_max(1.0) * 1.05).float()
        warped_mag = torch.exp((warped_env + warped_fine).clamp(-12.0, 6.0)) * (
            0.2 + 0.8 * nyq_mask
        )

        # Apply male chest resonance EQ & female air cut when lowering voice
        is_lowering = (formant_alpha < 0.96).float().view(bsz, 1, 1)
        freqs = self.freqs_hz.view(1, n_freqs, 1)
        chest_bump = torch.exp(-0.5 * ((freqs - 180.0) / 110.0) ** 2)
        air_shelf = torch.sigmoid((freqs - 3800.0) / 900.0)

        chest_db = (torch.rand(bsz, 1, 1, device=spec.device) * 5.0 + 2.0) * is_lowering
        air_cut_db = (torch.rand(bsz, 1, 1, device=spec.device) * 6.0 + 2.0) * is_lowering
        # Random parametric mic tilt
        rand_tilt = (torch.rand(bsz, 1, 1, device=spec.device) * 2.0 - 1.0) * 2.5
        tilt_curve = rand_tilt * (f_lin.view(1, n_freqs, 1))

        eq_db = chest_db * chest_bump - air_cut_db * air_shelf + tilt_curve
        eq_gain = torch.pow(10.0, eq_db / 20.0)
        warped_mag = warped_mag * eq_gain

        return torch.polar(warped_mag, warped_phase)

    @torch.no_grad()
    def forward(
        self,
        wav: Tensor,
        is_female: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Perturb source waveform batch into timbre-shifted / masculinized inputs.

        Parameters
        ----------
        wav : Tensor
            Clean waveform batch of shape ``(B, T)``.
        is_female : Tensor | None
            Boolean/float mask ``(B,)`` indicating female speakers (who receive strong
            asymmetric masculinizing perturbation). Male speakers receive milder
            timbre/formant randomization so their genuine male acoustics stay realistic.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``(perturbed_wav, pitch_shift_semitones)`` of shapes ``(B, T)`` and ``(B,)``.
        """
        if not self.feat_cfg.enable_masculinizing_perturbation:
            return wav, torch.zeros(wav.shape[0], device=wav.device, dtype=torch.float32)

        with torch.amp.autocast("cuda", enabled=False):
            x = wav.float()
            bsz, n_samples = x.shape
            dev = x.device

            if is_female is None:
                is_fem = torch.ones(bsz, device=dev, dtype=torch.bool)
            else:
                is_fem = is_female.bool().to(dev)

            # Decide which batch items get masculinized vs. neutral timbre randomization
            do_masc = (torch.rand(bsz, device=dev) < self.feat_cfg.masc_prob) & is_fem

            # Sample pitch shift in semitones
            masc_st = (
                torch.rand(bsz, device=dev)
                * (self.feat_cfg.masc_pitch_shift_max - self.feat_cfg.masc_pitch_shift_min)
                + self.feat_cfg.masc_pitch_shift_min
            )
            mild_st = torch.rand(bsz, device=dev) * 6.0 - 3.0
            semitones = torch.where(do_masc, masc_st, mild_st)

            # Sample formant warp ratio alpha (< 1 = longer male vocal tract)
            masc_alpha = (
                torch.rand(bsz, device=dev)
                * (self.feat_cfg.masc_formant_warp_max - self.feat_cfg.masc_formant_warp_min)
                + self.feat_cfg.masc_formant_warp_min
            )
            mild_alpha = torch.rand(bsz, device=dev) * 0.24 + 0.88
            formant_alpha = torch.where(do_masc, masc_alpha, mild_alpha)

            # Convert pitch shift semitones to frequency ratio
            pitch_ratio = torch.pow(2.0, semitones / 12.0)

            spec = torch.stft(
                x,
                n_fft=self.audio_cfg.n_fft,
                hop_length=self.audio_cfg.hop_length,
                win_length=self.audio_cfg.win_length,
                window=self.window.float(),
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            warped_spec = self._warp_spectrum(spec, formant_alpha, pitch_ratio)
            y = torch.istft(
                warped_spec,
                n_fft=self.audio_cfg.n_fft,
                hop_length=self.audio_cfg.hop_length,
                win_length=self.audio_cfg.win_length,
                window=self.window.float(),
                center=True,
                length=n_samples,
            )

            # Subtle glottal harshness (soft saturation) on masculinized samples
            drive = torch.where(
                do_masc,
                torch.rand(bsz, device=dev) * 1.2 + 1.1,
                torch.ones(bsz, device=dev),
            ).view(bsz, 1)
            y = torch.tanh(y * drive) / torch.tanh(drive).clamp_min(1e-4)

            # Preserve overall RMS energy so dynamics/expression aren't distorted
            src_rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
            out_rms = y.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
            y = y * (src_rms / out_rms).clamp(0.3, 3.0)

            # Light microphone noise augmentation
            noise_level = torch.rand(bsz, 1, device=dev) * 0.004
            y = y + torch.randn_like(y) * noise_level
            y = y.clamp(-0.99, 0.99)

            # Keep a small fraction completely unperturbed for identity calibration
            keep_clean = torch.rand(bsz, device=dev) < 0.08
            y = torch.where(keep_clean.view(bsz, 1), x, y)
            semitones = torch.where(keep_clean, torch.zeros_like(semitones), semitones)

            return y, semitones
