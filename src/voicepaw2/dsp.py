"""GPU-accelerated DSP feature extractors for musical-instrument voice conversion.

All spectral, phase, pitch, and autocorrelation routines execute in float32 even
under bf16 autocast to guarantee numerical stability and sharp phase fidelity.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from .config import AudioConfig


def _hz_to_mel(hz: Tensor) -> Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: Tensor) -> Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> Tensor:
    """Create a Slaney-normalized mel filterbank matrix of shape ``(n_mels, n_fft // 2 + 1)``."""
    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_min = _hz_to_mel(torch.tensor(fmin))
    m_max = _hz_to_mel(torch.tensor(fmax))
    m_pts = torch.linspace(float(m_min), float(m_max), n_mels + 2)
    f_pts = _mel_to_hz(m_pts)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0).clamp_min(1e-8)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp_min(1e-8)
    fb = torch.maximum(torch.zeros(1), torch.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]).clamp_min(1e-8)
    fb *= enorm.unsqueeze(0)
    return fb.transpose(0, 1).contiguous()


def stft_magnitude_phase(
    wav: Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute centered STFT magnitude and complex spectrum aligned to ``T // hop_length``."""
    with torch.amp.autocast("cuda", enabled=False):
        x = wav.float()
        if window is None or window.device != x.device:
            window = torch.hann_window(win_length, device=x.device, dtype=torch.float32)
        else:
            window = window.float()
        spec = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        n_frames = x.shape[-1] // hop_length
        spec = spec[..., :n_frames]
        mag = spec.abs().clamp_min(1e-7)
        return mag, spec


class MelSpectrogram(nn.Module):
    """Differentiable log-mel spectrogram aligned to exact 50 Hz frames."""

    mel_basis: Tensor
    window: Tensor

    def __init__(self, cfg: AudioConfig) -> None:
        """Initialize mel filterbank and Hann window buffers."""
        super().__init__()
        self.cfg = cfg
        fb = create_mel_filterbank(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            n_mels=cfg.n_mels,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
        )
        self.register_buffer("mel_basis", fb, persistent=False)
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

    def forward(self, wav: Tensor) -> Tensor:
        """Compute log-mel spectrogram of shape ``(B, n_mels, T_frames)``."""
        with torch.amp.autocast("cuda", enabled=False):
            mag, _ = stft_magnitude_phase(
                wav,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.hop_length,
                win_length=self.cfg.win_length,
                window=self.window,
            )
            mel = torch.matmul(self.mel_basis, mag)
            return torch.log(mel.clamp_min(1e-5))


class InstrumentFeatureExtractor(nn.Module):
    """Fast GPU timbre-free musical-instrument DSP feature extractor.

    Extracts frame-synchronous 50 Hz features directly from raw waveforms:
    - ``yingram``: Shift-equivariant lag-autocorrelation pitch salience map ``(B, K, T)``.
      Transposing by semitones corresponds to shifting bins vertically; preserves
      whispers, laughs, vocal fry, and subharmonics without scalar F0 octave jumps.
    - ``f0``: Continuous pitch estimate in Hz ``(B, 1, T)`` from cumulative mean
      normalized difference (YIN).
    - ``uv``: Soft voicing probability ``(B, 1, T)`` in ``[0, 1]``.
    - ``rms``: Log frame loudness ``(B, 1, T)``.
    - ``hnr``: Harmonic-to-noise / breathiness ratio ``(B, 1, T)``.
    - ``flux``: Spectral onset flux ``(B, 1, T)`` for crisp anime consonants & laughs.
    - ``whitened``: Cepstrally liftered high-quefrency / de-masculinized articulation
      representation ``(B, C, T)`` that removes low-order vocal-tract formant slope.
    - ``log_mag``: Full log STFT magnitude ``(B, F, T)`` for ``DualStreamFormantNet``.
    """

    window: Tensor
    lag_indices: Tensor
    yin_freqs: Tensor
    mel_basis: Tensor

    def __init__(self, cfg: AudioConfig, whitened_bins: int = 64) -> None:
        """Initialize precomputed lag grids and mel filterbank."""
        super().__init__()
        self.cfg = cfg
        self.whitened_bins = whitened_bins
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

        # Log-spaced frequency bins for shift-equivariant Yingram
        yin_freqs = torch.logspace(
            math.log10(cfg.yingram_fmin),
            math.log10(cfg.yingram_fmax),
            cfg.yingram_bins,
        )
        lags = torch.round(cfg.sample_rate / yin_freqs).long()
        lags = lags.clamp(min=2, max=cfg.n_fft // 2 - 2)
        self.register_buffer("yin_freqs", yin_freqs, persistent=False)
        self.register_buffer("lag_indices", lags, persistent=False)

        fb = create_mel_filterbank(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            n_mels=cfg.n_mels,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
        )
        self.register_buffer("mel_basis", fb, persistent=False)

    @torch.no_grad()
    def extract_yingram_and_f0(self, wav: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute YIN-style lag-autocorrelation Yingram, continuous F0, voicing, and HNR.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor, Tensor]
            ``(yingram, f0_hz, uv, hnr)`` with shapes ``(B, K, T)``, ``(B, 1, T)``,
            ``(B, 1, T)``, ``(B, 1, T)``.

        """
        with torch.amp.autocast("cuda", enabled=False):
            x = wav.float()
            _bsz, n_samples = x.shape
            hop = self.cfg.hop_length
            n_frames = n_samples // hop
            win = self.cfg.win_length
            pad = win // 2
            x_pad = F.pad(x, (pad, pad), mode="reflect")
            frames = x_pad.unfold(dimension=-1, size=win, step=hop)[:, :n_frames, :]  # (B, T, W)
            frames -= frames.mean(dim=-1, keepdim=True)

            # Frame autocorrelation via FFT (O(W log W) on GPU)
            fft_size = 1 << (2 * win - 1).bit_length()
            spec = torch.fft.rfft(frames, n=fft_size, dim=-1)
            acf = torch.fft.irfft(spec * spec.conj(), n=fft_size, dim=-1)[..., : win // 2]
            energy0 = acf[..., :1].clamp_min(1e-7)
            norm_acf = (acf / energy0).clamp(-1.0, 1.0)  # (B, T, W//2)

            # Cumulative mean normalized difference function (YIN)
            diff = (1.0 - norm_acf).clamp_min(0.0)
            cmnd = diff.clone()
            cumsum = torch.cumsum(diff[..., 1:], dim=-1)
            denom = torch.arange(1, diff.shape[-1], device=x.device, dtype=torch.float32)
            cmnd[..., 1:] = diff[..., 1:] * denom / cumsum.clamp_min(1e-7)

            # Sample Yingram at log-spaced lags: higher = stronger periodicity at that pitch
            yin_cmnd = cmnd.index_select(dim=-1, index=self.lag_indices)  # (B, T, K)
            yingram = (1.0 - yin_cmnd).clamp(-1.0, 1.0).transpose(1, 2).contiguous()  # (B, K, T)

            # Extract continuous F0 within [f0_min, f0_max]
            min_lag = max(2, int(self.cfg.sample_rate / self.cfg.f0_max))
            max_lag = min(cmnd.shape[-1] - 2, int(self.cfg.sample_rate / self.cfg.f0_min))
            search = cmnd[..., min_lag : max_lag + 1]  # (B, T, L)
            min_val, best_rel = search.min(dim=-1)  # (B, T)
            best_lag = best_rel + min_lag

            # Parabolic interpolation around best_lag for sub-sample pitch precision
            idx_m1 = (best_lag - 1).clamp_min(1)
            idx_p1 = (best_lag + 1).clamp_max(cmnd.shape[-1] - 1)
            y_m1 = cmnd.gather(-1, idx_m1.unsqueeze(-1)).squeeze(-1)
            y_0 = cmnd.gather(-1, best_lag.unsqueeze(-1)).squeeze(-1)
            y_p1 = cmnd.gather(-1, idx_p1.unsqueeze(-1)).squeeze(-1)
            parab_denom = (y_m1 - 2.0 * y_0 + y_p1).clamp_min(1e-6)
            delta = (0.5 * (y_m1 - y_p1) / parab_denom).clamp(-0.5, 0.5)
            refined_lag = (best_lag.float() + delta).clamp_min(float(min_lag))

            raw_f0 = self.cfg.sample_rate / refined_lag  # (B, T)
            # Soft voicing confidence from YIN dip depth + frame energy gate
            frame_rms = frames.pow(2).mean(dim=-1).sqrt()
            energy_gate = torch.sigmoid((torch.log(frame_rms.clamp_min(1e-6)) + 6.5) * 2.5)
            uv = torch.sigmoid((0.28 - min_val) * 10.0) * energy_gate
            f0 = raw_f0 * (uv > 0.35).float()

            # HNR / breathiness estimate from peak normalized autocorrelation in pitch range
            peak_acf = norm_acf[..., min_lag : max_lag + 1].amax(dim=-1).clamp(0.0, 0.999)
            hnr = torch.log((peak_acf + 1e-4) / (1.0 - peak_acf + 1e-4))
            hnr = (hnr / 6.0).clamp(-1.0, 1.0)

            return (
                yingram,
                f0.unsqueeze(1).contiguous(),
                uv.unsqueeze(1).contiguous(),
                hnr.unsqueeze(1).contiguous(),
            )

    def extract_spectral_and_expression(
        self,
        wav: Tensor,
    ) -> dict[str, Tensor]:
        """Extract all DSP features needed for training and inference."""
        with torch.amp.autocast("cuda", enabled=False):
            x = wav.float()
            mag, _ = stft_magnitude_phase(
                x,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.hop_length,
                win_length=self.cfg.win_length,
                window=self.window,
            )  # (B, F, T)
            log_mag = torch.log(mag.clamp_min(1e-5))
            mel = torch.log(torch.matmul(self.mel_basis, mag).clamp_min(1e-5))

            # Frame RMS loudness (log-normalized)
            hop = self.cfg.hop_length
            n_frames = mag.shape[-1]
            x_framed = x[:, : n_frames * hop].reshape(x.shape[0], n_frames, hop)
            rms = torch.log(x_framed.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)
            rms_norm = ((rms + 5.0) / 5.0).clamp(-2.0, 2.0)

            # Spectral flux (positive onset change -> captures laughs, plosives, consonant energy)
            prev_mel = F.pad(mel[..., :-1], (1, 0), mode="replicate")
            flux = F.relu(mel - prev_mel).mean(dim=1, keepdim=True)
            flux_norm = (flux / 1.5).clamp(0.0, 3.0)

            # Cepstral mean/slope removal (de-masculinized articulation):
            # Removes low-quefrency overall tilt (0..2) and speaker mean per-utterance,
            # preserving mid-quefrency phonetic contrast while stripping gross vocal tract length.
            mel_centered = mel - mel.mean(dim=-1, keepdim=True)
            ceps = torch.fft.rfft(mel_centered, dim=1)
            # Zero out DC and ultra-low tilt bins (0, 1, 2) that encode coarse gender tilt
            ceps[:, :3, :] = 0.0
            liftered = torch.fft.irfft(ceps, n=mel.shape[1], dim=1)
            whitened = F.interpolate(
                liftered.transpose(1, 2),
                size=self.whitened_bins,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            # Per-frame instance normalization removes remaining amplitude/tilt bias
            w_mean = whitened.mean(dim=1, keepdim=True)
            w_std = whitened.std(dim=1, keepdim=True).clamp_min(1e-4)
            whitened = ((whitened - w_mean) / w_std).clamp(-4.0, 4.0)

            yingram, f0, uv, hnr = self.extract_yingram_and_f0(x)

            return {
                "mel": mel,
                "log_mag": log_mag,
                "yingram": yingram,
                "f0": f0,
                "uv": uv,
                "rms": rms_norm,
                "hnr": hnr,
                "flux": flux_norm,
                "whitened": whitened,
            }


def shift_yingram_semitones(yingram: Tensor, semitones: Tensor, cfg: AudioConfig) -> Tensor:
    """Shift a log-frequency Yingram vertically by ``semitones`` (shape ``(B,)``).

    Because Yingram bins are log-spaced from ``yingram_fmin`` to ``yingram_fmax``,
    pitch transposition is an exact linear translation along the bin axis!
    """
    with torch.amp.autocast("cuda", enabled=False):
        bsz, n_bins, n_frames = yingram.shape
        total_semitones = 12.0 * math.log2(cfg.yingram_fmax / cfg.yingram_fmin)
        bins_per_semitone = (n_bins - 1) / total_semitones
        # Normalize shift to [-1, 1] grid coordinates for grid_sample
        shift_bins = semitones.float() * bins_per_semitone  # (B,)
        shift_norm = 2.0 * shift_bins / max(n_bins - 1, 1)  # (B,)

        y_lin = torch.linspace(-1.0, 1.0, n_bins, device=yingram.device)
        x_lin = torch.linspace(-1.0, 1.0, n_frames, device=yingram.device)
        grid_y = y_lin.view(1, n_bins, 1) - shift_norm.view(bsz, 1, 1)
        grid_y = grid_y.expand(bsz, n_bins, n_frames)
        grid_x = x_lin.view(1, 1, n_frames).expand(bsz, n_bins, n_frames)
        grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, K, T, 2)

        shifted = F.grid_sample(
            yingram.float().unsqueeze(1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return shifted.squeeze(1)


def map_pitch_to_target(
    f0: Tensor,
    uv: Tensor,
    src_log_mean: Tensor,
    src_log_std: Tensor,
    tgt_log_mean: Tensor,
    tgt_log_std: Tensor,
    extra_semitones: float = 0.0,
    expressiveness_scale: float = 1.0,
    f0_min: float = 55.0,
    f0_max: float = 1100.0,
) -> tuple[Tensor, Tensor]:
    """Map source F0 distribution into cute-anime target register while preserving exact contour.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(mapped_f0_hz, shift_semitones_per_item)`` where ``mapped_f0_hz`` has shape
        ``(B, 1, T)`` and ``shift_semitones_per_item`` has shape ``(B,)``.

    """
    with torch.amp.autocast("cuda", enabled=False):
        voiced = (f0 > 1.0) & (uv > 0.35)
        log_f0 = torch.log(f0.clamp_min(1.0))
        s_mu = src_log_mean.view(-1, 1, 1).float()
        s_sd = src_log_std.view(-1, 1, 1).float().clamp_min(0.05)
        t_mu = tgt_log_mean.view(-1, 1, 1).float()
        t_sd = tgt_log_std.view(-1, 1, 1).float().clamp_min(0.05)

        ratio = (t_sd / s_sd).clamp(0.7, 1.5) * expressiveness_scale
        extra_log = extra_semitones * (math.log(2.0) / 12.0)
        mapped_log = (log_f0 - s_mu) * ratio + t_mu + extra_log
        mapped_f0 = torch.exp(mapped_log).clamp(f0_min, f0_max)
        mapped_f0 = torch.where(voiced, mapped_f0, torch.zeros_like(mapped_f0))

        mean_shift_semitones = (tgt_log_mean.float() - src_log_mean.float() + extra_log) * (
            12.0 / math.log(2.0)
        )
        return mapped_f0, mean_shift_semitones
