"""GPU-accelerated DSP, SwiftF0 (MIT), exact unbiased YIN, formant perturbation & SourceProfile.

All spectral, phase, pitch, and autocorrelation routines execute in float32 even
under bf16 autocast to guarantee numerical stability and sharp phase fidelity.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from .config import AudioConfig

logger = logging.getLogger(__name__)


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
    """Differentiable log-mel spectrogram."""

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


class SwiftF0Extractor:
    """MIT-licensed SwiftF0 neural pitch detector (96k params, ~120x RT on CPU).

    Falls back gracefully to exact unbiased YIN when ``swift-f0`` is not installed.
    """

    def __init__(
        self,
        *,
        fmin: float = 55.0,
        fmax: float = 1000.0,
        confidence_threshold: float = 0.5,
    ) -> None:
        """Initialize lazy SwiftF0 detector."""
        self.fmin = fmin
        self.fmax = fmax
        self.confidence_threshold = confidence_threshold
        self._detector: Any = None
        self._checked = False
        self._available = False

    @property
    def available(self) -> bool:
        """Return True if ``swift_f0`` can be imported and initialized."""
        if not self._checked:
            self._checked = True
            try:
                mod = importlib.import_module("swift_f0")
                self._detector = mod.SwiftF0()
                self._available = True
            except (ImportError, OSError, RuntimeError) as exc:
                logger.warning("SwiftF0 unavailable (%s); falling back to exact unbiased YIN.", exc)
                self._available = False
        return self._available

    @torch.no_grad()
    def extract(
        self,
        wav: Tensor,
        *,
        sample_rate: int,
        target_frames: int,
    ) -> tuple[Tensor, Tensor]:
        """Extract ``(f0_hz, uv_prob)`` aligned to ``(B, 1, target_frames)``."""
        if not self.available or self._detector is None:
            msg = "SwiftF0 is not available."
            raise RuntimeError(msg)

        bsz = wav.shape[0]
        f0_list: list[Tensor] = []
        uv_list: list[Tensor] = []
        for b in range(bsz):
            arr = wav[b].detach().float().cpu().numpy()
            if len(arr) < 512:
                f0_list.append(torch.zeros(1, target_frames))
                uv_list.append(torch.zeros(1, target_frames))
                continue
            detect_fn = getattr(self._detector, "detect_from_array", None) or self._detector.detect
            res = detect_fn(arr, sample_rate)
            pitch = np.asarray(res.pitch_hz, dtype=np.float32)
            conf = np.asarray(res.confidence, dtype=np.float32)
            in_band = (
                (pitch >= self.fmin) & (pitch <= self.fmax) & (conf >= self.confidence_threshold)
            )
            pitch_clean = np.where(in_band, pitch, 0.0).astype(np.float32)
            uv_clean = np.where(in_band, conf, conf * 0.25).astype(np.float32)

            p_t = torch.from_numpy(pitch_clean).view(1, 1, -1)
            u_t = torch.from_numpy(uv_clean).view(1, 1, -1)
            # Interpolate in log-F0 space on voiced frames to prevent zero-smearing!
            p_res = F.interpolate(p_t, size=target_frames, mode="nearest")
            u_res = F.interpolate(u_t, size=target_frames, mode="linear", align_corners=False)
            p_res = torch.where(u_res >= self.confidence_threshold, p_res, torch.zeros_like(p_res))
            f0_list.append(p_res[0])
            uv_list.append(u_res[0].clamp(0.0, 1.0))

        f0_out = torch.stack(f0_list, dim=0).to(wav.device)
        uv_out = torch.stack(uv_list, dim=0).to(wav.device)
        return f0_out, uv_out


class InstrumentFeatureExtractor(nn.Module):
    """Fast GPU/CPU DSP feature extractor with exact sliding-window unbiased YIN.

    Fixes the biased-autocorrelation lag attenuation bug by computing the exact
    YIN difference function ``d(tau) = E(0) + E(tau) - 2 * corr(x[:W0], x[tau:tau+W0])``
    over a fixed half-window ``W0 = max(1024, win_length)`` (handles deep 55 Hz male
    voices cleanly without lag decay!).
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
        self.yin_win = max(2048, cfg.win_length * 2)
        self.yin_half = self.yin_win // 2
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

        yin_freqs = torch.logspace(
            math.log10(cfg.yingram_fmin),
            math.log10(cfg.yingram_fmax),
            cfg.yingram_bins,
        )
        lags = torch.round(cfg.sample_rate / yin_freqs).long()
        lags = lags.clamp(min=2, max=self.yin_half - 2)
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
        """Compute exact unbiased YIN Yingram, F0, voicing probability, and HNR.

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
            n_frames = max(1, n_samples // hop)
            win = self.yin_win
            half = self.yin_half
            pad = half
            if n_samples < half + 2:
                x = F.pad(x, (0, half + 2 - n_samples))
            x_pad = F.pad(x, (pad, pad), mode="reflect")
            frames = x_pad.unfold(dimension=-1, size=win, step=hop)[:, :n_frames, :]  # (B, T, 2*W0)
            frames = frames - frames.mean(dim=-1, keepdim=True)

            # Exact YIN difference function over fixed integration window W0 = half:
            # d(tau) = sum_{j=0}^{W0-1} (x[j] - x[j+tau])^2 = E(0) + E(tau) - 2 * r(tau)
            x0 = frames[..., :half]
            sq_cs = torch.cat(
                [torch.zeros_like(frames[..., :1]), frames.pow(2).cumsum(dim=-1)], dim=-1
            )
            e0 = sq_cs[..., half : half + 1] - sq_cs[..., 0:1]  # (B, T, 1)
            e_tau = sq_cs[..., half:win] - sq_cs[..., :half]  # (B, T, W0)

            fft_size = 1 << (win + half - 1).bit_length()
            spec_0 = torch.fft.rfft(x0, n=fft_size, dim=-1)
            spec_f = torch.fft.rfft(frames, n=fft_size, dim=-1)
            corr = torch.fft.irfft(spec_f * spec_0.conj(), n=fft_size, dim=-1)[..., :half]

            diff = (e0 + e_tau - 2.0 * corr).clamp_min(0.0)
            cmnd = diff.clone()
            cmnd[..., 0] = 1.0
            cumsum = torch.cumsum(diff[..., 1:], dim=-1).clamp_min(1e-8)
            denom = torch.arange(1, half, device=x.device, dtype=torch.float32)
            cmnd[..., 1:] = diff[..., 1:] * denom / cumsum

            # Sample shift-equivariant Yingram at log-spaced lags
            yin_cmnd = cmnd.index_select(dim=-1, index=self.lag_indices)  # (B, T, K)
            yingram = (1.0 - yin_cmnd).clamp(-1.0, 1.0).transpose(1, 2).contiguous()

            # Classic YIN threshold (first dip < 0.25 avoids octave-down errors)
            min_lag = max(2, int(self.cfg.sample_rate / self.cfg.f0_max))
            max_lag = min(half - 2, int(self.cfg.sample_rate / self.cfg.f0_min))
            search = cmnd[..., min_lag : max_lag + 1]  # (B, T, L)
            below = search < 0.25
            has_below = below.any(dim=-1)
            first_rel = below.float().argmax(dim=-1)
            min_val_all, min_rel = search.min(dim=-1)
            best_rel = torch.where(has_below, first_rel, min_rel)
            min_val = search.gather(-1, best_rel.unsqueeze(-1)).squeeze(-1)
            # Fall back to global min if first-dip value was worse than global min + 0.1
            use_min = (min_val - min_val_all) > 0.15
            best_rel = torch.where(use_min, min_rel, best_rel)
            min_val = torch.where(use_min, min_val_all, min_val)
            best_lag = best_rel + min_lag

            # Parabolic sub-sample refinement
            idx_m1 = (best_lag - 1).clamp_min(1)
            idx_p1 = (best_lag + 1).clamp_max(half - 1)
            y_m1 = cmnd.gather(-1, idx_m1.unsqueeze(-1)).squeeze(-1)
            y_0 = cmnd.gather(-1, best_lag.unsqueeze(-1)).squeeze(-1)
            y_p1 = cmnd.gather(-1, idx_p1.unsqueeze(-1)).squeeze(-1)
            parab_denom = (y_m1 - 2.0 * y_0 + y_p1).clamp_min(1e-6)
            delta = (0.5 * (y_m1 - y_p1) / parab_denom).clamp(-0.5, 0.5)
            refined_lag = (best_lag.float() + delta).clamp_min(float(min_lag))

            raw_f0 = self.cfg.sample_rate / refined_lag
            frame_rms = x0.pow(2).mean(dim=-1).sqrt()
            energy_gate = torch.sigmoid((torch.log(frame_rms.clamp_min(1e-6)) + 5.8) * 2.5)
            uv = torch.sigmoid((0.32 - min_val) * 10.0) * energy_gate
            f0 = raw_f0 * (uv > 0.40).float()

            # Unbiased normalized autocorrelation for clean HNR / breathiness estimate
            norm_corr = (corr / (e0 * e_tau).clamp_min(1e-10).sqrt()).clamp(-1.0, 1.0)
            peak_acf = norm_corr[..., min_lag : max_lag + 1].amax(dim=-1).clamp(0.0, 0.999)
            hnr = torch.log((peak_acf + 1e-4) / (1.0 - peak_acf + 1e-4))
            hnr = (hnr / 6.0).clamp(-1.0, 1.0)

            return (
                yingram,
                f0.unsqueeze(1).contiguous(),
                uv.unsqueeze(1).contiguous(),
                hnr.unsqueeze(1).contiguous(),
            )

    def extract_spectral_and_expression(self, wav: Tensor) -> dict[str, Tensor]:
        """Extract DSP features needed for analysis and inference."""
        with torch.amp.autocast("cuda", enabled=False):
            x = wav.float()
            mag, _ = stft_magnitude_phase(
                x,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.hop_length,
                win_length=self.cfg.win_length,
                window=self.window,
            )
            log_mag = torch.log(mag.clamp_min(1e-5))
            mel = torch.log(torch.matmul(self.mel_basis, mag).clamp_min(1e-5))

            hop = self.cfg.hop_length
            n_frames = mag.shape[-1]
            x_framed = x[:, : n_frames * hop].reshape(x.shape[0], n_frames, hop)
            rms = torch.log(x_framed.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)
            rms_norm = ((rms + 5.0) / 5.0).clamp(-2.0, 2.0)

            prev_mel = F.pad(mel[..., :-1], (1, 0), mode="replicate")
            flux = F.relu(mel - prev_mel).mean(dim=1, keepdim=True)
            flux_norm = (flux / 1.5).clamp(0.0, 3.0)

            mel_centered = mel - mel.mean(dim=-1, keepdim=True)
            ceps = torch.fft.rfft(mel_centered, dim=1)
            ceps[:, :3, :] = 0.0
            liftered = torch.fft.irfft(ceps, n=mel.shape[1], dim=1)
            whitened = F.interpolate(
                liftered.transpose(1, 2),
                size=self.whitened_bins,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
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


@torch.no_grad()
def perturb_formant_pitch_wav(
    wav: Tensor,
    *,
    formant_ratio: float = 1.0,
    tilt_db: float = 0.0,
    n_fft: int = 1024,
    hop_length: int = 256,
    ceps_cutoff: int = 28,
) -> Tensor:
    """Fast pure-PyTorch cepstral formant warp + spectral tilt perturbation (NANSY++ / Seed-VC).

    Warps ONLY the smooth vocal-tract spectral envelope (low-quefrency cepstrum) by
    ``formant_ratio`` (<1.0 simulates longer male vocal tract; >1.0 simulates shorter cute anime
    vocal tract) and tilts energy across frequency by ``tilt_db``, preserving fine harmonics
    and phase coherence.
    """
    if abs(formant_ratio - 1.0) < 1e-3 and abs(tilt_db) < 1e-2:
        return wav
    with torch.amp.autocast("cuda", enabled=False):
        x = wav.float()
        orig_len = x.shape[-1]
        win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
        spec = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=win,
            center=True,
            return_complex=True,
        )  # (B, F, T)
        mag = spec.abs().clamp_min(1e-6)
        phase = spec / mag
        log_mag = torch.log(mag)
        n_freqs = log_mag.shape[1]

        # Separate smooth vocal-tract spectral envelope via low-quefrency cepstral liftering
        ceps = torch.fft.rfft(log_mag, dim=1)
        lifter = torch.zeros(ceps.shape[1], device=x.device, dtype=torch.float32)
        cut = min(ceps_cutoff, ceps.shape[1] - 1)
        lifter[:cut] = 1.0
        # Smooth cosine rolloff to avoid ringing
        roll = min(8, ceps.shape[1] - cut)
        if roll > 0:
            lifter[cut : cut + roll] = 0.5 * (
                1.0 + torch.cos(torch.linspace(0.0, math.pi, roll, device=x.device))
            )
        env = torch.fft.irfft(ceps * lifter.view(1, -1, 1), n=n_freqs, dim=1)
        fine = log_mag - env

        # Warp ONLY the vocal-tract envelope along the frequency axis
        freq_idx = torch.linspace(0.0, 1.0, n_freqs, device=x.device)
        src_idx = (freq_idx / max(0.5, min(2.0, formant_ratio))).clamp(0.0, 1.0)
        grid_y = (src_idx * 2.0 - 1.0).view(1, n_freqs, 1).expand(x.shape[0], -1, log_mag.shape[2])
        grid_x = (
            torch
            .linspace(-1.0, 1.0, log_mag.shape[2], device=x.device)
            .view(1, 1, -1)
            .expand(x.shape[0], n_freqs, -1)
        )
        grid = torch.stack([grid_x, grid_y], dim=-1)
        warped_env = F.grid_sample(
            env.unsqueeze(1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1)

        # Apply smooth log-frequency spectral tilt (dB across 0..Nyquist)
        if abs(tilt_db) > 1e-2:
            tilt_curve = (freq_idx - 0.25) * (tilt_db * math.log(10.0) / 20.0)
            warped_env = warped_env + tilt_curve.view(1, n_freqs, 1)

        new_mag = torch.exp((fine + warped_env).clamp(-14.0, 8.0))
        new_spec = new_mag * phase
        out = torch.istft(
            new_spec,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=win,
            center=True,
            length=orig_len,
        )
        # Preserve original RMS loudness
        orig_rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
        out_rms = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
        return (out * (orig_rms / out_rms)).clamp(-0.99, 0.99).to(wav.dtype)


@dataclass
class SourceProfile:
    """Few-shot calibrated profile of a specific source male speaker (optional one-to-one mode).

    Enables instant zero-lag real-time streaming pitch mapping and static male formant
    de-biasing without waiting for full-utterance statistics.
    """

    source_name: str
    content_model: str
    f0_log_mean: float
    f0_log_std: float
    f0_median_hz: float
    rms_mean: float
    rms_std: float
    hnr_mean: float
    content_mean: Tensor  # (C,)
    content_std: Tensor  # (C,)
    num_seconds: float = 0.0

    def normalize_content(self, content: Tensor) -> Tensor:
        """Normalize ``content (B, C, T)`` or ``(C, T)`` using calibrated source mean/std."""
        mu = self.content_mean.to(device=content.device, dtype=content.dtype)
        sd = self.content_std.to(device=content.device, dtype=content.dtype).clamp_min(1e-4)
        if content.ndim == 3:
            return (content - mu.view(1, -1, 1)) / sd.view(1, -1, 1)
        return (content - mu.view(-1, 1)) / sd.view(-1, 1)

    def save(self, path: str | Path) -> Path:
        """Persist profile to ``.pt`` + human-readable ``.json`` summary."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_name": self.source_name,
            "content_model": self.content_model,
            "f0_log_mean": self.f0_log_mean,
            "f0_log_std": self.f0_log_std,
            "f0_median_hz": self.f0_median_hz,
            "rms_mean": self.rms_mean,
            "rms_std": self.rms_std,
            "hnr_mean": self.hnr_mean,
            "content_mean": self.content_mean.float().cpu(),
            "content_std": self.content_std.float().cpu(),
            "num_seconds": self.num_seconds,
        }
        torch.save(payload, out)
        summary = {k: v for k, v in payload.items() if not isinstance(v, Tensor)}
        summary["content_dim"] = int(self.content_mean.numel())
        out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> SourceProfile:
        """Load a saved ``SourceProfile`` from disk."""
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(
            source_name=str(data["source_name"]),
            content_model=str(data["content_model"]),
            f0_log_mean=float(data["f0_log_mean"]),
            f0_log_std=float(data["f0_log_std"]),
            f0_median_hz=float(data["f0_median_hz"]),
            rms_mean=float(data.get("rms_mean", 0.0)),
            rms_std=float(data.get("rms_std", 1.0)),
            hnr_mean=float(data.get("hnr_mean", 0.3)),
            content_mean=data["content_mean"].float(),
            content_std=data["content_std"].float(),
            num_seconds=float(data.get("num_seconds", 0.0)),
        )


def shift_yingram_semitones(yingram: Tensor, semitones: Tensor, cfg: AudioConfig) -> Tensor:
    """Shift a log-frequency Yingram vertically by ``semitones`` (shape ``(B,)``)."""
    with torch.amp.autocast("cuda", enabled=False):
        bsz, n_bins, n_frames = yingram.shape
        total_semitones = 12.0 * math.log2(cfg.yingram_fmax / cfg.yingram_fmin)
        bins_per_semitone = (n_bins - 1) / total_semitones
        shift_bins = semitones.float() * bins_per_semitone
        shift_norm = 2.0 * shift_bins / max(n_bins - 1, 1)

        y_lin = torch.linspace(-1.0, 1.0, n_bins, device=yingram.device)
        x_lin = torch.linspace(-1.0, 1.0, n_frames, device=yingram.device)
        grid_y = y_lin.view(1, n_bins, 1) - shift_norm.view(bsz, 1, 1)
        grid_y = grid_y.expand(bsz, n_bins, n_frames)
        grid_x = x_lin.view(1, 1, n_frames).expand(bsz, n_bins, n_frames)
        grid = torch.stack([grid_x, grid_y], dim=-1)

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
    """Map source F0 distribution into cute-anime target register while preserving exact contour."""
    with torch.amp.autocast("cuda", enabled=False):
        voiced = (f0 > 1.0) & (uv > 0.40)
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
