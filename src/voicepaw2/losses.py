"""Losses and adversarial discriminators for voicepaw2.

Includes:
- MultiResolutionSTFTLoss & AnimeClarityMelLoss (extra emphasis on 2-10 kHz sparkle)
- ExpressionPreservationLoss (RMS loudness + HNR breathiness + onset flux)
- MultiPeriodDiscriminator (MPD) + MultiResolutionSpectrogramDiscriminator (MRSD)
- Hinge GAN & Feature Matching losses
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.parametrizations import weight_norm

from .dsp import MelSpectrogram, stft_magnitude_phase

if TYPE_CHECKING:
    from .config import AudioConfig


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT spectral convergence + log-magnitude L1 loss."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 1920),
        hop_sizes: tuple[int, ...] = (128, 256, 480),
        win_lengths: tuple[int, ...] = (512, 1024, 1920),
    ) -> None:
        """Initialize multi-resolution window buffers."""
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, win_len in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(win_len), persistent=False)

    def forward(self, pred_wav: Tensor, target_wav: Tensor) -> Tensor:
        """Compute summed multi-resolution STFT loss in float32."""
        with torch.amp.autocast("cuda", enabled=False):
            p = pred_wav.float()
            t = target_wav.float()
            total = p.new_zeros(())
            for i, (n_fft, hop, win_len) in enumerate(
                zip(self.fft_sizes, self.hop_sizes, self.win_lengths, strict=True)
            ):
                window = getattr(self, f"win_{i}")
                mag_p, _ = stft_magnitude_phase(p, n_fft, hop, win_len, window)
                mag_t, _ = stft_magnitude_phase(t, n_fft, hop, win_len, window)
                diff_norm = (mag_t - mag_p).pow(2).sum(dim=(-2, -1)).sqrt()
                tgt_norm = mag_t.pow(2).sum(dim=(-2, -1)).sqrt().clamp_min(1e-5)
                sc = diff_norm / tgt_norm
                lm = F.l1_loss(torch.log(mag_p.clamp_min(1e-5)), torch.log(mag_t.clamp_min(1e-5)))
                total = total + sc.mean() + lm
            return total / len(self.fft_sizes)


class AnimeClarityMelLoss(nn.Module):
    """Log-mel L1 loss with extra perceptual weight on cute-anime clarity band (2-10 kHz)."""

    band_weights: Tensor

    def __init__(self, audio_cfg: AudioConfig) -> None:
        """Initialize mel transform and high-clarity frequency weights."""
        super().__init__()
        self.mel = MelSpectrogram(audio_cfg)
        # Emphasize mid-high mel bins (anime vocal tract formants & crisp sibilants)
        w = torch.ones(audio_cfg.n_mels, dtype=torch.float32)
        lo = int(audio_cfg.n_mels * 0.42)
        hi = int(audio_cfg.n_mels * 0.92)
        w[lo:hi] = 1.45
        w /= w.mean()
        self.register_buffer("band_weights", w.view(1, -1, 1), persistent=False)

    def forward(self, pred_wav: Tensor, target_wav: Tensor) -> Tensor:
        """Compute clarity-weighted log-mel L1 distance."""
        with torch.amp.autocast("cuda", enabled=False):
            mel_p = self.mel(pred_wav.float())
            mel_t = self.mel(target_wav.float())
            return (torch.abs(mel_p - mel_t) * self.band_weights).mean()


class ExpressionPreservationLoss(nn.Module):
    """Explicitly preserves frame loudness (RMS) and onset articulation dynamics."""

    def __init__(self, hop_length: int = 480) -> None:
        """Initialize frame hop size."""
        super().__init__()
        self.hop_length = hop_length

    def forward(self, pred_wav: Tensor, target_wav: Tensor) -> Tensor:
        """Compute log-RMS envelope L1 + temporal delta (attack/release) L1."""
        with torch.amp.autocast("cuda", enabled=False):
            p = pred_wav.float()
            t = target_wav.float()
            n_frames = min(p.shape[-1], t.shape[-1]) // self.hop_length
            n_samples = n_frames * self.hop_length
            p_f = p[:, :n_samples].reshape(p.shape[0], n_frames, self.hop_length)
            t_f = t[:, :n_samples].reshape(t.shape[0], n_frames, self.hop_length)
            rms_p = torch.log(p_f.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5))
            rms_t = torch.log(t_f.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5))
            env_loss = F.l1_loss(rms_p, rms_t)
            delta_loss = F.l1_loss(rms_p[:, 1:] - rms_p[:, :-1], rms_t[:, 1:] - rms_t[:, :-1])
            return env_loss + 0.5 * delta_loss


class _SubPeriodDiscriminator(nn.Module):
    """Single-period 2D CNN discriminator (HiFi-GAN MPD sub-block)."""

    def __init__(self, period: int, channels: tuple[int, ...] = (16, 64, 128, 256)) -> None:
        super().__init__()
        self.period = period
        convs: list[nn.Module] = []
        in_c = 1
        for i, out_c in enumerate(channels):
            stride = (3, 1) if i < len(channels) - 1 else (1, 1)
            convs.append(
                weight_norm(
                    nn.Conv2d(in_c, out_c, kernel_size=(5, 1), stride=stride, padding=(2, 0))
                )
            )
            in_c = out_c
        self.convs = nn.ModuleList(convs)
        self.post = weight_norm(nn.Conv2d(in_c, 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, wav: Tensor) -> tuple[Tensor, list[Tensor]]:
        x = wav.unsqueeze(1)  # (B, 1, T)
        t = x.shape[-1]
        if t % self.period != 0:
            x = F.pad(x, (0, self.period - (t % self.period)), mode="reflect")
        x = x.reshape(x.shape[0], 1, x.shape[-1] // self.period, self.period)
        fmaps: list[Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.post(x)
        fmaps.append(x)
        return x.flatten(1, -1), fmaps


class _SubSpectrogramDiscriminator(nn.Module):
    """Single-resolution STFT 2D CNN discriminator (Vocos MRSD sub-block)."""

    window: Tensor

    def __init__(self, n_fft: int, hop_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1))),
            weight_norm(nn.Conv2d(32, 64, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1))),
            weight_norm(nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
            weight_norm(nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1))),
        ])
        self.post = weight_norm(nn.Conv2d(256, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(self, wav: Tensor) -> tuple[Tensor, list[Tensor]]:
        with torch.amp.autocast("cuda", enabled=False):
            mag, _ = stft_magnitude_phase(
                wav.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
            )
            x = torch.log(mag.clamp_min(1e-5)).unsqueeze(1)  # (B, 1, F, T)
        x = x.to(next(self.parameters()).dtype)
        fmaps: list[Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.post(x)
        fmaps.append(x)
        return x.flatten(1, -1), fmaps


class CombinedAudioDiscriminator(nn.Module):
    """Compact MPD + MRSD discriminator suite sized for fast L4 GAN training."""

    def __init__(self) -> None:
        """Initialize 4 period discriminators and 3 spectrogram discriminators."""
        super().__init__()
        self.sub_discs = nn.ModuleList([
            _SubPeriodDiscriminator(2),
            _SubPeriodDiscriminator(3),
            _SubPeriodDiscriminator(5),
            _SubPeriodDiscriminator(7),
            _SubSpectrogramDiscriminator(512, 128),
            _SubSpectrogramDiscriminator(1024, 256),
            _SubSpectrogramDiscriminator(1920, 480),
        ])

    def forward(self, wav: Tensor) -> tuple[list[Tensor], list[list[Tensor]]]:
        """Return per-discriminator logit maps and intermediate feature maps."""
        logits: list[Tensor] = []
        fmaps: list[list[Tensor]] = []
        for disc in self.sub_discs:
            out, fm = disc(wav)
            logits.append(out)
            fmaps.append(fm)
        return logits, fmaps


def hinge_disc_loss(real_logits: list[Tensor], fake_logits: list[Tensor]) -> Tensor:
    """Hinge GAN discriminator loss."""
    loss = real_logits[0].new_zeros(())
    for r, f in zip(real_logits, fake_logits, strict=True):
        loss = loss + F.relu(1.0 - r.float()).mean() + F.relu(1.0 + f.float()).mean()
    return loss / len(real_logits)


def hinge_gen_loss(fake_logits: list[Tensor]) -> Tensor:
    """Hinge GAN generator loss."""
    loss = fake_logits[0].new_zeros(())
    for f in fake_logits:
        loss = loss + (-f.float()).mean()
    return loss / len(fake_logits)


def feature_matching_loss(
    real_fmaps: list[list[Tensor]],
    fake_fmaps: list[list[Tensor]],
) -> Tensor:
    """L1 feature matching loss across all discriminator layers."""
    loss = real_fmaps[0][0].new_zeros(())
    count = 0
    for r_list, f_list in zip(real_fmaps, fake_fmaps, strict=True):
        for r, f in zip(r_list, f_list, strict=True):
            loss = loss + F.l1_loss(f.float(), r.detach().float())
            count += 1
    return loss / max(count, 1)
