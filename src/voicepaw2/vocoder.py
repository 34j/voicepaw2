"""Exact BigVGAN-v2 24 kHz 100-band Slaney mel-spectrogram & frozen universal vocoder.

Matches `nvidia/bigvgan_v2_24khz_100band_256x` (`sr=24000, n_fft=1024, hop=256, win=1024,
num_mels=100, fmin=0, fmax=12000`, Slaney area-normalized mel filterbank, `log(clamp(mel, 1e-5))`)
in pure PyTorch/NumPy without requiring `librosa` or custom CUDA kernel compilation.
"""

from __future__ import annotations

import importlib
import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger(__name__)

BIGVGAN_V2_REPO = "nvidia/bigvgan_v2_24khz_100band_256x"
BIGVGAN_SR = 24_000
BIGVGAN_N_FFT = 1024
BIGVGAN_HOP = 256
BIGVGAN_WIN = 1024
BIGVGAN_N_MELS = 100
BIGVGAN_FMIN = 0.0
BIGVGAN_FMAX = 12_000.0

# Empirical normalization constants mapping log-mel [-11.5, 2.0] to roughly N(0, 1)
MEL_MEAN = -5.5
MEL_STD = 2.5


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    """Exact librosa Slaney Hz -> Mel formula (linear below 1 kHz, log above)."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    mels = (freqs - f_min) / f_sp
    log_mask = freqs >= min_log_hz
    mels[log_mask] = min_log_mel + np.log(freqs[log_mask] / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    """Exact librosa Slaney Mel -> Hz inverse formula."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    freqs = f_min + f_sp * mels
    log_mask = mels >= min_log_mel
    freqs[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
    return freqs


def build_slaney_mel_filterbank(
    sr: int = BIGVGAN_SR,
    n_fft: int = BIGVGAN_N_FFT,
    n_mels: int = BIGVGAN_N_MELS,
    fmin: float = BIGVGAN_FMIN,
    fmax: float = BIGVGAN_FMAX,
) -> Tensor:
    """Build exact librosa Slaney-normalized mel filterbank ``(n_mels, n_fft // 2 + 1)``."""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    min_mel = float(_hz_to_mel_slaney(np.array([fmin], dtype=np.float64))[0])
    max_mel = float(_hz_to_mel_slaney(np.array([fmax], dtype=np.float64))[0])
    mel_pts = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fftfreqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / np.maximum(fdiff[i], 1e-12)
        upper = ramps[i + 2] / np.maximum(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization: 2 / (f_{i+2} - f_i)
    enorm = 2.0 / np.maximum(hz_pts[2 : n_mels + 2] - hz_pts[:n_mels], 1e-12)
    weights *= enorm[:, None]
    return torch.from_numpy(weights.astype(np.float32))


def normalize_mel(mel: Tensor) -> Tensor:
    """Normalize log-mel spectrogram to approximately zero mean, unit variance."""
    return (mel - MEL_MEAN) / MEL_STD


def denormalize_mel(mel_norm: Tensor) -> Tensor:
    """Invert ``normalize_mel`` back to BigVGAN-v2 log-mel scale."""
    return (mel_norm * MEL_STD + MEL_MEAN).clamp(-11.5129, 4.0)


class BigVGANMelSpectrogram(nn.Module):
    """Exact BigVGAN-v2 24 kHz 100-band Slaney log-mel extractor (float32-safe)."""

    mel_basis: Tensor
    window: Tensor

    def __init__(
        self,
        sr: int = BIGVGAN_SR,
        n_fft: int = BIGVGAN_N_FFT,
        hop_length: int = BIGVGAN_HOP,
        win_length: int = BIGVGAN_WIN,
        n_mels: int = BIGVGAN_N_MELS,
        fmin: float = BIGVGAN_FMIN,
        fmax: float = BIGVGAN_FMAX,
    ) -> None:
        """Initialize Slaney mel filterbank and Hann window buffers."""
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.register_buffer(
            "mel_basis",
            build_slaney_mel_filterbank(sr, n_fft, n_mels, fmin, fmax),
            persistent=False,
        )
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def forward(self, wav: Tensor) -> Tensor:
        """Compute BigVGAN-v2 log-mel ``(B, 100, T)`` from waveform ``(B, T_wav)``."""
        with torch.amp.autocast("cuda", enabled=False):
            y = wav.float()
            pad = (self.n_fft - self.hop_length) // 2
            y = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            spec = torch.stft(
                y,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.float(),
                center=False,
                pad_mode="reflect",
                normalized=False,
                onesided=True,
                return_complex=True,
            )
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
            mel = torch.matmul(self.mel_basis.float(), mag)
            return torch.log(mel.clamp_min(1e-5))


class _GriffinLimFallback(nn.Module):
    """Fast pure-PyTorch pseudo-inverse + Griffin-Lim vocoder for offline CPU tests."""

    pinv_mel: Tensor
    window: Tensor

    def __init__(self, n_iters: int = 16) -> None:
        super().__init__()
        self.n_iters = n_iters
        mel_fb = build_slaney_mel_filterbank()
        self.register_buffer("pinv_mel", torch.linalg.pinv(mel_fb), persistent=False)
        self.register_buffer("window", torch.hann_window(BIGVGAN_WIN), persistent=False)

    @torch.no_grad()
    def forward(self, log_mel: Tensor) -> Tensor:
        mel = torch.exp(log_mel.float().clamp(-11.5, 4.0))
        mag = torch.matmul(self.pinv_mel.float(), mel).clamp_min(1e-5)
        angles = torch.exp(1j * torch.zeros_like(mag))
        length = log_mel.shape[-1] * BIGVGAN_HOP
        spec = mag.to(torch.complex64) * angles
        for _ in range(self.n_iters):
            wav = torch.istft(
                spec,
                n_fft=BIGVGAN_N_FFT,
                hop_length=BIGVGAN_HOP,
                win_length=BIGVGAN_WIN,
                window=self.window.float(),
                center=True,
                length=length,
            )
            re_spec = torch.stft(
                wav,
                n_fft=BIGVGAN_N_FFT,
                hop_length=BIGVGAN_HOP,
                win_length=BIGVGAN_WIN,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )[..., : mag.shape[-1]]
            phase = torch.angle(re_spec)
            spec = torch.polar(mag, phase)
        wav = torch.istft(
            spec,
            n_fft=BIGVGAN_N_FFT,
            hop_length=BIGVGAN_HOP,
            win_length=BIGVGAN_WIN,
            window=self.window.float(),
            center=True,
            length=length,
        )
        return wav.clamp(-1.0, 1.0)


class BigVGANv2Vocoder(nn.Module):
    """Frozen pretrained ``nvidia/bigvgan_v2_24khz_100band_256x`` neural vocoder.

    Loads pure-PyTorch anti-aliased SnakeBeta directly from the Hugging Face Hub snapshot
    (zero custom CUDA build needed). Falls back to Griffin-Lim when ``use_pretrained=False``.
    """

    def __init__(
        self,
        repo_id: str = BIGVGAN_V2_REPO,
        *,
        use_pretrained: bool = True,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        """Initialize vocoder wrapper (downloads lazily on first ``load`` or ``forward``)."""
        super().__init__()
        self.repo_id = repo_id
        self.use_pretrained = use_pretrained
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._model: nn.Module | None = None
        self._fallback = _GriffinLimFallback()

    def load(self, device: torch.device | str, *, trainable: bool = False) -> nn.Module | None:
        """Download and load BigVGAN-v2 weights (or fine-tuned override) onto ``device``."""
        if not self.use_pretrained:
            self._fallback.to(device)
            return None
        if self._model is not None:
            self._model.to(device)
            return self._model

        from huggingface_hub import snapshot_download

        snap_dir = Path(
            snapshot_download(
                repo_id=self.repo_id,
                allow_patterns=[
                    "bigvgan.py",
                    "activations.py",
                    "env.py",
                    "config.json",
                    "bigvgan_generator.pt",
                    "alias_free_activation/torch/*.py",
                ],
            )
        )
        snap_str = str(snap_dir)
        added = False
        if snap_str not in sys.path:
            sys.path.insert(0, snap_str)
            added = True
        prev_utils = sys.modules.get("utils")
        try:
            # Always inject a minimal `utils` stub so bigvgan.py never imports BigVGAN's
            # unused plotting/dataset helpers (which pull in matplotlib + meldataset + librosa).
            stub = types.ModuleType("utils")

            def _init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
                if "Conv" in m.__class__.__name__:
                    w = getattr(m, "weight", None)
                    if isinstance(w, Tensor):
                        w.data.normal_(mean, std)

            def _get_padding(kernel_size: int, dilation: int = 1) -> int:
                return int((kernel_size * dilation - dilation) / 2)

            stub.__dict__["init_weights"] = _init_weights
            stub.__dict__["get_padding"] = _get_padding
            sys.modules["utils"] = stub

            env_mod = importlib.import_module("env")
            bv_mod = importlib.import_module("bigvgan")
            cfg_dict: dict[str, Any] = json.loads(
                (snap_dir / "config.json").read_text(encoding="utf-8")
            )
            h = env_mod.AttrDict(cfg_dict)
            model: Any = bv_mod.BigVGAN(h, use_cuda_kernel=False)
            ckpt_path = (
                self.checkpoint_path
                if self.checkpoint_path is not None and self.checkpoint_path.exists()
                else snap_dir / "bigvgan_generator.pt"
            )
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            gen_state = (
                state["generator"] if isinstance(state, dict) and "generator" in state else state
            )
            if trainable:
                model.load_state_dict(gen_state, strict=False)
                model.train()
                for p in model.parameters():
                    p.requires_grad = True
            else:
                if any("weight_g" in k for k in gen_state):
                    model.load_state_dict(gen_state, strict=True)
                    model.remove_weight_norm()
                else:
                    model.remove_weight_norm()
                    model.load_state_dict(gen_state, strict=True)
                model.eval()
                for p in model.parameters():
                    p.requires_grad = False
            model.to(device)
            self._model = model
            logger.info(
                "Loaded %s BigVGAN-v2 vocoder from %s on %s",
                "trainable" if trainable else "frozen",
                ckpt_path,
                device,
            )
            return model
        finally:
            if prev_utils is None:
                sys.modules.pop("utils", None)
            else:
                sys.modules["utils"] = prev_utils
            if added and snap_str in sys.path:
                sys.path.remove(snap_str)

    @torch.no_grad()
    def forward(self, log_mel: Tensor) -> Tensor:
        """Decode BigVGAN-v2 log-mel ``(B, 100, T)`` into 24 kHz audio ``(B, T*256)``."""
        if not self.use_pretrained:
            self._fallback.to(log_mel.device)
            return self._fallback(log_mel)
        if self._model is None:
            self.load(log_mel.device)
        model = self._model
        if model is None:
            msg = "BigVGAN-v2 model failed to initialize."
            raise RuntimeError(msg)
        with torch.amp.autocast("cuda", enabled=False):
            wav = model(log_mel.float())
            if wav.ndim == 3:
                wav = wav.squeeze(1)
            return wav.clamp(-1.0, 1.0)
