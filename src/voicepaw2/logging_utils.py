"""Unified TensorBoard + optional MLflow experiment logger with audio & spectrogram support."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
import torch
from PIL import Image
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

if TYPE_CHECKING:
    from .config import LoggerBackend

logger = logging.getLogger(__name__)


def _mel_to_rgb_uint8(mel: Tensor) -> np.ndarray:
    """Convert a 2D log-mel tensor ``(M, T)`` into a high-contrast RGB spectrogram image."""
    arr = mel.detach().float().cpu().numpy()
    arr = np.flipud(arr)  # High frequencies on top
    lo = float(np.percentile(arr, 2.0))
    hi = float(np.percentile(arr, 99.5))
    norm = np.clip((arr - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    # Magma-like perceptual colormap without requiring matplotlib
    r = np.clip(1.6 * norm - 0.1, 0.0, 1.0)
    g = np.clip(norm**1.8, 0.0, 1.0)
    b = np.clip(0.55 * np.sin(norm * np.pi) + 0.35 * norm, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


class ExperimentLogger:
    """Logs scalars, validation ``.wav`` audio, and mel-spectrogram images."""

    def __init__(
        self,
        log_dir: str | Path,
        backend: LoggerBackend = "tensorboard",
        experiment_name: str = "voicepaw2",
        run_name: str = "run",
        hparams: dict[str, Any] | None = None,
    ) -> None:
        """Initialize selected tracker backend(s)."""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.tb: SummaryWriter | None = None
        self.mlflow: Any = None
        self._mlflow_active = False

        if backend in {"tensorboard", "both"}:
            self.tb = SummaryWriter(log_dir=str(self.log_dir / "tb" / run_name))

        if backend in {"mlflow", "both"}:
            self._init_mlflow(experiment_name, run_name, hparams)

    def _init_mlflow(
        self,
        experiment_name: str,
        run_name: str,
        hparams: dict[str, Any] | None,
    ) -> None:
        try:
            mlf = importlib.import_module("mlflow")
        except ImportError as exc:
            logger.warning("MLflow unavailable (%s); falling back to TensorBoard only.", exc)
            if self.tb is None:
                self.tb = SummaryWriter(log_dir=str(self.log_dir / "tb" / run_name))
            return

        mlf.set_tracking_uri(f"file://{(self.log_dir / 'mlruns').resolve()}")
        mlf.set_experiment(experiment_name)
        mlf.start_run(run_name=run_name)
        if hparams:
            flat = {k: str(v)[:250] for k, v in hparams.items()}
            mlf.log_params(flat)
        self.mlflow = mlf
        self._mlflow_active = True

    def log_scalars(self, metrics: dict[str, float], step: int) -> None:
        """Record scalar metrics."""
        if self.tb is not None:
            for k, v in metrics.items():
                self.tb.add_scalar(k, v, global_step=step)
        if self._mlflow_active and self.mlflow is not None:
            self.mlflow.log_metrics(metrics, step=step)

    def log_audio(self, tag: str, wav: Tensor, sample_rate: int, step: int) -> Path:
        """Save WAV to disk and attach to TensorBoard and/or MLflow."""
        wav_np = wav.detach().float().cpu().clamp(-1.0, 1.0).numpy()
        safe_tag = tag.replace("/", "_")
        out_path = self.log_dir / "samples" / f"step_{step:07d}_{safe_tag}.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, wav_np, sample_rate, subtype="PCM_16")

        if self.tb is not None:
            self.tb.add_audio(
                tag,
                torch.from_numpy(wav_np).unsqueeze(0),
                global_step=step,
                sample_rate=sample_rate,
            )
        if self._mlflow_active and self.mlflow is not None:
            self.mlflow.log_artifact(str(out_path), artifact_path=f"audio/step_{step:07d}")
        return out_path

    def log_mel_image(self, tag: str, mel: Tensor, step: int) -> None:
        """Render and log a 2D log-mel spectrogram image."""
        rgb = _mel_to_rgb_uint8(mel)
        if self.tb is not None:
            self.tb.add_image(tag, rgb, global_step=step, dataformats="HWC")
        if self._mlflow_active and self.mlflow is not None:
            img = Image.fromarray(rgb)
            safe_tag = tag.replace("/", "_")
            self.mlflow.log_image(img, key=safe_tag, step=step)

    def close(self) -> None:
        """Flush and close active trackers."""
        if self.tb is not None:
            self.tb.flush()
            self.tb.close()
        if self._mlflow_active and self.mlflow is not None:
            self.mlflow.end_run()
            self._mlflow_active = False
