"""Offline & chunk-streaming inference and ONNX export for voicepaw2."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from scipy.signal import resample_poly
from torch import Tensor, nn

from .config import AudioConfig, FeatureConfig, ModelConfig, TrainConfig
from .dsp import InstrumentFeatureExtractor, map_pitch_to_target, shift_yingram_semitones
from .models import ModelOutput, create_model
from .ssl import OptionalSSLAnchor


def _config_from_dict(data: dict[str, Any]) -> TrainConfig:
    audio_d = data.get("audio", {})
    feat_d = data.get("features", {})
    model_d = dict(data.get("model", {}))
    if "matryoshka_scales" in model_d and isinstance(model_d["matryoshka_scales"], list):
        model_d["matryoshka_scales"] = tuple(float(x) for x in model_d["matryoshka_scales"])
    return TrainConfig(
        audio=AudioConfig(**audio_d),
        features=FeatureConfig(**feat_d),
        model=ModelConfig(**model_d),
    )


class VoiceConverter:
    """High-level converter for low-male -> cute-anime Japanese voice conversion."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        enable_ssl: bool | None = None,
    ) -> None:
        """Load safetensors weights, config metadata, and speaker register stats."""
        self.ckpt_path = Path(checkpoint_path)
        meta_path = self.ckpt_path.with_suffix(".json")
        if not meta_path.exists():
            msg = f"Checkpoint metadata JSON not found at {meta_path}"
            raise FileNotFoundError(msg)

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.cfg = _config_from_dict(meta["config"])
        if enable_ssl is not None:
            self.cfg.features.use_ssl = enable_ssl

        self.speakers: dict[str, dict[str, Any]] = {s["name"]: s for s in meta.get("speakers", [])}
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = create_model(self.cfg.audio, self.cfg.features, self.cfg.model)
        state = load_file(str(self.ckpt_path))
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

        self.extractor = InstrumentFeatureExtractor(
            self.cfg.audio,
            whitened_bins=self.cfg.features.whitened_ceps_bins,
        ).to(self.device)
        self.ssl_anchor = OptionalSSLAnchor(
            model_name=self.cfg.features.ssl_model_name,
            sample_rate=self.cfg.audio.sample_rate,
            enabled=self.cfg.features.use_ssl,
        ).to(self.device)

    def _resolve_target_speaker(self, target_speaker: str | int) -> dict[str, Any]:
        if isinstance(target_speaker, str) and target_speaker in self.speakers:
            return self.speakers[target_speaker]
        if isinstance(target_speaker, int):
            for s in self.speakers.values():
                if int(s["speaker_id"]) == target_speaker:
                    return s
        # Fallback to first female speaker in checkpoint
        for s in self.speakers.values():
            if s.get("gender") == "female":
                return s
        if self.speakers:
            return next(iter(self.speakers.values()))
        return {
            "speaker_id": 0,
            "name": "default",
            "f0_log_mean": math.log(310.0),
            "f0_log_std": 0.25,
        }

    @torch.no_grad()
    def convert_tensor(
        self,
        wav: Tensor,
        target_speaker: str | int = "Nahida",
        pitch_shift_semitones: float | None = None,
        pitch_lock: float = 0.85,
        expressiveness: float = 1.0,
        width_scale: float = 1.0,
        use_f0: bool = True,
        use_ssl: bool | None = None,
    ) -> Tensor:
        """Convert a mono 24 kHz waveform tensor ``(T,)`` or ``(1, T)`` into target anime voice."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        orig_len = wav.shape[-1]
        hop = self.cfg.audio.hop_length
        pad = (hop - (orig_len % hop)) % hop
        if pad > 0:
            wav = torch.nn.functional.pad(wav, (0, pad))
        wav = wav.to(self.device, dtype=torch.float32)

        feats = self.extractor.extract_spectral_and_expression(wav)
        tgt_meta = self._resolve_target_speaker(target_speaker)
        tgt_id = torch.tensor([int(tgt_meta["speaker_id"])], device=self.device, dtype=torch.long)

        # Estimate source speaker log-F0 stats directly from voiced frames of input
        f0 = feats["f0"]
        uv = feats["uv"]
        voiced = (f0 > 1.0) & (uv > 0.35)
        if bool(voiced.any()):
            log_f0 = torch.log(f0[voiced])
            src_mu = log_f0.mean().unsqueeze(0)
            src_sd = log_f0.std().clamp_min(0.1).unsqueeze(0)
        else:
            src_mu = torch.tensor([math.log(130.0)], device=self.device)
            src_sd = torch.tensor([0.2], device=self.device)

        if pitch_shift_semitones is not None:
            ratio = 2.0 ** (pitch_shift_semitones / 12.0)
            mapped_f0 = (f0 * ratio).clamp(self.cfg.audio.f0_min, self.cfg.audio.f0_max)
            mapped_f0 = torch.where(voiced, mapped_f0, torch.zeros_like(mapped_f0))
            shift_st = torch.tensor([pitch_shift_semitones], device=self.device)
        else:
            mapped_f0, shift_st = map_pitch_to_target(
                f0=f0,
                uv=uv,
                src_log_mean=src_mu,
                src_log_std=src_sd,
                tgt_log_mean=torch.tensor([float(tgt_meta["f0_log_mean"])], device=self.device),
                tgt_log_std=torch.tensor([float(tgt_meta["f0_log_std"])], device=self.device),
                expressiveness_scale=expressiveness,
                f0_min=self.cfg.audio.f0_min,
                f0_max=self.cfg.audio.f0_max,
            )

        shifted_yin = shift_yingram_semitones(feats["yingram"], shift_st, self.cfg.audio)
        run_ssl = self.cfg.features.use_ssl if use_ssl is None else use_ssl
        ssl_feat = self.ssl_anchor(wav, target_frames=feats["mel"].shape[-1]) if run_ssl else None

        out: ModelOutput = self.model(
            whitened=feats["whitened"],
            yingram=shifted_yin,
            log_mag=feats["log_mag"],
            target_f0=mapped_f0,
            uv=uv,
            rms=feats["rms"],
            hnr=feats["hnr"],
            flux=feats["flux"],
            speaker_id=tgt_id,
            ssl_feat=ssl_feat,
            width_scale=width_scale,
            pitch_lock=pitch_lock,
            force_drop_f0=not use_f0,
            force_drop_ssl=not run_ssl,
        )
        return out.wav[0, :orig_len].detach().cpu()

    def convert_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        target_speaker: str | int = "Nahida",
        pitch_shift_semitones: float | None = None,
        pitch_lock: float = 0.85,
        expressiveness: float = 1.0,
        width_scale: float = 1.0,
        use_f0: bool = True,
    ) -> Path:
        """Convert an audio file on disk and write a 24 kHz 16-bit WAV."""
        audio, orig_sr = sf.read(input_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        target_sr = self.cfg.audio.sample_rate
        if int(orig_sr) != target_sr:
            g = math.gcd(int(orig_sr), target_sr)
            audio = resample_poly(audio, target_sr // g, int(orig_sr) // g).astype(np.float32)

        converted = self.convert_tensor(
            torch.from_numpy(np.ascontiguousarray(audio)),
            target_speaker=target_speaker,
            pitch_shift_semitones=pitch_shift_semitones,
            pitch_lock=pitch_lock,
            expressiveness=expressiveness,
            width_scale=width_scale,
            use_f0=use_f0,
        )
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_p, converted.numpy(), target_sr, subtype="PCM_16")
        return out_p


class _ONNXExportWrapper(nn.Module):
    """Stateless-IO wrapper exposing raw feature tensors -> output waveform for ONNX export."""

    def __init__(
        self, model: nn.Module, width_scale: float = 1.0, pitch_lock: float = 0.85
    ) -> None:
        super().__init__()
        self.model = model
        self.width_scale = width_scale
        self.pitch_lock = pitch_lock

    def forward(
        self,
        whitened: Tensor,
        yingram: Tensor,
        log_mag: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
    ) -> Tensor:
        out: ModelOutput = self.model(
            whitened=whitened,
            yingram=yingram,
            log_mag=log_mag,
            target_f0=target_f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            flux=flux,
            speaker_id=speaker_id,
            ssl_feat=None,
            width_scale=self.width_scale,
            pitch_lock=self.pitch_lock,
            force_drop_ssl=True,
        )
        return out.wav


def export_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    width_scale: float = 1.0,
    pitch_lock: float = 0.85,
    n_frames: int = 32,
) -> Path:
    """Export a trained voicepaw2 checkpoint slice to ONNX for C++/Rust ``ort`` runtime."""
    conv = VoiceConverter(checkpoint_path, device="cpu", enable_ssl=False)
    wrapper = _ONNXExportWrapper(conv.model, width_scale=width_scale, pitch_lock=pitch_lock).eval()
    cfg = conv.cfg
    n_freqs = cfg.audio.n_fft // 2 + 1
    dummy = (
        torch.zeros(1, cfg.features.whitened_ceps_bins, n_frames),
        torch.zeros(1, cfg.audio.yingram_bins, n_frames),
        torch.zeros(1, n_freqs, n_frames),
        torch.full((1, 1, n_frames), 300.0),
        torch.ones(1, 1, n_frames),
        torch.zeros(1, 1, n_frames),
        torch.zeros(1, 1, n_frames),
        torch.zeros(1, 1, n_frames),
        torch.zeros(1, dtype=torch.long),
    )
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_p),
        input_names=[
            "whitened",
            "yingram",
            "log_mag",
            "target_f0",
            "uv",
            "rms",
            "hnr",
            "flux",
            "speaker_id",
        ],
        output_names=["wav"],
        opset_version=18,
    )
    return out_p
