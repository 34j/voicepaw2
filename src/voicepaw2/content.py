"""Permissive speech content extraction, SwiftF0/YIN prosody, SourceProfile & disk cache.

Default content encoder: ``prj-beatrice/japanese-hubert-base-phoneme-ctc-v4`` (**Apache-2.0**,
94M params, Japanese ReazonSpeech + OpenJTalk phoneme CTC): returns concatenated
``[last_hidden_state (768), softmax_ctc_probs (48)] = 816-d`` with minimal gender leakage.

Efficiency & anti-noise highlights:
- Native 50 Hz ``fp16`` content storage (~47% smaller disk, RAM & HF Hub footprint with exact
  linear interpolation at load time).
- Length-sorted batched GPU HuBERT extraction (``cache_batch_size=16``) for 4-5x faster caching.
- Input-side denoising + formant/tilt augmentation inside ``content_aug`` (target ``mel_gt`` stays
  studio-clean!).
- Online male-prosody/HNR/flux/RMS perturbation during training so deep male prosody never
  triggers high-frequency hiss during cross-gender M->F conversion.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from .config import AudioConfig, F0Backend
from .dsp import (
    InstrumentFeatureExtractor,
    SourceProfile,
    SwiftF0Extractor,
    perturb_formant_pitch_wav,
)
from .hf_sync import (
    pull_feature_cache_from_hf,
    pull_partial_feature_cache_from_hf,
    push_feature_cache_to_hf,
    upload_cache_manifest_to_hf,
    upload_cache_metadata_to_hf,
    upload_cache_shard_to_hf,
)
from .vocoder import BIGVGAN_HOP, BIGVGAN_N_FFT, BIGVGAN_SR, BIGVGAN_WIN, BigVGANMelSpectrogram

logger = logging.getLogger(__name__)

DEFAULT_CONTENT_MODEL = "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4"
DEFAULT_CONTENT_DIM = 816


def content_cache_subdir(
    data_dir: str | Path,
    content_model: str,
    *,
    use_pretrained: bool,
    f0_backend: F0Backend = "swiftf0",
) -> Path:
    """Return deterministic cache subdirectory for a given content encoder + F0 backend."""
    slug = (
        re.sub(r"[^a-zA-Z0-9._-]+", "_", content_model).strip("_")
        if use_pretrained
        else "synthetic_fallback"
    )
    return Path(data_dir) / "cache" / f"{slug}__{f0_backend}"


def _resample_24k_to_16k(wav_24k: Tensor) -> Tensor:
    """Fast GPU/CPU resample from 24 kHz to 16 kHz."""
    bsz, n_samples = wav_24k.shape
    target_len = max(400, round(n_samples * 16_000 / BIGVGAN_SR))
    if wav_24k.is_cuda:
        return F.interpolate(
            wav_24k.unsqueeze(1).float(),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).squeeze(1)
    out = np.stack([
        resample_poly(wav_24k[b].cpu().numpy(), up=2, down=3).astype(np.float32) for b in range(bsz)
    ])
    return torch.from_numpy(out).to(wav_24k.device)


def _add_input_denoising_noise(wav: Tensor, rng: random.Random) -> Tensor:
    """Inject light microphone/pink noise (24-38 dB SNR) ONLY on content-encoder input."""
    if rng.random() > 0.5:
        return wav
    snr_db = rng.uniform(24.0, 38.0)
    sig_rms = wav.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
    white = torch.randn_like(wav, dtype=torch.float32)
    # Approximate pink-ish noise via simple 1-pole low-pass mix
    if white.shape[-1] > 8:
        k = torch.tensor([0.15, 0.25, 0.25, 0.2, 0.15], device=wav.device).view(1, 1, 5)
        pink = F.conv1d(white.unsqueeze(1), k, padding=2).squeeze(1)
        noise = 0.7 * pink + 0.3 * white
    else:
        noise = white
    n_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
    scale = sig_rms * (10.0 ** (-snr_db / 20.0)) / n_rms
    return (wav.float() + noise * scale).clamp(-1.0, 1.0).to(wav.dtype)


def _build_dsp_extractor_93hz(device: torch.device) -> InstrumentFeatureExtractor:
    audio_cfg = AudioConfig(
        sample_rate=BIGVGAN_SR,
        n_fft=BIGVGAN_N_FFT,
        hop_length=BIGVGAN_HOP,
        win_length=BIGVGAN_WIN,
        n_mels=100,
    )
    return InstrumentFeatureExtractor(audio_cfg).to(device)


def _parse_manifest(
    manifest: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Normalize ``genshin.py`` manifest (``train``/``val``/``unseen_val`` + speaker stats)."""
    speakers: dict[int, dict[str, Any]] = {}
    for raw_s in manifest.get("speakers", []):
        sid = int(raw_s.get("speaker_id", raw_s.get("id", 0)))
        is_fem = (
            raw_s["gender"] == "female"
            if "gender" in raw_s
            else bool(raw_s.get("is_female", False))
        )
        speakers[sid] = {
            **raw_s,
            "speaker_id": sid,
            "is_female": is_fem,
            "is_unseen": bool(raw_s.get("is_unseen", False)),
        }

    items: list[dict[str, Any]] = []
    if "items" in manifest:
        for it in manifest["items"]:
            sid = int(it["speaker_id"])
            smeta = speakers.get(sid, {})
            items.append({
                **it,
                "speaker_id": sid,
                "is_female": bool(it.get("is_female", smeta.get("is_female", False))),
                "split": str(it.get("split", "train")),
                "f0_log_mean": float(
                    it.get("f0_log_mean", smeta.get("f0_log_mean", math.log(220.0)))
                ),
                "f0_log_std": float(it.get("f0_log_std", smeta.get("f0_log_std", 0.22))),
            })
    else:
        for split_name in ("train", "val", "unseen_val"):
            for it in manifest.get(split_name, []):
                sid = int(it["speaker_id"])
                smeta = speakers.get(sid, {})
                items.append({
                    **it,
                    "speaker_id": sid,
                    "is_female": bool(it.get("is_female", smeta.get("is_female", False))),
                    "split": split_name,
                    "f0_log_mean": float(smeta.get("f0_log_mean", math.log(220.0))),
                    "f0_log_std": float(smeta.get("f0_log_std", 0.22)),
                })
    return speakers, items


def extract_prosody_93hz(
    wav: Tensor,
    *,
    mel_extractor: BigVGANMelSpectrogram,
    dsp_extractor: InstrumentFeatureExtractor | None = None,
    swiftf0_extractor: SwiftF0Extractor | None = None,
    f0_backend: F0Backend = "swiftf0",
) -> dict[str, Tensor]:
    """Extract frame-aligned 93.75 Hz ``(mel, f0, uv, rms, hnr, flux)`` using SwiftF0 or YIN."""
    with torch.amp.autocast("cuda", enabled=False):
        y = wav.float()
        mel = mel_extractor(y)  # (B, 100, T)
        n_frames = mel.shape[-1]

        dsp_ext = (
            dsp_extractor if dsp_extractor is not None else _build_dsp_extractor_93hz(y.device)
        )
        _, yin_f0, yin_uv, hnr = dsp_ext.extract_yingram_and_f0(y)
        hnr = F.interpolate(hnr, size=n_frames, mode="linear", align_corners=False)

        use_swift = f0_backend == "swiftf0"
        if use_swift:
            sf0 = swiftf0_extractor if swiftf0_extractor is not None else SwiftF0Extractor()
            if sf0.available:
                f0, uv = sf0.extract(y, sample_rate=BIGVGAN_SR, target_frames=n_frames)
            else:
                f0 = F.interpolate(yin_f0, size=n_frames, mode="nearest")
                uv = F.interpolate(yin_uv, size=n_frames, mode="nearest")
        else:
            f0 = F.interpolate(yin_f0, size=n_frames, mode="nearest")
            uv = F.interpolate(yin_uv, size=n_frames, mode="nearest")

        pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
        y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        frames = y_pad.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :n_frames, :]
        rms = torch.log(frames.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)
        rms = (rms + 4.0) / 2.0

        mel_diff = F.relu(mel[:, :, 1:] - mel[:, :, :-1]).mean(dim=1, keepdim=True)
        flux = F.pad(mel_diff, (1, 0), mode="constant", value=0.0)
        flux = flux / (flux.amax(dim=-1, keepdim=True).clamp_min(1e-3))

        return {
            "mel": mel,
            "f0": f0,
            "uv": uv,
            "rms": rms,
            "hnr": hnr,
            "flux": flux,
        }


class SpeechContentExtractor(nn.Module):
    """Unified permissive speech content encoder (default: Japanese HuBERT Phoneme CTC).

    - For CTC phoneme encoders (e.g. ``prj-beatrice/japanese-hubert-base-phoneme-ctc-v4``,
      Apache-2.0): concatenates ``last_hidden_state (768)`` + ``softmax(ctc_logits) (48)``
      = ``816-d``.
    - For general SSL encoders (e.g. ``facebook/w2v-bert-2.0``, MIT): extracts
      ``last_hidden_state (1024)``.
    - Supports length-aware batched GPU extraction (`extract_batch_native`) for 4-5x faster
      feature caching and CTC phoneme posterior extraction (`extract_ctc_probs`) for evaluation.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CONTENT_MODEL,
        *,
        use_pretrained: bool = True,
        fallback_dim: int = DEFAULT_CONTENT_DIM,
    ) -> None:
        """Initialize lazy content encoder (deterministic mel projection in offline test mode)."""
        super().__init__()
        self.model_name = model_name
        self.use_pretrained = use_pretrained
        self.feature_dim = fallback_dim
        self.is_ctc = False
        self._model: nn.Module | None = None
        self._feat_ext: Any = None
        self._test_proj = nn.Conv1d(100, fallback_dim, kernel_size=3, padding=1, bias=False)
        for p in self._test_proj.parameters():
            p.requires_grad = False

    def load(self, device: torch.device | str) -> None:
        """Load frozen pretrained speech encoder and feature extractor onto ``device``."""
        if not self.use_pretrained:
            self._test_proj.to(device)
            return
        if self._model is not None:
            self._model.to(device)
            return

        transformers = importlib.import_module("transformers")
        try:
            self._feat_ext = transformers.AutoFeatureExtractor.from_pretrained(self.model_name)
        except (OSError, ValueError):
            self._feat_ext = None

        model: nn.Module
        if "ctc" in self.model_name.lower():
            try:
                model = transformers.AutoModelForCTC.from_pretrained(self.model_name)
                self.is_ctc = True
            except (OSError, ValueError):
                model = transformers.AutoModel.from_pretrained(self.model_name)
                self.is_ctc = False
        else:
            model = transformers.AutoModel.from_pretrained(self.model_name)
            self.is_ctc = False

        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        model.to(device)
        self._model = model

        cfg = getattr(model, "config", None)
        hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "d_model", None)
        vocab = getattr(cfg, "vocab_size", 0) if self.is_ctc else 0
        if isinstance(hidden, int) and hidden > 0:
            self.feature_dim = hidden + (int(vocab) if isinstance(vocab, int) and vocab > 0 else 0)

        logger.info(
            "Loaded frozen speech content encoder '%s' (ctc=%s, dim=%d) on %s",
            self.model_name,
            self.is_ctc,
            self.feature_dim,
            device,
        )

    @torch.no_grad()
    def extract_batch_native(
        self,
        wavs_24k: list[Tensor],
        *,
        mel_fallbacks: list[Tensor] | None = None,
    ) -> list[Tensor]:
        """Extract native-rate (~50 Hz) ``(C, T_native)`` features for a variable-length batch."""
        if not wavs_24k:
            return []
        dev = wavs_24k[0].device
        if not self.use_pretrained:
            self._test_proj.to(dev)
            mel_ext = BigVGANMelSpectrogram().to(dev)
            outs: list[Tensor] = []
            for i, w in enumerate(wavs_24k):
                m = mel_fallbacks[i] if mel_fallbacks is not None else mel_ext(w.unsqueeze(0))
                if m.ndim == 2:
                    m = m.unsqueeze(0)
                feat = self._test_proj(m.float())[0]  # (C, T_93)
                t_50 = max(1, round(feat.shape[-1] * 16_000 / BIGVGAN_SR * 256 / 320))
                feat_50 = F.interpolate(
                    feat.unsqueeze(0), size=t_50, mode="linear", align_corners=False
                )[0]
                outs.append(feat_50)
            return outs

        if self._model is None:
            self.load(dev)
        model = self._model
        if model is None:
            msg = f"Content model '{self.model_name}' failed to initialize."
            raise RuntimeError(msg)

        wav_16k_np: list[np.ndarray] = []
        lengths_16k: list[int] = []
        for w in wavs_24k:
            w16 = _resample_24k_to_16k(w.unsqueeze(0))[0].float().cpu().numpy()
            wav_16k_np.append(w16)
            lengths_16k.append(len(w16))
        max_len = max(lengths_16k)

        if self._feat_ext is not None:
            fe_out = self._feat_ext(
                wav_16k_np,
                sampling_rate=16_000,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
            )
            model_inputs = {k: v.to(dev) for k, v in fe_out.items() if isinstance(v, Tensor)}
        else:
            padded = torch.zeros(len(wav_16k_np), max_len, dtype=torch.float32)
            mask = torch.zeros(len(wav_16k_np), max_len, dtype=torch.long)
            for i, arr in enumerate(wav_16k_np):
                t_arr = torch.from_numpy(arr)
                t_arr = (t_arr - t_arr.mean()) / t_arr.std().clamp_min(1e-5)
                padded[i, : len(arr)] = t_arr
                mask[i, : len(arr)] = 1
            model_inputs = {"input_values": padded.to(dev), "attention_mask": mask.to(dev)}

        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            outputs = model(**model_inputs, output_hidden_states=True)
            h_states = getattr(outputs, "hidden_states", None)
            last_h = h_states[-1].float() if h_states else outputs.last_hidden_state.float()
            logits = getattr(outputs, "logits", None)
            if self.is_ctc and isinstance(logits, Tensor):
                probs = F.softmax(logits.float(), dim=-1)
                feat_all = torch.cat([last_h, probs], dim=-1)
            else:
                feat_all = last_h

        self.feature_dim = int(feat_all.shape[-1])
        max_t_out = int(feat_all.shape[1])

        # Compute exact valid output frame counts per clip so padding never leaks
        out_lens_fn = getattr(model, "_get_feat_extract_output_lengths", None)
        if out_lens_fn is None and hasattr(model, "hubert"):
            out_lens_fn = getattr(model.hubert, "_get_feat_extract_output_lengths", None)

        results: list[Tensor] = []
        for i, l16 in enumerate(lengths_16k):
            if callable(out_lens_fn):
                t_valid = int(out_lens_fn(torch.tensor(l16)).item())
            else:
                t_valid = round(max_t_out * (l16 / max(1, max_len)))
            t_valid = max(1, min(max_t_out, t_valid))
            results.append(feat_all[i, :t_valid].transpose(0, 1).contiguous())
        return results

    @torch.no_grad()
    def extract_ctc_probs(self, wav_24k: Tensor) -> Tensor | None:
        """Return frame-level CTC phoneme probability sequence ``(T_50, V)`` if CTC-capable."""
        if not self.use_pretrained:
            return None
        if self._model is None:
            self.load(wav_24k.device)
        if not self.is_ctc or self._model is None:
            return None
        w_in = wav_24k[0] if wav_24k.ndim == 2 else wav_24k
        feat = self.extract_batch_native([w_in])[0]  # (C, T_50)
        cfg = getattr(self._model, "config", None)
        vocab = int(getattr(cfg, "vocab_size", 0) or 0)
        if vocab <= 0 or feat.shape[0] < vocab:
            return None
        return feat[-vocab:].transpose(0, 1).float()  # (T_50, V)

    @torch.no_grad()
    def forward(
        self,
        wav_24k: Tensor,
        target_frames: int,
        *,
        mel_fallback: Tensor | None = None,
    ) -> Tensor:
        """Extract frame-aligned phonetic features ``(B, C, target_frames)``."""
        bsz = wav_24k.shape[0]
        mels = [mel_fallback[b] for b in range(bsz)] if mel_fallback is not None else None
        native = self.extract_batch_native(
            [wav_24k[b] for b in range(bsz)],
            mel_fallbacks=mels,
        )
        aligned = [
            F.interpolate(f.unsqueeze(0), size=target_frames, mode="linear", align_corners=False)[0]
            for f in native
        ]
        return torch.stack(aligned, dim=0)


@torch.no_grad()
def knn_replace_content(
    content: Tensor,
    target_bank: Tensor,
    *,
    index_rate: float = 0.25,
    top_k: int = 8,
) -> Tensor:
    """RVC/kNN-VC soft content retrieval against target anime speaker's feature bank."""
    if index_rate <= 0.0 or target_bank.numel() == 0:
        return content
    orig_dtype = content.dtype
    bank = target_bank.to(device=content.device, dtype=torch.float32)  # (N, C)
    if bank.shape[-1] != content.shape[1]:
        return content
    bank_norm = F.normalize(bank, dim=-1)

    x = content.float().transpose(1, 2)  # (B, T, C)
    x_norm = F.normalize(x, dim=-1)
    x_mag = x.norm(dim=-1, keepdim=True).clamp_min(1e-5)

    sim = torch.matmul(x_norm, bank_norm.transpose(0, 1))
    k = min(top_k, bank.shape[0])
    top_vals, top_idx = torch.topk(sim, k=k, dim=-1)
    weights = F.softmax(top_vals * 10.0, dim=-1)
    gathered = bank[top_idx]
    retrieved = (gathered * weights.unsqueeze(-1)).sum(dim=-2)
    retrieved = F.normalize(retrieved, dim=-1) * x_mag

    blended = (1.0 - index_rate) * x + index_rate * retrieved
    return blended.transpose(1, 2).to(orig_dtype)


@torch.no_grad()
def calibrate_source_profile(
    audio_paths: list[Path] | Path,
    *,
    source_name: str = "user",
    content_model: str = DEFAULT_CONTENT_MODEL,
    use_pretrained: bool = True,
    f0_backend: F0Backend = "swiftf0",
    device: str | None = None,
    max_seconds: float = 120.0,
) -> SourceProfile:
    """Build a few-shot ``SourceProfile`` from 10s..2min of a user's voice (1-to-1 mode)."""
    paths = (
        sorted(p for p in Path(audio_paths).rglob("*.wav"))
        if isinstance(audio_paths, Path) and audio_paths.is_dir()
        else (
            [Path(audio_paths)] if isinstance(audio_paths, Path) else [Path(p) for p in audio_paths]
        )
    )
    if not paths:
        msg = f"No .wav files found for calibration in {audio_paths}"
        raise FileNotFoundError(msg)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mel_ext = BigVGANMelSpectrogram().to(dev)
    dsp_ext = _build_dsp_extractor_93hz(dev)
    sf0_ext = SwiftF0Extractor() if f0_backend == "swiftf0" else None
    content_ext = SpeechContentExtractor(content_model, use_pretrained=use_pretrained).to(dev)
    content_ext.load(dev)

    all_f0: list[Tensor] = []
    all_rms: list[Tensor] = []
    all_hnr: list[Tensor] = []
    c_sum: Tensor | None = None
    c_sq_sum: Tensor | None = None
    c_count = 0
    total_sec = 0.0

    for p in paths:
        if total_sec >= max_seconds:
            break
        audio, sr = sf.read(p, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if sr != BIGVGAN_SR:
            g = math.gcd(sr, BIGVGAN_SR)
            audio = resample_poly(audio, BIGVGAN_SR // g, sr // g).astype(np.float32)
        if len(audio) < BIGVGAN_SR // 2:
            continue
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-4:
            audio = audio * (0.89 / peak)
        total_sec += len(audio) / BIGVGAN_SR

        wav_t = torch.from_numpy(audio).unsqueeze(0).to(dev)
        feats = extract_prosody_93hz(
            wav_t,
            mel_extractor=mel_ext,
            dsp_extractor=dsp_ext,
            swiftf0_extractor=sf0_ext,
            f0_backend=f0_backend,
        )
        mel = feats["mel"]
        c = content_ext(wav_t, target_frames=mel.shape[-1], mel_fallback=mel)[0].float().cpu()
        if c_sum is None or c_sq_sum is None:
            c_sum = c.sum(dim=-1)
            c_sq_sum = c.pow(2).sum(dim=-1)
        else:
            c_sum += c.sum(dim=-1)
            c_sq_sum += c.pow(2).sum(dim=-1)
        c_count += int(c.shape[-1])

        f0 = feats["f0"][0, 0].cpu()
        uv = feats["uv"][0, 0].cpu()
        voiced = (f0 > 1.0) & (uv > 0.45)
        if voiced.any():
            all_f0.append(f0[voiced])
        all_rms.append(feats["rms"][0, 0].cpu())
        all_hnr.append(feats["hnr"][0, 0].cpu())

    if c_sum is None or c_sq_sum is None or c_count == 0:
        msg = "Calibration failed: no valid audio frames processed."
        raise RuntimeError(msg)

    c_mean = c_sum / float(c_count)
    c_var = (c_sq_sum / float(c_count) - c_mean.pow(2)).clamp_min(1e-6)
    c_std = c_var.sqrt()

    if all_f0:
        f0_cat = torch.cat(all_f0)
        log_f0 = torch.log(f0_cat.clamp(50.0, 1000.0))
        f0_log_mean = float(log_f0.mean().item())
        f0_log_std = float(max(0.08, log_f0.std().item()))
        f0_med = float(f0_cat.median().item())
    else:
        f0_med = 120.0
        f0_log_mean = math.log(f0_med)
        f0_log_std = 0.22

    rms_cat = torch.cat(all_rms)
    hnr_cat = torch.cat(all_hnr)
    return SourceProfile(
        source_name=source_name,
        content_model=content_model,
        f0_log_mean=f0_log_mean,
        f0_log_std=f0_log_std,
        f0_median_hz=f0_med,
        rms_mean=float(rms_cat.mean().item()),
        rms_std=float(max(0.05, rms_cat.std().item())),
        hnr_mean=float(hnr_cat.mean().item()),
        content_mean=c_mean,
        content_std=c_std,
        num_seconds=round(total_sec, 2),
    )


def _available_ram_bytes() -> int:
    """Return available Linux system RAM in bytes via ``/proc/meminfo`` (0 if unavailable)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 0
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return 0
    return 0


def _local_cache_complete(
    *,
    manifest_path: Path,
    cache_dir: Path,
    use_pretrained: bool,
    content_model: str,
    f0_backend: F0Backend,
) -> dict[str, Any] | None:
    """Return parsed ``cache_meta.json`` if local manifest & feature cache are complete."""
    meta_p = cache_dir / "cache_meta.json"
    required = (
        manifest_path,
        meta_p,
        cache_dir / "speaker_banks.pt",
        cache_dir / "speaker_profiles.pt",
        cache_dir / "mel_channel_std.pt",
    )
    if not all(p.exists() for p in required):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _, items = _parse_manifest(manifest)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if (
        meta.get("use_pretrained") == use_pretrained
        and meta.get("content_model") == content_model
        and meta.get("f0_backend") == f0_backend
        and meta.get("num_items") == len(items)
    ):
        return meta
    return None


def _build_duration_capped_batches(
    indices: list[int],
    items: list[dict[str, Any]],
    *,
    max_bs: int,
    max_batch_seconds: float,
) -> list[list[int]]:
    """Sort clip indices by duration and pack into VRAM-safe duration-capped batches."""
    ordered = sorted(indices, key=lambda i: float(items[i].get("duration", 3.0)))
    batches: list[list[int]] = []
    cur_b: list[int] = []
    cur_max_dur = 0.0
    for idx in ordered:
        dur = max(1.0, float(items[idx].get("duration", 3.0)))
        next_max = max(cur_max_dur, dur)
        if cur_b and (len(cur_b) >= max_bs or next_max * (len(cur_b) + 1) > max_batch_seconds):
            batches.append(cur_b)
            cur_b = [idx]
            cur_max_dur = dur
        else:
            cur_b.append(idx)
            cur_max_dur = next_max
    if cur_b:
        batches.append(cur_b)
    return batches


def _read_wav_24k(wav_path: Path) -> np.ndarray:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sr != BIGVGAN_SR:
        g = math.gcd(sr, BIGVGAN_SR)
        audio = resample_poly(audio, BIGVGAN_SR // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.99:
        audio = audio * (0.95 / peak)
    return audio


def prepare_feature_cache(
    data_dir: str | Path,
    *,
    use_pretrained: bool = True,
    content_model: str = DEFAULT_CONTENT_MODEL,
    f0_backend: F0Backend = "swiftf0",
    cache_formant_aug: bool = True,
    bank_size_per_speaker: int = 2048,
    cache_batch_size: int = 16,
    device: str | None = None,
    hf_cache_repo: str | None = None,
    hf_cache_key: str | None = None,
    hf_private: bool = False,
) -> Path:
    """Pre-extract BigVGAN mel, native 50 Hz content + denoised formant-aug content, & SwiftF0.

    Uses length-sorted batched GPU extraction (``cache_batch_size=16``) for 4-5x throughput,
    stores content at native 50 Hz ``fp16`` (47% smaller footprint), and supports transparent
    pull/push via public Hugging Face dataset tar shards.
    """
    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    cache_dir = content_cache_subdir(
        root, content_model, use_pretrained=use_pretrained, f0_backend=f0_backend
    )
    resolved_key = hf_cache_key or f"{root.name}__{cache_dir.name}"

    existing_meta = _local_cache_complete(
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        use_pretrained=use_pretrained,
        content_model=content_model,
        f0_backend=f0_backend,
    )
    if existing_meta is not None:
        logger.info(
            "Reusing existing feature cache in %s (%d clips, dim=%s, f0=%s)",
            cache_dir,
            existing_meta["num_items"],
            existing_meta.get("content_dim"),
            f0_backend,
        )
        if hf_cache_repo:
            push_feature_cache_to_hf(
                repo_id=hf_cache_repo,
                cache_key=resolved_key,
                data_dir=root,
                cache_dir=cache_dir,
                private=hf_private,
            )
        return cache_dir

    if hf_cache_repo and pull_feature_cache_from_hf(
        repo_id=hf_cache_repo,
        cache_key=resolved_key,
        data_dir=root,
        cache_dir=cache_dir,
    ):
        pulled_meta = _local_cache_complete(
            manifest_path=manifest_path,
            cache_dir=cache_dir,
            use_pretrained=use_pretrained,
            content_model=content_model,
            f0_backend=f0_backend,
        )
        if pulled_meta is not None:
            return cache_dir

    if hf_cache_repo:
        # Resume from any partial shards already uploaded to HF Hub (at most 1 shard lost!)
        pull_partial_feature_cache_from_hf(
            repo_id=hf_cache_repo,
            cache_key=resolved_key,
            data_dir=root,
            cache_dir=cache_dir,
        )

    if not manifest_path.exists():
        msg = f"manifest.json not found in {root}. Run `voicepaw2 prepare` first."
        raise FileNotFoundError(msg)

    if hf_cache_repo:
        upload_cache_manifest_to_hf(
            repo_id=hf_cache_repo,
            cache_key=resolved_key,
            manifest_path=manifest_path,
            private=hf_private,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _speakers, items = _parse_manifest(manifest)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_meta_path = cache_dir / "cache_meta.json"
    banks_path = cache_dir / "speaker_banks.pt"
    profiles_path = cache_dir / "speaker_profiles.pt"
    mel_stats_path = cache_dir / "mel_channel_std.pt"

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mel_ext = BigVGANMelSpectrogram().to(dev)
    dsp_ext = _build_dsp_extractor_93hz(dev)
    sf0_ext = SwiftF0Extractor() if f0_backend == "swiftf0" else None
    content_ext = SpeechContentExtractor(content_model, use_pretrained=use_pretrained).to(dev)
    content_ext.load(dev)

    bank_pools: dict[int, list[Tensor]] = {}
    spk_c_sum: dict[int, Tensor] = {}
    spk_c_sq: dict[int, Tensor] = {}
    spk_c_n: dict[int, int] = {}
    spk_f0_vals: dict[int, list[Tensor]] = {}
    mel_sum = torch.zeros(100, dtype=torch.float64)
    mel_sq = torch.zeros(100, dtype=torch.float64)
    mel_n = 0

    def _accum_stats(
        item: dict[str, Any],
        c_cpu: Tensor,
        mel_cpu: Tensor,
        f0_cpu: Tensor,
        uv_cpu: Tensor,
    ) -> None:
        nonlocal mel_n
        spk_id = int(item["speaker_id"])
        is_train = item["split"] == "train"
        if spk_id not in spk_c_sum:
            spk_c_sum[spk_id] = c_cpu.sum(dim=-1)
            spk_c_sq[spk_id] = c_cpu.pow(2).sum(dim=-1)
            spk_c_n[spk_id] = int(c_cpu.shape[-1])
        else:
            spk_c_sum[spk_id] += c_cpu.sum(dim=-1)
            spk_c_sq[spk_id] += c_cpu.pow(2).sum(dim=-1)
            spk_c_n[spk_id] += int(c_cpu.shape[-1])

        voiced = (f0_cpu > 1.0) & (uv_cpu > 0.45)
        if voiced.any():
            spk_f0_vals.setdefault(spk_id, []).append(f0_cpu[voiced])

        if is_train:
            mel_sum.add_(mel_cpu.double().sum(dim=-1))
            mel_sq.add_(mel_cpu.double().pow(2).sum(dim=-1))
            mel_n += int(mel_cpu.shape[-1])
            if len(bank_pools.get(spk_id, [])) < 120:
                step_stride = max(1, c_cpu.shape[-1] // 24)
                bank_pools.setdefault(spk_id, []).append(c_cpu[:, ::step_stride].transpose(0, 1))

    # Process in deterministic contiguous shards (2500 clips each = ~2.5 min on L4).
    # Each finished shard uploads immediately to HF Hub so preemption loses at most 1 shard!
    shard_size = 2500
    num_shards = max(1, math.ceil(len(items) / shard_size))
    rng = random.Random(42)
    max_bs = max(1, int(cache_batch_size))
    max_batch_seconds = 48.0
    desc = f"Caching ({content_model.rsplit('/', maxsplit=1)[-1]} + {f0_backend}, max_bs={max_bs})"

    with ThreadPoolExecutor(max_workers=4) as io_pool:
        pbar = tqdm(total=len(items), desc=desc)
        for shard_idx in range(num_shards):
            s_lo = shard_idx * shard_size
            s_hi = min(len(items), s_lo + shard_size)
            shard_pending: list[int] = []
            shard_paths: list[Path] = []

            for idx in range(s_lo, s_hi):
                out_pt = cache_dir / f"{idx:06d}.pt"
                shard_paths.append(out_pt)
                if out_pt.exists():
                    cached = torch.load(out_pt, map_location="cpu", weights_only=False)
                    _accum_stats(
                        items[idx],
                        cached["content"].float(),
                        cached["mel"].float(),
                        cached["f0"].float()[0],
                        cached["uv"].float()[0],
                    )
                    pbar.update(1)
                else:
                    shard_pending.append(idx)

            batches = _build_duration_capped_batches(
                shard_pending, items, max_bs=max_bs, max_batch_seconds=max_batch_seconds
            )

            for b_step, batch_idxs in enumerate(batches):
                wav_paths = [root / items[i]["path"] for i in batch_idxs]
                audios = list(io_pool.map(_read_wav_24k, wav_paths))

                wav_tensors: list[Tensor] = []
                feats_list: list[dict[str, Tensor]] = []
                aug_wav_tensors: list[Tensor] = []
                aug_mel_fallbacks: list[Tensor] = []
                aug_positions: list[int] = []

                for pos, (orig_idx, audio) in enumerate(zip(batch_idxs, audios, strict=True)):
                    item = items[orig_idx]
                    wav_t = torch.from_numpy(audio).to(dev)
                    feats = extract_prosody_93hz(
                        wav_t.unsqueeze(0),
                        mel_extractor=mel_ext,
                        dsp_extractor=dsp_ext,
                        swiftf0_extractor=sf0_ext,
                        f0_backend=f0_backend,
                    )
                    wav_tensors.append(wav_t)
                    feats_list.append(feats)

                    if not (cache_formant_aug and item["split"] == "train"):
                        continue
                    f_ratio = (
                        rng.uniform(0.76, 0.92) if item["is_female"] else rng.uniform(1.06, 1.26)
                    )
                    t_db = rng.uniform(-6.0, -1.5) if item["is_female"] else rng.uniform(1.5, 6.0)
                    wav_aug = perturb_formant_pitch_wav(
                        wav_t.unsqueeze(0), formant_ratio=f_ratio, tilt_db=t_db
                    )
                    wav_aug = _add_input_denoising_noise(wav_aug, rng)[0]
                    aug_wav_tensors.append(wav_aug)
                    if not use_pretrained:
                        aug_mel_fallbacks.append(mel_ext(wav_aug.unsqueeze(0))[0])
                    aug_positions.append(pos)

                mel_fbs = [f["mel"][0] for f in feats_list] if not use_pretrained else None
                content_native = content_ext.extract_batch_native(
                    wav_tensors, mel_fallbacks=mel_fbs
                )

                aug_native_map: dict[int, Tensor] = {}
                if aug_wav_tensors:
                    aug_native = content_ext.extract_batch_native(
                        aug_wav_tensors,
                        mel_fallbacks=aug_mel_fallbacks if not use_pretrained else None,
                    )
                    aug_native_map.update(dict(zip(aug_positions, aug_native, strict=True)))

                for pos, orig_idx in enumerate(batch_idxs):
                    item = items[orig_idx]
                    feats = feats_list[pos]
                    c_nat = content_native[pos]
                    payload: dict[str, Any] = {
                        "mel": feats["mel"][0].half().cpu(),
                        "content": c_nat.half().cpu(),
                        "f0": feats["f0"][0].float().cpu(),
                        "uv": feats["uv"][0].half().cpu(),
                        "rms": feats["rms"][0].half().cpu(),
                        "hnr": feats["hnr"][0].half().cpu(),
                        "flux": feats["flux"][0].half().cpu(),
                        "speaker_id": int(item["speaker_id"]),
                        "speaker": str(item["speaker"]),
                        "is_female": int(item["is_female"]),
                        "split": str(item["split"]),
                        "f0_log_mean": float(item["f0_log_mean"]),
                        "f0_log_std": float(item["f0_log_std"]),
                        "content_rate": "native",
                    }
                    if pos in aug_native_map:
                        payload["content_aug"] = aug_native_map[pos].half().cpu()

                    out_pt = cache_dir / f"{orig_idx:06d}.pt"
                    tmp_pt = cache_dir / f".{orig_idx:06d}.pt.tmp"
                    torch.save(payload, tmp_pt)
                    tmp_pt.replace(out_pt)

                    _accum_stats(
                        item,
                        c_nat.float().cpu(),
                        feats["mel"][0].float().cpu(),
                        feats["f0"][0, 0].float().cpu(),
                        feats["uv"][0, 0].float().cpu(),
                    )
                del wav_tensors, feats_list, aug_wav_tensors, aug_mel_fallbacks
                del content_native, aug_native_map
                if dev.type == "cuda" and (b_step + 1) % 32 == 0:
                    torch.cuda.empty_cache()
                pbar.update(len(batch_idxs))

            if dev.type == "cuda":
                torch.cuda.empty_cache()
            shard_marker = cache_dir / f".part_{shard_idx:03d}.done"
            if hf_cache_repo and not shard_marker.exists():
                ok_s = upload_cache_shard_to_hf(
                    repo_id=hf_cache_repo,
                    cache_key=resolved_key,
                    shard_idx=shard_idx,
                    clip_paths=shard_paths,
                    private=hf_private,
                )
                if ok_s:
                    shard_marker.write_text("ok\n", encoding="utf-8")
        pbar.close()

    # Build per-speaker SourceProfile stats + clean SwiftF0 speaker F0 statistics
    speaker_profiles: dict[int, dict[str, Any]] = {}
    for spk_id, n_frames in spk_c_n.items():
        mu = spk_c_sum[spk_id] / float(max(1, n_frames))
        var = (spk_c_sq[spk_id] / float(max(1, n_frames)) - mu.pow(2)).clamp_min(1e-6)
        sd = var.sqrt()
        f_list = spk_f0_vals.get(spk_id, [])
        if f_list:
            f_all = torch.cat(f_list)
            lf = torch.log(f_all.clamp(50.0, 1000.0))
            f0_mu = float(lf.mean().item())
            f0_sd = float(max(0.08, lf.std().item()))
            f0_med = float(f_all.median().item())
        else:
            f0_med = 220.0
            f0_mu = math.log(f0_med)
            f0_sd = 0.22
        speaker_profiles[spk_id] = {
            "content_mean": mu.float(),
            "content_std": sd.float(),
            "f0_log_mean": f0_mu,
            "f0_log_std": f0_sd,
            "f0_median_hz": f0_med,
        }

    # Build normalized kNN speaker banks (consistent with SourceProfile-normalized content!)
    speaker_banks: dict[int, Tensor] = {}
    for spk_id, chunks in bank_pools.items():
        all_vecs = torch.cat(chunks, dim=0)
        if spk_id in speaker_profiles:
            mu = speaker_profiles[spk_id]["content_mean"]
            sd = speaker_profiles[spk_id]["content_std"].clamp_min(1e-4)
            all_vecs = (all_vecs - mu.unsqueeze(0)) / sd.unsqueeze(0)
        if all_vecs.shape[0] > bank_size_per_speaker:
            perm = torch.randperm(all_vecs.shape[0])[:bank_size_per_speaker]
            all_vecs = all_vecs[perm]
        speaker_banks[spk_id] = all_vecs.half()

    if mel_n > 0:
        m_mean = mel_sum / float(mel_n)
        m_std = (mel_sq / float(mel_n) - m_mean.pow(2)).clamp_min(0.25).sqrt().float()
    else:
        m_std = torch.full((100,), 2.5, dtype=torch.float32)

    torch.save(speaker_banks, banks_path)
    torch.save(speaker_profiles, profiles_path)
    torch.save(m_std, mel_stats_path)
    cache_meta_path.write_text(
        json.dumps(
            {
                "use_pretrained": use_pretrained,
                "content_model": content_model,
                "f0_backend": f0_backend,
                "content_dim": int(content_ext.feature_dim),
                "content_rate": "native",
                "num_items": len(items),
                "num_speaker_banks": len(speaker_banks),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Built feature cache in %s (%d clips, dim=%d, f0=%s, %d speaker profiles)",
        cache_dir,
        len(items),
        content_ext.feature_dim,
        f0_backend,
        len(speaker_profiles),
    )
    if hf_cache_repo:
        # Shards uploaded incrementally; publish final metadata + atomic READY.json!
        upload_cache_metadata_to_hf(
            repo_id=hf_cache_repo,
            cache_key=resolved_key,
            data_dir=root,
            cache_dir=cache_dir,
            num_clips=len(items),
            num_shards=num_shards,
            private=hf_private,
        )
    return cache_dir


class CachedMelFeatureDataset(Dataset[dict[str, Any]]):
    """Dataset supporting Any-to-One, calibrated 1-to-1, native 50 Hz content & prosody aug.

    During training:
    - Applies pre-cached formant/tilt/denoising-perturbed content with ``formant_aug_prob``.
    - Mixes 50% speaker-profile norm (calibrated 1-to-1) and 50% utterance norm (any-to-1).
    - Applies online male-prosody perturbation (``prosody_aug_prob``): degrades HNR downward
      and jitters flux/RMS so gravelly male prosody never induces HF hiss during M->F VC!
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        content_model: str = DEFAULT_CONTENT_MODEL,
        use_pretrained: bool = True,
        f0_backend: F0Backend = "swiftf0",
        split: str = "train",
        segment_frames: int = 256,
        formant_aug_prob: float = 0.5,
        prosody_aug_prob: float = 0.5,
        ram_cache: Literal["auto", "on", "off"] = "auto",
    ) -> None:
        """Load manifest index pointing to ``cache/<model_slug>__<f0>/*.pt``."""
        self.root = Path(data_dir)
        self.cache_dir = content_cache_subdir(
            self.root, content_model, use_pretrained=use_pretrained, f0_backend=f0_backend
        )
        self.split = split
        self.segment_frames = segment_frames
        self.formant_aug_prob = formant_aug_prob
        self.prosody_aug_prob = prosody_aug_prob

        meta_path = self.cache_dir / "cache_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.content_dim = int(meta.get("content_dim", DEFAULT_CONTENT_DIM))
        else:
            self.content_dim = DEFAULT_CONTENT_DIM

        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.speakers, all_items = _parse_manifest(manifest)

        profiles_path = self.cache_dir / "speaker_profiles.pt"
        self.speaker_profiles: dict[int, dict[str, Any]] = (
            torch.load(profiles_path, map_location="cpu", weights_only=False)
            if profiles_path.exists()
            else {}
        )
        for sid, prof in self.speaker_profiles.items():
            if sid in self.speakers:
                self.speakers[sid]["f0_log_mean"] = float(prof["f0_log_mean"])
                self.speakers[sid]["f0_log_std"] = float(prof["f0_log_std"])
                self.speakers[sid]["f0_median_hz"] = float(prof["f0_median_hz"])

        self.female_speaker_ids = [
            sid
            for sid, s in self.speakers.items()
            if bool(s["is_female"]) and not bool(s.get("is_unseen", False))
        ]
        self.male_speaker_ids = [
            sid
            for sid, s in self.speakers.items()
            if not bool(s["is_female"]) and not bool(s.get("is_unseen", False))
        ]
        self.indices: list[int] = [i for i, it in enumerate(all_items) if it["split"] == split]
        self.items: list[dict[str, Any]] = [all_items[i] for i in self.indices]

        banks_path = self.cache_dir / "speaker_banks.pt"
        self.speaker_banks: dict[int, Tensor] = (
            torch.load(banks_path, map_location="cpu", weights_only=False)
            if banks_path.exists()
            else {}
        )
        mel_stats_path = self.cache_dir / "mel_channel_std.pt"
        self.mel_channel_std: Tensor = (
            torch.load(mel_stats_path, map_location="cpu", weights_only=False).float()
            if mel_stats_path.exists()
            else torch.full((100,), 2.5, dtype=torch.float32)
        )

        self._ram_store: dict[int, dict[str, Any]] | None = None
        if ram_cache != "off" and self.indices:
            total_bytes = sum(
                (self.cache_dir / f"{i:06d}.pt").stat().st_size
                for i in self.indices
                if (self.cache_dir / f"{i:06d}.pt").exists()
            )
            avail_bytes = _available_ram_bytes()
            should_preload = ram_cache == "on" or (
                total_bytes > 0 and avail_bytes >= int(total_bytes * 2.2)
            )
            if should_preload:
                logger.info(
                    "Preloading %d '%s' clips (%.2f GB) into RAM cache (avail=%.1f GB)...",
                    len(self.indices),
                    split,
                    total_bytes / 1e9,
                    avail_bytes / 1e9,
                )
                self._ram_store = {
                    orig_idx: torch.load(
                        self.cache_dir / f"{orig_idx:06d}.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    for orig_idx in self.indices
                }

    def __len__(self) -> int:
        """Return number of cached items in this split."""
        return len(self.indices)

    def _crop_or_pad(self, x: Tensor, start: int, length: int) -> Tensor:
        t = x.shape[-1]
        if t >= start + length:
            return x[..., start : start + length]
        if t >= length:
            return x[..., :length]
        return F.pad(x, (0, length - t), mode="constant", value=0.0)

    def _normalize_content_item(self, content: Tensor, spk_id: int) -> Tensor:
        """Mix speaker-profile norm (1-to-1) and utterance norm (any-to-1) cleanly."""
        prof = self.speaker_profiles.get(spk_id)
        use_spk_prof = prof is not None and (self.split != "train" or random.random() < 0.5)
        if use_spk_prof and prof is not None:
            mu = prof["content_mean"].view(-1, 1).to(content.dtype)
            sd = prof["content_std"].view(-1, 1).to(content.dtype).clamp_min(1e-4)
            return (content - mu) / sd
        mu = content.mean(dim=-1, keepdim=True)
        sd = content.std(dim=-1, keepdim=True).clamp_min(1e-4)
        return (content - mu) / sd

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load cached BigVGAN mel, normalized speech content, prosody, and speaker metadata."""
        orig_idx = self.indices[index]
        payload = (
            self._ram_store[orig_idx]
            if self._ram_store is not None
            else torch.load(
                self.cache_dir / f"{orig_idx:06d}.pt", map_location="cpu", weights_only=False
            )
        )
        mel = payload["mel"].float()
        t = mel.shape[-1]
        spk_id = int(payload["speaker_id"])

        use_aug = (
            self.split == "train"
            and "content_aug" in payload
            and random.random() < self.formant_aug_prob
        )
        content_raw = (payload["content_aug"] if use_aug else payload["content"]).float()
        content = self._normalize_content_item(content_raw, spk_id)
        if content.shape[-1] != t:
            content = F.interpolate(
                content.unsqueeze(0), size=t, mode="linear", align_corners=False
            )[0]

        f0 = payload["f0"].float()
        uv = payload["uv"].float()
        rms = payload["rms"].float()
        hnr = payload["hnr"].float()
        flux = payload["flux"].float()

        # Online male-prosody perturbation during training: prevents low-HNR / harsh-flux
        # male inputs from injecting gravelly high-frequency hiss into cute female outputs!
        if self.split == "train" and self.prosody_aug_prob > 0.0:
            if random.random() < self.prosody_aug_prob:
                # Shift HNR downward (mimicking deeper/raspier male source) + light noise
                hnr_shift = random.uniform(-0.28, 0.08)
                hnr = (hnr + hnr_shift + torch.randn_like(hnr) * 0.03).clamp(0.0, 1.0)
            if random.random() < self.prosody_aug_prob:
                # Jitter fricative flux & loudness envelope slightly
                flux = (flux * random.uniform(0.65, 1.35)).clamp(0.0, 1.0)
                rms = rms + random.uniform(-0.15, 0.15)

        if self.split == "train":
            start = random.randint(0, max(0, t - self.segment_frames))
            length = self.segment_frames
        else:
            start = 0
            length = min(512, max(64, ((t + 31) // 32) * 32))

        prof = self.speaker_profiles.get(spk_id)
        f0_log_mean = (
            float(prof["f0_log_mean"]) if prof is not None else float(payload["f0_log_mean"])
        )
        f0_log_std = float(prof["f0_log_std"]) if prof is not None else float(payload["f0_log_std"])

        return {
            "mel": self._crop_or_pad(mel, start, length),
            "content": self._crop_or_pad(content, start, length),
            "f0": self._crop_or_pad(f0, start, length),
            "uv": self._crop_or_pad(uv, start, length),
            "rms": self._crop_or_pad(rms, start, length),
            "hnr": self._crop_or_pad(hnr, start, length),
            "flux": self._crop_or_pad(flux, start, length),
            "speaker_id": torch.tensor(spk_id, dtype=torch.long),
            "is_female": torch.tensor(int(payload["is_female"]), dtype=torch.long),
            "speaker": str(payload["speaker"]),
            "f0_log_mean": torch.tensor(f0_log_mean, dtype=torch.float32),
            "f0_log_std": torch.tensor(f0_log_std, dtype=torch.float32),
            "valid_frames": min(t, length),
        }


def build_dataloaders(
    data_dir: str | Path,
    *,
    content_model: str = DEFAULT_CONTENT_MODEL,
    use_pretrained: bool = True,
    f0_backend: F0Backend = "swiftf0",
    batch_size: int = 32,
    num_workers: int = 6,
    segment_frames: int = 256,
    female_sample_weight: float = 0.75,
    formant_aug_prob: float = 0.5,
    prosody_aug_prob: float = 0.5,
    ram_cache: Literal["auto", "on", "off"] = "auto",
) -> tuple[
    DataLoader[dict[str, Any]],
    CachedMelFeatureDataset,
    CachedMelFeatureDataset,
    CachedMelFeatureDataset,
]:
    """Create speaker-balanced training DataLoader, val dataset & unseen-male eval dataset."""
    train_ds = CachedMelFeatureDataset(
        data_dir,
        content_model=content_model,
        use_pretrained=use_pretrained,
        f0_backend=f0_backend,
        split="train",
        segment_frames=segment_frames,
        formant_aug_prob=formant_aug_prob,
        prosody_aug_prob=prosody_aug_prob,
        ram_cache=ram_cache,
    )
    val_ds = CachedMelFeatureDataset(
        data_dir,
        content_model=content_model,
        use_pretrained=use_pretrained,
        f0_backend=f0_backend,
        split="val",
        segment_frames=segment_frames,
        formant_aug_prob=0.0,
        prosody_aug_prob=0.0,
        ram_cache=ram_cache,
    )
    unseen_ds = CachedMelFeatureDataset(
        data_dir,
        content_model=content_model,
        use_pretrained=use_pretrained,
        f0_backend=f0_backend,
        split="unseen_val",
        segment_frames=segment_frames,
        formant_aug_prob=0.0,
        prosody_aug_prob=0.0,
        ram_cache=ram_cache,
    )

    # Balanced sampling: female_sample_weight across female speakers (with mild sqrt
    # speaker balancing so Paimon doesn't drown out smaller cute anime characters!)
    spk_counts: dict[int, int] = {}
    for it in train_ds.items:
        sid = int(it["speaker_id"])
        spk_counts[sid] = spk_counts.get(sid, 0) + 1

    raw_w: list[float] = []
    for it in train_ds.items:
        sid = int(it["speaker_id"])
        # Inverse sqrt clip count balances speaker diversity without starving large clean banks
        raw_w.append(1.0 / math.sqrt(max(1, spk_counts[sid])))

    fem_sum = sum(w for w, it in zip(raw_w, train_ds.items, strict=True) if it["is_female"])
    male_sum = sum(w for w, it in zip(raw_w, train_ds.items, strict=True) if not it["is_female"])
    weights: list[float] = []
    for w, it in zip(raw_w, train_ds.items, strict=True):
        if it["is_female"] and fem_sum > 0:
            weights.append(female_sample_weight * (w / fem_sum))
        elif not it["is_female"] and male_sum > 0:
            weights.append((1.0 - female_sample_weight) * (w / male_sum))
        else:
            weights.append(1.0 / max(1, len(train_ds.items)))

    sampler = WeightedRandomSampler(
        weights, num_samples=max(len(train_ds), batch_size), replacement=True
    )
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(train_ds) >= batch_size,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return train_loader, train_ds, val_ds, unseen_ds
