"""Permissive speech content extraction, SwiftF0/YIN prosody, SourceProfile & disk cache.

Default content encoder: ``prj-beatrice/japanese-hubert-base-phoneme-ctc-v4`` (**Apache-2.0**,
94M params, Japanese ReazonSpeech + OpenJTalk phoneme CTC): returns concatenated
``[last_hidden_state (768), softmax_ctc_probs (48)] = 816-d`` with minimal gender leakage
and 5.4x faster extraction than ``w2v-bert-2.0``.

Also swappable with ``facebook/w2v-bert-2.0`` (**MIT**, 1024-d last layer) or any
Hugging Face ``transformers`` speech encoder via ``--content-model``.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import random
import re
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
from .hf_sync import pull_feature_cache_from_hf, push_feature_cache_to_hf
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
    """Normalize ``genshin.py`` manifest (``train``/``val`` + ``speaker_id``/``gender``)."""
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
        for split_name in ("train", "val"):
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
    """Unified permissive speech content encoder (default: Japanese HuBERT Phoneme CTC v4).

    - For CTC phoneme encoders (e.g. ``prj-beatrice/japanese-hubert-base-phoneme-ctc-v4``,
      Apache-2.0): concatenates ``last_hidden_state (768)`` + ``softmax(ctc_logits) (48)``
      = ``816-d`` (empirically verified minimal male/female gender leakage + 5.4x faster!).
    - For general SSL encoders (e.g. ``facebook/w2v-bert-2.0``, MIT): extracts
      ``last_hidden_state (1024)`` (much lower gender leakage than mid-layers!).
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
    def forward(
        self,
        wav_24k: Tensor,
        target_frames: int,
        *,
        mel_fallback: Tensor | None = None,
    ) -> Tensor:
        """Extract frame-aligned phonetic features ``(B, C, target_frames)``."""
        if not self.use_pretrained:
            self._test_proj.to(wav_24k.device)
            if mel_fallback is None:
                mel_fallback = BigVGANMelSpectrogram().to(wav_24k.device)(wav_24k)
            feat = self._test_proj(mel_fallback.float())
            return F.interpolate(feat, size=target_frames, mode="linear", align_corners=False)

        if self._model is None:
            self.load(wav_24k.device)
        model = self._model
        if model is None:
            msg = f"Content model '{self.model_name}' failed to initialize."
            raise RuntimeError(msg)

        wav_16k = _resample_24k_to_16k(wav_24k)
        dev = wav_24k.device

        if self._feat_ext is not None:
            wav_list = [wav_16k[b].float().cpu().numpy() for b in range(wav_16k.shape[0])]
            fe_out = self._feat_ext(
                wav_list,
                sampling_rate=16_000,
                return_tensors="pt",
                padding=True,
            )
            model_inputs = {k: v.to(dev) for k, v in fe_out.items() if isinstance(v, Tensor)}
        else:
            mean = wav_16k.mean(dim=-1, keepdim=True)
            std = wav_16k.std(dim=-1, keepdim=True).clamp_min(1e-5)
            model_inputs = {"input_values": (wav_16k - mean) / std}

        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            outputs = model(**model_inputs, output_hidden_states=True)
            h_states = getattr(outputs, "hidden_states", None)
            last_h = h_states[-1].float() if h_states else outputs.last_hidden_state.float()
            logits = getattr(outputs, "logits", None)
            if self.is_ctc and isinstance(logits, Tensor):
                probs = F.softmax(logits.float(), dim=-1)
                feat = torch.cat([last_h, probs], dim=-1)
            else:
                feat = last_h

        self.feature_dim = int(feat.shape[-1])
        feat_ct = feat.transpose(1, 2)  # (B, C, T_50)
        return F.interpolate(feat_ct, size=target_frames, mode="linear", align_corners=False)


@torch.no_grad()
def knn_replace_content(
    content: Tensor,
    target_bank: Tensor,
    *,
    index_rate: float = 0.35,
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
    """Build a few-shot ``SourceProfile`` from 10s..2min of a user's voice (optional 1-to-1 mode).

    Extracts exact SwiftF0 pitch register, RMS/HNR range, and per-channel SSL content mean/std
    for zero-lag real-time male vocal-tract de-biasing.
    """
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


def prepare_feature_cache(
    data_dir: str | Path,
    *,
    use_pretrained: bool = True,
    content_model: str = DEFAULT_CONTENT_MODEL,
    f0_backend: F0Backend = "swiftf0",
    cache_formant_aug: bool = True,
    bank_size_per_speaker: int = 2048,
    device: str | None = None,
    hf_cache_repo: str | None = None,
    hf_cache_key: str | None = None,
    hf_private: bool = False,
) -> Path:
    """Pre-extract BigVGAN mel, content + formant-perturbed content, SwiftF0/YIN & stats.

    When ``hf_cache_repo`` is set, pulls pre-extracted tar shards directly from HF Hub
    (skipping Genshin downloads, HuBERT inference, and SwiftF0 entirely!) and auto-publishes
    newly built caches so no future VM ever repeats feature extraction.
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

    if not manifest_path.exists():
        msg = f"manifest.json not found in {root}. Run `voicepaw2 prepare` first."
        raise FileNotFoundError(msg)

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

    rng = random.Random(42)
    desc = f"Caching ({content_model.rsplit('/', maxsplit=1)[-1]} + {f0_backend})"

    for idx, item in enumerate(tqdm(items, desc=desc)):
        out_pt = cache_dir / f"{idx:06d}.pt"
        spk_id = int(item["speaker_id"])
        is_train = item["split"] == "train"

        if out_pt.exists():
            cached = torch.load(out_pt, map_location="cpu", weights_only=False)
            c_cpu = cached["content"].float()
            mel_cpu = cached["mel"].float()
            f0_cpu = cached["f0"].float()[0]
            uv_cpu = cached["uv"].float()[0]
        else:
            wav_path = root / item["path"]
            audio, sr = sf.read(wav_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=-1)
            if sr != BIGVGAN_SR:
                g = math.gcd(sr, BIGVGAN_SR)
                audio = resample_poly(audio, BIGVGAN_SR // g, sr // g).astype(np.float32)

            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            if peak > 0.99:
                audio = audio * (0.95 / peak)

            wav_t = torch.from_numpy(audio).unsqueeze(0).to(dev)
            feats = extract_prosody_93hz(
                wav_t,
                mel_extractor=mel_ext,
                dsp_extractor=dsp_ext,
                swiftf0_extractor=sf0_ext,
                f0_backend=f0_backend,
            )
            mel = feats["mel"]  # (1, 100, T)
            content = content_ext(wav_t, target_frames=mel.shape[-1], mel_fallback=mel)

            # Formant-and-tilt-perturbed content view for anti-manliness training!
            content_aug: Tensor | None = None
            if cache_formant_aug and is_train:
                # Warp female speakers DOWN (male vocal tract!) & male speakers UP/varied
                if item["is_female"]:
                    f_ratio = rng.uniform(0.76, 0.92)
                    t_db = rng.uniform(-6.0, -1.5)
                else:
                    f_ratio = rng.uniform(1.06, 1.26)
                    t_db = rng.uniform(1.5, 6.0)
                wav_aug = perturb_formant_pitch_wav(wav_t, formant_ratio=f_ratio, tilt_db=t_db)
                mel_aug = mel_ext(wav_aug) if not use_pretrained else None
                content_aug = content_ext(
                    wav_aug, target_frames=mel.shape[-1], mel_fallback=mel_aug
                )

            payload: dict[str, Any] = {
                "mel": mel[0].half().cpu(),
                "content": content[0].half().cpu(),
                "f0": feats["f0"][0].float().cpu(),
                "uv": feats["uv"][0].half().cpu(),
                "rms": feats["rms"][0].half().cpu(),
                "hnr": feats["hnr"][0].half().cpu(),
                "flux": feats["flux"][0].half().cpu(),
                "speaker_id": spk_id,
                "speaker": str(item["speaker"]),
                "is_female": int(item["is_female"]),
                "split": str(item["split"]),
                "f0_log_mean": float(item["f0_log_mean"]),
                "f0_log_std": float(item["f0_log_std"]),
            }
            if content_aug is not None:
                payload["content_aug"] = content_aug[0].half().cpu()

            tmp_pt = cache_dir / f".{idx:06d}.pt.tmp"
            torch.save(payload, tmp_pt)
            tmp_pt.replace(out_pt)

            c_cpu = content[0].float().cpu()
            mel_cpu = mel[0].float().cpu()
            f0_cpu = feats["f0"][0, 0].float().cpu()
            uv_cpu = feats["uv"][0, 0].float().cpu()

        if is_train:
            mel_sum += mel_cpu.double().sum(dim=-1)
            mel_sq += mel_cpu.double().pow(2).sum(dim=-1)
            mel_n += int(mel_cpu.shape[-1])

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

            if len(bank_pools.get(spk_id, [])) < 120:
                step_stride = max(1, c_cpu.shape[-1] // 24)
                bank_pools.setdefault(spk_id, []).append(c_cpu[:, ::step_stride].transpose(0, 1))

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

    # Empirical per-mel-bin std for YingMusic-SVC Energy-Balanced Rectified Flow loss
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
        push_feature_cache_to_hf(
            repo_id=hf_cache_repo,
            cache_key=resolved_key,
            data_dir=root,
            cache_dir=cache_dir,
            private=hf_private,
        )
    return cache_dir


class CachedMelFeatureDataset(Dataset[dict[str, Any]]):
    """Dataset supporting BOTH Any-to-One and calibrated One(Few-Shot)-to-One training.

    During training:
    - Applies pre-cached formant/tilt-perturbed content with probability ``formant_aug_prob``.
    - Mixes 50% speaker-profile normalization (simulating calibrated one-to-one mode) and
      50% utterance-level normalization (simulating pure uncalibrated any-to-one mode) so
      a single base model excels natively in BOTH regimes with zero train-test mismatch!
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        content_model: str = DEFAULT_CONTENT_MODEL,
        use_pretrained: bool = True,
        f0_backend: F0Backend = "swiftf0",
        split: str = "train",
        segment_frames: int = 192,
        formant_aug_prob: float = 0.5,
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
        # Upgrade speaker F0 stats with clean SwiftF0 estimates computed during caching!
        for sid, prof in self.speaker_profiles.items():
            if sid in self.speakers:
                self.speakers[sid]["f0_log_mean"] = float(prof["f0_log_mean"])
                self.speakers[sid]["f0_log_std"] = float(prof["f0_log_std"])
                self.speakers[sid]["f0_median_hz"] = float(prof["f0_median_hz"])

        self.female_speaker_ids = [sid for sid, s in self.speakers.items() if bool(s["is_female"])]
        self.male_speaker_ids = [
            sid for sid, s in self.speakers.items() if not bool(s["is_female"])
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
        spk_id = int(payload["speaker_id"])

        use_aug = (
            self.split == "train"
            and "content_aug" in payload
            and random.random() < self.formant_aug_prob
        )
        content_raw = (payload["content_aug"] if use_aug else payload["content"]).float()
        content = self._normalize_content_item(content_raw, spk_id)

        f0 = payload["f0"].float()
        uv = payload["uv"].float()
        rms = payload["rms"].float()
        hnr = payload["hnr"].float()
        flux = payload["flux"].float()

        t = mel.shape[-1]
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
    num_workers: int = 4,
    segment_frames: int = 192,
    female_sample_weight: float = 0.78,
    formant_aug_prob: float = 0.5,
    ram_cache: Literal["auto", "on", "off"] = "auto",
) -> tuple[DataLoader[dict[str, Any]], CachedMelFeatureDataset, CachedMelFeatureDataset]:
    """Create gender-balanced training DataLoader and validation dataset."""
    train_ds = CachedMelFeatureDataset(
        data_dir,
        content_model=content_model,
        use_pretrained=use_pretrained,
        f0_backend=f0_backend,
        split="train",
        segment_frames=segment_frames,
        formant_aug_prob=formant_aug_prob,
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
        ram_cache=ram_cache,
    )

    n_fem = sum(1 for it in train_ds.items if it["is_female"])
    n_male = max(1, len(train_ds.items) - n_fem)
    fem_w = female_sample_weight / max(1, n_fem)
    male_w = (1.0 - female_sample_weight) / n_male
    weights = [fem_w if it["is_female"] else male_w for it in train_ds.items]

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
    return train_loader, train_ds, val_ds
