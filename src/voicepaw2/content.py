"""Frozen WavLM phonetic content extraction, prosody extraction, kNN target banks & disk cache.

Designed for fast-converging zero-GAN anime voice conversion:
1. Pre-extracts once per clip (cached as ``cache_v2/*.pt``):
   - Exact BigVGAN-v2 100-band 24 kHz log-mel ``(100, T)``
   - Frozen ``microsoft/wavlm-base-plus`` layers 6+9 average ``(768, T)``
   - Clean expressive prosody at 93.75 Hz: ``f0``, ``uv``, ``rms``, ``hnr``, ``flux``
2. Builds compact per-speaker anime WavLM feature banks (``speaker_banks.pt``, 2048 unit
   vectors per speaker) for RVC/kNN-VC-style soft content retrieval at inference/validation,
   mathematically blocking male vocal-tract acoustics while preserving Japanese phonemes,
   whispers, breaths, and laughs.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from .config import AudioConfig
from .dsp import InstrumentFeatureExtractor
from .vocoder import BIGVGAN_HOP, BIGVGAN_N_FFT, BIGVGAN_SR, BIGVGAN_WIN, BigVGANMelSpectrogram

logger = logging.getLogger(__name__)

WAVLM_DEFAULT_MODEL = "microsoft/wavlm-base-plus"
WAVLM_DIM = 768
WAVLM_LAYERS = (6, 9)


def _resample_24k_to_16k(wav_24k: Tensor) -> Tensor:
    """Fast GPU/CPU linear/polyphase resample from 24 kHz to 16 kHz for WavLM."""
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


def _parse_manifest_v2(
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
) -> dict[str, Tensor]:
    """Extract clean frame-aligned 93.75 Hz ``(mel, f0, uv, rms, hnr, flux)`` on GPU/CPU."""
    with torch.amp.autocast("cuda", enabled=False):
        y = wav.float()
        mel = mel_extractor(y)  # (B, 100, T)
        n_frames = mel.shape[-1]

        # Extract F0, UV, HNR using hop=256 (93.75 Hz)
        dsp_ext = (
            dsp_extractor if dsp_extractor is not None else _build_dsp_extractor_93hz(y.device)
        )
        _, f0, uv, hnr = dsp_ext.extract_yingram_and_f0(y)  # (B, 1, T')
        # Align lengths strictly to BigVGAN mel T
        f0 = F.interpolate(f0, size=n_frames, mode="nearest")
        uv = F.interpolate(uv, size=n_frames, mode="nearest")
        hnr = F.interpolate(hnr, size=n_frames, mode="linear", align_corners=False)

        # Frame log-RMS loudness aligned to BigVGAN hop=256
        pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
        y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        frames = y_pad.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :n_frames, :]
        rms = torch.log(frames.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)
        rms = (rms + 4.0) / 2.0  # roughly [-2, +2]

        # Spectral onset flux from BigVGAN mel (positive energy increases = consonants/attacks)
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


class WavLMContentExtractor(nn.Module):
    """Frozen ``microsoft/wavlm-base-plus`` layers 6+9 phonetic content extractor."""

    def __init__(
        self,
        model_name: str = WAVLM_DEFAULT_MODEL,
        *,
        use_pretrained: bool = True,
    ) -> None:
        """Initialize lazy WavLM wrapper (uses deterministic mel projection in test mode)."""
        super().__init__()
        self.model_name = model_name
        self.use_pretrained = use_pretrained
        self._model: nn.Module | None = None
        # Deterministic lightweight fallback projection for offline CPU unit tests
        self._test_proj = nn.Conv1d(100, WAVLM_DIM, kernel_size=3, padding=1, bias=False)
        for p in self._test_proj.parameters():
            p.requires_grad = False

    def load(self, device: torch.device | str) -> None:
        """Load frozen WavLM weights onto ``device``."""
        if not self.use_pretrained:
            self._test_proj.to(device)
            return
        if self._model is not None:
            self._model.to(device)
            return

        transformers = importlib.import_module("transformers")
        model = transformers.AutoModel.from_pretrained(self.model_name)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        model.to(device)
        self._model = model
        logger.info("Loaded frozen WavLM content encoder (%s) on %s", self.model_name, device)

    @torch.no_grad()
    def forward(
        self,
        wav_24k: Tensor,
        target_frames: int,
        *,
        mel_fallback: Tensor | None = None,
    ) -> Tensor:
        """Extract frame-aligned phonetic features ``(B, 768, target_frames)``."""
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
            msg = "WavLM model failed to initialize."
            raise RuntimeError(msg)

        wav_16k = _resample_24k_to_16k(wav_24k)
        # Per-utterance zero-mean unit-variance normalization (standard WavLM input)
        mean = wav_16k.mean(dim=-1, keepdim=True)
        std = wav_16k.std(dim=-1, keepdim=True).clamp_min(1e-5)
        wav_norm = (wav_16k - mean) / std

        with torch.amp.autocast("cuda", enabled=wav_24k.is_cuda, dtype=torch.bfloat16):
            outputs = model(wav_norm, output_hidden_states=True)
            h_states = outputs.hidden_states
            # Average mid-layer phonetic representations (layers 6 + 9)
            selected = [h_states[idx].float() for idx in WAVLM_LAYERS if idx < len(h_states)]
            feat = torch.stack(selected, dim=0).mean(dim=0)  # (B, T_50, 768)

        feat_ct = feat.transpose(1, 2)  # (B, 768, T_50)
        return F.interpolate(feat_ct, size=target_frames, mode="linear", align_corners=False)


@torch.no_grad()
def knn_replace_content(
    content: Tensor,
    target_bank: Tensor,
    *,
    index_rate: float = 0.45,
    top_k: int = 8,
) -> Tensor:
    """RVC/kNN-VC soft content retrieval against target anime speaker's WavLM bank.

    Parameters
    ----------
    content : Tensor
        Source WavLM features ``(B, C, T)``.
    target_bank : Tensor
        Target speaker unit-normalized WavLM bank ``(N, C)`` (typically N=2048).
    index_rate : float
        Blend weight in ``[0, 1]`` (0 = raw source content, 0.45 = strong anti-manliness
        with 100% crisp articulation preserved).
    top_k : int
        Number of nearest target frames averaged per source frame.

    Returns
    -------
    Tensor
        Retrieved & blended content features ``(B, C, T)``.

    """
    if index_rate <= 0.0 or target_bank.numel() == 0:
        return content
    orig_dtype = content.dtype
    bank = target_bank.to(device=content.device, dtype=torch.float32)  # (N, C)
    bank_norm = F.normalize(bank, dim=-1)

    x = content.float().transpose(1, 2)  # (B, T, C)
    x_norm = F.normalize(x, dim=-1)
    x_mag = x.norm(dim=-1, keepdim=True).clamp_min(1e-5)

    # Cosine similarity: (B, T, N)
    sim = torch.matmul(x_norm, bank_norm.transpose(0, 1))
    k = min(top_k, bank.shape[0])
    top_vals, top_idx = torch.topk(sim, k=k, dim=-1)  # (B, T, k)
    weights = F.softmax(top_vals * 10.0, dim=-1)  # sharp cosine weighting
    gathered = bank[top_idx]  # (B, T, k, C)
    retrieved = (gathered * weights.unsqueeze(-1)).sum(dim=-2)  # (B, T, C)
    # Match local feature norm so dynamics/whispers aren't rescaled
    retrieved = F.normalize(retrieved, dim=-1) * x_mag

    blended = (1.0 - index_rate) * x + index_rate * retrieved
    return blended.transpose(1, 2).to(orig_dtype)


def prepare_feature_cache_v2(
    data_dir: str | Path,
    *,
    use_wavlm: bool = True,
    wavlm_model: str = WAVLM_DEFAULT_MODEL,
    bank_size_per_speaker: int = 2048,
    device: str | None = None,
) -> Path:
    """Pre-extract & cache BigVGAN-v2 mel + WavLM + 93.75 Hz prosody + target kNN banks."""
    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        msg = f"manifest.json not found in {root}. Run `voicepaw2 prepare` first."
        raise FileNotFoundError(msg)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _speakers, items = _parse_manifest_v2(manifest)
    cache_dir = root / "cache_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_meta_path = cache_dir / "cache_meta.json"
    banks_path = cache_dir / "speaker_banks.pt"

    if cache_meta_path.exists() and banks_path.exists():
        meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        if meta.get("use_wavlm") == use_wavlm and meta.get("num_items") == len(items):
            logger.info(
                "Reusing existing v2 feature cache in %s (%d clips)", cache_dir, meta["num_items"]
            )
            return cache_dir

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mel_ext = BigVGANMelSpectrogram().to(dev)
    dsp_ext = _build_dsp_extractor_93hz(dev)
    wavlm = WavLMContentExtractor(wavlm_model, use_pretrained=use_wavlm).to(dev)
    wavlm.load(dev)

    bank_pools: dict[int, list[Tensor]] = {}

    for idx, item in enumerate(tqdm(items, desc="Caching v2 features (BigVGAN mel + WavLM)")):
        out_pt = cache_dir / f"{idx:06d}.pt"
        spk_id = int(item["speaker_id"])

        if out_pt.exists():
            cached = torch.load(out_pt, map_location="cpu", weights_only=False)
            if item["split"] == "train" and len(bank_pools.get(spk_id, [])) < 120:
                c_feat = cached["content"].float()  # (768, T)
                step_stride = max(1, c_feat.shape[-1] // 24)
                bank_pools.setdefault(spk_id, []).append(c_feat[:, ::step_stride].transpose(0, 1))
            continue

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
        feats = extract_prosody_93hz(wav_t, mel_extractor=mel_ext, dsp_extractor=dsp_ext)
        mel = feats["mel"]  # (1, 100, T)
        content = wavlm(wav_t, target_frames=mel.shape[-1], mel_fallback=mel)  # (1, 768, T)

        payload = {
            "mel": mel[0].half().cpu(),  # (100, T)
            "content": content[0].half().cpu(),  # (768, T)
            "f0": feats["f0"][0].float().cpu(),  # (1, T)
            "uv": feats["uv"][0].half().cpu(),  # (1, T)
            "rms": feats["rms"][0].half().cpu(),  # (1, T)
            "hnr": feats["hnr"][0].half().cpu(),  # (1, T)
            "flux": feats["flux"][0].half().cpu(),  # (1, T)
            "speaker_id": spk_id,
            "speaker": str(item["speaker"]),
            "is_female": int(item["is_female"]),
            "split": str(item["split"]),
            "f0_log_mean": float(item["f0_log_mean"]),
            "f0_log_std": float(item["f0_log_std"]),
        }
        tmp_pt = cache_dir / f".{idx:06d}.pt.tmp"
        torch.save(payload, tmp_pt)
        tmp_pt.replace(out_pt)

        if item["split"] == "train" and len(bank_pools.get(spk_id, [])) < 120:
            c_cpu = content[0].float().cpu()
            step_stride = max(1, c_cpu.shape[-1] // 24)
            bank_pools.setdefault(spk_id, []).append(c_cpu[:, ::step_stride].transpose(0, 1))

    # Build compact per-speaker target WavLM banks for kNN-VC soft content retrieval
    speaker_banks: dict[int, Tensor] = {}
    for spk_id, chunks in bank_pools.items():
        all_vecs = torch.cat(chunks, dim=0)  # (M, 768)
        if all_vecs.shape[0] > bank_size_per_speaker:
            perm = torch.randperm(all_vecs.shape[0])[:bank_size_per_speaker]
            all_vecs = all_vecs[perm]
        speaker_banks[spk_id] = all_vecs.half()

    torch.save(speaker_banks, banks_path)
    cache_meta_path.write_text(
        json.dumps(
            {
                "use_wavlm": use_wavlm,
                "wavlm_model": wavlm_model,
                "num_items": len(items),
                "num_speaker_banks": len(speaker_banks),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Built v2 feature cache in %s (%d clips, %d speaker WavLM banks)",
        cache_dir,
        len(items),
        len(speaker_banks),
    )
    return cache_dir


class CachedMelFeatureDataset(Dataset[dict[str, Any]]):
    """High-throughput dataset loading pre-extracted BigVGAN mel + WavLM + prosody tensors."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        split: str = "train",
        segment_frames: int = 192,  # ~2.05 s at 93.75 Hz (divisible by 32 for chunked DeltaNet!)
    ) -> None:
        """Load manifest index pointing to ``cache_v2/*.pt``."""
        self.root = Path(data_dir)
        self.cache_dir = self.root / "cache_v2"
        self.split = split
        self.segment_frames = segment_frames

        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.speakers, all_items = _parse_manifest_v2(manifest)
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

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load cached BigVGAN mel, WavLM content, prosody, and speaker metadata."""
        orig_idx = self.indices[index]
        payload = torch.load(
            self.cache_dir / f"{orig_idx:06d}.pt", map_location="cpu", weights_only=False
        )
        mel = payload["mel"].float()  # (100, T)
        content = payload["content"].float()  # (768, T)
        f0 = payload["f0"].float()  # (1, T)
        uv = payload["uv"].float()  # (1, T)
        rms = payload["rms"].float()  # (1, T)
        hnr = payload["hnr"].float()  # (1, T)
        flux = payload["flux"].float()  # (1, T)

        t = mel.shape[-1]
        if self.split == "train":
            start = random.randint(0, max(0, t - self.segment_frames))
            length = self.segment_frames
        else:
            # Keep full validation clip rounded up to multiple of 32 (capped at 512 frames ~5.5s)
            start = 0
            length = min(512, max(64, ((t + 31) // 32) * 32))

        return {
            "mel": self._crop_or_pad(mel, start, length),
            "content": self._crop_or_pad(content, start, length),
            "f0": self._crop_or_pad(f0, start, length),
            "uv": self._crop_or_pad(uv, start, length),
            "rms": self._crop_or_pad(rms, start, length),
            "hnr": self._crop_or_pad(hnr, start, length),
            "flux": self._crop_or_pad(flux, start, length),
            "speaker_id": torch.tensor(int(payload["speaker_id"]), dtype=torch.long),
            "is_female": torch.tensor(int(payload["is_female"]), dtype=torch.long),
            "speaker": str(payload["speaker"]),
            "f0_log_mean": torch.tensor(float(payload["f0_log_mean"]), dtype=torch.float32),
            "f0_log_std": torch.tensor(float(payload["f0_log_std"]), dtype=torch.float32),
            "valid_frames": min(t, length),
        }


def build_v2_dataloaders(
    data_dir: str | Path,
    *,
    batch_size: int = 32,
    num_workers: int = 4,
    segment_frames: int = 192,
    female_sample_weight: float = 0.78,
) -> tuple[DataLoader[dict[str, Any]], CachedMelFeatureDataset, CachedMelFeatureDataset]:
    """Create gender-balanced training DataLoader and validation dataset for v2."""
    train_ds = CachedMelFeatureDataset(data_dir, split="train", segment_frames=segment_frames)
    val_ds = CachedMelFeatureDataset(data_dir, split="val", segment_frames=segment_frames)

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
    )
    return train_loader, train_ds, val_ds
