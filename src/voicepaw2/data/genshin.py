"""Curated downloader and preprocessor for ``simon3000/genshin-voice``.

Avoids streaming the entire 360 GB multi-language dataset by fetching only
curated Japanese per-speaker ZIP archives from ``speaker-archives/Japanese/501-plus/``.
Combines high-priority cute/expressive anime female voices (target bank) with
real deep Japanese male voices (for anti-manliness GRL disentanglement and
real low-male -> cute-anime validation monitoring).
"""

from __future__ import annotations

import io
import json
import logging
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from tqdm import tqdm

logger = logging.getLogger(__name__)

DATASET_REPO_ID = "simon3000/genshin-voice"

# Tier 1: Iconic cute/high/expressive Japanese anime female voices (target bank)
CUTE_ANIME_FEMALE_SPEAKERS: tuple[str, ...] = (
    "Nahida",
    "Furina",
    "Klee",
    "Sigewinne",
    "Diona",
    "Barbara",
    "Citlali",
    "Yoimiya",
    "Mualani",
    "Hu_Tao",
    "Kamisato_Ayaka",
    "Sayu",
    "Nilou",
    "Kachina",
)

# Tier 2: Real deep Japanese male voices (anti-manliness disentanglement + eval)
DEEP_MALE_SPEAKERS: tuple[str, ...] = (
    "Dainsleif",
    "Wriothesley",
    "Zhongli",
    "Alhaitham",
    "Arataki_Itto",
    "Neuvillette",
)

PRESET_SPEAKERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # ~3.5 GB download, super fast sanity/iteration
    "compact": (
        ("Nahida", "Furina", "Klee", "Sigewinne", "Hu_Tao", "Yoimiya"),
        ("Dainsleif", "Wriothesley", "Zhongli"),
    ),
    # ~8.5 GB download, balanced sweet spot for <=24h L4 training
    "balanced": (
        CUTE_ANIME_FEMALE_SPEAKERS,
        DEEP_MALE_SPEAKERS,
    ),
    # Includes subsampled Paimon for massive high-pitched anime coverage
    "full_anime": (
        (*CUTE_ANIME_FEMALE_SPEAKERS, "Paimon"),
        DEEP_MALE_SPEAKERS,
    ),
}


@dataclass
class SpeakerMeta:
    """Metadata and pitch register statistics for a prepared speaker."""

    speaker_id: int
    name: str
    gender: str  # "female" | "male"
    num_train: int
    num_val: int
    total_seconds: float
    f0_log_mean: float
    f0_log_std: float
    f0_median_hz: float


def _trim_silence(wav: np.ndarray, sr: int, top_db: float = 38.0) -> np.ndarray:
    """Trim leading and trailing silence using RMS energy thresholding."""
    frame_len = max(1, int(sr * 0.02))
    hop = max(1, frame_len // 2)
    if len(wav) < frame_len:
        return wav
    n_frames = 1 + (len(wav) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop
    rms = np.sqrt(np.mean(wav[idx] ** 2, axis=1) + 1e-10)
    ref = float(np.max(rms))
    if ref < 1e-4:
        return np.zeros(0, dtype=np.float32)
    thresh = ref * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(rms > thresh)
    if len(active) == 0:
        return np.zeros(0, dtype=np.float32)
    start = max(0, int(active[0]) * hop - int(sr * 0.05))
    end = min(len(wav), int(active[-1]) * hop + frame_len + int(sr * 0.05))
    return wav[start:end]


def _estimate_clip_f0_hz(
    wav: np.ndarray, sr: int, f0_min: float = 60.0, f0_max: float = 900.0
) -> np.ndarray:
    """Fast numpy autocorrelation pitch estimator for speaker register statistics."""
    win = int(sr * 0.04)
    hop = int(sr * 0.02)
    if len(wav) < win:
        return np.zeros(0, dtype=np.float32)
    min_lag = max(2, int(sr / f0_max))
    max_lag = min(win // 2 - 1, int(sr / f0_min))
    if max_lag <= min_lag:
        return np.zeros(0, dtype=np.float32)

    n_frames = 1 + (len(wav) - win) // hop
    # Subsample at most 40 frames per clip for fast stats computation
    step = max(1, n_frames // 40)
    f0s: list[float] = []
    fft_n = 1 << (2 * win - 1).bit_length()
    for i in range(0, n_frames, step):
        seg = wav[i * hop : i * hop + win]
        rms = float(np.sqrt(np.mean(seg**2)))
        if rms < 0.015:
            continue
        seg -= np.mean(seg)
        spec = np.fft.rfft(seg, n=fft_n)
        acf = np.fft.irfft(spec * np.conj(spec), n=fft_n)[: win // 2]
        if acf[0] <= 1e-8:
            continue
        norm_acf = acf / acf[0]
        region = norm_acf[min_lag : max_lag + 1]
        peak_idx = int(np.argmax(region))
        if float(region[peak_idx]) > 0.55:
            lag = min_lag + peak_idx
            f0s.append(sr / lag)
    return np.asarray(f0s, dtype=np.float32)


def _resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(wav, target_sr // g, orig_sr // g).astype(np.float32)


def _prepare_single_speaker(
    *,
    spk_id: int,
    speaker_name: str,
    gender: str,
    out_root: Path,
    wav_root: Path,
    target_sr: int,
    max_clips_per_speaker: int,
    val_clips_per_speaker: int,
    min_duration: float,
    max_duration: float,
    cleanup_zips: bool,
) -> tuple[SpeakerMeta, list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Download, extract, resample, and compute F0 stats for one speaker (resumable)."""
    spk_dir = wav_root / speaker_name
    spk_dir.mkdir(parents=True, exist_ok=True)
    cache_file = spk_dir / "_speaker_cache.json"

    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            meta_d = dict(cached["meta"])
            meta_d["speaker_id"] = spk_id
            for rec in cached["train"]:
                rec["speaker_id"] = spk_id
            for rec in cached["val"]:
                rec["speaker_id"] = spk_id
            return SpeakerMeta(**meta_d), cached["train"], cached["val"]
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            pass

    archive_rel = f"speaker-archives/Japanese/501-plus/{speaker_name}.zip"
    try:
        zip_path = Path(
            hf_hub_download(
                repo_id=DATASET_REPO_ID,
                repo_type="dataset",
                filename=archive_rel,
            )
        )
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Skipping speaker %s (download failed: %s)", speaker_name, exc)
        return None

    clip_records: list[dict[str, Any]] = []
    all_f0: list[np.ndarray] = []
    total_sec = 0.0

    with zipfile.ZipFile(zip_path, "r") as zf:
        name_set = set(zf.namelist())
        wav_names = sorted(n for n in name_set if n.endswith(".wav"))
        if len(wav_names) > max_clips_per_speaker:
            stride = len(wav_names) / max_clips_per_speaker
            wav_names = [wav_names[int(i * stride)] for i in range(max_clips_per_speaker)]

        for idx, member in enumerate(wav_names):
            try:
                raw = zf.read(member)
                audio, orig_sr = sf.read(io.BytesIO(raw), dtype="float32")
            except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
                logger.debug("Skipping unreadable clip %s: %s", member, exc)
                continue

            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = _resample_audio(audio, int(orig_sr), target_sr)
            audio = _trim_silence(audio, target_sr)
            dur = len(audio) / target_sr
            if dur < min_duration or dur > max_duration:
                continue

            peak = float(np.max(np.abs(audio)))
            if peak < 1e-3:
                continue
            audio = (audio / peak) * 0.89

            text = ""
            json_member = member[:-4] + ".json"
            if json_member in name_set:
                try:
                    meta_j = json.loads(zf.read(json_member).decode("utf-8"))
                    text = str(meta_j.get("transcription", ""))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    text = ""

            out_wav = spk_dir / f"{idx:05d}.wav"
            sf.write(out_wav, audio, target_sr, subtype="PCM_16")

            f0_vals = _estimate_clip_f0_hz(
                audio,
                target_sr,
                f0_min=65.0 if gender == "male" else 130.0,
                f0_max=360.0 if gender == "male" else 850.0,
            )
            if len(f0_vals) > 0:
                all_f0.append(f0_vals)

            total_sec += dur
            clip_records.append({
                "path": str(out_wav.relative_to(out_root)),
                "speaker": speaker_name,
                "speaker_id": spk_id,
                "gender": gender,
                "is_female": gender == "female",
                "duration": round(dur, 3),
                "text": text,
            })

    if cleanup_zips:
        try:
            resolved = zip_path.resolve()
            zip_path.unlink(missing_ok=True)
            if resolved != zip_path:
                resolved.unlink(missing_ok=True)
        except OSError:
            pass

    if not clip_records:
        logger.warning("No valid clips extracted for %s", speaker_name)
        return None

    if all_f0:
        cat_f0 = np.concatenate(all_f0)
        log_f0 = np.log(np.clip(cat_f0, 50.0, 1000.0))
        f0_log_mean = float(np.mean(log_f0))
        f0_log_std = float(max(0.08, np.std(log_f0)))
        f0_med = float(np.median(cat_f0))
    else:
        f0_med = 300.0 if gender == "female" else 125.0
        f0_log_mean = math.log(f0_med)
        f0_log_std = 0.22

    n_val = min(val_clips_per_speaker, max(1, len(clip_records) // 20))
    val_part = clip_records[:n_val]
    train_part = clip_records[n_val:]
    meta = SpeakerMeta(
        speaker_id=spk_id,
        name=speaker_name,
        gender=gender,
        num_train=len(train_part),
        num_val=len(val_part),
        total_seconds=round(total_sec, 1),
        f0_log_mean=round(f0_log_mean, 4),
        f0_log_std=round(f0_log_std, 4),
        f0_median_hz=round(f0_med, 1),
    )
    cache_file.write_text(
        json.dumps(
            {"meta": asdict(meta), "train": train_part, "val": val_part},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return meta, train_part, val_part


def prepare_genshin_dataset(
    output_dir: str | Path,
    preset: str = "balanced",
    female_speakers: list[str] | None = None,
    male_speakers: list[str] | None = None,
    target_sr: int = 24000,
    max_clips_per_speaker: int = 1200,
    val_clips_per_speaker: int = 12,
    min_duration: float = 1.2,
    max_duration: float = 15.0,
    cleanup_zips: bool = True,
    max_workers: int = 4,
) -> Path:
    """Download curated Japanese Genshin Voice speaker ZIPs and prepare 24 kHz corpus."""
    out_root = Path(output_dir)
    wav_root = out_root / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    if preset not in PRESET_SPEAKERS:
        msg = f"Unknown preset '{preset}'. Choose from {tuple(PRESET_SPEAKERS)}."
        raise ValueError(msg)

    default_f, default_m = PRESET_SPEAKERS[preset]
    fem_list = list(female_speakers) if female_speakers is not None else list(default_f)
    male_list = list(male_speakers) if male_speakers is not None else list(default_m)

    speaker_plan: list[tuple[str, str]] = [
        *((name, "female") for name in fem_list),
        *((name, "male") for name in male_list),
    ]

    results_by_id: dict[int, tuple[SpeakerMeta, list[dict[str, Any]], list[dict[str, Any]]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        future_map = {
            pool.submit(
                _prepare_single_speaker,
                spk_id=spk_id,
                speaker_name=speaker_name,
                gender=gender,
                out_root=out_root,
                wav_root=wav_root,
                target_sr=target_sr,
                max_clips_per_speaker=max_clips_per_speaker,
                val_clips_per_speaker=val_clips_per_speaker,
                min_duration=min_duration,
                max_duration=max_duration,
                cleanup_zips=cleanup_zips,
            ): (spk_id, speaker_name)
            for spk_id, (speaker_name, gender) in enumerate(speaker_plan)
        }
        pbar = tqdm(
            as_completed(future_map),
            total=len(future_map),
            desc="Preparing Genshin Japanese speakers",
        )
        for fut in pbar:
            spk_id, spk_name = future_map[fut]
            pbar.set_postfix(speaker=spk_name)
            res = fut.result()
            if res is not None:
                results_by_id[spk_id] = res

    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    speakers_meta: list[SpeakerMeta] = []
    for spk_id in sorted(results_by_id):
        meta, tr, va = results_by_id[spk_id]
        speakers_meta.append(meta)
        train_items.extend(tr)
        val_items.extend(va)

    manifest = {
        "dataset": DATASET_REPO_ID,
        "preset": preset,
        "sample_rate": target_sr,
        "speakers": [asdict(s) for s in speakers_meta],
        "train": train_items,
        "val": val_items,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Prepared %d speakers (%d train, %d val clips) -> %s",
        len(speakers_meta),
        len(train_items),
        len(val_items),
        manifest_path,
    )
    return manifest_path
