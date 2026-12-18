"""Full-Japanese & curated downloader/cleaner for ``simon3000/genshin-voice``.

Supports:
- ``all_ja`` (default): Dynamically discovers ALL substantive single-speaker Japanese
  characters from ``speaker-archives/Japanese/501-plus/`` and ``11-500/`` (~180-200
  characters), applies an optional fast studio-cleanliness filter rejecting clipping,
  reverb/background hiss, and radio/telepathy FX, auto-classifies gender via curated
  character table + median F0 fallback, and strictly holds out 4 unseen deep male
  speakers (``Dainsleif``, ``Alhaitham``, ``Wriothesley``, ``Zhongli``) into
  ``unseen_val`` for zero-shot cross-gender evaluation.
- ``balanced``, ``full_anime``, ``compact``: Faster curated presets.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly
from tqdm import tqdm

logger = logging.getLogger(__name__)

DATASET_REPO_ID = "simon3000/genshin-voice"

# Tier 1: Iconic cute/high/expressive Japanese anime female voices (priority target bank)
CUTE_ANIME_FEMALE_SPEAKERS: tuple[str, ...] = (
    "Furina",
    "Klee",
    "Sigewinne",
    "Nahida",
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

# Strictly held-out deep male speakers for honest zero-shot M->F evaluation!
UNSEEN_EVAL_MALES: tuple[str, ...] = (
    "Dainsleif",
    "Alhaitham",
    "Wriothesley",
    "Zhongli",
)

# Real Japanese male voices kept in training for anti-manliness disentanglement
TRAIN_MALE_SPEAKERS: tuple[str, ...] = (
    "Neuvillette",
    "Arataki_Itto",
    "Kaeya",
    "Diluc",
    "Childe",
    "Kamisato_Ayato",
    "Tighnari",
    "Cyno",
    "Kaveh",
    "Thoma",
    "Albedo",
    "Baizhu",
    "Xiao",
    "Kaedehara_Kazuha",
    "Gorou",
    "Shikanoin_Heizou",
    "Chongyun",
    "Bennett",
    "Venti",
    "Lyney",
    "Ororon",
    "Kinich",
    "Varka",
    "Flins",
    "Xingqiu",
    "Freminet",
    "Sethos",
    "Gaming",
    "Mika",
    "Hero",
    "The_Doctor",
    "The_Jester",
    "Regrator",
    "Dahlia",
    "Lohen",
    "Valeriy",
    "Alyosha",
    "Mitya",
    "Cyrus",
)

KNOWN_FEMALE_SPEAKERS: frozenset[str] = frozenset({
    *CUTE_ANIME_FEMALE_SPEAKERS,
    "Paimon",
    "Heroine",
    "Mavuika",
    "Marionette",
    "Navia",
    "Vodyanitsa",
    "Nefer",
    "The_Damselette",
    "Yae_Miko",
    "Nicole",
    "Dori",
    "Lauma",
    "Dehya",
    "Xilonen",
    "Ineffa",
    "Odette",
    "Ningguang",
    "Jahoda",
    "Clorinde",
    "Layla",
    "Yelan",
    "Vesna",
    "Chasca",
    "Beidou",
    "The_Knave",
    "Noelle",
    "Faruzan",
    "Escoffier",
    "Yumemizuki_Mizuki",
    "Yanfei",
    "Iansan",
    "Lynette",
    "Varesa",
    "Yun_Jin",
    "Collei",
    "Charlotte",
    "Xianyun",
    "Linnea",
    "Aino",
    "Emilie",
    "Skirk",
    "Chiori",
    "Sangonomiya_Kokomi",
    "Jean",
    "Anastasya",
    "Kuki_Shinobu",
    "Raiden_Shogun",
    "Amber",
    "Lisa",
    "Columbina",
    "Chevreuse",
    "Alice",
    "Lan_Yan",
    "Ganyu",
    "Xiangling",
    "Eula",
    "Mona",
    "Shenhe",
    "Sucrose",
    "Katheryne",
    "Barbeloth",
    "Fischl",
    "Yaoyao",
    "Kirara",
    "Ei",
    "Keqing",
    "Rosaria",
    "Kujou_Sara",
    "Dunyarzad",
    "Candace",
    "Danica",
    "Zibai",
    "Prune",
    "Aeval",
})

KNOWN_MALE_SPEAKERS: frozenset[str] = frozenset({*UNSEEN_EVAL_MALES, *TRAIN_MALE_SPEAKERS})

_EXCLUDED_EXACT: frozenset[str] = frozenset({
    "Tips",
    "CS",
    "M",
    "Narration",
    "Narrator",
    "System",
    "Announcer",
    "Unknown",
    "Crowd",
    "All",
    "Everyone",
})
_EXCLUDED_RE = re.compile(
    r"(#|\{|\}|\(|\)|&|_and_|_&_|\btest\b|\bdiscard|\bbot\b|\blector\b|\bherald\b|\bsystem\b)",
    re.IGNORECASE,
)

PRESET_SPEAKERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # ~3.5 GB download, super fast sanity/iteration
    "compact": (
        ("Furina", "Klee", "Sigewinne", "Nahida", "Hu_Tao", "Yoimiya"),
        ("Dainsleif", "Wriothesley", "Zhongli", "Neuvillette", "Arataki_Itto"),
    ),
    # ~10 GB download, curated anime females + deep males
    "balanced": (
        CUTE_ANIME_FEMALE_SPEAKERS,
        (*UNSEEN_EVAL_MALES, "Neuvillette", "Arataki_Itto", "Kaeya", "Diluc", "Childe"),
    ),
    # Curated females + Paimon + deep males
    "full_anime": (
        (*CUTE_ANIME_FEMALE_SPEAKERS, "Paimon"),
        (*UNSEEN_EVAL_MALES, "Neuvillette", "Arataki_Itto", "Kaeya", "Diluc", "Childe"),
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
    is_unseen: bool = False
    num_filtered: int = 0


def _is_valid_speaker_name(name: str) -> bool:
    if not name or len(name) < 2 or name in _EXCLUDED_EXACT:
        return False
    return _EXCLUDED_RE.search(name) is None


def discover_all_japanese_speakers(
    *,
    min_11_500_mb: float = 45.0,
    include_paimon: bool = True,
) -> list[tuple[str, str, str]]:
    """List substantive single-speaker Japanese archives ``(name, archive_rel, gender_hint)``."""
    api = HfApi()
    plan: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    for bucket, min_bytes in (("501-plus", 0), ("11-500", int(min_11_500_mb * 1e6))):
        prefix = f"speaker-archives/Japanese/{bucket}"
        tree = list(
            api.list_repo_tree(
                DATASET_REPO_ID,
                path_in_repo=prefix,
                repo_type="dataset",
                recursive=False,
            )
        )
        entries: list[tuple[str, str, int]] = []
        for item in tree:
            p = item.path
            if not p.endswith(".zip"):
                continue
            name = p.rsplit("/", maxsplit=1)[-1][:-4]
            size = int(getattr(item, "size", 0) or 0)
            if size < min_bytes or not _is_valid_speaker_name(name):
                continue
            if not include_paimon and name == "Paimon":
                continue
            entries.append((name, p, size))
        entries.sort(key=lambda x: -x[2])
        for name, rel_path, _ in entries:
            if name in seen:
                continue
            seen.add(name)
            if name in KNOWN_FEMALE_SPEAKERS:
                hint = "female"
            elif name in KNOWN_MALE_SPEAKERS:
                hint = "male"
            else:
                hint = "auto"
            plan.append((name, rel_path, hint))

    # Ensure priority eval & target speakers appear first with stable speaker IDs
    priority_order = [
        *CUTE_ANIME_FEMALE_SPEAKERS,
        *UNSEEN_EVAL_MALES,
    ]
    prio_rank = {n: i for i, n in enumerate(priority_order)}
    plan.sort(key=lambda x: (prio_rank.get(x[0], 10_000), x[0]))
    return plan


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


def assess_clip_cleanliness(
    wav: np.ndarray,
    sr: int,
    *,
    raw_clip_ratio: float = 0.0,
) -> tuple[bool, dict[str, float]]:
    """Fast studio-cleanliness check rejecting clipping, reverb hiss, and telepathy FX.

    Returns ``(is_clean, stats)`` with ``flat_2_10k``, ``quiet_rms_db``, ``quiet_hf_db``,
    and ``clip_ratio``.
    """
    n_fft = 1024
    hop = 256
    if len(wav) < n_fft:
        return False, {
            "flat_2_10k": 1.0,
            "quiet_rms_db": 0.0,
            "quiet_hf_db": 0.0,
            "clip_ratio": 1.0,
        }

    n_frames = 1 + (len(wav) - n_fft) // hop
    step = max(1, n_frames // 96)
    starts = np.arange(0, n_frames, step) * hop
    idx = starts[:, None] + np.arange(n_fft)[None, :]
    frames = wav[idx].astype(np.float64)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-9)

    win = np.hanning(n_fft)[None, :]
    pwr = np.abs(np.fft.rfft(frames * win, n=n_fft)) ** 2 + 1e-14
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    hf_mask = (freqs >= 2000.0) & (freqs <= min(10_000.0, sr * 0.45))

    # Spectral flatness on active frames (upper 60% energy)
    p40 = float(np.percentile(rms_db, 40))
    active = rms_db >= p40
    hf_active = pwr[active][:, hf_mask] if np.any(active) else pwr[:, hf_mask]
    geo = np.exp(np.mean(np.log(hf_active), axis=1))
    arith = np.mean(hf_active, axis=1)
    flat_2_10k = float(np.median(geo / np.maximum(arith, 1e-14)))

    # Quiet-frame noise floor (bottom 15% frames)
    p15 = float(np.percentile(rms_db, 15))
    quiet = rms_db <= p15 + 1e-6
    quiet_rms_db = float(np.median(rms_db[quiet])) if np.any(quiet) else -60.0
    hf_energy_db = 10.0 * np.log10(np.mean(pwr[:, hf_mask], axis=1) + 1e-14)
    quiet_hf_db = float(np.median(hf_energy_db[quiet])) if np.any(quiet) else -80.0

    is_clean = (
        raw_clip_ratio <= 0.005
        and flat_2_10k <= 0.175
        and quiet_rms_db <= -33.0
        and quiet_hf_db <= -28.0
    )
    return is_clean, {
        "flat_2_10k": round(flat_2_10k, 4),
        "quiet_rms_db": round(quiet_rms_db, 2),
        "quiet_hf_db": round(quiet_hf_db, 2),
        "clip_ratio": round(raw_clip_ratio, 5),
    }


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
    step = max(1, n_frames // 40)
    f0s: list[float] = []
    fft_n = 1 << (2 * win - 1).bit_length()
    for i in range(0, n_frames, step):
        seg = wav[i * hop : i * hop + win]
        rms = float(np.sqrt(np.mean(seg**2)))
        if rms < 0.015:
            continue
        seg = seg - np.mean(seg)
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
    archive_rel: str,
    gender_hint: str,
    is_unseen: bool,
    out_root: Path,
    wav_root: Path,
    target_sr: int,
    max_clips_per_speaker: int,
    val_clips_per_speaker: int,
    min_duration: float,
    max_duration: float,
    clean_filter: bool,
    cleanup_zips: bool,
) -> tuple[SpeakerMeta, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Download, clean, resample, and compute F0 stats for one speaker (resumable)."""
    spk_dir = wav_root / speaker_name
    spk_dir.mkdir(parents=True, exist_ok=True)
    cache_file = spk_dir / "_speaker_cache.json"

    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("clean_filter") == clean_filter and cached.get("is_unseen") == is_unseen:
                meta_d = dict(cached["meta"])
                meta_d["speaker_id"] = spk_id
                for bucket_key in ("train", "val", "unseen_val"):
                    for rec in cached.get(bucket_key, []):
                        rec["speaker_id"] = spk_id
                return (
                    SpeakerMeta(**meta_d),
                    cached.get("train", []),
                    cached.get("val", []),
                    cached.get("unseen_val", []),
                )
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            pass

    zip_path: Path | None = None
    for dl_attempt in range(1, 4):
        try:
            zip_path = Path(
                hf_hub_download(
                    repo_id=DATASET_REPO_ID,
                    repo_type="dataset",
                    filename=archive_rel,
                )
            )
            break
        except (OSError, ValueError, RuntimeError) as exc:
            if dl_attempt < 3:
                time.sleep(5.0 * dl_attempt)
            else:
                logger.warning("Skipping speaker %s (download failed: %s)", speaker_name, exc)
                return None
    if zip_path is None:
        return None

    clip_records: list[dict[str, Any]] = []
    all_f0: list[np.ndarray] = []
    total_sec = 0.0
    num_filtered = 0
    # Cap Paimon modestly so one narrator doesn't overwhelm speaker diversity
    cap = min(max_clips_per_speaker, 1200) if speaker_name == "Paimon" else max_clips_per_speaker
    # For strictly held-out unseen eval males, we only need ~32 clean clips
    if is_unseen:
        cap = min(cap, max(32, val_clips_per_speaker * 2))

    with zipfile.ZipFile(zip_path, "r") as zf:
        name_set = set(zf.namelist())
        wav_names = sorted(n for n in name_set if n.endswith(".wav"))
        # Oversample slightly when clean_filter is on so we still hit target cap
        cand_cap = int(cap * 1.4) if clean_filter else cap
        if len(wav_names) > cand_cap:
            stride = len(wav_names) / cand_cap
            wav_names = [wav_names[int(i * stride)] for i in range(cand_cap)]

        for idx, member in enumerate(wav_names):
            if len(clip_records) >= cap:
                break
            try:
                raw = zf.read(member)
                audio, orig_sr = sf.read(io.BytesIO(raw), dtype="float32")
            except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
                logger.debug("Skipping unreadable clip %s: %s", member, exc)
                continue

            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            raw_clip_ratio = float(np.mean(np.abs(audio) >= 0.995)) if len(audio) else 1.0
            audio = _resample_audio(audio, int(orig_sr), target_sr)
            audio = _trim_silence(audio, target_sr)
            dur = len(audio) / target_sr
            if dur < min_duration or dur > max_duration:
                continue

            peak = float(np.max(np.abs(audio)))
            if peak < 1e-3:
                continue
            audio = (audio / peak) * 0.89

            if clean_filter:
                ok_clean, q_stats = assess_clip_cleanliness(
                    audio, target_sr, raw_clip_ratio=raw_clip_ratio
                )
                if not ok_clean:
                    num_filtered += 1
                    continue
            else:
                q_stats = {}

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

            f0_lo = 130.0 if gender_hint == "female" else 65.0
            f0_hi = 360.0 if gender_hint == "male" else 850.0
            f0_vals = _estimate_clip_f0_hz(audio, target_sr, f0_min=f0_lo, f0_max=f0_hi)
            if len(f0_vals) > 0:
                all_f0.append(f0_vals)

            total_sec += dur
            clip_records.append({
                "path": str(out_wav.relative_to(out_root)),
                "speaker": speaker_name,
                "speaker_id": spk_id,
                "duration": round(dur, 3),
                "text": text,
                **q_stats,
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
        logger.warning("No valid clips extracted for %s (filtered=%d)", speaker_name, num_filtered)
        return None

    if all_f0:
        cat_f0 = np.concatenate(all_f0)
        log_f0 = np.log(np.clip(cat_f0, 50.0, 1000.0))
        f0_log_mean = float(np.mean(log_f0))
        f0_log_std = float(max(0.08, np.std(log_f0)))
        f0_med = float(np.median(cat_f0))
    else:
        f0_med = 125.0 if gender_hint == "male" else 280.0
        f0_log_mean = math.log(f0_med)
        f0_log_std = 0.22

    # Auto-classify gender for newly discovered Japanese characters via median F0
    if gender_hint in {"female", "male"}:
        gender = gender_hint
    else:
        gender = "male" if f0_med < 175.0 else "female"

    for rec in clip_records:
        rec["gender"] = gender
        rec["is_female"] = gender == "female"

    if is_unseen:
        train_part: list[dict[str, Any]] = []
        val_part: list[dict[str, Any]] = []
        unseen_part = clip_records
    else:
        n_val = min(val_clips_per_speaker, max(1, len(clip_records) // 20))
        val_part = clip_records[:n_val]
        train_part = clip_records[n_val:]
        unseen_part = []

    meta = SpeakerMeta(
        speaker_id=spk_id,
        name=speaker_name,
        gender=gender,
        num_train=len(train_part),
        num_val=len(val_part) + len(unseen_part),
        total_seconds=round(total_sec, 1),
        f0_log_mean=round(f0_log_mean, 4),
        f0_log_std=round(f0_log_std, 4),
        f0_median_hz=round(f0_med, 1),
        is_unseen=is_unseen,
        num_filtered=num_filtered,
    )
    cache_file.write_text(
        json.dumps(
            {
                "clean_filter": clean_filter,
                "is_unseen": is_unseen,
                "meta": asdict(meta),
                "train": train_part,
                "val": val_part,
                "unseen_val": unseen_part,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return meta, train_part, val_part, unseen_part


def restore_missing_wavs_for_manifest(
    output_dir: str | Path,
    cache_dir: str | Path,
    *,
    preset: str = "all_ja",
    target_sr: int = 24000,
    max_clips_per_speaker: int = 650,
    val_clips_per_speaker: int = 8,
    min_duration: float = 1.2,
    max_duration: float = 14.0,
    clean_filter: bool = True,
    min_11_500_mb: float = 45.0,
    cleanup_zips: bool = True,
    max_workers: int = 6,
) -> int:
    """Download ONLY speakers needed by uncached clips in an existing ``manifest.json``."""
    out_root = Path(output_dir)
    manifest_path = out_root / "manifest.json"
    if not manifest_path.exists():
        return 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_items: list[dict[str, Any]] = []
    for split_name in ("train", "val", "unseen_val"):
        all_items.extend(manifest.get(split_name, []))

    c_dir = Path(cache_dir)
    needed_speakers: set[str] = set()
    for idx, it in enumerate(all_items):
        if (c_dir / f"{idx:06d}.pt").exists():
            continue
        if not (out_root / it["path"]).exists():
            needed_speakers.add(str(it["speaker"]))

    if not needed_speakers:
        return 0

    logger.info(
        "Resuming partial cache: restoring raw wavs for %d remaining speakers (skipping cached!).",
        len(needed_speakers),
    )
    rel_map: dict[str, tuple[str, str]] = {}
    if preset == "all_ja":
        for name, rel_path, hint in discover_all_japanese_speakers(min_11_500_mb=min_11_500_mb):
            rel_map[name] = (rel_path, hint)
    spk_meta_map = {str(s["name"]): s for s in manifest.get("speakers", [])}
    wav_root = out_root / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = []
        for spk_name in sorted(needed_speakers):
            sm = spk_meta_map.get(spk_name, {})
            rel_path, hint = rel_map.get(
                spk_name,
                (
                    f"speaker-archives/Japanese/501-plus/{spk_name}.zip",
                    str(sm.get("gender", "auto")),
                ),
            )
            futs.append(
                pool.submit(
                    _prepare_single_speaker,
                    spk_id=int(sm.get("speaker_id", 0)),
                    speaker_name=spk_name,
                    archive_rel=rel_path,
                    gender_hint=hint,
                    is_unseen=bool(sm.get("is_unseen", False)),
                    out_root=out_root,
                    wav_root=wav_root,
                    target_sr=target_sr,
                    max_clips_per_speaker=max_clips_per_speaker,
                    val_clips_per_speaker=val_clips_per_speaker,
                    min_duration=min_duration,
                    max_duration=max_duration,
                    clean_filter=clean_filter,
                    cleanup_zips=cleanup_zips,
                )
            )
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Restoring missing speaker wavs"):
            fut.result()
    return len(needed_speakers)


def prepare_genshin_dataset(
    output_dir: str | Path,
    preset: str = "all_ja",
    female_speakers: list[str] | None = None,
    male_speakers: list[str] | None = None,
    target_sr: int = 24000,
    max_clips_per_speaker: int = 650,
    val_clips_per_speaker: int = 8,
    min_duration: float = 1.2,
    max_duration: float = 14.0,
    clean_filter: bool = True,
    holdout_unseen_males: bool = True,
    min_11_500_mb: float = 45.0,
    cleanup_zips: bool = True,
    max_workers: int = 6,
) -> Path:
    """Download Japanese Genshin Voice speaker ZIPs, clean studio audio & build manifest."""
    out_root = Path(output_dir)
    wav_root = out_root / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    # Plan entries: (speaker_name, archive_rel, gender_hint, is_unseen)
    speaker_plan: list[tuple[str, str, str, bool]] = []
    unseen_set = set(UNSEEN_EVAL_MALES) if holdout_unseen_males else set()

    if preset == "all_ja" and female_speakers is None and male_speakers is None:
        discovered = discover_all_japanese_speakers(min_11_500_mb=min_11_500_mb)
        for name, rel_path, hint in discovered:
            speaker_plan.append((name, rel_path, hint, name in unseen_set))
    else:
        if preset not in PRESET_SPEAKERS:
            msg = f"Unknown preset '{preset}'. Choose from ('all_ja', *PRESET_SPEAKERS)."
            raise ValueError(msg)
        default_f, default_m = PRESET_SPEAKERS[preset]
        fem_list = list(female_speakers) if female_speakers is not None else list(default_f)
        male_list = list(male_speakers) if male_speakers is not None else list(default_m)
        # Only hold out unseen males if at least 1 other male stays in train
        train_males_left = [m for m in male_list if m not in unseen_set]
        effective_unseen = unseen_set if train_males_left else set()
        speaker_plan.extend(
            (name, f"speaker-archives/Japanese/501-plus/{name}.zip", "female", False)
            for name in fem_list
        )
        speaker_plan.extend(
            (
                name,
                f"speaker-archives/Japanese/501-plus/{name}.zip",
                "male",
                name in effective_unseen,
            )
            for name in male_list
        )

    logger.info(
        "Preparing Genshin Japanese corpus (preset=%s, speakers=%d, clean_filter=%s, holdout=%d)",
        preset,
        len(speaker_plan),
        clean_filter,
        sum(1 for *_, u in speaker_plan if u),
    )

    results_by_id: dict[
        int, tuple[SpeakerMeta, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]
    ] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        future_map = {
            pool.submit(
                _prepare_single_speaker,
                spk_id=spk_id,
                speaker_name=name,
                archive_rel=rel_path,
                gender_hint=hint,
                is_unseen=is_unseen,
                out_root=out_root,
                wav_root=wav_root,
                target_sr=target_sr,
                max_clips_per_speaker=max_clips_per_speaker,
                val_clips_per_speaker=val_clips_per_speaker,
                min_duration=min_duration,
                max_duration=max_duration,
                clean_filter=clean_filter,
                cleanup_zips=cleanup_zips,
            ): (spk_id, name)
            for spk_id, (name, rel_path, hint, is_unseen) in enumerate(speaker_plan)
        }
        pbar = tqdm(
            as_completed(future_map),
            total=len(future_map),
            desc=f"Preparing Genshin JA ({preset})",
        )
        for fut in pbar:
            spk_id, spk_name = future_map[fut]
            pbar.set_postfix(speaker=spk_name)
            res = fut.result()
            if res is not None:
                results_by_id[spk_id] = res

    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    unseen_items: list[dict[str, Any]] = []
    speakers_meta: list[SpeakerMeta] = []
    total_filtered = 0

    for new_id, old_id in enumerate(sorted(results_by_id)):
        meta, tr, va, un = results_by_id[old_id]
        meta.speaker_id = new_id
        for rec in (*tr, *va, *un):
            rec["speaker_id"] = new_id
        speakers_meta.append(meta)
        train_items.extend(tr)
        val_items.extend(va)
        unseen_items.extend(un)
        total_filtered += meta.num_filtered

    total_hours = sum(s.total_seconds for s in speakers_meta if not s.is_unseen) / 3600.0
    n_fem = sum(1 for s in speakers_meta if s.gender == "female" and not s.is_unseen)
    n_male = sum(1 for s in speakers_meta if s.gender == "male" and not s.is_unseen)
    n_unseen = sum(1 for s in speakers_meta if s.is_unseen)

    manifest = {
        "dataset": DATASET_REPO_ID,
        "preset": preset,
        "clean_filter": clean_filter,
        "sample_rate": target_sr,
        "summary": {
            "num_speakers": len(speakers_meta),
            "num_train_female_speakers": n_fem,
            "num_train_male_speakers": n_male,
            "num_unseen_eval_speakers": n_unseen,
            "num_train_clips": len(train_items),
            "num_val_clips": len(val_items),
            "num_unseen_val_clips": len(unseen_items),
            "num_filtered_noisy_clips": total_filtered,
            "train_hours": round(total_hours, 2),
        },
        "speakers": [asdict(s) for s in speakers_meta],
        "train": train_items,
        "val": val_items,
        "unseen_val": unseen_items,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Prepared %d speakers (%dF/%dM train + %d unseen eval | %.1fh | %d train, %d val, "
        "%d unseen, %d filtered) -> %s",
        len(speakers_meta),
        n_fem,
        n_male,
        n_unseen,
        total_hours,
        len(train_items),
        len(val_items),
        len(unseen_items),
        total_filtered,
        manifest_path,
    )
    return manifest_path
