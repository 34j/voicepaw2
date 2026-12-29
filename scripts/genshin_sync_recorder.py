#!/usr/bin/env python3
"""Genshin Parallel Shadowing & Sync Studio Recorder (port 8773, 0 MiB VRAM).

Designed for recording maximum-sync human-to-anime parallel ground-truth takes
against real Genshin studio voice lines (Nahida, Furina, Klee, Sigewinne, etc.):
  - Exact Japanese transcripts + real studio reference audio from `data/bench_local/manifest.json`
  - 3 Sync Recording Modes:
      1. Listen -> 3-2-1 Count-In -> Record (Zero headphone bleed + live visual playhead!)
      2. 3-2-1 Count-In -> Simultaneous Shadow (Headphones + live Ref audio + playhead!)
      3. Manual Free Record (Space start/stop)
  - Live visual Reference Waveform + F0 Pitch Guide + sweeping playhead + live mic pitch cursor
  - Instant post-take Sync Analyzer (envelope cross-correlation lag in ms, envelope sync %,
    speech duration ratio, octave-normalized F0 correlation, clipping check)
  - Instant Stereo-Split Sync Playback (Left = Target, Right = You, lag-aligned!) & Double-Track Mix
  - Saves raw 48 kHz mono 16-bit PCM WAVs -> `data/sync_recordings/{Character}/{clip_stem}.wav`
    with non-destructive `.history/` backups and structured `manifest.json` for downstream
    stitching, overfitting, and forensic analysis!
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import struct
import threading
import time
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

MANIFEST_PATH = Path("/home/z/voicepaw2/data/bench_local/manifest.json")
BENCH_ROOT = Path("/home/z/voicepaw2/data/bench_local")
DEFAULT_OUT_DIR = Path("/home/z/voicepaw2/data/sync_recordings")

PREFERRED_ORDER = [
    "Nahida",
    "Furina",
    "Klee",
    "Sigewinne",
    "Neuvillette",
    "Kaeya",
    "Arataki_Itto",
    "Dainsleif",
    "Alhaitham",
    "Wriothesley",
    "Zhongli",
]

JP_CHAR_RE = re.compile(r"[ぁ-んァ-ヶ一-龥]")
BAD_TEXT_RE = re.compile(r"[{}\#<>]|PLAYERAVATAR|NICKNAME")


# =============================================================================
# Fast CPU Acoustic Envelope + YIN F0 + Sync Correlation (0 MiB VRAM, ~30ms)
# =============================================================================


def load_mono_16k(path: Path) -> tuple[np.ndarray, int, float]:
    """Read WAV, return (mono_16k_float32, orig_sr, orig_dur_s)."""
    w, sr = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    dur_s = len(w) / max(sr, 1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        w16 = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
    else:
        w16 = w.astype(np.float32)
    return w16, int(sr), float(dur_s)


def extract_env_and_f0_fast(
    w16: np.ndarray,
    *,
    hop_ms: int = 20,
    fmin: float = 75.0,
    fmax: float = 580.0,
    yin_thresh: float = 0.20,
) -> dict[str, Any]:
    """Fast vectorized 50 Hz (20ms hop) RMS envelope + YIN F0 pitch tracker in pure NumPy."""
    sr = 16000
    hop = int(sr * hop_ms / 1000)  # 320 samples @ 16 kHz = 50 Hz
    win = 640  # 40ms window
    n = len(w16)
    if n < win:
        w16 = np.pad(w16, (0, win - n))
        n = len(w16)
    n_frames = max(1, (n - win) // hop + 1)

    # Frame matrix (n_frames, win)
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = w16[idx]  # (T, W)

    # RMS envelope (normalized 0..1 for visualization & correlation)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)
    rms_max = float(np.percentile(rms, 98)) if len(rms) > 4 else float(np.max(rms))
    env = np.clip(rms / max(rms_max, 1e-5), 0.0, 1.25).astype(np.float32)

    # Active speech bounds (frames > 8% of active level)
    act = np.where(env > 0.08)[0]
    if len(act) >= 2:
        speech_start_s = float(act[0] * hop_ms / 1000.0)
        speech_end_s = float((act[-1] + 1) * hop_ms / 1000.0)
    else:
        speech_start_s, speech_end_s = 0.0, float(n / sr)

    # Fast FFT-based YIN CMNDF for pitch tracking (~15ms per 5s clip!)
    tau_min = max(16, int(sr / fmax))
    tau_max = min(win // 2 - 2, int(sr / fmin))
    f0 = np.zeros(n_frames, dtype=np.float32)

    if tau_max > tau_min + 2:
        w_half = win // 2
        x = frames - frames.mean(axis=1, keepdims=True)
        # Autocorrelation via FFT
        n_fft = 1024
        fx = np.fft.rfft(x, n=n_fft, axis=1)
        x_a = x[:, :w_half]
        fx_a = np.fft.rfft(x_a, n=n_fft, axis=1)
        # Cross-term sum_{j=0}^{w_half-1} x[j] * x[j+tau]
        acf = np.fft.irfft(fx * np.conj(fx_a), n=n_fft, axis=1)[:, : tau_max + 1]
        # Cumulative squared energy for sliding window energy
        sq = np.cumsum(x * x, axis=1)
        e0 = sq[:, w_half - 1 : w_half]  # (T, 1)
        e_tau = np.empty((n_frames, tau_max + 1), dtype=np.float64)
        e_tau[:, 0] = e0[:, 0]
        taus = np.arange(1, tau_max + 1)
        e_tau[:, 1:] = sq[:, w_half - 1 + taus] - sq[:, taus - 1]
        diff = np.maximum(e0 + e_tau - 2.0 * acf, 0.0)
        # Cumulative mean normalized difference function (CMNDF)
        cmndf = np.ones_like(diff)
        csum = np.cumsum(diff[:, 1:], axis=1)
        cmndf[:, 1:] = diff[:, 1:] * np.arange(1, tau_max + 1)[None, :] / np.maximum(csum, 1e-12)

        voiced_energy_thresh = max(float(rms_max) * 0.07, 1e-4)
        for ti in range(n_frames):
            if rms[ti] < voiced_energy_thresh:
                continue
            seg = cmndf[ti, tau_min : tau_max + 1]
            below = np.where(seg < yin_thresh)[0]
            if len(below) > 0:
                k = int(below[0])
                while k + 1 < len(seg) and seg[k + 1] < seg[k]:
                    k += 1
                tau = tau_min + k
            else:
                k = int(np.argmin(seg))
                if seg[k] > 0.35:
                    continue
                tau = tau_min + k
            # Parabolic interpolation around tau
            if 1 <= tau < tau_max:
                y0, y1, y2 = cmndf[ti, tau - 1], cmndf[ti, tau], cmndf[ti, tau + 1]
                denom = (y0 - 2.0 * y1 + y2)
                shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
                tau_f = tau + max(-0.5, min(0.5, shift))
            else:
                tau_f = float(tau)
            hz = sr / max(tau_f, 1.0)
            if fmin <= hz <= fmax:
                f0[ti] = hz

        # 3-frame median despike on voiced regions
        f0_clean = f0.copy()
        for ti in range(1, n_frames - 1):
            if f0[ti] > 0 and f0[ti - 1] > 0 and f0[ti + 1] > 0:
                f0_clean[ti] = float(np.median([f0[ti - 1], f0[ti], f0[ti + 1]]))
            elif f0[ti] > 0 and f0[ti - 1] == 0 and f0[ti + 1] == 0:
                f0_clean[ti] = 0.0
        f0 = f0_clean

    v = f0 > 0
    f0_med = float(np.median(f0[v])) if v.sum() >= 3 else 0.0
    return {
        "hop_ms": hop_ms,
        "dur_s": round(float(n / sr), 3),
        "env": [round(float(x), 3) for x in env],
        "f0": [round(float(x), 1) for x in f0],
        "f0_med_hz": round(f0_med, 1),
        "speech_start_s": round(speech_start_s, 3),
        "speech_end_s": round(speech_end_s, 3),
        "speech_dur_s": round(max(0.05, speech_end_s - speech_start_s), 3),
    }


def compute_sync_metrics(ref_feat: dict[str, Any], usr_feat: dict[str, Any]) -> dict[str, Any]:
    """Compute exact lag (ms), envelope sync correlation, speech duration ratio, & F0 contour sync."""
    hop_ms = int(ref_feat["hop_ms"])
    e_ref = np.asarray(ref_feat["env"], dtype=np.float64)
    e_usr = np.asarray(usr_feat["env"], dtype=np.float64)
    if len(e_ref) < 5 or len(e_usr) < 5:
        return {"est_offset_ms": 0.0, "env_corr": 0.0, "speech_dur_ratio": 1.0, "f0_corr": 0.0}

    # Cross-correlate smoothed envelopes within +/- 900 ms
    # Positive lag `shift` means user started `shift * hop_ms` AFTER reference!
    max_lag = int(900 // hop_ms)
    r0 = e_ref - e_ref.mean()
    u0 = e_usr - e_usr.mean()
    # Pad to equal length for simple lagged correlation search
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            # user[lag:] aligns with ref[:L]
            L = min(len(r0), len(u0) - lag)
            if L < 10:
                continue
            a = r0[:L]
            b = u0[lag : lag + L]
        else:
            # user[:L] aligns with ref[-lag:]
            L = min(len(r0) + lag, len(u0))
            if L < 10:
                continue
            a = r0[-lag : -lag + L]
            b = u0[:L]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        c = float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0
        if c > best_corr:
            best_corr = c
            best_lag = lag

    est_offset_ms = round(float(best_lag * hop_ms), 1)
    dur_ratio = round(float(usr_feat["speech_dur_s"] / max(ref_feat["speech_dur_s"], 0.1)), 3)

    # Octave-normalized log-F0 correlation on jointly voiced aligned frames!
    f_ref = np.asarray(ref_feat["f0"], dtype=np.float64)
    f_usr = np.asarray(usr_feat["f0"], dtype=np.float64)
    if best_lag >= 0:
        L = min(len(f_ref), len(f_usr) - best_lag)
        fr_a, fu_a = f_ref[:L], f_usr[best_lag : best_lag + L]
    else:
        L = min(len(f_ref) + best_lag, len(f_usr))
        fr_a, fu_a = f_ref[-best_lag : -best_lag + L], f_usr[:L]

    joint = (fr_a > 40.0) & (fu_a > 40.0)
    f0_corr = 0.0
    if joint.sum() >= 8:
        lr = np.log2(fr_a[joint])
        lu = np.log2(fu_a[joint])
        lr -= lr.mean()
        lu -= lu.mean()
        dn = float(np.linalg.norm(lr) * np.linalg.norm(lu))
        if dn > 1e-9:
            f0_corr = float(np.dot(lr, lu) / dn)

    return {
        "est_offset_ms": est_offset_ms,
        "env_corr": round(max(0.0, best_corr), 3),
        "speech_dur_ratio": dur_ratio,
        "f0_corr": round(f0_corr, 3),
    }


def wav_stats(path: Path) -> dict[str, Any]:
    w, sr = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    dur = len(w) / max(sr, 1)
    peak = float(np.max(np.abs(w))) if len(w) > 0 else 0.0
    rms = float(np.sqrt(np.mean(w * w) + 1e-12)) if len(w) > 0 else 0.0
    return {
        "duration_s": round(dur, 3),
        "sample_rate": int(sr),
        "peak_db": round(20.0 * math.log10(peak) if peak > 1e-6 else -96.0, 2),
        "rms_db": round(20.0 * math.log10(rms) if rms > 1e-6 else -96.0, 2),
        "mtime": int(path.stat().st_mtime * 1000),
    }


# =============================================================================
# Dataset Index & Sync State Manager
# =============================================================================


class SyncRecorderStore:
    def __init__(self, manifest_path: Path, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._ref_feat_cache: dict[str, dict[str, Any]] = {}
        self._usr_feat_cache: dict[str, tuple[int, dict[str, Any]]] = {}

        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        all_items = m.get("train", []) + m.get("val", []) + m.get("unseen_val", [])
        spk_meta = {s["name"]: s for s in m.get("speakers", [])}

        by_char: dict[str, list[dict[str, Any]]] = {}
        for it in all_items:
            spk = str(it["speaker"])
            rel = str(it["path"])
            wp = BENCH_ROOT / rel
            if not wp.is_file():
                continue
            txt = str(it.get("text", "")).strip()
            if not txt or BAD_TEXT_RE.search(txt):
                continue
            if len(JP_CHAR_RE.findall(txt)) < 6:
                continue
            stem = wp.stem
            dur = float(it.get("duration", 0.0))
            is_curated = 2.2 <= dur <= 6.5
            by_char.setdefault(spk, []).append({
                "character": spk,
                "stem": stem,
                "rel_path": rel,
                "abs_path": str(wp),
                "duration": round(dur, 2),
                "text": txt,
                "curated": is_curated,
                "gender": str(it.get("gender", spk_meta.get(spk, {}).get("gender", "unknown"))),
            })

        # Order characters cleanly (female anime targets first!)
        self.characters: list[dict[str, Any]] = []
        self.clips_by_char: dict[str, list[dict[str, Any]]] = {}
        self.clip_lookup: dict[tuple[str, str], dict[str, Any]] = {}

        ordered_names = [c for c in PREFERRED_ORDER if c in by_char] + [c for c in sorted(by_char) if c not in PREFERRED_ORDER]
        for spk in ordered_names:
            items = by_char[spk]
            # Sort: curated ideal clips (2.2-6.5s) first ordered gently short->medium, then longer/shorter clips
            curated = sorted([x for x in items if x["curated"]], key=lambda x: (x["duration"], x["stem"]))
            rest = sorted([x for x in items if not x["curated"]], key=lambda x: (x["duration"], x["stem"]))
            combined = curated + rest
            for i, x in enumerate(combined, start=1):
                x["idx"] = i
                self.clip_lookup[(spk, x["stem"])] = x
            self.clips_by_char[spk] = combined
            sm = spk_meta.get(spk, {})
            self.characters.append({
                "name": spk,
                "gender": sm.get("gender", "unknown"),
                "f0_median_hz": round(float(sm.get("f0_median_hz", 270.0)), 1),
                "num_curated": len(curated),
                "num_total": len(combined),
            })

        self._meta_path = self.out_dir / "takes_meta.json"
        self.takes_meta: dict[str, dict[str, Any]] = {}
        if self._meta_path.exists():
            try:
                self.takes_meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.takes_meta = {}
        self._scan_existing_takes()

    def _take_key(self, char: str, stem: str) -> str:
        return f"{char}/{stem}"

    def _take_wav_path(self, char: str, stem: str) -> Path:
        return self.out_dir / char / f"{stem}.wav"

    def _scan_existing_takes(self) -> None:
        changed = False
        for (char, stem), clip in self.clip_lookup.items():
            wp = self._take_wav_path(char, stem)
            tk = self._take_key(char, stem)
            if wp.is_file():
                if tk not in self.takes_meta:
                    st = wav_stats(wp)
                    rf = self.get_ref_features(char, stem)
                    uf = self.get_user_features(char, stem)
                    sm = compute_sync_metrics(rf, uf)
                    self.takes_meta[tk] = {
                        "character": char,
                        "stem": stem,
                        "text": clip["text"],
                        "ref_wav": clip["abs_path"],
                        "user_wav": str(wp),
                        "ref_dur_s": clip["duration"],
                        "sync_mode": "unknown",
                        **st,
                        **sm,
                    }
                    changed = True
            elif tk in self.takes_meta:
                del self.takes_meta[tk]
                changed = True
        if changed:
            self._persist_meta()

    def _persist_meta(self) -> None:
        tmp = self._meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.takes_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._meta_path)
        # Also write a clean list-style manifest for training/analysis scripts!
        man_path = self.out_dir / "sync_manifest.json"
        rows = sorted(self.takes_meta.values(), key=lambda x: (x["character"], x["stem"]))
        man_tmp = man_path.with_suffix(".tmp")
        man_tmp.write_text(json.dumps({"count": len(rows), "pairs": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(man_tmp, man_path)

    def get_ref_features(self, char: str, stem: str) -> dict[str, Any]:
        tk = self._take_key(char, stem)
        if tk in self._ref_feat_cache:
            return self._ref_feat_cache[tk]
        clip = self.clip_lookup[(char, stem)]
        w16, _, _ = load_mono_16k(Path(clip["abs_path"]))
        fmin = 120.0 if clip["gender"] == "female" else 65.0
        fmax = 620.0 if clip["gender"] == "female" else 340.0
        feat = extract_env_and_f0_fast(w16, hop_ms=20, fmin=fmin, fmax=fmax)
        self._ref_feat_cache[tk] = feat
        return feat

    def get_user_features(self, char: str, stem: str) -> dict[str, Any]:
        wp = self._take_wav_path(char, stem)
        mtime = int(wp.stat().st_mtime * 1000)
        tk = self._take_key(char, stem)
        cached = self._usr_feat_cache.get(tk)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        w16, _, _ = load_mono_16k(wp)
        feat = extract_env_and_f0_fast(w16, hop_ms=20, fmin=65.0, fmax=520.0)
        self._usr_feat_cache[tk] = (mtime, feat)
        return feat

    def save_take(self, char: str, stem: str, wav_bytes: bytes, *, sync_mode: str = "shadow", note: str = "") -> dict[str, Any]:
        clip = self.clip_lookup[(char, stem)]
        cdir = self.out_dir / char
        cdir.mkdir(parents=True, exist_ok=True)
        wp = cdir / f"{stem}.wav"

        with self.lock:
            # Backup previous take non-destructively so an awesome take is never lost!
            if wp.is_file():
                hdir = cdir / ".history"
                hdir.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                backup = hdir / f"{stem}_{stamp}.wav"
                if not backup.exists():
                    backup.write_bytes(wp.read_bytes())

            tmp = cdir / f".{stem}.wav.tmp"
            tmp.write_bytes(wav_bytes)
            os.replace(tmp, wp)

            st = wav_stats(wp)
            rf = self.get_ref_features(char, stem)
            uf = self.get_user_features(char, stem)
            sm = compute_sync_metrics(rf, uf)
            rec = {
                "character": char,
                "stem": stem,
                "text": clip["text"],
                "ref_wav": clip["abs_path"],
                "user_wav": str(wp),
                "ref_dur_s": clip["duration"],
                "sync_mode": sync_mode,
                "note": note,
                **st,
                **sm,
            }
            self.takes_meta[self._take_key(char, stem)] = rec
            self._persist_meta()
            return {"meta": rec, "ref_feat": rf, "usr_feat": uf}

    def delete_take(self, char: str, stem: str) -> bool:
        wp = self._take_wav_path(char, stem)
        tk = self._take_key(char, stem)
        with self.lock:
            if wp.is_file():
                hdir = wp.parent / ".history"
                hdir.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                (hdir / f"{stem}_del_{stamp}.wav").write_bytes(wp.read_bytes())
                wp.unlink()
            self.takes_meta.pop(tk, None)
            self._usr_feat_cache.pop(tk, None)
            self._persist_meta()
            return True


# =============================================================================
# Web UI (HTML + Canvas Waveform/F0 Overlay + 3-2-1 Sync Engine + Stereo Split)
# =============================================================================

HTML_PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Genshin Parallel Sync &amp; Shadowing Studio</title>
<style>
  :root {
    --bg: #0b101d; --card: #151c2e; --card2: #0f1524; --border: #28334e;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
    --green: #10b981; --red: #f43f5e; --amber: #f59e0b; --pink: #f472b6; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, "Noto Sans JP", sans-serif;
    background: var(--bg); color: var(--text); padding: 16px 22px; max-width: 1120px; margin-inline: auto;
  }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
  h1 { font-size: 1.2rem; margin: 0; font-weight: 700; }
  .stats { font-size: 0.86rem; color: var(--muted); display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  .stats b { color: var(--accent); }
  .bar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-bottom: 12px; font-size: 0.85rem;
  }
  .char-pills { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 12px; }
  .pill {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 999px; padding: 6px 13px; font-size: 0.84rem; cursor: pointer; font-weight: 600;
  }
  .pill.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .pill .cnt { font-size: 0.75rem; opacity: 0.85; margin-left: 4px; color: #a7f3d0; }
  select, button, input[type=text] {
    background: #1e273e; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 0.86rem; cursor: pointer;
  }
  input[type=text] { cursor: text; min-width: 150px; }
  input[type=range] { vertical-align: middle; }
  button:hover:not(:disabled) { border-color: var(--accent); filter: brightness(1.08); }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  label.chk { display: inline-flex; align-items: center; gap: 5px; color: var(--muted); cursor: pointer; user-select: none; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 20px; margin-bottom: 12px; position: relative;
  }
  .meta-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; font-size: 0.88rem; color: var(--muted); }
  .badge { padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; background: #1f293d; color: var(--muted); }
  .badge.done { background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4); }
  .badge.rec { background: rgba(244,63,94,0.25); color: #fda4af; border: 1px solid #f43f5e; animation: pulse 0.9s infinite; }
  .badge.warn { background: rgba(245,158,11,0.2); color: #fcd34d; }
  @keyframes pulse { 50% { opacity: 0.5; } }
  .prompt {
    font-size: 1.55rem; line-height: 1.6; font-weight: 600; color: #fef3c7;
    padding: 8px 10px; background: var(--card2); border: 1px solid var(--border); border-radius: 9px;
    margin-bottom: 12px; letter-spacing: 0.02em;
  }
  .canvas-wrap { position: relative; margin-bottom: 10px; }
  canvas { width: 100%; display: block; background: #070b14; border: 1px solid var(--border); border-radius: 9px; }
  #syncCanvas { height: 220px; }
  .countdown-overlay {
    position: absolute; inset: 0; display: none; align-items: center; justify-content: center;
    background: rgba(7,11,20,0.68); border-radius: 9px; font-size: 4.5rem; font-weight: 900;
    color: #38bdf8; text-shadow: 0 0 28px rgba(56,189,248,0.8); pointer-events: none;
  }
  .countdown-overlay.show { display: flex; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.76rem; color: var(--muted); margin-bottom: 6px; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  .meter-track { height: 10px; background: #070b14; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; margin-bottom: 5px; }
  .meter-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--green) 0%, var(--amber) 76%, var(--red) 96%); transition: width 35ms linear; }
  .meter-info { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); margin-bottom: 12px; flex-wrap: wrap; gap: 8px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .btn-rec { background: var(--red); border-color: var(--red); color: #fff; font-weight: 700; padding: 9px 18px; min-width: 195px; }
  .btn-rec.recording { background: #fff; color: #be123c; border-color: #fff; }
  .btn-ref { background: #0284c7; border-color: #38bdf8; color: #fff; font-weight: 600; }
  .btn-split { background: #7c3aed; border-color: #a78bfa; color: #fff; font-weight: 600; }
  .btn-ok { background: #059669; border-color: #34d399; color: #fff; font-weight: 600; }
  .btn-danger { color: #fda4af; }
  .sync-kpis { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  .kpi { background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 0.8rem; }
  .kpi b { font-size: 0.92rem; color: var(--accent); margin-left: 4px; }
  .kpi.good b { color: #34d399; }
  .kpi.mid b { color: #fbbf24; }
  .kpi.bad b { color: #fb7185; }
  .players { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 10px; }
  .players audio { width: 100%; height: 34px; margin-top: 4px; }
  .keys { margin-top: 10px; font-size: 0.77rem; color: var(--muted); display: flex; flex-wrap: wrap; gap: 11px; }
  kbd { background: #1e273e; border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px; font-family: monospace; color: var(--text); }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(76px, 1fr));
    gap: 5px; background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px; max-height: 210px; overflow-y: auto;
  }
  .cell {
    text-align: center; padding: 5px 4px; border-radius: 6px; font-size: 0.76rem;
    cursor: pointer; background: #1b2236; color: var(--muted); border: 1px solid transparent; user-select: none;
  }
  .cell.done { background: rgba(16,185,129,0.22); color: #a7f3d0; }
  .cell.active { border-color: var(--accent); color: #fff; font-weight: 700; box-shadow: 0 0 0 1px var(--accent); }
  .cell .sub { display: block; font-size: 0.67rem; opacity: 0.8; }
  .status-line { font-size: 0.82rem; color: #a7f3d0; margin-top: 8px; min-height: 1.2em; }
</style>
</head>
<body>
  <header>
    <h1>🎙️ Genshin Parallel Sync &amp; Shadowing Studio</h1>
    <div class="stats">
      <span>This Character: <b id="charDone">0</b> recorded</span>
      <span>All Characters: <b id="totalDone">0</b> takes (<b id="totalDur">0:00</b>)</span>
      <span id="outDirLabel" style="font-family:monospace;font-size:0.77rem;"></span>
    </div>
  </header>

  <div id="charPills" class="char-pills"></div>

  <!-- Hardware & Sync Mode Toolbar -->
  <div class="bar">
    <span style="color:var(--muted)">Mic:</span>
    <select id="micSelect" style="max-width:220px;"><option value="">Click "Enable Mic" or Space</option></select>
    <button id="btnInitMic" type="button">Enable Mic</button>

    <span style="color:var(--muted); margin-left:6px;">Sync Mode:</span>
    <select id="syncMode">
      <option value="shadow_sim" selected>1. Simultaneous Shadow: 3-2-1 → Listen + Speak Together</option>
      <option value="preview_then_shadow">2. Preview Once → 3-2-1 → Listen + Speak Together</option>
      <option value="shadow_instant">3. Instant Simultaneous Shadow (No Count-In)</option>
      <option value="listen_then_rec">4. Listen → 3-2-1 → Record Silent (Zero Bleed)</option>
      <option value="manual">5. Manual Free Record (Space Start/Stop)</option>
    </select>

    <span style="color:var(--muted);">Count-in:</span>
    <select id="countInMs">
      <option value="450">3-2-1 (450ms)</option>
      <option value="350">Fast (350ms)</option>
      <option value="600">Slow (600ms)</option>
      <option value="0">Off</option>
    </select>
  </div>

  <!-- Practice & Alignment Options Bar -->
  <div class="bar">
    <label class="chk">Ref Vol: <input id="refVol" type="range" min="0.05" max="1.0" step="0.05" value="0.65" style="width:76px;"><span id="refVolLbl">65%</span></label>
    <label class="chk">Ref Ear:
      <select id="refPan">
        <option value="0">Both Ears</option>
        <option value="-1">Left Ear Only</option>
        <option value="1">Right Ear Only</option>
      </select>
    </label>
    <label class="chk">Practice Speed:
      <select id="refRate">
        <option value="1.0">1.00× (Real)</option>
        <option value="0.85">0.85× (Rehearse)</option>
        <option value="0.75">0.75× (Slow)</option>
      </select>
    </label>
    <label class="chk"><input id="autoStop" type="checkbox" checked /> Auto-stop (ref + 1.0s)</label>
    <label class="chk"><input id="alignOverlay" type="checkbox" checked /> Lag-align overlay</label>
    <label class="chk"><input id="livePitchChk" type="checkbox" checked /> Live pitch dot (+1 oct)</label>
    <label class="chk"><input id="curatedOnly" type="checkbox" checked /> Curated 2.2–6.5s</label>
    <input id="searchBox" type="text" placeholder="Filter text / ID..." style="margin-left:auto;" />
  </div>

  <!-- Main Recording Card -->
  <div class="card">
    <div class="meta-row">
      <div>
        <b id="clipTitle" style="color:var(--text); font-size:1.05rem;">Nahida #1</b>
        &nbsp;<span id="clipMeta">00284.wav · 2.42s · Ref F0 med 272 Hz</span>
      </div>
      <span id="takeBadge" class="badge">Not recorded</span>
    </div>

    <div id="promptText" class="prompt">Loading...</div>

    <div class="legend">
      <span><span class="dot" style="background:#38bdf8;"></span>Target Waveform</span>
      <span><span class="dot" style="background:#f472b6;"></span>Target F0 Contour (Hz)</span>
      <span><span class="dot" style="background:#fb923c;"></span>Your Recorded Waveform</span>
      <span><span class="dot" style="background:#fde047;"></span>Your F0 (Shifted to Target Median)</span>
      <span style="margin-left:auto; color:#cbd5e1;" id="livePitchLbl">Live Mic F0: -- Hz</span>
    </div>

    <div class="canvas-wrap">
      <canvas id="syncCanvas" width="1060" height="220"></canvas>
      <div id="countdownOverlay" class="countdown-overlay">3</div>
    </div>

    <div class="meter-track"><div id="meterFill" class="meter-fill"></div></div>
    <div class="meter-info">
      <span id="recTimer">0.00 s / 0.00 s</span>
      <span>Mic Level: <b id="dbLabel">-∞ dB</b> &nbsp;<span id="clipWarn" style="color:#f43f5e;font-weight:700;display:none;">⚠ CLIP!</span></span>
    </div>

    <div class="controls">
      <button id="btnRec" class="btn-rec" type="button">● Record Sync (Space)</button>
      <button id="btnRef" class="btn-ref" type="button">▶ Target Ref (R)</button>
      <button id="btnLoopRef" type="button">🔁 Loop Ref (L)</button>
      <button id="btnPlay" type="button" disabled>▶ My Take (P)</button>
      <button id="btnSplit" class="btn-split" type="button" disabled>🎧 Stereo Split L=Tgt R=Me (B)</button>
      <button id="btnMix" class="btn-ok" type="button" disabled>🎛️ Double-Track Mix (M)</button>
      <button id="btnPrev" type="button">← Prev</button>
      <button id="btnNext" type="button">Next →</button>
      <button id="btnNextMissing" type="button">Next Empty (N)</button>
      <button id="btnDel" class="btn-danger" type="button" disabled style="margin-left:auto;">Delete</button>
    </div>

    <div id="syncKpis" class="sync-kpis"></div>

    <div class="players">
      <div>
        <div style="font-size:0.78rem; color:var(--muted);">Real Target Studio Audio (<span id="refSpkLbl">Nahida</span>)</div>
        <audio id="refPlayer" controls></audio>
      </div>
      <div>
        <div style="font-size:0.78rem; color:var(--muted);">Your Recorded Sync Take (48 kHz raw PCM)</div>
        <audio id="usrPlayer" controls></audio>
      </div>
    </div>

    <div id="statusLine" class="status-line">Ready — Simultaneous Shadow is ON by default! Press Space to hear the target in your ears and speak together (try "Left Ear Only" if you want one ear free).</div>
    <div class="keys">
      <span><kbd>Space</kbd> Start / Stop &amp; Save</span>
      <span><kbd>R</kbd> Play Target Ref</span>
      <span><kbd>L</kbd> Loop Ref</span>
      <span><kbd>P</kbd> Play My Take</span>
      <span><kbd>B</kbd> Stereo Split (L=Target, R=You)</span>
      <span><kbd>M</kbd> Double-Track Mix</span>
      <span><kbd>←</kbd>/<kbd>→</kbd> Prev/Next</span>
      <span><kbd>N</kbd> Next Unrecorded</span>
    </div>
  </div>

  <div id="grid" class="grid"></div>

<script>
const state = {
  characters: [],
  curChar: 'Nahida',
  clips: [],
  filteredClips: [],
  curStem: null,
  takes: {},       // "Char/stem" -> meta
  refFeat: null,
  usrFeat: null,
  refAudioBuf: null,
  usrAudioBuf: null,
  // Audio engine
  ctx: null,
  stream: null,
  srcNode: null,
  procNode: null,
  analyser: null,
  sampleRate: 48000,
  meterRaf: null,
  // Live session
  phase: 'idle',   // idle | listen | countdown | recording
  chunks: [],
  peakAbs: 0,
  recStartPerf: 0,
  autoStopTimer: null,
  activeSources: [],
  loopingRef: false,
  playheadT: -1,
  playheadRaf: null,
  livePitchTrail: [], // [{t, hz}]
};

const $ = (id) => document.getElementById(id);

function fmtDur(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function stopActivePlayback() {
  state.loopingRef = false;
  $('btnLoopRef').textContent = '🔁 Loop Ref (L)';
  for (const s of state.activeSources) {
    try { s.stop(); } catch {}
    try { s.disconnect(); } catch {}
  }
  state.activeSources = [];
  if (state.playheadRaf) { cancelAnimationFrame(state.playheadRaf); state.playheadRaf = null; }
  state.playheadT = -1;
  drawCanvas();
}

async function ensureAudioCtx() {
  if (!state.ctx) {
    state.ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000 });
    state.sampleRate = state.ctx.sampleRate;
  }
  if (state.ctx.state === 'suspended') await state.ctx.resume();
}

async function initMic(deviceId = null) {
  await ensureAudioCtx();
  if (state.stream) state.stream.getTracks().forEach(t => t.stop());
  const constraints = {
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      channelCount: 1,
      sampleRate: { ideal: 48000 },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  };
  state.stream = await navigator.mediaDevices.getUserMedia(constraints);
  const devices = await navigator.mediaDevices.enumerateDevices();
  const mics = devices.filter(d => d.kind === 'audioinput');
  const sel = $('micSelect');
  const curId = deviceId || state.stream.getAudioTracks()[0]?.getSettings()?.deviceId || '';
  sel.innerHTML = '';
  for (const m of mics) {
    const opt = document.createElement('option');
    opt.value = m.deviceId;
    opt.textContent = m.label || `Mic ${sel.options.length + 1}`;
    if (m.deviceId === curId) opt.selected = true;
    sel.appendChild(opt);
  }
  if (curId) localStorage.setItem('sync_mic_id', curId);

  if (state.srcNode) try { state.srcNode.disconnect(); } catch {}
  if (state.procNode) try { state.procNode.disconnect(); } catch {}
  state.srcNode = state.ctx.createMediaStreamSource(state.stream);
  state.analyser = state.ctx.createAnalyser();
  state.analyser.fftSize = 2048;
  state.srcNode.connect(state.analyser);

  state.procNode = state.ctx.createScriptProcessor(2048, 1, 1);
  state.procNode.onaudioprocess = (ev) => {
    if (state.phase !== 'recording') return;
    const ch = ev.inputBuffer.getChannelData(0);
    const copy = new Float32Array(ch.length);
    copy.set(ch);
    state.chunks.push(copy);
    for (let i = 0; i < copy.length; i++) {
      const a = Math.abs(copy[i]);
      if (a > state.peakAbs) state.peakAbs = a;
    }
  };
  state.srcNode.connect(state.procNode);
  const silent = state.ctx.createGain();
  silent.gain.value = 0;
  state.procNode.connect(silent);
  silent.connect(state.ctx.destination);
  startMeter();
  $('statusLine').textContent = `Mic ready (${state.sampleRate} Hz raw PCM, DSP off)`;
}

// Fast lightweight live autocorrelation pitch detector for real-time visual dot
function detectLivePitch(buf, sr) {
  let rms = 0;
  for (let i = 0; i < buf.length; i++) rms += buf[i] * buf[i];
  rms = Math.sqrt(rms / buf.length);
  if (rms < 0.015) return 0;
  const minLag = Math.floor(sr / 450);
  const maxLag = Math.min(Math.floor(buf.length / 2), Math.floor(sr / 70));
  let bestLag = -1, bestCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag += 2) {
    let sum = 0, e1 = 0, e2 = 0;
    for (let i = 0; i < maxLag; i += 2) {
      const a = buf[i], b = buf[i + lag];
      sum += a * b; e1 += a * a; e2 += b * b;
    }
    const c = sum / (Math.sqrt(e1 * e2) + 1e-9);
    if (c > bestCorr) { bestCorr = c; bestLag = lag; }
  }
  return (bestCorr > 0.65 && bestLag > 0) ? (sr / bestLag) : 0;
}

function startMeter() {
  if (state.meterRaf) cancelAnimationFrame(state.meterRaf);
  const buf = new Float32Array(state.analyser.fftSize);
  let lastPitchMs = 0;
  const tick = () => {
    state.analyser.getFloatTimeDomainData(buf);
    let peak = 0;
    for (let i = 0; i < buf.length; i++) { const a = Math.abs(buf[i]); if (a > peak) peak = a; }
    const db = peak > 1e-6 ? 20 * Math.log10(peak) : -96;
    $('meterFill').style.width = `${Math.max(0, Math.min(100, ((db + 60) / 60) * 100))}%`;
    $('dbLabel').textContent = db > -95 ? `${db.toFixed(1)} dB` : '-∞ dB';
    $('clipWarn').style.display = (peak >= 0.96 || (state.phase === 'recording' && state.peakAbs >= 0.96)) ? 'inline' : 'none';

    const now = performance.now();
    if ($('livePitchChk').checked && now - lastPitchMs > 45) {
      lastPitchMs = now;
      const hz = detectLivePitch(buf, state.sampleRate);
      $('livePitchLbl').textContent = hz > 0 ? `Live Mic F0: ${hz.toFixed(0)} Hz (×2=${(hz*2).toFixed(0)})` : 'Live Mic F0: -- Hz';
      if (state.phase === 'recording' && hz > 0) {
        const t = (now - state.recStartPerf) / 1000;
        state.livePitchTrail.push({ t, hz: hz * 2.0 });
      }
    }
    if (state.phase === 'recording') {
      const elapsed = (now - state.recStartPerf) / 1000;
      const refDur = state.refFeat?.dur_s || 0;
      $('recTimer').textContent = `${elapsed.toFixed(2)} s / ${refDur.toFixed(2)} s`;
      state.playheadT = elapsed;
      drawCanvas();
    }
    state.meterRaf = requestAnimationFrame(tick);
  };
  tick();
}

function playBeep(freq, durSec, gainVal = 0.25) {
  const osc = state.ctx.createOscillator();
  const g = state.ctx.createGain();
  osc.type = 'triangle';
  osc.frequency.value = freq;
  g.gain.setValueAtTime(gainVal, state.ctx.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, state.ctx.currentTime + durSec);
  osc.connect(g); g.connect(state.ctx.destination);
  osc.start(); osc.stop(state.ctx.currentTime + durSec);
}

function encodeWav16Mono(chunks, sampleRate) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const buf = new ArrayBuffer(44 + total * 2);
  const view = new DataView(buf);
  const ws = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  ws(0, 'RIFF'); view.setUint32(4, 36 + total * 2, true); ws(8, 'WAVE');
  ws(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ws(36, 'data'); view.setUint32(40, total * 2, true);
  let off = 44;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++) {
      const s = Math.max(-1, Math.min(1, c[i]));
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

// =============================================================================
// Data Loading & UI Rendering
// =============================================================================

async function loadState(jumpEmpty = true) {
  const r = await fetch(`/api/state?char=${encodeURIComponent(state.curChar)}`);
  const d = await r.json();
  state.characters = d.characters;
  state.curChar = d.cur_char;
  state.clips = d.clips;
  state.takes = d.takes;
  $('outDirLabel').textContent = d.out_dir;
  renderCharPills();
  applyFilter();
  if (jumpEmpty || !state.curStem || !state.filteredClips.some(c => c.stem === state.curStem)) {
    const firstEmpty = state.filteredClips.find(c => !state.takes[`${state.curChar}/${c.stem}`]);
    const target = firstEmpty || state.filteredClips[0];
    if (target) await selectClip(target.stem);
  } else {
    renderHeaderAndGrid();
  }
}

function renderCharPills() {
  const counts = {};
  let totalCnt = 0, totalDur = 0;
  for (const [k, v] of Object.entries(state.takes)) {
    const ch = k.split('/')[0];
    counts[ch] = (counts[ch] || 0) + 1;
    totalCnt += 1;
    totalDur += v.duration_s || 0;
  }
  $('charDone').textContent = counts[state.curChar] || 0;
  $('totalDone').textContent = totalCnt;
  $('totalDur').textContent = fmtDur(totalDur);

  $('charPills').innerHTML = state.characters.map(c => {
    const cnt = counts[c.name] || 0;
    const cls = c.name === state.curChar ? 'pill active' : 'pill';
    const gIcon = c.gender === 'female' ? '♀' : '♂';
    return `<button class="${cls}" onclick="switchChar('${c.name}')">${gIcon} ${c.name} <span class="cnt">${cnt}/${c.num_curated}</span></button>`;
  }).join('');
}

async function switchChar(name) {
  if (state.phase !== 'idle') return;
  stopActivePlayback();
  state.curChar = name;
  state.curStem = null;
  await loadState(true);
}

function applyFilter() {
  const curOnly = $('curatedOnly').checked;
  const q = $('searchBox').value.trim().toLowerCase();
  state.filteredClips = state.clips.filter(c => {
    if (curOnly && !c.curated) return false;
    if (q && !c.text.toLowerCase().includes(q) && !c.stem.includes(q)) return false;
    return true;
  });
  renderHeaderAndGrid();
}

function renderHeaderAndGrid() {
  renderCharPills();
  const grid = $('grid');
  grid.innerHTML = state.filteredClips.map((c, idx) => {
    const tk = `${state.curChar}/${c.stem}`;
    const take = state.takes[tk];
    const cls = ['cell'];
    if (take) cls.push('done');
    if (c.stem === state.curStem) cls.push('active');
    const sub = take ? `${Math.round((take.env_corr || 0)*100)}%` : `${c.duration}s`;
    return `<div class="${cls.join(' ')}" onclick="selectClip('${c.stem}')" title="${c.stem}: ${c.text}">#${idx+1}<span class="sub">${sub}</span></div>`;
  }).join('');
}

async function selectClip(stem) {
  if (state.phase !== 'idle') return;
  stopActivePlayback();
  state.curStem = stem;
  state.livePitchTrail = [];
  const clip = state.clips.find(c => c.stem === stem);
  if (!clip) return;

  const idxInFilt = state.filteredClips.findIndex(c => c.stem === stem) + 1;
  $('clipTitle').textContent = `${state.curChar} #${idxInFilt || clip.idx} / ${state.filteredClips.length}`;
  $('clipMeta').textContent = `${clip.stem}.wav · ${clip.duration.toFixed(2)}s`;
  $('promptText').textContent = clip.text;
  $('refSpkLbl').textContent = state.curChar;
  $('recTimer').textContent = `0.00 s / ${clip.duration.toFixed(2)} s`;

  const refUrl = `/ref/${encodeURIComponent(state.curChar)}/${encodeURIComponent(stem)}.wav`;
  $('refPlayer').src = refUrl;

  // Fetch acoustic features (target + existing user take if present)
  const r = await fetch(`/api/clip_detail?char=${encodeURIComponent(state.curChar)}&stem=${encodeURIComponent(stem)}`);
  const d = await r.json();
  state.refFeat = d.ref_feat;
  state.usrFeat = d.usr_feat;
  if (d.take_meta) state.takes[`${state.curChar}/${stem}`] = d.take_meta;
  $('clipMeta').textContent = `${clip.stem}.wav · ${clip.duration.toFixed(2)}s · Ref F0 med ${d.ref_feat.f0_med_hz} Hz`;

  // Decode audio buffers for zero-latency WebAudio sync & stereo-split playback
  await ensureAudioCtx();
  const refArr = await (await fetch(refUrl)).arrayBuffer();
  state.refAudioBuf = await state.ctx.decodeAudioData(refArr);
  state.usrAudioBuf = null;

  updateTakeUI();
  renderHeaderAndGrid();
  drawCanvas();
}

async function ensureUserAudioBuf() {
  const tk = `${state.curChar}/${state.curStem}`;
  const take = state.takes[tk];
  if (!take) return null;
  if (state.usrAudioBuf && state.usrAudioBuf._mtime === take.mtime) return state.usrAudioBuf;
  await ensureAudioCtx();
  const url = `/take/${encodeURIComponent(state.curChar)}/${encodeURIComponent(state.curStem)}.wav?t=${take.mtime}`;
  const arr = await (await fetch(url)).arrayBuffer();
  const ab = await state.ctx.decodeAudioData(arr);
  ab._mtime = take.mtime;
  state.usrAudioBuf = ab;
  return ab;
}

function updateTakeUI() {
  const tk = `${state.curChar}/${state.curStem}`;
  const take = state.takes[tk];
  const badge = $('takeBadge');
  const up = $('usrPlayer');

  if (state.phase === 'recording') {
    badge.className = 'badge rec'; badge.textContent = '● RECORDING';
  } else if (state.phase === 'countdown') {
    badge.className = 'badge warn'; badge.textContent = '⏳ COUNT-IN';
  } else if (state.phase === 'listen') {
    badge.className = 'badge warn'; badge.textContent = '👂 LISTEN TO TARGET...';
  } else if (take) {
    badge.className = 'badge done';
    badge.textContent = `Saved · ${take.duration_s.toFixed(2)}s · peak ${take.peak_db.toFixed(1)} dB`;
  } else {
    badge.className = 'badge'; badge.textContent = 'Not recorded';
  }

  if (take) {
    const url = `/take/${encodeURIComponent(state.curChar)}/${encodeURIComponent(state.curStem)}.wav?t=${take.mtime}`;
    if (up.getAttribute('data-url') !== url) { up.setAttribute('data-url', url); up.src = url; }
    $('btnPlay').disabled = false;
    $('btnSplit').disabled = false;
    $('btnMix').disabled = false;
    $('btnDel').disabled = false;

    const ec = Math.round((take.env_corr || 0) * 100);
    const ecCls = ec >= 70 ? 'good' : (ec >= 45 ? 'mid' : 'bad');
    const fc = Math.round((take.f0_corr || 0) * 100);
    const fcCls = fc >= 60 ? 'good' : (fc >= 30 ? 'mid' : 'bad');
    const dr = take.speech_dur_ratio || 1.0;
    const drCls = (dr >= 0.88 && dr <= 1.12) ? 'good' : ((dr >= 0.78 && dr <= 1.25) ? 'mid' : 'bad');
    const off = take.est_offset_ms || 0;
    $('syncKpis').innerHTML = `
      <div class="kpi ${ecCls}">Timing / Envelope Sync: <b>${ec}%</b></div>
      <div class="kpi ${drCls}">Speed Ratio (You/Tgt): <b>${dr.toFixed(2)}×</b></div>
      <div class="kpi ${fcCls}">Pitch Contour Corr: <b>${fc}%</b></div>
      <div class="kpi">Detected Start Lag: <b>${off >= 0 ? '+' : ''}${off.toFixed(0)} ms</b></div>
      <div class="kpi">RMS / Peak: <b>${(take.rms_db||-96).toFixed(1)} / ${(take.peak_db||-96).toFixed(1)} dB</b></div>
    `;
  } else {
    up.removeAttribute('src'); up.removeAttribute('data-url'); up.load();
    $('btnPlay').disabled = true;
    $('btnSplit').disabled = true;
    $('btnMix').disabled = true;
    $('btnDel').disabled = true;
    $('syncKpis').innerHTML = '';
  }
}

// =============================================================================
// Dual-Overlay Sync Canvas (Waveform Envelope + F0 Pitch + Playhead)
// =============================================================================

function drawCanvas() {
  const cvs = $('syncCanvas');
  const ctx = cvs.getContext('2d');
  const W = cvs.width, H = cvs.height;
  ctx.clearRect(0, 0, W, H);
  if (!state.refFeat) return;

  const rf = state.refFeat;
  const uf = state.usrFeat;
  const tk = `${state.curChar}/${state.curStem}`;
  const take = state.takes[tk];
  const lagSec = ($('alignOverlay').checked && take) ? (take.est_offset_ms || 0) / 1000.0 : 0.0;

  const dur = Math.max(rf.dur_s, 1.5);
  const padL = 44, padR = 14, topY = 12, midY = 128, botY = H - 22;
  const xOf = (t) => padL + (t / dur) * (W - padL - padR);
  // Top panel (y=topY..midY-6): F0 Pitch (120..560 Hz)
  const fMin = 110, fMax = 560;
  const yF0 = (hz) => (midY - 8) - ((Math.max(fMin, Math.min(fMax, hz)) - fMin) / (fMax - fMin)) * (midY - 8 - topY);
  // Bottom panel (y=midY+6..botY): Waveform Envelopes (0..1.1)
  const yEnv = (v) => botY - Math.max(0, Math.min(1.15, v)) / 1.15 * (botY - midY - 10);

  // Grid & labels
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.lineWidth = 1;
  ctx.font = '10px monospace';
  for (const hz of [150, 250, 350, 450, 550]) {
    const y = yF0(hz);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(hz + 'Hz', 4, y + 3);
  }
  ctx.strokeStyle = 'rgba(148,163,184,0.35)';
  ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(W - padR, midY); ctx.stroke();
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('ENV', 10, (midY + botY) / 2);

  for (let t = 0; t <= dur; t += 0.5) {
    const x = xOf(t);
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.beginPath(); ctx.moveTo(x, topY); ctx.lineTo(x, botY); ctx.stroke();
    if (Math.abs(t - Math.round(t)) < 1e-3 || dur < 3.5) {
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(t.toFixed(1) + 's', x - 10, H - 6);
    }
  }

  const hopS = (rf.hop_ms || 20) / 1000.0;

  // 1. Target Waveform Envelope (cyan fill)
  ctx.fillStyle = 'rgba(56,189,248,0.22)';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(xOf(0), yEnv(0));
  for (let i = 0; i < rf.env.length; i++) {
    ctx.lineTo(xOf(i * hopS), yEnv(rf.env[i]));
  }
  ctx.lineTo(xOf((rf.env.length - 1) * hopS), yEnv(0));
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // 2. User Recorded Waveform Envelope (orange overlay, lag-aligned!)
  if (uf && uf.env && uf.env.length > 1) {
    ctx.fillStyle = 'rgba(251,146,60,0.20)';
    ctx.strokeStyle = '#fb923c';
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < uf.env.length; i++) {
      const t = i * hopS - lagSec;
      if (t < 0 || t > dur) continue;
      const x = xOf(t), y = yEnv(uf.env[i]);
      if (!started) { ctx.moveTo(x, yEnv(0)); ctx.lineTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    if (started) { ctx.stroke(); }
  }

  // 3. Target F0 Pitch Contour (pink)
  ctx.strokeStyle = '#f472b6';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  let pen = false;
  for (let i = 0; i < rf.f0.length; i++) {
    const hz = rf.f0[i];
    if (hz > 40) {
      const x = xOf(i * hopS), y = yF0(hz);
      if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
    } else pen = false;
  }
  ctx.stroke();

  // 4. User F0 Contour shifted to Target Median (yellow)
  if (uf && uf.f0 && uf.f0.length > 1 && uf.f0_med_hz > 40 && rf.f0_med_hz > 40) {
    const ratio = rf.f0_med_hz / uf.f0_med_hz;
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    pen = false;
    for (let i = 0; i < uf.f0.length; i++) {
      const t = i * hopS - lagSec;
      const hz = uf.f0[i];
      if (hz > 40 && t >= 0 && t <= dur) {
        const x = xOf(t), y = yF0(hz * ratio);
        if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
      } else pen = false;
    }
    ctx.stroke();
  }

  // 5. Live mic pitch trail while recording!
  if (state.phase === 'recording' && state.livePitchTrail.length > 0) {
    ctx.fillStyle = '#fde047';
    for (const pt of state.livePitchTrail) {
      if (pt.t >= 0 && pt.t <= dur) {
        ctx.beginPath();
        ctx.arc(xOf(pt.t), yF0(pt.hz), 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // 6. Sweeping Playhead Cursor!
  if (state.playheadT >= 0 && state.playheadT <= dur + 0.05) {
    const px = xOf(Math.min(state.playheadT, dur));
    ctx.strokeStyle = state.phase === 'recording' ? '#f43f5e' : '#34d399';
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(px, topY); ctx.lineTo(px, botY); ctx.stroke();
  }
}

// =============================================================================
// Playback Modes: Reference, Loop, Stereo Split (L=Target, R=Me), Double-Track
// =============================================================================

async function playRef(loop = false) {
  if (!state.refAudioBuf) return;
  stopActivePlayback();
  await ensureAudioCtx();
  const rate = parseFloat($('refRate').value) || 1.0;
  const vol = parseFloat($('refVol').value) || 0.7;
  const src = state.ctx.createBufferSource();
  src.buffer = state.refAudioBuf;
  src.playbackRate.value = rate;
  src.loop = loop;
  const g = state.ctx.createGain();
  g.gain.value = vol;
  src.connect(g); g.connect(state.ctx.destination);
  const startCtx = state.ctx.currentTime;
  src.start(startCtx);
  state.activeSources.push(src);
  state.loopingRef = loop;
  if (loop) $('btnLoopRef').textContent = '⏹ Stop Loop (L)';

  const dur = state.refAudioBuf.duration;
  const anim = () => {
    if (!state.activeSources.includes(src)) return;
    const t = ((state.ctx.currentTime - startCtx) * rate);
    state.playheadT = loop ? (t % dur) : t;
    drawCanvas();
    if (loop || t <= dur) state.playheadRaf = requestAnimationFrame(anim);
    else { state.playheadT = -1; drawCanvas(); }
  };
  anim();
  src.onended = () => {
    if (!loop) { state.playheadT = -1; drawCanvas(); }
  };
}

async function playSyncedPair(stereoSplit = true) {
  if (!state.refAudioBuf) return;
  const uBuf = await ensureUserAudioBuf();
  if (!uBuf) return;
  stopActivePlayback();
  await ensureAudioCtx();
  const tk = `${state.curChar}/${state.curStem}`;
  const take = state.takes[tk];
  const lagSec = ($('alignOverlay').checked && take) ? (take.est_offset_ms || 0) / 1000.0 : 0.0;
  const refVol = parseFloat($('refVol').value) || 0.7;

  const sRef = state.ctx.createBufferSource();
  sRef.buffer = state.refAudioBuf;
  const gRef = state.ctx.createGain();
  gRef.gain.value = refVol;

  const sUsr = state.ctx.createBufferSource();
  sUsr.buffer = uBuf;
  const gUsr = state.ctx.createGain();
  gUsr.gain.value = 0.95;

  if (stereoSplit && state.ctx.createStereoPanner) {
    const pL = state.ctx.createStereoPanner(); pL.pan.value = -0.92;
    const pR = state.ctx.createStereoPanner(); pR.pan.value = 0.92;
    sRef.connect(gRef); gRef.connect(pL); pL.connect(state.ctx.destination);
    sUsr.connect(gUsr); gUsr.connect(pR); pR.connect(state.ctx.destination);
  } else {
    sRef.connect(gRef); gRef.connect(state.ctx.destination);
    sUsr.connect(gUsr); gUsr.connect(state.ctx.destination);
  }

  const t0 = state.ctx.currentTime + 0.04;
  // Positive lagSec means user started AFTER ref -> skip lagSec into user buffer!
  if (lagSec >= 0) {
    sRef.start(t0, 0);
    sUsr.start(t0, Math.min(lagSec, Math.max(0, uBuf.duration - 0.1)));
  } else {
    sRef.start(t0, 0);
    sUsr.start(t0 + (-lagSec), 0);
  }
  state.activeSources.push(sRef, sUsr);
  $('statusLine').textContent = stereoSplit
    ? `Playing Stereo Split: LEFT = ${state.curChar}, RIGHT = You (aligned by ${Math.round(lagSec*1000)} ms)`
    : `Playing Double-Track Mix: ${state.curChar} + You stacked (aligned by ${Math.round(lagSec*1000)} ms)`;

  const dur = state.refAudioBuf.duration;
  const anim = () => {
    if (!state.activeSources.includes(sRef)) return;
    const t = state.ctx.currentTime - t0;
    state.playheadT = Math.max(0, t);
    drawCanvas();
    if (t <= dur + 0.2) state.playheadRaf = requestAnimationFrame(anim);
    else { state.playheadT = -1; drawCanvas(); }
  };
  anim();
}

// =============================================================================
// 3-2-1 Count-In & Sync Recording Flow
// =============================================================================

async function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function runCountdown(beatMs) {
  if (beatMs <= 0) return true;
  state.phase = 'countdown';
  updateTakeUI();
  const ov = $('countdownOverlay');
  ov.classList.add('show');
  for (const [lbl, freq] of [['3', 660], ['2', 660], ['1', 880]]) {
    if (state.phase !== 'countdown') { ov.classList.remove('show'); return false; }
    ov.textContent = lbl;
    playBeep(freq, 0.075, 0.20);
    await sleep(beatMs);
  }
  ov.textContent = 'GO!';
  setTimeout(() => ov.classList.remove('show'), 150);
  return state.phase === 'countdown';
}

function connectRefOutput(src, vol) {
  const g = state.ctx.createGain();
  g.gain.value = vol;
  const panVal = parseFloat($('refPan')?.value || '0') || 0;
  if (Math.abs(panVal) > 0.01 && state.ctx.createStereoPanner) {
    const pan = state.ctx.createStereoPanner();
    pan.pan.value = panVal;
    src.connect(g); g.connect(pan); pan.connect(state.ctx.destination);
  } else {
    src.connect(g); g.connect(state.ctx.destination);
  }
}

async function startOrStopRecording() {
  if (state.phase === 'listen' || state.phase === 'countdown') {
    // Cancel pending sequence cleanly
    state.phase = 'idle';
    $('countdownOverlay').classList.remove('show');
    stopActivePlayback();
    $('btnRec').classList.remove('recording');
    $('btnRec').textContent = '● Record Sync (Space)';
    $('statusLine').textContent = 'Cancelled.';
    updateTakeUI();
    return;
  }

  if (state.phase === 'recording') {
    await finishRecording();
    return;
  }

  // Start new recording flow!
  if (!state.stream) {
    const savedId = localStorage.getItem('sync_mic_id') || null;
    try { await initMic(savedId); } catch { await initMic(null); }
  }
  await ensureAudioCtx();
  stopActivePlayback();
  $('refPlayer').pause();
  $('usrPlayer').pause();

  const mode = $('syncMode').value;
  const beatMs = parseInt($('countInMs').value, 10) || 0;
  const isSimultaneous = (mode === 'shadow_sim' || mode === 'preview_then_shadow' || mode === 'shadow_instant');
  const needsPreview = (mode === 'listen_then_rec' || mode === 'preview_then_shadow');
  const needsCountIn = (mode !== 'manual' && mode !== 'shadow_instant' && beatMs > 0);
  $('btnRec').classList.add('recording');
  $('btnRec').textContent = '■ Stop / Cancel (Space)';

  // Optional Preview pass before count-in (Mode 2 & Mode 4)
  if (needsPreview && state.refAudioBuf) {
    state.phase = 'listen';
    updateTakeUI();
    $('statusLine').textContent = mode === 'preview_then_shadow'
      ? `Previewing ${state.curChar} once — after 3-2-1 she plays AGAIN while you speak together!`
      : `Listen carefully to ${state.curChar} first, then speak right on GO!`;
    await new Promise((resolve) => {
      const src = state.ctx.createBufferSource();
      src.buffer = state.refAudioBuf;
      connectRefOutput(src, parseFloat($('refVol').value) || 0.65);
      const tStart = state.ctx.currentTime;
      src.start(tStart);
      state.activeSources.push(src);
      const dur = state.refAudioBuf.duration;
      const anim = () => {
        if (state.phase !== 'listen') { resolve(); return; }
        state.playheadT = state.ctx.currentTime - tStart;
        drawCanvas();
        if (state.playheadT <= dur) state.playheadRaf = requestAnimationFrame(anim);
      };
      anim();
      src.onended = () => { state.playheadT = -1; drawCanvas(); resolve(); };
    });
    if (state.phase !== 'listen') return;
    await sleep(160);
  }

  // Count-in (silent on GO so zero beep enters mic!)
  if (needsCountIn) {
    const ok = await runCountdown(beatMs);
    if (!ok) return;
  }

  // Begin actual PCM capture!
  state.chunks = [];
  state.peakAbs = 0;
  state.livePitchTrail = [];
  state.recStartPerf = performance.now();
  state.phase = 'recording';
  $('btnRec').textContent = '■ Stop & Save (Space)';
  updateTakeUI();

  // Simultaneous Shadow modes -> play Target reference in ears RIGHT NOW while recording!
  if (isSimultaneous && state.refAudioBuf) {
    const src = state.ctx.createBufferSource();
    src.buffer = state.refAudioBuf;
    connectRefOutput(src, parseFloat($('refVol').value) || 0.65);
    src.start(state.ctx.currentTime);
    state.activeSources.push(src);
    $('statusLine').textContent = `🎧 Simultaneous Shadowing ${state.curChar} — listen & speak together!`;
  } else {
    $('statusLine').textContent = `Recording ${state.curChar}/${state.curStem} — follow the sweeping cursor!`;
  }

  // Optional auto-stop generously after reference clip duration (+1.0s for natural shadowing lag)
  if (state.autoStopTimer) clearTimeout(state.autoStopTimer);
  if (mode !== 'manual' && $('autoStop').checked && state.refFeat?.dur_s) {
    const stopMs = Math.round((state.refFeat.dur_s + 1.00) * 1000);
    state.autoStopTimer = setTimeout(() => {
      if (state.phase === 'recording') finishRecording();
    }, stopMs);
  }
}

async function finishRecording() {
  if (state.autoStopTimer) { clearTimeout(state.autoStopTimer); state.autoStopTimer = null; }
  state.phase = 'idle';
  stopActivePlayback();
  $('btnRec').classList.remove('recording');
  $('btnRec').textContent = '● Record Sync (Space)';

  const blob = encodeWav16Mono(state.chunks, state.sampleRate);
  $('statusLine').textContent = 'Analyzing sync & saving WAV...';
  const mode = $('syncMode').value;
  const r = await fetch(
    `/api/save/${encodeURIComponent(state.curChar)}/${encodeURIComponent(state.curStem)}?mode=${encodeURIComponent(mode)}`,
    { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: blob }
  );
  if (!r.ok) {
    $('statusLine').textContent = `Save error: ${await r.text()}`;
    updateTakeUI();
    return;
  }
  const d = await r.json();
  state.takes[`${state.curChar}/${state.curStem}`] = d.meta;
  state.usrFeat = d.usr_feat;
  state.usrAudioBuf = null;
  const ec = Math.round((d.meta.env_corr || 0) * 100);
  const clipWarn = d.meta.peak_db > -0.5 ? ' ⚠ CLIPPING — lower mic gain!' : '';
  $('statusLine').textContent = `Saved ${state.curChar}/${state.curStem}.wav — Timing Sync ${ec}%, Speed ${(d.meta.speech_dur_ratio||1).toFixed(2)}×, Lag ${Math.round(d.meta.est_offset_ms||0)} ms! Press [B] for Stereo Split check.${clipWarn}`;
  updateTakeUI();
  renderHeaderAndGrid();
  drawCanvas();
}

async function deleteTake() {
  if (state.phase !== 'idle') return;
  const tk = `${state.curChar}/${state.curStem}`;
  if (!state.takes[tk]) return;
  const r = await fetch(`/api/delete/${encodeURIComponent(state.curChar)}/${encodeURIComponent(state.curStem)}`, { method: 'DELETE' });
  if (r.ok) {
    delete state.takes[tk];
    state.usrFeat = null;
    state.usrAudioBuf = null;
    $('statusLine').textContent = `Deleted ${tk}.wav (backup archived in .history/)`;
    updateTakeUI();
    renderHeaderAndGrid();
    drawCanvas();
  }
}

function goDelta(d) {
  if (state.phase !== 'idle' || !state.filteredClips.length) return;
  const i = state.filteredClips.findIndex(c => c.stem === state.curStem);
  const ni = Math.max(0, Math.min(state.filteredClips.length - 1, (i < 0 ? 0 : i) + d));
  selectClip(state.filteredClips[ni].stem);
}

function goNextEmpty() {
  if (state.phase !== 'idle' || !state.filteredClips.length) return;
  const i = state.filteredClips.findIndex(c => c.stem === state.curStem);
  const after = state.filteredClips.slice(i + 1).find(c => !state.takes[`${state.curChar}/${c.stem}`]);
  const any = after || state.filteredClips.find(c => !state.takes[`${state.curChar}/${c.stem}`]);
  if (any) selectClip(any.stem);
  else $('statusLine').textContent = `All ${state.filteredClips.length} shown ${state.curChar} clips recorded!`;
}

// Event wiring
$('btnInitMic').onclick = () => initMic($('micSelect').value || null).catch(e => $('statusLine').textContent = String(e));
$('micSelect').onchange = () => initMic($('micSelect').value).catch(e => $('statusLine').textContent = String(e));
$('refVol').oninput = () => {
  $('refVolLbl').textContent = Math.round(parseFloat($('refVol').value) * 100) + '%';
  localStorage.setItem('sync_ref_vol', $('refVol').value);
};
$('syncMode').onchange = () => localStorage.setItem('sync_mode', $('syncMode').value);
$('refPan').onchange = () => localStorage.setItem('sync_ref_pan', $('refPan').value);
$('countInMs').onchange = () => localStorage.setItem('sync_count_ms', $('countInMs').value);
// Restore user preferences
if (localStorage.getItem('sync_mode')) $('syncMode').value = localStorage.getItem('sync_mode');
if (localStorage.getItem('sync_ref_pan')) $('refPan').value = localStorage.getItem('sync_ref_pan');
if (localStorage.getItem('sync_count_ms')) $('countInMs').value = localStorage.getItem('sync_count_ms');
if (localStorage.getItem('sync_ref_vol')) {
  $('refVol').value = localStorage.getItem('sync_ref_vol');
  $('refVolLbl').textContent = Math.round(parseFloat($('refVol').value) * 100) + '%';
}
$('curatedOnly').onchange = applyFilter;
$('alignOverlay').onchange = drawCanvas;
$('searchBox').oninput = applyFilter;
$('btnRec').onclick = () => startOrStopRecording().catch(e => $('statusLine').textContent = String(e));
$('btnRef').onclick = () => playRef(false).catch(e => $('statusLine').textContent = String(e));
$('btnLoopRef').onclick = () => { if (state.loopingRef) stopActivePlayback(); else playRef(true); };
$('btnPlay').onclick = () => { const p = $('usrPlayer'); if (p.src) { p.currentTime = 0; p.play(); } };
$('btnSplit').onclick = () => playSyncedPair(true).catch(e => $('statusLine').textContent = String(e));
$('btnMix').onclick = () => playSyncedPair(false).catch(e => $('statusLine').textContent = String(e));
$('btnPrev').onclick = () => goDelta(-1);
$('btnNext').onclick = () => goDelta(1);
$('btnNextMissing').onclick = goNextEmpty;
$('btnDel').onclick = deleteTake;

window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' && e.target.type === 'text')) return;
  if (e.target && (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT')) {
    if (e.code === 'Space') e.target.blur();
    else return;
  }
  if (e.code === 'Space') { e.preventDefault(); startOrStopRecording().catch(err => $('statusLine').textContent = String(err)); }
  else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); playRef(false); }
  else if (e.key === 'l' || e.key === 'L') { e.preventDefault(); if (state.loopingRef) stopActivePlayback(); else playRef(true); }
  else if (e.key === 'p' || e.key === 'P') { e.preventDefault(); $('btnPlay').click(); }
  else if (e.key === 'b' || e.key === 'B') { e.preventDefault(); playSyncedPair(true); }
  else if (e.key === 'm' || e.key === 'M') { e.preventDefault(); playSyncedPair(false); }
  else if (e.code === 'ArrowRight' || e.code === 'Enter') { e.preventDefault(); goDelta(1); }
  else if (e.code === 'ArrowLeft') { e.preventDefault(); goDelta(-1); }
  else if (e.key === 'n' || e.key === 'N') { e.preventDefault(); goNextEmpty(); }
  else if (e.code === 'Escape') { stopActivePlayback(); }
});

loadState(true);
</script>
</body>
</html>
"""


# =============================================================================
# HTTP Server
# =============================================================================


def make_handler(store: SyncRecorderStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            p = u.path

            if p in ("/", "/index.html"):
                self._send(HTTPStatus.OK, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if p == "/api/state":
                req_char = qs.get("char", ["Nahida"])[0]
                if req_char not in store.clips_by_char:
                    req_char = store.characters[0]["name"]
                self._send_json({
                    "characters": store.characters,
                    "cur_char": req_char,
                    "clips": store.clips_by_char[req_char],
                    "takes": store.takes_meta,
                    "out_dir": str(store.out_dir),
                })
                return
            if p == "/api/clip_detail":
                char = qs.get("char", ["Nahida"])[0]
                stem = qs.get("stem", [""])[0]
                if (char, stem) not in store.clip_lookup:
                    self._send(HTTPStatus.NOT_FOUND, b"Clip not found", "text/plain")
                    return
                rf = store.get_ref_features(char, stem)
                tk = f"{char}/{stem}"
                take_meta = store.takes_meta.get(tk)
                uf = None
                if take_meta is not None and (store.out_dir / char / f"{stem}.wav").is_file():
                    uf = store.get_user_features(char, stem)
                self._send_json({"ref_feat": rf, "usr_feat": uf, "take_meta": take_meta})
                return
            if p.startswith("/ref/") and p.endswith(".wav"):
                parts = p[len("/ref/") : -len(".wav")].split("/", 1)
                if len(parts) == 2 and (parts[0], parts[1]) in store.clip_lookup:
                    wp = Path(store.clip_lookup[(parts[0], parts[1])]["abs_path"])
                    self._send(HTTPStatus.OK, wp.read_bytes(), "audio/wav")
                    return
            if p.startswith("/take/") and p.endswith(".wav"):
                parts = p[len("/take/") : -len(".wav")].split("/", 1)
                if len(parts) == 2 and (parts[0], parts[1]) in store.clip_lookup:
                    wp = store.out_dir / parts[0] / f"{parts[1]}.wav"
                    if wp.is_file():
                        self._send(HTTPStatus.OK, wp.read_bytes(), "audio/wav")
                        return
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

        def do_POST(self) -> None:
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            p = u.path
            if p.startswith("/api/save/"):
                parts = p[len("/api/save/") :].split("/", 1)
                if len(parts) != 2 or (parts[0], parts[1]) not in store.clip_lookup:
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid character/stem", "text/plain")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length < 44 or length > 60_000_000:
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid WAV size", "text/plain")
                    return
                data = self.rfile.read(length)
                if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                    self._send(HTTPStatus.BAD_REQUEST, b"Not a valid WAV file", "text/plain")
                    return
                with wave.open(io.BytesIO(data), "rb") as wf:
                    if wf.getnframes() <= 0:
                        self._send(HTTPStatus.BAD_REQUEST, b"Empty WAV", "text/plain")
                        return
                mode = qs.get("mode", ["shadow"])[0]
                res = store.save_take(parts[0], parts[1], data, sync_mode=mode)
                self._send_json(res)
                return
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

        def do_DELETE(self) -> None:
            p = urlparse(self.path).path
            if p.startswith("/api/delete/"):
                parts = p[len("/api/delete/") :].split("/", 1)
                if len(parts) == 2 and (parts[0], parts[1]) in store.clip_lookup:
                    store.delete_take(parts[0], parts[1])
                    self._send_json({"ok": True})
                    return
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Genshin Parallel Sync & Shadowing Studio Recorder")
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8773)
    args = ap.parse_args()

    store = SyncRecorderStore(args.manifest, args.out_dir)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    total_cur = sum(c["num_curated"] for c in store.characters)
    print(
        f"[SyncRecorder] Listening on http://{args.host}:{args.port} "
        f"({len(store.characters)} characters, {total_cur} curated clips -> {args.out_dir})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
