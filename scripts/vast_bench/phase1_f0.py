"""Phase 1: Exhaustive F0 Extractor Benchmark (9 permissive extractors).

Evaluates SwiftF0, TorchFCPE (GPU/CPU), TorchCREPE (tiny/full), PyWORLD Harvest,
PyWORLD DIO+StoneMask, Librosa pYIN, and Voicepaw2 Unbiased YIN on:
- Synthetic exact-GT deep male voices (68-155 Hz, male formants, vocal fry, 20dB/12dB noise)
- 80 real Genshin JA clips (40 unseen deep males + 40 cute females)
- Clean vs 20dB home-mic noise+reverb stability
- Cross-extractor consensus octave-error detection
- 200ms streaming chunk drift + exact CPU/GPU latency
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyworld
import soundfile as sf
import torch
import torch.nn.functional as F
import torchcrepe
import torchfcpe
from scipy.signal import butter, lfilter

from voicepaw2.config import AudioConfig
from voicepaw2.dsp import InstrumentFeatureExtractor, SwiftF0Extractor

from .common import (
    HOP,
    SR,
    add_mic_noise_reverb,
    free_gpu,
    hf_push_file,
    resample_audio,
    setup_logging,
)

logger = logging.getLogger("vast_bench.phase1")

FMIN = 55.0
FMAX = 1000.0

ALL_F0_METHODS = [
    "swiftf0",
    "torchfcpe_gpu",
    "torchfcpe_cpu",
    "torchcrepe_tiny",
    "torchcrepe_full",
    "pyworld_harvest",
    "pyworld_dio",
    "librosa_pyin",
    "voicepaw_yin",
]


def synth_deep_male_clip(
    seed: int, dur: float = 3.0, vocal_fry: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_samples = int(dur * SR)
    n_frames = n_samples // HOP
    t_frames = np.arange(n_frames, dtype=np.float32) * HOP / SR

    base_f0 = rng.uniform(70.0, 132.0)
    mod_hz = rng.uniform(0.4, 1.4)
    depth = rng.uniform(0.10, 0.25)
    f0_gt = base_f0 * np.exp(
        depth * np.sin(2 * np.pi * mod_hz * t_frames + rng.uniform(0, 6.28))
        + 0.06 * np.sin(2 * np.pi * 2.7 * t_frames)
    )
    uv_gt = np.ones(n_frames, dtype=np.float32)
    for pause_start in (0.0, 0.95, 1.95, 2.75):
        s_i = int(pause_start * SR / HOP)
        e_i = min(n_frames, s_i + int(rng.uniform(0.12, 0.25) * SR / HOP))
        uv_gt[s_i:e_i] = 0.0
    f0_gt = np.where(uv_gt > 0.5, f0_gt, 0.0).astype(np.float32)

    f0_s = np.interp(
        np.arange(n_samples, dtype=np.float32),
        np.arange(n_frames, dtype=np.float32) * HOP + HOP * 0.5,
        np.where(f0_gt > 0, f0_gt, base_f0),
    )
    uv_s = np.interp(
        np.arange(n_samples, dtype=np.float32),
        np.arange(n_frames, dtype=np.float32) * HOP + HOP * 0.5,
        uv_gt,
    )
    phase = 2.0 * np.pi * np.cumsum(f0_s / SR)
    sig = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 24):
        sig += (1.0 / (k**1.15)) * np.sin(k * phase)
    if vocal_fry:
        sig *= 0.55 + 0.45 * np.sin(0.5 * phase)
    sig *= uv_s
    sig += rng.standard_normal(n_samples).astype(np.float32) * 0.08 * (1.0 - uv_s)

    b1, a1 = butter(2, [350.0 / (SR * 0.5), 650.0 / (SR * 0.5)], btype="band")
    b2, a2 = butter(2, [950.0 / (SR * 0.5), 1400.0 / (SR * 0.5)], btype="band")
    b3, a3 = butter(2, [2100.0 / (SR * 0.5), 2700.0 / (SR * 0.5)], btype="band")
    out = 0.55 * lfilter(b1, a1, sig) + 0.30 * lfilter(b2, a2, sig) + 0.15 * lfilter(b3, a3, sig)
    out = out / (np.max(np.abs(out)) + 1e-8) * 0.85
    return out.astype(np.float32), f0_gt, uv_gt


def resample_frames(arr: np.ndarray, target_frames: int) -> np.ndarray:
    if len(arr) == target_frames:
        return arr.astype(np.float32)
    return np.interp(
        np.linspace(0.0, 1.0, target_frames),
        np.linspace(0.0, 1.0, len(arr)),
        arr,
    ).astype(np.float32)


def eval_f0_pair(f0_pred: np.ndarray, f0_ref: np.ndarray) -> dict[str, float]:
    n = min(len(f0_pred), len(f0_ref))
    p, r = f0_pred[:n], f0_ref[:n]
    vp, vr = p > 20.0, r > 20.0
    tp = int(np.sum(vp & vr))
    vuv_f1 = (2 * tp) / max(1, int(np.sum(vp)) + int(np.sum(vr)))
    both = vp & vr
    if int(np.sum(both)) < 5:
        return {"rpa_50c": 0.0, "rca_50c": 0.0, "oct_err": 1.0, "gpe_20": 1.0, "vuv_f1": float(vuv_f1)}
    cents = 1200.0 * np.log2(np.clip(p[both], 1.0, 4000.0) / np.clip(r[both], 1.0, 4000.0))
    abs_c = np.abs(cents)
    rpa_50c = float(np.mean(abs_c <= 50.0))
    chroma_err = np.abs(((cents + 600.0) % 1200.0) - 600.0)
    rca_50c = float(np.mean(chroma_err <= 50.0))
    oct_err = float(np.mean((np.abs(abs_c - 1200.0) <= 180.0) | (np.abs(abs_c - 2400.0) <= 180.0)))
    gpe_20 = float(np.mean(np.abs(p[both] - r[both]) / r[both] > 0.20))
    return {
        "rpa_50c": rpa_50c,
        "rca_50c": rca_50c,
        "oct_err": oct_err,
        "gpe_20": gpe_20,
        "vuv_f1": float(vuv_f1),
    }


class F0Runner:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.swift = SwiftF0Extractor(fmin=FMIN, fmax=FMAX)
        self.fcpe_gpu = (
            torchfcpe.spawn_bundled_infer_model(device="cuda:0")
            if device.type == "cuda"
            else None
        )
        self.fcpe_cpu = torchfcpe.spawn_bundled_infer_model(device="cpu")
        self.dsp = InstrumentFeatureExtractor(
            AudioConfig(sample_rate=SR, n_fft=1024, hop_length=HOP, win_length=1024)
        ).to(device)

    def run(self, name: str, wav_24k: np.ndarray, target_frames: int) -> np.ndarray:
        if name == "swiftf0":
            t = torch.from_numpy(wav_24k).unsqueeze(0)
            f0, uv = self.swift.extract(t, sample_rate=SR, target_frames=target_frames)
            return torch.where(uv >= 0.5, f0, torch.zeros_like(f0)).squeeze().cpu().numpy().astype(np.float32)

        if name == "torchfcpe_gpu":
            model = self.fcpe_gpu or self.fcpe_cpu
            dev = torch.device("cuda:0") if self.fcpe_gpu is not None else torch.device("cpu")
            w16 = torch.from_numpy(resample_audio(wav_24k, SR, 16_000)).unsqueeze(0).unsqueeze(-1).to(dev)
            with torch.no_grad():
                f0 = model.infer(
                    w16, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                    f0_min=FMIN, f0_max=FMAX, interp_uv=False, output_interp_target_length=target_frames,
                )
            return f0.squeeze().cpu().numpy().astype(np.float32)

        if name == "torchfcpe_cpu":
            w16 = torch.from_numpy(resample_audio(wav_24k, SR, 16_000)).unsqueeze(0).unsqueeze(-1)
            with torch.no_grad():
                f0 = self.fcpe_cpu.infer(
                    w16, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                    f0_min=FMIN, f0_max=FMAX, interp_uv=False, output_interp_target_length=target_frames,
                )
            return f0.squeeze().numpy().astype(np.float32)

        if name in ("torchcrepe_tiny", "torchcrepe_full"):
            sz = "tiny" if name.endswith("tiny") else "full"
            w16 = torch.from_numpy(resample_audio(wav_24k, SR, 16_000)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                f0, pd = torchcrepe.predict(
                    w16, 16000, hop_length=160, fmin=FMIN, fmax=FMAX,
                    model=sz, batch_size=256, device=self.device,
                    return_periodicity=True, decoder=torchcrepe.decode.viterbi,
                )
                pd = torchcrepe.filter.median(pd, 3)
                f0 = torchcrepe.threshold.At(0.21)(f0, pd)
                f0 = torch.nan_to_num(f0, nan=0.0)
            return resample_frames(f0.squeeze().cpu().numpy(), target_frames)

        if name == "pyworld_harvest":
            f0, _ = pyworld.harvest(
                wav_24k.astype(np.float64), SR, f0_floor=FMIN, f0_ceil=FMAX,
                frame_period=HOP * 1000.0 / SR,
            )
            return resample_frames(f0.astype(np.float32), target_frames)

        if name == "pyworld_dio":
            x = wav_24k.astype(np.float64)
            _f0, t = pyworld.dio(x, SR, f0_floor=FMIN, f0_ceil=FMAX, frame_period=HOP * 1000.0 / SR)
            f0 = pyworld.stonemask(x, _f0, t, SR)
            return resample_frames(f0.astype(np.float32), target_frames)

        if name == "librosa_pyin":
            f0, voiced, _ = librosa.pyin(
                wav_24k, fmin=FMIN, fmax=FMAX, sr=SR, hop_length=HOP, frame_length=1024
            )
            f0 = np.where(voiced & np.isfinite(f0), f0, 0.0)
            return resample_frames(f0.astype(np.float32), target_frames)

        if name == "voicepaw_yin":
            t = torch.from_numpy(wav_24k).unsqueeze(0).to(self.device)
            with torch.no_grad():
                _, f0, uv, _ = self.dsp.extract_yingram_and_f0(t)
                f0 = F.interpolate(f0, size=target_frames, mode="nearest")
                uv = F.interpolate(uv, size=target_frames, mode="nearest")
            return torch.where(uv >= 0.5, f0, torch.zeros_like(f0)).squeeze().cpu().numpy().astype(np.float32)

        raise ValueError(f"Unknown F0 method: {name}")


def run_phase1(
    data_dir: Path,
    out_dir: Path,
    *,
    hf_repo: str | None = None,
    hf_prefix: str = "vast_bench_v1",
    dry_run: bool = False,
) -> Path:
    out_phase = out_dir / "phase1_f0"
    out_phase.mkdir(parents=True, exist_ok=True)
    done_file = out_phase / "phase1_f0.done.json"
    if done_file.exists() and not dry_run:
        logger.info("Phase 1 already complete (%s); skipping.", done_file)
        return done_file

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for split in ("unseen_val", "val", "train"):
        for it in manifest.get(split, []):
            by_spk.setdefault(it["speaker"], []).append(it)

    male_spks = ["Dainsleif", "Alhaitham", "Wriothesley", "Zhongli"]
    fem_spks = ["Furina", "Klee", "Nahida", "Sigewinne"]
    n_per_spk = 1 if dry_run else 10
    real_clips: list[tuple[str, str, np.ndarray]] = []
    for spk in male_spks + fem_spks:
        g = "M" if spk in male_spks else "F"
        for it in by_spk.get(spk, [])[:n_per_spk]:
            w, sr = sf.read(data_dir / it["path"], dtype="float32")
            if sr != SR:
                w = resample_audio(w, sr, SR)
            real_clips.append((spk, g, w[: SR * 6]))

    n_synth = 4 if dry_run else 30
    synth_clips = []
    for i in range(n_synth):
        vf = i >= (n_synth // 2)
        w, f0_gt, _ = synth_deep_male_clip(seed=100 + i, dur=2.0 if dry_run else 3.0, vocal_fry=vf)
        synth_clips.append((
            vf, w,
            add_mic_noise_reverb(w, SR, 20.0, seed=1000 + i),
            add_mic_noise_reverb(w, SR, 12.0, seed=2000 + i),
            f0_gt,
        ))

    runner = F0Runner(device)
    methods = ["swiftf0", "torchfcpe_cpu", "pyworld_dio"] if dry_run else ALL_F0_METHODS
    results: dict[str, dict[str, Any]] = {}
    real_preds: dict[str, list[np.ndarray]] = {}

    for m in methods:
        logger.info("Benchmarking F0 method: %s", m)
        try:
            _ = runner.run(m, synth_clips[0][1], len(synth_clips[0][4]))
            if device.type == "cuda":
                torch.cuda.synchronize()

            s_clean, s_fry, s_n20, s_n12 = [], [], [], []
            for vf, w, w20, w12, f0_gt in synth_clips:
                nf = len(f0_gt)
                (s_fry if vf else s_clean).append(eval_f0_pair(runner.run(m, w, nf), f0_gt))
                s_n20.append(eval_f0_pair(runner.run(m, w20, nf), f0_gt))
                s_n12.append(eval_f0_pair(runner.run(m, w12, nf), f0_gt))

            clean_list, noisy_m, noisy_f, chunk_drifts, chunk_ms = [], [], [], [], []
            for idx, (_, gender, w) in enumerate(real_clips):
                nf = max(4, len(w) // HOP)
                pc = runner.run(m, w, nf)
                clean_list.append(pc)
                pn = runner.run(m, add_mic_noise_reverb(w, SR, 20.0, seed=5000 + idx), nf)
                (noisy_m if gender == "M" else noisy_f).append(eval_f0_pair(pn, pc))

                if idx < 8 or (len(real_clips) // 2 <= idx < len(real_clips) // 2 + 8):
                    cs = int(0.20 * SR)
                    cf = cs // HOP
                    parts = []
                    for st in range(0, len(w) - cs + 1, cs):
                        ct0 = time.perf_counter()
                        pf0 = runner.run(m, w[st : st + cs], cf)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        chunk_ms.append((time.perf_counter() - ct0) * 1000.0)
                        parts.append(pf0)
                    if parts:
                        c_full = np.concatenate(parts)
                        chunk_drifts.append(eval_f0_pair(c_full, pc[: len(c_full)]))

            t0 = time.perf_counter()
            lat_s = 0.0
            for _, _, w in real_clips[: min(20, len(real_clips))]:
                lat_s += len(w) / SR
                _ = runner.run(m, w, max(4, len(w) // HOP))
            if device.type == "cuda":
                torch.cuda.synchronize()
            rtf = (time.perf_counter() - t0) / max(1e-6, lat_s)

            real_preds[m] = clean_list

            def _avg(lst, k):
                return float(np.mean([x[k] for x in lst])) if lst else 0.0

            results[m] = {
                "synth_clean_rpa": _avg(s_clean, "rpa_50c"),
                "synth_clean_oct": _avg(s_clean, "oct_err"),
                "synth_fry_rpa": _avg(s_fry, "rpa_50c"),
                "synth_fry_oct": _avg(s_fry, "oct_err"),
                "synth_20db_rpa": _avg(s_n20, "rpa_50c"),
                "synth_12db_rpa": _avg(s_n12, "rpa_50c"),
                "real_M_20db_rpa": _avg(noisy_m, "rpa_50c"),
                "real_M_20db_oct": _avg(noisy_m, "oct_err"),
                "real_M_20db_vuv": _avg(noisy_m, "vuv_f1"),
                "real_F_20db_rpa": _avg(noisy_f, "rpa_50c"),
                "chunk200_rpa": _avg(chunk_drifts, "rpa_50c"),
                "chunk200_oct": _avg(chunk_drifts, "oct_err"),
                "chunk200_ms": float(np.mean(chunk_ms)) if chunk_ms else 0.0,
                "rtf": float(rtf),
            }
        except Exception as exc:
            logger.exception("F0 method %s failed: %s", m, exc)
            results[m] = {"error": str(exc)}
        free_gpu()

    # Cross-extractor consensus on clean real audio
    panel = [p for p in ("swiftf0", "torchfcpe_gpu", "torchcrepe_full", "pyworld_harvest") if p in real_preds]
    if len(panel) < 2:
        panel = list(real_preds.keys())
    for m, clean_list in real_preds.items():
        cm, cf_l = [], []
        for idx, (_, gender, _) in enumerate(real_clips):
            stack = np.stack([real_preds[p][idx] for p in panel], axis=0)
            vc = np.sum(stack > 20.0, axis=0)
            min_agree = max(2, (len(panel) + 1) // 2)
            cons = np.zeros(stack.shape[1], dtype=np.float32)
            for ti in range(stack.shape[1]):
                if vc[ti] >= min_agree:
                    vals = stack[:, ti]
                    cons[ti] = float(np.median(vals[vals > 20.0]))
            sc = eval_f0_pair(clean_list[idx], cons)
            (cm if gender == "M" else cf_l).append(sc)
        results[m]["real_M_cons_rpa"] = float(np.mean([x["rpa_50c"] for x in cm]))
        results[m]["real_M_cons_oct"] = float(np.mean([x["oct_err"] for x in cm]))
        results[m]["real_F_cons_rpa"] = float(np.mean([x["rpa_50c"] for x in cf_l]))
        results[m]["real_F_cons_oct"] = float(np.mean([x["oct_err"] for x in cf_l]))

    done_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if hf_repo:
        hf_push_file(done_file, f"{hf_prefix}/phase1_f0/phase1_f0.done.json", repo_id=hf_repo)
    logger.info("Phase 1 F0 DONE -> %s", done_file)
    return done_file


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default=None)
    ap.add_argument("--hf-prefix", type=str, default="vast_bench_v1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_phase1(
        args.data_dir,
        args.out_dir,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
