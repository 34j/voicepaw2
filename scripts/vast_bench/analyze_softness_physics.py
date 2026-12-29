"""Physical & Acoustic Domain-Knowledge Autopsy:
"Why does Real Nahida sound soft, kind, and sigh-like (これ（小さいへ）ぇ, あ, 使え in 00132)
 while my voice / 04 sounds strict and harsh?"

Measures interpretable physical acoustics across all 27 DTW-aligned parallel pairs
(Real Nahida vs Your Shadowing) + frame-by-frame forensic zoom on clip `00132`
(`これ、あなたも使えるわよね。`) + Pure-Physics F0/UV Decomposition & Softening Ablation
(ZERO neural training!):

  Physical quantities measured (all 27 parallel pairs):
    1. F0 Slew Rate |dF0/dt| (st/s) & Curvature/Jerk |d²F0/dt²| (st/s²) — corner sharpness!
    2. Accent Fall Violence (p10 negative slope in st/s) — harsh downward chopping!
    3. Voiced Onset Scoop (first 55ms slope: rising soft glide '+' vs hard glottal slam '-')!
    4. Pre-Pause / Clause-End Tail Slope (last 140ms before pause: gentle float vs stern drop)!
    5. Voicing Mask (UV) Mismatch & Post-Vowel Breathy Release ("息抜き" sigh tail duration in ms)!
    6. Glottal Spectral Tilt (Low 0-1kHz minus Mid-High 2-5kHz dB) — warm/breathy vs pressed/harsh!
    7. Voiced Breathiness / High-Band Aspiration (3-8kHz spectral flatness during voiced frames)!
    8. Syllable Amplitude Attack Sharpness (max d(RMS_dB)/dt at voiced onsets)!

  Controlled Pure-Physics F0/UV Synthesis Probes (FIXED `c_ref`, ZERO neural training!) on 00132, 00189, 00030:
    - phys_00_oracle_nahida_f0        (Real Nahida F0 + UV = "Soft & Kind" ground truth)
    - phys_01_user_sculpted_04        (Your Lung-Air F0 + Your UV = "Strict & Harsh" baseline)
    - phys_02_user_f0_plus_nahida_uv  (Isolates pure UV/sigh-boundary voicing cut!)
    - phys_03_macro_nahida_micro_user (F0 split @ 2.2Hz: Real Nahida MACRO melody + Your MICRO!)
    - phys_04_macro_user_micro_nahida (F0 split @ 2.2Hz: Your MACRO melody + Real Nahida MICRO!)
    - phys_05_physics_softened_f0     (Pure physics softening of YOUR F0: slew-limit + 55ms scoop + soft clause-end float!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchfcpe
from scipy.ndimage import gaussian_filter1d

from voicepaw2.vocoder import BIGVGAN_HOP, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .analyze_parallel_nahida_sync import dtw_align_user_to_ref
from .common import SR, free_gpu, resample_audio, setup_logging
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc
from .exp_v6 import BREATH_ID, PHONEME_VOCAB, load_ephon_with_optional_lora, load_phon_vc
from .f0_simple_methods import TARGET_F0_DEFAULTS, transform_f0_simple
from .local_encoder_and_f0_lab import load_target_ref_mels, pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0, extract_rms_db

SYNC_DIR = Path("/home/z/voicepaw2/data/sync_recordings")
OUT_DIR = Path("/home/z/voicepaw2/bench_results/parallel_nahida_gt/physics")
FPS = SR / BIGVGAN_HOP  # 93.75 Hz (10.67 ms / frame)


# =============================================================================
# 1. Pure Physical Acoustic Feature Extractors
# =============================================================================


def interp_log_f0(f0: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Interpolate log2(F0) smoothly across unvoiced gaps for differentiation & band-splitting."""
    v = (uv > 0.5) & (f0 > 45.0)
    n = len(f0)
    if v.sum() < 2:
        return np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    lf = np.interp(idx, idx[v], 12.0 * np.log2(np.maximum(f0[v], 45.0)))
    return lf


def measure_f0_physics(f0: np.ndarray, uv: np.ndarray) -> dict[str, Any]:
    """Compute physical softness/harshness metrics from an F0+UV trajectory."""
    v = (uv > 0.5) & (f0 > 45.0)
    n = len(f0)
    if v.sum() < 12:
        return {}

    lf = np.where(v, 12.0 * np.log2(np.maximum(f0, 45.0)), np.nan)
    # 1st derivative (st/s) & 2nd derivative (st/s²) STRICTLY inside contiguous voiced runs!
    df1: list[float] = []
    df2: list[float] = []
    onset_slopes: list[float] = []   # first 5 frames (~53ms) of each voiced segment >= 8 frames
    offset_slopes: list[float] = []  # last 12 frames (~128ms) before a pause >= 10 frames (~107ms)
    voiced_runs: list[tuple[int, int]] = []

    i = 0
    while i < n:
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            voiced_runs.append((i, j))
            seg = lf[i:j]
            if len(seg) >= 4:
                # Light 1-frame smooth to avoid 1-sample FCPE quantization noise
                seg_s = gaussian_filter1d(seg, sigma=1.0)
                d1 = np.diff(seg_s) * FPS  # st/s
                df1.extend(d1.tolist())
                if len(d1) >= 2:
                    d2 = np.diff(d1) * FPS  # st/s²
                    df2.extend(d2.tolist())
            if len(seg) >= 8:
                # Onset slope over first ~53ms (5 frames): positive = gentle upward scoop, negative = hard glottal slam!
                k = min(6, len(seg))
                t_on = np.arange(k) / FPS
                onset_slopes.append(float(np.polyfit(t_on, seg[:k], 1)[0]))
            # Check if followed by a pause >= 10 frames (~107ms) or end of clip
            gap_end = j
            while gap_end < n and not v[gap_end]:
                gap_end += 1
            if (gap_end - j >= 10 or j >= n - 5) and len(seg) >= 10:
                k = min(13, len(seg))
                t_off = np.arange(k) / FPS
                offset_slopes.append(float(np.polyfit(t_off, seg[-k:], 1)[0]))
            i = j
        else:
            i += 1

    d1_arr = np.asarray(df1, dtype=np.float64)
    d2_arr = np.asarray(df2, dtype=np.float64)
    return {
        "voiced_frac": float(v.mean()),
        "slew_abs_med_st_s": float(np.median(np.abs(d1_arr))) if len(d1_arr) else 0.0,
        "slew_abs_p90_st_s": float(np.percentile(np.abs(d1_arr), 90)) if len(d1_arr) else 0.0,
        "fall_p10_st_s": float(np.percentile(d1_arr, 10)) if len(d1_arr) else 0.0,
        "rise_p90_st_s": float(np.percentile(d1_arr, 90)) if len(d1_arr) else 0.0,
        "curv_abs_p90_st_s2": float(np.percentile(np.abs(d2_arr), 90)) if len(d2_arr) else 0.0,
        "onset_slope_med_st_s": float(np.median(onset_slopes)) if onset_slopes else 0.0,
        "onset_pos_scoop_pct": float(np.mean([x > 0 for x in onset_slopes]) * 100.0) if onset_slopes else 0.0,
        "clause_end_slope_med_st_s": float(np.median(offset_slopes)) if offset_slopes else 0.0,
        "clause_end_gentle_pct": float(np.mean([x > -8.0 for x in offset_slopes]) * 100.0) if offset_slopes else 0.0,
    }


def measure_glottal_and_breath_physics(
    wav: np.ndarray,
    uv: np.ndarray,
    rms_db: np.ndarray,
) -> dict[str, Any]:
    """Measure physical glottal softness & sigh-like breathiness directly from the 24 kHz waveform!

    - Spectral Tilt (dB): Low (0.1–1.0 kHz) minus Mid-High (2.0–5.0 kHz) energy during voiced speech.
      Higher positive tilt = warmer, softer, steeper glottal roll-off (breathy/gentle).
      Lower/flatter tilt = harder, brighter, pressed modal glottal closure!
    - Voiced High-Band Breathiness / Flatness (3.0–8.5 kHz): Wiener entropy (geom/arith mean) during voiced frames.
      Higher flatness = more air turbulence / aspiration riding on top of voiced harmonics ("sigh-like"!).
    - Post-Vowel Breathy Release ("息抜き", like `これ（小さいへ）ぇ`):
      Right after a voiced segment ends (`uv: 1 -> 0`), count how many frames still have soft
      broadband aspiration noise (`rms > noise_floor + 8 dB` & high flatness > 0.25)!
    - Syllable Attack Sharpness (max d(RMS_dB)/dt in first 40ms of voiced onsets):
      Lower = soft cushioned entry; Higher = percussive/strict punch!
    """
    nf = len(uv)
    win = 1024
    hop = BIGVGAN_HOP
    freqs = np.fft.rfftfreq(win, d=1.0 / SR)
    b_low = (freqs >= 120) & (freqs <= 1000)
    b_midhi = (freqs >= 2000) & (freqs <= 5000)
    b_air = (freqs >= 3000) & (freqs <= 8500)
    hann = np.hanning(win).astype(np.float32)

    w_pad = np.pad(wav, (win // 2, win // 2))
    tilt_arr = np.full(nf, np.nan, dtype=np.float32)
    air_flat_arr = np.full(nf, np.nan, dtype=np.float32)
    air_ratio_db = np.full(nf, np.nan, dtype=np.float32)

    for i in range(nf):
        s = i * hop
        seg = w_pad[s : s + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        mag2 = np.abs(np.fft.rfft(seg * hann)) ** 2 + 1e-12
        e_low = float(np.mean(mag2[b_low]))
        e_mh = float(np.mean(mag2[b_midhi]))
        e_air = mag2[b_air]
        tilt_arr[i] = 10.0 * math.log10(e_low / e_mh)
        # Spectral flatness (Wiener entropy) in 3-8.5 kHz air band!
        gmean = float(np.exp(np.mean(np.log(e_air))))
        amean = float(np.mean(e_air))
        air_flat_arr[i] = gmean / max(amean, 1e-12)
        air_ratio_db[i] = 10.0 * math.log10(amean / e_low)

    v = uv > 0.5
    noise_floor = float(np.percentile(rms_db, 10))

    # Measure syllable attack sharpness (dB / 100ms) at voiced onsets & post-vowel sigh tail duration (ms)!
    attacks: list[float] = []
    sigh_tails_ms: list[float] = []
    i = 0
    while i < nf:
        if v[i]:
            j = i
            while j < nf and v[j]:
                j += 1
            if j - i >= 6 and i >= 2:
                # Max upward RMS jump around onset [i-2..i+4]
                seg_r = rms_db[max(0, i - 2) : min(nf, i + 5)]
                if len(seg_r) >= 2:
                    attacks.append(float(np.max(np.diff(seg_r)) * FPS / 10.0))  # dB per 100ms
            # Check post-vowel unvoiced breathy release ("これ（小さいへ）ぇ"!)
            if j < nf - 3:
                k = j
                while k < nf and (not v[k]) and (rms_db[k] > noise_floor + 7.0) and (air_flat_arr[k] > 0.18) and (k - j < 40):
                    k += 1
                if k - j >= 2:  # >= 21ms audible breathy sigh release
                    sigh_tails_ms.append((k - j) * 1000.0 / FPS)
            i = j
        else:
            i += 1

    return {
        "tilt_voiced_med_db": float(np.nanmedian(tilt_arr[v])) if v.any() else 0.0,
        "air_flat_voiced_med": float(np.nanmedian(air_flat_arr[v])) if v.any() else 0.0,
        "air_flat_voiced_p90": float(np.nanpercentile(air_flat_arr[v], 90)) if v.any() else 0.0,
        "attack_sharp_med_db_100ms": float(np.median(attacks)) if attacks else 0.0,
        "attack_sharp_p90_db_100ms": float(np.percentile(attacks, 90)) if attacks else 0.0,
        "num_sigh_releases": len(sigh_tails_ms),
        "mean_sigh_tail_ms": float(np.mean(sigh_tails_ms)) if sigh_tails_ms else 0.0,
        "total_sigh_ms": float(np.sum(sigh_tails_ms)) if sigh_tails_ms else 0.0,
        "tilt_curve": tilt_arr,
        "air_flat_curve": air_flat_arr,
    }


# =============================================================================
# 2. Pure-Physics F0 Band-Split & "Kind/Soft" Prosody Reshaper (Zero Neural!)
# =============================================================================


def split_macro_micro_f0(f0: np.ndarray, uv: np.ndarray, sigma_frames: float = 7.0) -> tuple[np.ndarray, np.ndarray]:
    """Decompose log2-F0 (semitones) into Macro Melody (< ~2.2 Hz, sigma~75ms) + Micro Inflection (> ~2.2 Hz)."""
    lf = interp_log_f0(f0, uv)
    macro = gaussian_filter1d(lf, sigma=sigma_frames)
    micro = lf - macro
    return macro, micro


def combine_f0_st(st_curve: np.ndarray, uv: np.ndarray) -> np.ndarray:
    hz = 2.0 ** (st_curve / 12.0)
    return np.where(uv > 0.5, np.clip(hz, 120.0, 560.0), 0.0).astype(np.float32)


def soften_f0_pure_physics(
    f0_sculpted: np.ndarray,
    uv: np.ndarray,
    *,
    max_fall_st_s: float = 28.0,
    max_rise_st_s: float = 34.0,
    round_sigma: float = 2.8,
    onset_scoop_st: float = 1.1,
    onset_ms: float = 55.0,
    tail_float_st: float = 1.4,
    tail_ms: float = 140.0,
) -> np.ndarray:
    """Pure interpretable physical softening of a strict/harsh F0 contour (ZERO neural training!):

    1. **Corner Rounding + Consonant CF0 Preservation:** Gently rounds harsh angular F0 corners
       (`round_sigma ~ 30ms`) while re-injecting micro consonant dips (`cf0`) so `/b/,/d/,/g/` stay crisp.
    2. **Asymmetric Slew-Rate Limiter:** Caps violent downward accent chops (`|fall| <= 28 st/s`)
       so accented drops glide softly instead of snapping harshly.
    3. **Soft Breathy Onset Scoop:** Starts voiced phrases 1.1 st lower and glides smoothly UP
       over 55ms (replacing hard glottal attack slams with Nahida's gentle entry!).
    4. **Soft Clause-End Float/Lift:** Replaces stern downward sentence/clause chops in the final
       140ms before pauses with a gentle floating raised-cosine cushion!
    """
    v = (uv > 0.5) & (f0_sculpted > 45.0)
    n = len(f0_sculpted)
    if v.sum() < 6:
        return f0_sculpted.copy()

    lf_raw = interp_log_f0(f0_sculpted, uv)
    # Extract tiny consonant CF0 dips (< 25ms) so voiced stops stay crisp
    cf0 = np.clip(lf_raw - gaussian_filter1d(lf_raw, sigma=1.4), -0.25, 0.25)

    # 1. Soften angular corners inside macro contour
    lf = gaussian_filter1d(lf_raw, sigma=round_sigma)

    # 2. Asymmetric slew-rate limiter (forward-backward pass inside each voiced run!)
    max_dn = max_fall_st_s / FPS
    max_up = max_rise_st_s / FPS
    out = lf.copy()
    i = 0
    while i < n:
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            seg = out[i:j].copy()
            # Forward pass limiting abrupt falls/rises
            for k in range(1, len(seg)):
                d = seg[k] - seg[k - 1]
                if d < -max_dn:
                    seg[k] = seg[k - 1] - max_dn
                elif d > max_up:
                    seg[k] = seg[k - 1] + max_up
            # Light re-smooth of slew-clamped knees
            if len(seg) >= 5:
                seg = gaussian_filter1d(seg, sigma=1.4)

            # 3. Soft Onset Scoop (only on runs >= 8 frames following a gap >= 4 frames)
            if len(seg) >= 8 and (i == 0 or not v[max(0, i - 4) : i].any()):
                on_n = min(len(seg) // 2, max(3, int(round(onset_ms * FPS / 1000.0))))
                ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, on_n)))  # 1 -> 0 smoothly
                seg[:on_n] -= onset_scoop_st * ramp

            # 4. Soft Clause-End Float/Cushion (only before pause >= 8 frames or clip end)
            gap_e = j
            while gap_e < n and not v[gap_e]:
                gap_e += 1
            if (gap_e - j >= 8 or j >= n - 5) and len(seg) >= 10:
                tl_n = min(len(seg) // 2, max(4, int(round(tail_ms * FPS / 1000.0))))
                # Measure how harshly this tail was dropping; only lift harsh downward chops!
                slope_tail = float(np.polyfit(np.arange(tl_n) / FPS, seg[-tl_n:], 1)[0])
                extra = max(0.0, min(tail_float_st * 1.6, (-slope_tail - 5.0) * 0.08))
                lift = (tail_float_st * 0.45 + extra) * (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, tl_n))))
                seg[-tl_n:] += lift

            out[i:j] = seg
            i = j
        else:
            i += 1

    # Add back tiny consonant CF0 dips so /b/, /d/, /g/ stay crisp
    out = out + 0.65 * cf0
    return combine_f0_st(out, uv)


# =============================================================================
# 3. Main Forensic Analysis + 00132 Zoom Plot + Pure-Physics Controlled Synthesis
# =============================================================================


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run inside `nix develop --command .venv/bin/python`!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = OUT_DIR / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== SOFTNESS & BREATHINESS PHYSICAL AUTOPSY on {torch.cuda.get_device_name(0)} ===", flush=True)
    man = json.loads((SYNC_DIR / "sync_manifest.json").read_text(encoding="utf-8"))
    raw_pairs = [p for p in man["pairs"] if p["character"] == "Nahida"]

    ck = pull_local_models()
    phon_net, phon_meta, phon_extra = load_phon_vc(ck["v6"] / "phon_fsq4_base", torch.device("cpu"))
    mel_mean = phon_extra["mel_mean"].float().to(dev)
    mel_std = phon_extra["mel_std"].float().to(dev)
    spk_name_to_id = phon_meta["spk_name_to_id"]
    del phon_net
    free_gpu()

    mel_ext = BigVGANMelSpectrogram().to(dev).eval()
    ref_mel_map, _, _ = load_target_ref_mels(mel_ext, mel_mean, mel_std, dev)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    e_base, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, None)
    e_26, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, ck["v6"] / "lora_34j_2026")

    agg_f0_ref: list[dict[str, float]] = []
    agg_f0_usr_raw: list[dict[str, float]] = []
    agg_f0_usr_sc: list[dict[str, float]] = []
    agg_gl_ref: list[dict[str, float]] = []
    agg_gl_usr: list[dict[str, float]] = []
    uv_mismatches: list[tuple[float, float]] = []  # (usr_voiced_when_ref_unvoiced, ref_voiced_when_usr_unvoiced)

    focus_data: dict[str, dict[str, Any]] = {}
    focus_stems = {"00132", "00189", "00030"}

    for rec in raw_pairs:
        stem = rec["stem"]
        wr_ref, sr_ref = sf.read(rec["ref_wav"], dtype="float32")
        if wr_ref.ndim > 1:
            wr_ref = wr_ref.mean(axis=1)
        w_ref = np.clip(resample_audio(wr_ref, sr_ref, SR) if sr_ref != SR else wr_ref.astype(np.float32), -0.99, 0.99)

        wr_usr, sr_usr = sf.read(rec["user_wav"], dtype="float32")
        if wr_usr.ndim > 1:
            wr_usr = wr_usr.mean(axis=1)
        w_usr = resample_audio(wr_usr, sr_usr, SR) if sr_usr != SR else wr_usr.astype(np.float32)
        w_usr = w_usr - float(np.mean(w_usr))
        pk = float(np.max(np.abs(w_usr)))
        if pk > 1e-4:
            w_usr = (w_usr * (0.75 / pk)).astype(np.float32)

        nf_r = len(w_ref) // BIGVGAN_HOP
        nf_u = len(w_usr) // BIGVGAN_HOP
        c_list = kotoba.extract_batch([w_ref, w_usr], batch_size=2)
        c_ref_t = norm_kotoba(c_list[0], nf_r).unsqueeze(0).to(dev)
        c_usr_t = norm_kotoba(c_list[1], nf_u).unsqueeze(0).to(dev)

        with torch.no_grad():
            f0_ref = extract_fcpe_f0(fcpe, w_ref, nf_r, dev)
            f0_usr = extract_fcpe_f0(fcpe, w_usr, nf_u, dev)
            uv_ref = (f0_ref > 45.0).astype(np.float32)
            uv_usr = (f0_usr > 45.0).astype(np.float32)
            rms_ref = extract_rms_db(w_ref, nf_r)
            rms_usr = extract_rms_db(w_usr, nf_u)
            p_ref = e_base.predict_simplex(c_ref_t, tau=0.5, top_k=4)[0].cpu().numpy()
            p_usr = e_26.predict_simplex(c_usr_t, tau=0.5, top_k=4)[0].cpu().numpy()
            m_ref = mel_ext(torch.from_numpy(w_ref).float().unsqueeze(0).to(dev))[0][:, :nf_r].cpu().numpy()
            m_usr = mel_ext(torch.from_numpy(w_usr).float().unsqueeze(0).to(dev))[0][:, :nf_u].cpu().numpy()

        c_ref_np = c_ref_t[0].transpose(0, 1).cpu().numpy().astype(np.float32)
        c_usr_np = c_usr_t[0].transpose(0, 1).cpu().numpy().astype(np.float32)
        er = np.clip((rms_ref + 50.0) / 40.0, 0.0, 1.0)
        eu = np.clip((rms_usr + 50.0) / 40.0, 0.0, 1.0)
        est_lag_f = int(round(float(rec.get("est_offset_ms", 180.0)) * SR / (1000.0 * BIGVGAN_HOP)))
        u_map, _ = dtw_align_user_to_ref(p_usr, p_ref, c_usr_np, c_ref_np, eu, er, est_lag_frames=est_lag_f)

        f0_usr_aln = f0_usr[u_map]
        uv_usr_aln = uv_usr[u_map]
        rms_usr_aln = rms_usr[u_map]
        ids_usr_aln = p_usr[:, u_map].argmax(axis=0)
        ids_ref = p_ref.argmax(axis=0)

        f0_usr_sc = transform_f0_simple(
            f0_usr_aln, uv_usr_aln, ids_usr_aln, rms_db=rms_usr_aln,
            method="lung_air_cumulative", target_med_hz=TARGET_F0_DEFAULTS["Nahida"]["med_hz"],
            swing_scale=0.74, air_lift_st=2.8, air_knee=0.35, air_power=2.2,
            use_soft_clamp=True, preserve_cf0=True,
        )

        # Measure F0 physics (on natural unwarped timelines for fair derivative rates + on sculpted 04!)
        agg_f0_ref.append(measure_f0_physics(f0_ref, uv_ref))
        agg_f0_usr_raw.append(measure_f0_physics(f0_usr, uv_usr))
        agg_f0_usr_sc.append(measure_f0_physics(f0_usr_sc, uv_usr_aln))

        # Measure Glottal & Breathiness physics (on unwarped waveforms!)
        gl_r = measure_glottal_and_breath_physics(w_ref, uv_ref, rms_ref)
        gl_u = measure_glottal_and_breath_physics(w_usr, uv_usr, rms_usr)
        agg_gl_ref.append({k: v for k, v in gl_r.items() if not isinstance(v, np.ndarray)})
        agg_gl_usr.append({k: v for k, v in gl_u.items() if not isinstance(v, np.ndarray)})

        # UV mismatch (when you voice over Nahida's breathy/unvoiced sigh vs vice versa!)
        u_over = float(np.mean((uv_usr_aln > 0.5) & (uv_ref <= 0.5)) * 100.0)
        r_over = float(np.mean((uv_ref > 0.5) & (uv_usr_aln <= 0.5)) * 100.0)
        uv_mismatches.append((u_over, r_over))

        if stem in focus_stems:
            focus_data[stem] = {
                "stem": stem, "text": rec["text"], "nf_r": nf_r,
                "c_ref": c_ref_np, "c_usr_aln": c_usr_np[u_map],
                "f0_ref": f0_ref, "uv_ref": uv_ref,
                "f0_usr_aln": f0_usr_aln, "uv_usr_aln": uv_usr_aln,
                "f0_usr_sc": f0_usr_sc,
                "rms_ref": rms_ref, "rms_usr_aln": rms_usr_aln,
                "m_ref": m_ref, "m_usr_aln": m_usr[:, u_map],
                "ids_ref": ids_ref, "ids_usr_aln": ids_usr_aln,
                "tilt_ref": gl_r["tilt_curve"], "tilt_usr_aln": gl_u["tilt_curve"][u_map],
                "air_flat_ref": gl_r["air_flat_curve"], "air_flat_usr_aln": gl_u["air_flat_curve"][u_map],
            }

    del mel_ext, fcpe, kotoba, e_base, e_26
    free_gpu()

    # Aggregate 27-clip physical comparison table!
    def _mean_d(lst: list[dict[str, float]], key: str) -> float:
        vs = [x[key] for x in lst if key in x and math.isfinite(x[key])]
        return float(np.mean(vs)) if vs else 0.0

    summary_stats = {
        "f0_physics": {
            k: {
                "real_nahida": round(_mean_d(agg_f0_ref, k), 2),
                "user_raw_shadow": round(_mean_d(agg_f0_usr_raw, k), 2),
                "user_sculpted_04": round(_mean_d(agg_f0_usr_sc, k), 2),
            }
            for k in (
                "voiced_frac", "slew_abs_med_st_s", "slew_abs_p90_st_s",
                "fall_p10_st_s", "rise_p90_st_s", "curv_abs_p90_st_s2",
                "onset_slope_med_st_s", "onset_pos_scoop_pct",
                "clause_end_slope_med_st_s", "clause_end_gentle_pct",
            )
        },
        "glottal_breath_physics": {
            k: {
                "real_nahida": round(_mean_d(agg_gl_ref, k), 3),
                "user_shadow": round(_mean_d(agg_gl_usr, k), 3),
            }
            for k in (
                "tilt_voiced_med_db", "air_flat_voiced_med", "air_flat_voiced_p90",
                "attack_sharp_med_db_100ms", "attack_sharp_p90_db_100ms",
                "num_sigh_releases", "mean_sigh_tail_ms", "total_sigh_ms",
            )
        },
        "uv_mismatch_pct": {
            "user_voiced_when_nahida_unvoiced_sigh": round(float(np.mean([x[0] for x in uv_mismatches])), 2),
            "nahida_voiced_when_user_unvoiced": round(float(np.mean([x[1] for x in uv_mismatches])), 2),
        },
    }
    (OUT_DIR / "softness_physics.json").write_text(json.dumps(summary_stats, indent=2), encoding="utf-8")

    # =========================================================================
    # 2. Pure-Physics Controlled Synthesis Probes on 00132, 00189, 00030 (FIXED c_ref!)
    # =========================================================================
    print("=== Synthesizing 6 Pure-Physics Softness Probes (FIXED Real Nahida c_ref, ZERO neural training!) ===", flush=True)
    vocoder = BigVGANv2Vocoder(use_pretrained=True).to(dev).eval()
    spec_net, _ = _load_vib_vc(ck["v4"] / "nahida_specialist_168m.pt", dev)
    sid_nahida = torch.tensor([int(spk_name_to_id["Nahida"])], device=dev, dtype=torch.long)
    ref_nahida = ref_mel_map["Nahida"]

    def _synth(c_np: np.ndarray, f0_np: np.ndarray, uv_np: np.ndarray, out_p: Path) -> None:
        nf = len(f0_np)
        c_t = torch.from_numpy(c_np.T).unsqueeze(0).to(dev)
        f0_t = torch.from_numpy(f0_np).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(uv_np).view(1, 1, nf).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, _ = spec_net.purify_content(c_t)
            mel_n = spec_net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=torch.zeros_like(uv_t),
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
            mel_hat = mel_n.float() * mel_std + mel_mean
            wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        sf.write(out_p, np.clip(wav, -0.99, 0.99), SR, subtype="PCM_16")

    probe_records: list[dict[str, Any]] = []
    f0_soft_00132 = None
    f0_macro_r_micro_u_00132 = None

    for stem in ("00132", "00189", "00030"):
        fd = focus_data[stem]
        c_r = fd["c_ref"]
        f0_r, uv_r = fd["f0_ref"], fd["uv_ref"]
        f0_u, uv_u = fd["f0_usr_sc"], fd["uv_usr_aln"]

        # Frequency-band F0 decomposition at ~2.2 Hz (sigma=7 frames = 75ms)!
        mac_r, mic_r = split_macro_micro_f0(f0_r, uv_r, sigma_frames=7.0)
        mac_u, mic_u = split_macro_micro_f0(f0_u, uv_u, sigma_frames=7.0)
        f0_mac_r_mic_u = combine_f0_st(mac_r + mic_u, uv_r)
        f0_mac_u_mic_r = combine_f0_st(mac_u + mic_r, uv_r)
        f0_phys_soft = soften_f0_pure_physics(f0_u, uv_u)

        if stem == "00132":
            f0_soft_00132 = f0_phys_soft
            f0_macro_r_micro_u_00132 = f0_mac_r_mic_u

        variants = [
            ("phys_00_oracle_02_nahida_f0_uv", f0_r, uv_r, "Oracle Soft & Kind: Real Nahida F0 + Real Nahida UV"),
            ("phys_01_harsh_04_user_f0_uv", f0_u, uv_u, "Strict & Harsh Baseline: Your Sculpted F0 + Your UV"),
            ("phys_02_user_f0_plus_nahida_uv", np.where(uv_r > 0.5, np.where(f0_u > 45, f0_u, f0_r), 0.0).astype(np.float32), uv_r, "UV-Only Fix: Your F0 + Nahida UV (unvoices her sighs!)"),
            ("phys_03_macro_nahida_micro_user", f0_mac_r_mic_u, uv_r, "Smoking Gun A: Nahida MACRO melody (<2.2Hz) + Your MICRO"),
            ("phys_04_macro_user_micro_nahida", f0_mac_u_mic_r, uv_r, "Smoking Gun B: Your MACRO melody (<2.2Hz) + Nahida MICRO"),
            ("phys_05_pure_physics_softened_f0", f0_phys_soft, uv_u, "Pure Physics Softening of YOUR F0 (slew-limit + 55ms scoop + soft clause float, ZERO Nahida F0!)"),
        ]
        for vname, vf0, vuv, desc in variants:
            wp = wav_dir / f"{vname}_{stem}.wav"
            _synth(c_r, vf0, vuv, wp)
            probe_records.append({
                "stem": stem, "text": fd["text"], "variant": vname,
                "wav": wp.name, "desc": desc,
            })

    (OUT_DIR / "physics_probes.json").write_text(json.dumps(probe_records, indent=2, ensure_ascii=False), encoding="utf-8")
    del spec_net, vocoder
    free_gpu()

    # =========================================================================
    # 3. Plot A: Ultra-Detailed Frame-by-Frame Forensic Zoom on `00132` (`これ、あなたも使えるわよね。`)
    # =========================================================================
    fd = focus_data["00132"]
    nf = fd["nf_r"]
    t_ax = np.arange(nf) / FPS

    fig, axes = plt.subplots(5, 1, figsize=(16, 13.5), dpi=135, sharex=True)
    fig.suptitle(
        "Clip 00132 Physical Zoom: Real Nahida (Soft/Kind/Sigh-like) vs Your Aligned Voice (Strict/Harsh)",
        fontsize=13, fontweight="bold",
    )

    # Panel 1: Real Nahida Mel Spectrogram + Phoneme Ribbon
    ax = axes[0]
    ax.imshow(fd["m_ref"], origin="lower", aspect="auto", extent=[0, t_ax[-1], 0, 100], cmap="magma", vmin=-11, vmax=1.5)
    ax.set_ylabel("Nahida Mel")
    ax.set_title("1. REAL Nahida Mel Spectrogram (look for soft air/sigh tail right after これ ~0.45-0.65s & breathy harmonics on あ/使え!)", loc="left", fontsize=10)
    # Annotate Nahida phoneme runs along top
    ids_r = fd["ids_ref"]
    i = 0
    while i < nf:
        j = i
        while j < nf and ids_r[j] == ids_r[i]:
            j += 1
        tok = PHONEME_VOCAB[int(ids_r[i])]
        if tok != "<sil>" and (j - i) >= 3:
            xm = 0.5 * (i + j) / FPS
            ax.text(xm, 91, tok, color="#fef08a", fontsize=7.5, ha="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="#00000088", ec="none"))
        i = j

    # Panel 2: Your Aligned Mel Spectrogram
    ax = axes[1]
    ax.imshow(fd["m_usr_aln"], origin="lower", aspect="auto", extent=[0, t_ax[-1], 0, 100], cmap="magma", vmin=-11, vmax=1.5)
    ax.set_ylabel("Your Mel")
    ax.set_title("2. YOUR DTW-Aligned Mel Spectrogram (compare crisp/pressed harmonic energy & sharp stop vs Nahida's breathy release!)", loc="left", fontsize=10)

    # Panel 3: Exact F0 Trajectory Comparison (`02` Real Nahida vs `04` Your Sculpted vs `phys_05` Pure Physics Softened!)
    ax = axes[2]
    ax.plot(t_ax, np.where(fd["f0_ref"] > 45, fd["f0_ref"], np.nan), color="#ec4899", lw=2.6, label="02 Real Nahida F0 (Soft & Kind)")
    ax.plot(t_ax, np.where(fd["f0_usr_sc"] > 45, fd["f0_usr_sc"], np.nan), color="#ef4444", lw=1.8, ls="--", label="04 Your Lung-Air F0 (Strict & Harsh)")
    if f0_soft_00132 is not None:
        ax.plot(t_ax, np.where(f0_soft_00132 > 45, f0_soft_00132, np.nan), color="#10b981", lw=2.0, label="phys_05 Pure-Physics Softened F0 (Slew + Scoop + Soft Tail)")
    # Shade UV mismatch regions where USER is voiced while NAHIDA is unvoiced (sighing!)
    u_over_mask = (fd["uv_usr_aln"] > 0.5) & (fd["uv_ref"] <= 0.5)
    ax.fill_between(t_ax, 140, 440, where=u_over_mask, color="#f59e0b", alpha=0.22, label="UV Mismatch: You Voiced while Nahida Unvoiced/Sighing!")
    ax.set_ylim(140, 430)
    ax.set_ylabel("F0 (Hz)")
    ax.set_title("3. Exact F0 Contour Comparison on 00132 (Why 04 sounded strict/harsh while 02 sounded soft/kind!)", loc="left", fontsize=10)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel 4: F0 Slew Rate dF0/dt (st/s) — Harshness / Chopping Speed!
    ax = axes[3]
    def _voiced_deriv(f0_a: np.ndarray, uv_a: np.ndarray) -> np.ndarray:
        v = (uv_a > 0.5) & (f0_a > 45.0)
        lf = interp_log_f0(f0_a, uv_a)
        lf_s = gaussian_filter1d(lf, sigma=1.2)
        d = np.gradient(lf_s) * FPS
        return np.where(v, d, np.nan)
    ax.axhline(0, color="#64748b", lw=0.8)
    ax.axhspan(-28, 28, color="#10b981", alpha=0.10, label="Gentle Slew Zone (±28 st/s)")
    ax.plot(t_ax, _voiced_deriv(fd["f0_ref"], fd["uv_ref"]), color="#ec4899", lw=2.0, label="Real Nahida dF0/dt (st/s)")
    ax.plot(t_ax, _voiced_deriv(fd["f0_usr_sc"], fd["uv_usr_aln"]), color="#ef4444", lw=1.6, alpha=0.85, label="Your 04 dF0/dt (spikes = harsh/strict chops!)")
    ax.set_ylim(-90, 90)
    ax.set_ylabel("dF0/dt (st/s)")
    ax.set_title("4. Pitch Slew Rate dF0/dt (Large Negative Spikes = Strict Downward Chops; Smooth Curves = Soft Arcs)", loc="left", fontsize=10)
    ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel 5: Glottal Breathiness (3-8.5kHz Air Flatness) & Spectral Tilt (Warmth)
    ax = axes[4]
    ax.plot(t_ax, gaussian_filter1d(fd["air_flat_ref"], sigma=1.5), color="#38bdf8", lw=2.2, label="Real Nahida 3-8.5kHz Breathiness/Air Flatness (↑ = more sigh-like!)")
    ax.plot(t_ax, gaussian_filter1d(fd["air_flat_usr_aln"], sigma=1.5), color="#f97316", lw=1.8, ls="--", label="Your Aligned 3-8.5kHz Air Flatness")
    ax2 = ax.twinx()
    ax2.plot(t_ax, np.where(fd["uv_ref"] > 0.5, gaussian_filter1d(fd["tilt_ref"], sigma=1.5), np.nan), color="#a855f7", lw=1.6, alpha=0.8, label="Nahida Spectral Tilt dB (↑ = warmer)")
    ax2.plot(t_ax, np.where(fd["uv_usr_aln"] > 0.5, gaussian_filter1d(fd["tilt_usr_aln"], sigma=1.5), np.nan), color="#94a3b8", lw=1.4, ls=":", alpha=0.8, label="Your Spectral Tilt dB")
    ax.set_ylabel("Air Flatness (0..1)")
    ax2.set_ylabel("Spectral Tilt (dB)")
    ax.set_xlabel("Aligned Time (s) — Clip 00132")
    ax.set_title("5. Glottal Source Physics: Air Breathiness (息漏れ) & Spectral Tilt (Warmth vs Pressed Harshness)", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(OUT_DIR / "clip_00132_softness_zoom.png")
    plt.close(fig)

    # =========================================================================
    # 4. Plot B: 27-Clip Population Physical Fingerprint (Real Nahida vs You!)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=135)
    fp = summary_stats["f0_physics"]
    gp = summary_stats["glottal_breath_physics"]

    # Left: F0 Softness vs Harshness Physics
    ax = axes[0]
    m_lbls = [
        "Median |dF0/dt|\n(st/s)",
        "p90 |dF0/dt|\n(st/s)",
        "p10 Fall Chop\n(|st/s|)",
        "Onset Scoop\n(% rising)",
        "Gentle Clause-End\n(% > -8 st/s)",
    ]
    v_n = [
        fp["slew_abs_med_st_s"]["real_nahida"],
        fp["slew_abs_p90_st_s"]["real_nahida"],
        abs(fp["fall_p10_st_s"]["real_nahida"]),
        fp["onset_pos_scoop_pct"]["real_nahida"],
        fp["clause_end_gentle_pct"]["real_nahida"],
    ]
    v_u = [
        fp["slew_abs_med_st_s"]["user_sculpted_04"],
        fp["slew_abs_p90_st_s"]["user_sculpted_04"],
        abs(fp["fall_p10_st_s"]["user_sculpted_04"]),
        fp["onset_pos_scoop_pct"]["user_sculpted_04"],
        fp["clause_end_gentle_pct"]["user_sculpted_04"],
    ]
    x = np.arange(len(m_lbls))
    ax.bar(x - 0.18, v_n, 0.36, color="#ec4899", label="Real Nahida (27 clips)")
    ax.bar(x + 0.18, v_u, 0.36, color="#38bdf8", label="Your 04 Sculpted F0 (27 clips)")
    for xi, (a, b) in enumerate(zip(v_n, v_u)):
        ax.text(xi - 0.18, a + 1.2, f"{a:.1f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(xi + 0.18, b + 1.2, f"{b:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.5)
    ax.set_title("A. F0 Softness vs Harshness Physics (All 27 Same-Sentence Pairs)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Right: Glottal Source & Sigh Breathiness Physics
    ax = axes[1]
    g_lbls = [
        "Spectral Tilt\n(dB, ↑=warmer)",
        "Voiced Breathiness\n(Flat×100, ↑=airy)",
        "Attack Sharpness\n(dB/100ms, ↓=softer)",
        "Post-Vowel Sighs\n(count/clip)",
        "Total Sigh Tail\n(ms/clip ÷ 10)",
    ]
    gn = [
        gp["tilt_voiced_med_db"]["real_nahida"],
        gp["air_flat_voiced_med"]["real_nahida"] * 100.0,
        gp["attack_sharp_med_db_100ms"]["real_nahida"],
        gp["num_sigh_releases"]["real_nahida"],
        gp["total_sigh_ms"]["real_nahida"] / 10.0,
    ]
    gu = [
        gp["tilt_voiced_med_db"]["user_shadow"]["real_nahida"] if False else gp["tilt_voiced_med_db"]["user_shadow"],
        gp["air_flat_voiced_med"]["user_shadow"] * 100.0,
        gp["attack_sharp_med_db_100ms"]["user_shadow"],
        gp["num_sigh_releases"]["user_shadow"],
        gp["total_sigh_ms"]["user_shadow"] / 10.0,
    ]
    x = np.arange(len(g_lbls))
    ax.bar(x - 0.18, gn, 0.36, color="#a855f7", label="Real Nahida (27 clips)")
    ax.bar(x + 0.18, gu, 0.36, color="#f59e0b", label="Your Shadowing (27 clips)")
    for xi, (a, b) in enumerate(zip(gn, gu)):
        ax.text(xi - 0.18, a + 0.6, f"{a:.1f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(xi + 0.18, b + 0.6, f"{b:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, fontsize=8.5)
    ax.set_title("B. Glottal Warmth, Breathiness & Sigh Release Physics (27 Pairs)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "population_softness_physics.png")
    plt.close(fig)

    # Print crisp report!
    print("\n=== 27-CLIP PHYSICAL AUTOPSY SUMMARY ===")
    print("F0 Physics (Real Nahida vs Your Raw vs Your 04 Sculpted):")
    for k, d in summary_stats["f0_physics"].items():
        print(f"  {k:28s}: Nahida={d['real_nahida']:7.2f} | RawYou={d['user_raw_shadow']:7.2f} | Sculpt04={d['user_sculpted_04']:7.2f}")
    print("\nGlottal & Breathiness Physics (Real Nahida vs Your Shadowing):")
    for k, d in summary_stats["glottal_breath_physics"].items():
        print(f"  {k:28s}: Nahida={d['real_nahida']:7.3f} | You={d['user_shadow']:7.3f}")
    print("\nUV Mismatch:", summary_stats["uv_mismatch_pct"])
    print(f"Saved plots & {len(probe_records)} pure-physics audio probes -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
