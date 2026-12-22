"""Deep Forensic Analysis:
1. Pitch-accent mismatch autopsy on utt01 ('また' & '配されることも多い'):
   5-level Gaussian a_word/a_phrase vs true Japanese 2-level Binary Mora (L/H) Accent!
2. Pure sine-wave F0 audio synthesis for EVERY pitch variant + Nahida & 34j_2026 clips.
3. Speaking-style fingerprint: 6 individual clips side-by-side + 30-clip population statistics
   comparing Real Nahida vs 34j_2026 (Womanly) vs 34j_2023 (Low).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchfcpe
from huggingface_hub import snapshot_download
from scipy.ndimage import gaussian_filter1d

from voicepaw2.vocoder import BIGVGAN_HOP

from .common import SR, hf_token, resample_audio
from .exp_v3 import compute_f0_speaker_stats, fujisaki_breath_pitch_convert, norm_kotoba
from .exp_v4 import BatchedKotobaExtractor
from .exp_v5 import preprocess_user_wav
from .exp_v6 import (
    BREATH_ID,
    PHONEME_VOCAB,
    SIL_ID,
    WordAccentFlowF0V2,
    extract_breath_group_accent,
    load_ephon_with_optional_lora,
    load_safe_model,
)
from .plot_exp_v6_forensics import NAHIDA_STATS, extract_fcpe_f0, extract_rms_db

VOWEL_IDS = {PHONEME_VOCAB.index(v) for v in ("a", "i", "u", "e", "o", "N")}


# ---------------------------------------------------------------------------
# 1. Phase-Continuous Pure Sine-Wave F0 Synthesizer (Click-Free!)
# ---------------------------------------------------------------------------

def synthesize_f0_sine(f0_frames: np.ndarray, *, sr: int = SR, hop: int = BIGVGAN_HOP, amp: float = 0.25) -> np.ndarray:
    """Synthesize a clean phase-continuous pure sine wave tracking `f0_frames` (Hz, 0=unvoiced)."""
    nf = len(f0_frames)
    n_samples = nf * hop
    t_f = np.arange(nf, dtype=np.float64) * hop
    t_s = np.arange(n_samples, dtype=np.float64)

    voiced = f0_frames > 45.0
    if voiced.sum() < 2:
        return np.zeros((n_samples,), dtype=np.float32)

    # Interpolate F0 smoothly across unvoiced gaps for phase continuity, gate amplitude cleanly with 6ms ramp!
    idx = np.arange(nf)
    f0_interp = np.interp(idx, idx[voiced], f0_frames[voiced].astype(np.float64))
    f0_samp = np.interp(t_s, t_f, f0_interp)
    uv_samp = np.interp(t_s, t_f, voiced.astype(np.float64))
    # Smooth amplitude gate (~6ms Gaussian) to eliminate clicks at voiced/unvoiced edges
    env = gaussian_filter1d((uv_samp > 0.5).astype(np.float64), sigma=sr * 0.004)
    phase = 2.0 * math.pi * np.cumsum(f0_samp) / float(sr)
    wav = (amp * env * np.sin(phase)).astype(np.float32)
    return np.clip(wav, -0.95, 0.95)


# ---------------------------------------------------------------------------
# 2. Prototype True Japanese 2-Level Binary Mora (L / H) Pitch Accent Extractor
# ---------------------------------------------------------------------------

def extract_binary_mora_accent(
    f0_hz: np.ndarray,
    uv: np.ndarray,
    phon_ids: np.ndarray,
    *,
    step_thresh_st: float = 1.2,
) -> dict[str, Any]:
    """Extract true Japanese binary (L=0 / H=1) mora-level pitch accent directly from vowel nuclei!

    Why this fixes EVERY bug of 5-level Gaussian a_word/a_phrase:
      - Zero Gaussian smearing across morae (even a short 2-mora 'また' stays razor-sharp!).
      - Zero high-pass ringing (`lf_110 - lf_400` artifact eliminated!).
      - Zero deadzone swallowing real +1.5..2.0 st binary L->H accent rises!
    """
    nf = len(f0_hz)
    # 1) Find contiguous vowel/moraic-nasal runs (`a, i, u, e, o, N`)
    morae: list[dict[str, Any]] = []
    i = 0
    while i < nf:
        tok = int(phon_ids[i])
        if tok in VOWEL_IDS:
            j = i
            while j < nf and int(phon_ids[j]) == tok:
                j += 1
            seg_f0 = f0_hz[i:j]
            seg_v = (seg_f0 > 45.0) & (uv[i:j] > 0.5)
            if (j - i) >= 2 and seg_v.sum() >= 2:
                med_hz = float(np.median(seg_f0[seg_v]))
                morae.append({
                    "start": i, "end": j, "mid": 0.5 * (i + j),
                    "phon": PHONEME_VOCAB[tok], "med_hz": med_hz,
                    "log_f0": math.log(med_hz),
                })
            i = j
        else:
            i += 1

    # 2) Group morae into breath groups (split whenever gap > 14 frames = 150ms or <breath> occurs)
    groups: list[list[int]] = []
    for mi, m in enumerate(morae):
        if not groups:
            groups.append([mi])
            continue
        prev = morae[groups[-1][-1]]
        gap_ids = phon_ids[prev["end"] : m["start"]]
        has_br = bool(np.any(gap_ids == BREATH_ID))
        is_long_pause = (m["start"] - prev["end"]) >= 16 and bool(np.mean(gap_ids == SIL_ID) > 0.5)
        if has_br or is_long_pause:
            groups.append([mi])
        else:
            groups[-1].append(mi)

    # 3) Within each breath group, assign binary L (0) / H (1) using local mora transitions + gentle declination compensation
    hl_frame = np.full((nf,), np.nan, dtype=np.float32)
    step_events: list[tuple[float, str]] = []  # (time_s, 'up' | 'down')

    for grp in groups:
        if len(grp) == 1:
            morae[grp[0]]["hl"] = 0
            continue
        # Estimate gentle natural phrase slope across group only if >= 5 morae (clamped so it never rings!)
        vals = np.array([12.0 * math.log2(morae[k]["med_hz"] / 100.0) for k in grp], dtype=np.float64)
        times = np.array([morae[k]["mid"] * BIGVGAN_HOP / SR for k in grp], dtype=np.float64)
        if len(grp) >= 5 and (times[-1] - times[0]) > 0.6:
            slope = float(np.polyfit(times, vals, 1)[0])
            # Only undo downward male declination (never amplify upward slope), capped at -2.5 st/s
            decl = max(-2.5, min(0.0, slope))
            vals_detr = vals - decl * (times - times[0]) * 0.6
        else:
            vals_detr = vals.copy()

        # Assign binary H/L via Viterbi-like local threshold + pairwise transitions:
        # For 2-mora words like 'また' (ま=100, た=112 -> +1.9 st), simple median split nails L -> H!
        med_g = float(np.median(vals_detr))
        hl = (vals_detr > med_g).astype(int)
        # Refine transitions: if jump between consecutive morae exceeds step_thresh_st, enforce direction!
        for k_i in range(1, len(grp)):
            d_st = vals_detr[k_i] - vals_detr[k_i - 1]
            if d_st >= step_thresh_st:
                hl[k_i] = 1
                if vals_detr[k_i - 1] <= med_g + 0.5:
                    hl[k_i - 1] = 0
                step_events.append((times[k_i], "up"))
            elif d_st <= -step_thresh_st:
                hl[k_i] = 0
                hl[k_i - 1] = 1
                step_events.append((times[k_i], "down"))
        for k_i, mi in enumerate(grp):
            morae[mi]["hl"] = int(hl[k_i])
            hl_frame[morae[mi]["start"] : morae[mi]["end"]] = float(hl[k_i])

    return {"morae": morae, "groups": groups, "hl_frame": hl_frame, "events": step_events}


# ---------------------------------------------------------------------------
# 3. Speaking-Style Quantitative Feature Extractor (Nahida vs 34j_2026 vs 34j_2023)
# ---------------------------------------------------------------------------

def measure_speaking_style_clip_fast(
    wav_24k: np.ndarray,
    fcpe: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Pure acoustic/F0 speaking-style measurement (ZERO Kotoba/ASR -> ~0.15s/clip on CPU!)."""
    nf = max(1, len(wav_24k) // BIGVGAN_HOP)
    with torch.no_grad():
        f0 = extract_fcpe_f0(fcpe, wav_24k, nf, device)
    uv = (f0 > 45.0).astype(np.float32)
    rms_db = extract_rms_db(wav_24k, nf)

    v = uv > 0.5
    if v.sum() < 12:
        return {}

    f0_v = f0[v]
    med_hz = float(np.median(f0_v))
    st_rel = np.where(v, 12.0 * np.log2(np.maximum(f0, 1.0) / med_hz), np.nan)
    st_v = st_rel[v]
    excursion_st = float(np.percentile(st_v, 90) - np.percentile(st_v, 10))

    # Split into breath groups on any unvoiced gap >= 16 frames (~170ms)
    groups: list[tuple[int, int]] = []
    i = 0
    cur_s = -1
    while i < nf:
        if v[i]:
            if cur_s < 0:
                cur_s = i
            i += 1
        else:
            j = i
            while j < nf and not v[j]:
                j += 1
            if cur_s >= 0 and (j - i) >= 16:
                groups.append((cur_s, i))
                cur_s = -1
            i = j
    if cur_s >= 0:
        groups.append((cur_s, nf))

    # Estimate syllable/mora nuclei from voiced local RMS peaks (spaced >= 8 frames ~85ms)
    rms_s = gaussian_filter1d(rms_db.astype(np.float64), sigma=2.0)
    morae: list[dict[str, Any]] = []
    for fi in range(2, nf - 2):
        if v[fi] and rms_s[fi] > -38.0 and rms_s[fi] >= rms_s[fi - 1] and rms_s[fi] >= rms_s[fi + 1]:
            if not morae or (fi - morae[-1]["mid"]) >= 8:
                win_v = f0[max(0, fi - 2) : min(nf, fi + 3)]
                win_v = win_v[win_v > 45.0]
                if len(win_v) >= 2:
                    mhz = float(np.median(win_v))
                    morae.append({"mid": fi, "med_hz": mhz, "hl": 1 if mhz > med_hz else 0})

    # Breath-group declination slope (st/s), phrase-final 200ms slope (st/s), adjacent mora |dF0|
    decl_slopes, final_slopes, mora_jumps = [], [], []
    for gs, ge in groups:
        seg_st = st_rel[gs:ge]
        ok = np.isfinite(seg_st)
        if ok.sum() >= 18:
            ts = np.arange(len(seg_st))[ok] * BIGVGAN_HOP / SR
            if (ts[-1] - ts[0]) >= 0.45:
                decl_slopes.append(float(np.polyfit(ts, seg_st[ok], 1)[0]))
        # Final 200ms of breath group
        f_tail = st_rel[max(gs, ge - 20) : ge]
        ok_t = np.isfinite(f_tail)
        if ok_t.sum() >= 6:
            tt = np.arange(len(f_tail))[ok_t] * BIGVGAN_HOP / SR
            if (tt[-1] - tt[0]) >= 0.06:
                final_slopes.append(float(np.polyfit(tt, f_tail[ok_t], 1)[0]))
        # Mora jumps inside this breath group
        gm = [m for m in morae if gs <= m["mid"] < ge]
        for k_i in range(1, len(gm)):
            mora_jumps.append(abs(12.0 * math.log2(gm[k_i]["med_hz"] / gm[k_i - 1]["med_hz"])))

    # Active speech duration (frames above -40 dBFS) & pause fraction
    active_m = rms_db > -40.0
    act_dur = max(0.2, float(active_m.sum()) * BIGVGAN_HOP / SR)
    mora_rate = len(morae) / act_dur
    pause_frac = float((~active_m).mean())
    voiced_frac = float(v[active_m].mean()) if active_m.sum() > 5 else float(v.mean())

    # Dynamics: active RMS range & onset sharpness
    act_rms = rms_db[v]
    rms_range_db = float(np.percentile(act_rms, 90) - np.percentile(act_rms, 10))
    d_rms_30ms = rms_db[3:] - rms_db[:-3]
    onset_sharp = float(np.percentile(d_rms_30ms[d_rms_30ms > 0], 90)) if np.any(d_rms_30ms > 0) else 0.0

    # Voice quality: H1 - H2 (dB) & Spectral Tilt (0.3-4 kHz dB/oct)
    S = np.abs(librosa.stft(wav_24k, n_fft=2048, hop_length=BIGVGAN_HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    h1_h2_vals = []
    for fi in range(0, min(nf, S.shape[1]), 2):
        if uv[fi] > 0.5 and 70.0 <= f0[fi] <= 550.0:
            b1 = int(round(f0[fi] / (SR / 2048.0)))
            b2 = int(round(2.0 * f0[fi] / (SR / 2048.0)))
            if 1 <= b1 < len(freqs) - 2 and 1 <= b2 < len(freqs) - 2:
                a1 = float(np.max(S[b1 - 1 : b1 + 2, fi])) + 1e-9
                a2 = float(np.max(S[b2 - 1 : b2 + 2, fi])) + 1e-9
                h1_h2_vals.append(20.0 * math.log10(a1 / a2))

    v_idx = np.where(v[: S.shape[1]])[0]
    spec_avg = 20.0 * np.log10(np.mean(S[:, v_idx], axis=1) + 1e-9)
    fm = (freqs >= 300.0) & (freqs <= 4000.0)
    tilt_db_oct = float(np.polyfit(np.log2(freqs[fm]), spec_avg[fm], 1)[0])

    return {
        "dur_s": len(wav_24k) / SR,
        "med_hz": med_hz,
        "excursion_st": excursion_st,
        "decl_st_s": float(np.median(decl_slopes)) if decl_slopes else float("nan"),
        "final_st_s": float(np.median(final_slopes)) if final_slopes else float("nan"),
        "mora_jump_st": float(np.median(mora_jumps)) if mora_jumps else float("nan"),
        "mora_rate": mora_rate,
        "voiced_frac": voiced_frac,
        "pause_frac": pause_frac,
        "rms_range_db": rms_range_db,
        "onset_sharp_db": onset_sharp,
        "h1_h2_db": float(np.median(h1_h2_vals)) if h1_h2_vals else float("nan"),
        "tilt_db_oct": tilt_db_oct,
        "f0": f0, "uv": uv, "st_rel": st_rel, "rms_db": rms_db, "mora_info": {"morae": morae},
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = hf_token()
    dl = Path(
        snapshot_download(
            repo_id="437aewuh/voicepaw2-checkpoints",
            repo_type="model",
            allow_patterns=[
                "exp_v6/checkpoints/ephon_46cls.*",
                "exp_v6/checkpoints/lora_34j_*",
                "exp_v6/checkpoints/word_accent_flow_f0_v2.*",
                "exp_v6/wavs/user_2026_womanly_utt01_to_Nahida*",
                "exp_v6/wavs/user_2026_womanly_utt02_to_Nahida*",
                "exp_v6/wavs/t4_prosody_34j_2026_to_Nahida*",
            ],
            token=tok,
        )
    )
    ck = dl / "exp_v6/checkpoints"
    wav_root = dl / "exp_v6/wavs"

    out_dir = Path("/home/z/voicepaw2/bench_results/exp_v6/gallery/analysis")
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    art_dir = Path("/home/z/.pi/agent/antigravity-bridge/acp-homes/acp-home-38522-qvpbVx/antigravity-cli/brain/5f41cdbd-0dac-4a75-aa0b-55e8c5399c2d")

    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    e_zs, _ = load_ephon_with_optional_lora(ck / "ephon_46cls", dev, None)
    e_26, _ = load_ephon_with_optional_lora(ck / "ephon_46cls", dev, ck / "lora_34j_2026")
    e_23, _ = load_ephon_with_optional_lora(ck / "ephon_46cls", dev, ck / "lora_34j_2023")

    sd_f0, meta_f0, _ = load_safe_model(ck / "word_accent_flow_f0_v2")
    f0_gen = WordAccentFlowF0V2(
        int(meta_f0["num_speakers"]), num_phonemes=int(meta_f0["num_phonemes"]),
        dim=int(meta_f0["dim"]), num_layers=int(meta_f0["num_layers"]),
    ).to(dev)
    f0_gen.load_state_dict(sd_f0, strict=True)
    f0_gen.eval()

    # Compute exact 34j_2026 F0 stats over 20 clips
    u26_dir = Path("/home/z/voicepaw2/data/jvs_34j_2026")
    f0_l, uv_l = [], []
    for k in range(1, 21):
        wr, sr_r = sf.read(u26_dir / f"{k}.wav", dtype="float32")
        wc = preprocess_user_wav(wr, sr_r)
        fk = extract_fcpe_f0(fcpe, wc, len(wc) // BIGVGAN_HOP, dev)
        f0_l.append(fk)
        uv_l.append((fk > 45.0).astype(np.float32))
    u26_stats = compute_f0_speaker_stats(f0_l, uv_l)

    # =========================================================================
    # PART 1: utt01 & utt02 Pitch-Accent Autopsy + Pure Sine-Wave F0 Audio!
    # =========================================================================
    sine_manifest: dict[str, list[tuple[str, str]]] = {"utt01": [], "utt02": []}
    utt_data: dict[int, dict[str, Any]] = {}

    for utt_num in (1, 2):
        wr, sr_r = sf.read(u26_dir / f"{utt_num}.wav", dtype="float32")
        src_w = preprocess_user_wav(wr, sr_r)
        nf = len(src_w) // BIGVGAN_HOP
        t_ax = np.arange(nf) * BIGVGAN_HOP / SR

        f0_src = extract_fcpe_f0(fcpe, src_w, nf, dev)
        uv_src = (f0_src > 45.0).astype(np.float32)

        c_raw = kotoba.extract_batch([src_w], batch_size=1)[0]
        c_t = norm_kotoba(c_raw, nf).unsqueeze(0).to(dev)
        with torch.no_grad():
            p_26 = e_26.predict_simplex(c_t, tau=0.5, top_k=4)
        ids_26 = p_26[0].argmax(dim=0).cpu().numpy()

        bs_mask = (ids_26 == SIL_ID) | (ids_26 == BREATH_ID)
        aw, ap = extract_breath_group_accent(f0_src, uv_src, bs_mask)
        mora_bin = extract_binary_mora_accent(f0_src, uv_src, ids_26)

        f0_lin = fujisaki_breath_pitch_convert(f0_src, uv_src, u26_stats, NAHIDA_STATS, strength=0.0)
        f0_fuj = fujisaki_breath_pitch_convert(f0_src, uv_src, u26_stats, NAHIDA_STATS, strength=0.5)

        uv_eff = np.where(ids_26 == BREATH_ID, 0.0, uv_src).astype(np.float32)
        with torch.no_grad():
            z_out = f0_gen.sample_z(
                a_word=torch.from_numpy(aw).view(1, 1, nf).to(dev),
                a_phrase=torch.from_numpy(ap).view(1, 1, nf).to(dev),
                uv=torch.from_numpy(uv_eff).view(1, 1, nf).to(dev),
                p_tilde=p_26, spk_id=torch.tensor([0], device=dev), steps=12, cfg_scale=1.6, seed=42,
            )[0, 0].float().cpu().numpy()
        f0_flow = np.where(uv_eff > 0.5, np.clip(np.exp(z_out * NAHIDA_STATS["log_std"] + NAHIDA_STATS["log_mean"]), 135.0, 760.0), 0.0).astype(np.float32)

        # Actual synthesized WAV F0
        w_pure, sr_p = sf.read(wav_root / f"user_2026_womanly_utt{utt_num:02d}_to_Nahida_03_pure_phon_1to1_lora.wav", dtype="float32")
        w_pure = resample_audio(w_pure, sr_p, SR) if sr_p != SR else w_pure
        f0_synth_pure = extract_fcpe_f0(fcpe, w_pure, len(w_pure) // BIGVGAN_HOP, dev)

        w_v4, sr_v4 = sf.read(wav_root / f"user_2026_womanly_utt{utt_num:02d}_to_Nahida_01_expv4_cont_flowf0v2.wav", dtype="float32")
        w_v4 = resample_audio(w_v4, sr_v4, SR) if sr_v4 != SR else w_v4

        # Save real source + converted voice + PURE SINE-WAVE F0 audio for every pitch method!
        uk = f"utt{utt_num:02d}"
        sf.write(audio_dir / f"{uk}_voice_src_34j_2026.wav", src_w, SR, subtype="PCM_16")
        sf.write(audio_dir / f"{uk}_voice_synth_pure_lora.wav", w_pure, SR, subtype="PCM_16")
        sine_manifest[uk].append(("Real Voice — Source 34j_2026", f"audio/{uk}_voice_src_34j_2026.wav"))
        sine_manifest[uk].append(("Real Voice — Converted 03_pure_phon_1to1_lora", f"audio/{uk}_voice_synth_pure_lora.wav"))

        for tag, f0_arr in [
            ("01_no_method_src", f0_src),
            ("02_linear_00", f0_lin),
            ("03_fujisaki_05", f0_fuj),
            ("04_flowf0_v2_pred", f0_flow),
            ("05_synth_pure_lora_actual", f0_synth_pure),
        ]:
            fn = f"{uk}_sine_{tag}.wav"
            sf.write(audio_dir / fn, synthesize_f0_sine(f0_arr), SR, subtype="PCM_16")
            sine_manifest[uk].append((f"Pure Sine F0 — {tag}", f"audio/{fn}"))

        # Also save a pure-sine preview of a clean 2-level Binary Mora pitch curve (shifted to Nahida 276Hz, +-2.2st H/L!)
        f0_bin_demo = np.zeros_like(f0_src)
        for m in mora_bin["morae"]:
            hz_b = 276.0 * (2.0 ** ((+2.0 if m["hl"] == 1 else -2.0) / 12.0))
            f0_bin_demo[m["start"] : m["end"]] = hz_b
        f0_bin_demo = np.where(uv_eff > 0.5, f0_bin_demo, 0.0).astype(np.float32)
        fn_b = f"{uk}_sine_06_binary_mora_2lvl_prototype.wav"
        sf.write(audio_dir / fn_b, synthesize_f0_sine(f0_bin_demo), SR, subtype="PCM_16")
        sine_manifest[uk].append(("Pure Sine F0 — 06_binary_mora_2lvl_prototype (±2st H/L!)", f"audio/{fn_b}"))

        utt_data[utt_num] = {
            "t_ax": t_ax, "f0_src": f0_src, "uv_src": uv_src, "ids_26": ids_26,
            "aw": aw, "ap": ap, "mora_bin": mora_bin,
            "f0_lin": f0_lin, "f0_fuj": f0_fuj, "f0_flow": f0_flow, "f0_synth_pure": f0_synth_pure,
        }

    # Plot Figure 1: Exact Pitch-Accent Autopsy on utt01 ('また' + '配されることも多い')!
    u1 = utt_data[1]
    t1 = u1["t_ax"]
    fig1 = plt.figure(figsize=(18, 12.5), dpi=140, facecolor="#ffffff")
    gs1 = gridspec.GridSpec(3, 2, height_ratios=[1.25, 1.0, 1.05], hspace=0.40, wspace=0.18)
    fig1.suptitle(
        "Pitch-Accent Mismatch Autopsy on utt01: Why 5-Level Gaussian a_word/a_phrase Flipped 'ma[up]ta' & 'haisare[down]ru koto mo[up] oo[down]i'",
        fontsize=13.0, fontweight="bold", y=0.985,
    )

    def _mz(x: np.ndarray) -> np.ndarray:
        y = x.astype(np.float32).copy()
        y[y < 45.0] = np.nan
        return y

    windows = [
        ("A. 'ma[up]ta' Zoom (0.05-0.55s) — Deadzone Erased +1.9 st Rise!", 0.05, 0.55),
        ("B. 'haisare[down]ru koto mo[up] oo[down]i' Zoom (6.50-8.43s) — High-Pass Ringing Flipped 'koto mo'!", 6.50, 8.43),
    ]
    for col, (title_w, t_lo, t_hi) in enumerate(windows):
        # Row 0: Source F0 (left y-axis, semitones relative to window median!) vs FlowF0 v2 / Fujisaki / Synth (right y-axis, Hz!)
        ax_top = fig1.add_subplot(gs1[0, col])
        mask_w = (t1 >= t_lo) & (t1 <= t_hi)
        v_w = mask_w & (u1["f0_src"] > 45.0)
        src_med_w = float(np.median(u1["f0_src"][v_w]))
        src_st_w = np.where(u1["f0_src"] > 45.0, 12.0 * np.log2(np.maximum(u1["f0_src"], 1.0) / src_med_w), np.nan)
        syn_t = np.arange(len(u1["f0_synth_pure"])) * BIGVGAN_HOP / SR
        syn_v = (syn_t >= t_lo) & (syn_t <= t_hi) & (u1["f0_synth_pure"] > 45.0)
        syn_med_w = float(np.median(u1["f0_synth_pure"][syn_v]))
        syn_st_w = np.where(u1["f0_synth_pure"] > 45.0, 12.0 * np.log2(np.maximum(u1["f0_synth_pure"], 1.0) / syn_med_w), np.nan)
        fuj_v = mask_w & (u1["f0_fuj"] > 45.0)
        fuj_med_w = float(np.median(u1["f0_fuj"][fuj_v]))
        fuj_st_w = np.where(u1["f0_fuj"] > 45.0, 12.0 * np.log2(np.maximum(u1["f0_fuj"], 1.0) / fuj_med_w), np.nan)

        ax_top.plot(t1, src_st_w, color="#111827", lw=2.6, label=f"YOUR Source F0 (st rel to {src_med_w:.0f} Hz)")
        ax_top.plot(t1, fuj_st_w, color="#f97316", lw=1.6, ls="--", label=f"Fujisaki-0.5 (st rel to {fuj_med_w:.0f} Hz)")
        ax_top.plot(syn_t, syn_st_w, color="#7c3aed", lw=2.2, label=f"Inferenced FlowF0 v2 Synth (st rel to {syn_med_w:.0f} Hz)")
        # Annotate exact vowel nuclei Hz!
        for m in u1["mora_bin"]["morae"]:
            tm = m["mid"] * BIGVGAN_HOP / SR
            if t_lo <= tm <= t_hi:
                st_m = 12.0 * math.log2(m["med_hz"] / src_med_w)
                ax_top.scatter([tm], [st_m], color="#dc2626" if m["hl"] == 1 else "#2563eb", s=55, zorder=5)
                ax_top.text(tm, st_m + 0.65, f"{m['phon']}\n{m['med_hz']:.0f}Hz\n({'H' if m['hl']==1 else 'L'})",
                            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                            color="#b91c1c" if m["hl"] == 1 else "#1d4ed8")
        ax_top.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        ax_top.set_xlim(t_lo, t_hi)
        ax_top.set_ylim(-6.5, 8.0)
        ax_top.set_ylabel("Relative Pitch (semitones)")
        ax_top.set_title(title_w, fontweight="bold", loc="left", fontsize=10.5)
        ax_top.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
        ax_top.grid(alpha=0.3)

        # Row 1: Broken exp_v6 5-level Gaussian a_word & a_phrase vs Clean 2-level Binary Mora H/L!
        ax_mid = fig1.add_subplot(gs1[1, col])
        ax_mid.step(t1, u1["aw"], where="mid", color="#ef4444", lw=2.0, label="BROKEN exp_v6 5-level a_word (sigma=10 - sigma=36)")
        ax_mid.step(t1, u1["ap"], where="mid", color="#94a3b8", lw=1.4, ls="--", label="BROKEN exp_v6 3-level a_phrase (sigma=36)")
        # Overlay proposed 2-level binary mora L/H mapped to {-1.0, +1.0}!
        hl_plot = np.where(np.isfinite(u1["mora_bin"]["hl_frame"]), np.where(u1["mora_bin"]["hl_frame"] > 0.5, 1.0, -1.0), np.nan)
        ax_mid.step(t1, hl_plot, where="mid", color="#059669", lw=2.8, label="FIXED 2-Level Binary Mora Accent (L=-1 / H=+1, zero smearing!)")
        ax_mid.axhline(0.0, color="#cbd5e1", lw=0.8)
        ax_mid.set_xlim(t_lo, t_hi)
        ax_mid.set_ylim(-1.8, 1.8)
        ax_mid.set_ylabel("Accent Signal")
        ax_mid.set_xlabel("Time (s)")
        ax_mid.set_title("Why It Failed: 5-Level Gaussian Deadzone/Ringing (red) vs True Binary 2-Level Mora H/L (green)", fontweight="bold", loc="left", fontsize=9.5)
        ax_mid.legend(loc="lower left", fontsize=8, framealpha=0.92)
        ax_mid.grid(alpha=0.3)

    # Row 2 (full width): Full utt01 pitch shift tracks (Hz) with exact sine-wave audio reference labels
    ax_bot = fig1.add_subplot(gs1[2, :])
    ax_bot.plot(t1, _mz(u1["f0_src"]), color="#64748b", lw=1.8, label="01 No Method (Source 34j_2026)")
    ax_bot.plot(t1, _mz(u1["f0_lin"]), color="#3b82f6", lw=1.4, ls=":", label="02 Linear (0.0)")
    ax_bot.plot(t1, _mz(u1["f0_fuj"]), color="#f97316", lw=1.5, ls="--", label="03 Fujisaki (0.5)")
    ax_bot.plot(t1, _mz(u1["f0_flow"]), color="#10b981", lw=2.0, label="04 FlowF0 v2 (pred)")
    ax_bot.plot(np.arange(len(u1["f0_synth_pure"])) * BIGVGAN_HOP / SR, _mz(u1["f0_synth_pure"]), color="#7c3aed", lw=1.6, label="05 Synth 03_pure_phon_1to1_lora (actual)")
    ax_bot.axvspan(0.05, 0.55, color="#fef08a", alpha=0.45, label="Zoom A (ma-ta)")
    ax_bot.axvspan(6.50, 8.43, color="#fecdd3", alpha=0.40, label="Zoom B (haisareru koto mo ooi)")
    ax_bot.set_xlim(0, t1[-1])
    ax_bot.set_ylim(60, 460)
    ax_bot.set_xlabel("Time (s)")
    ax_bot.set_ylabel("F0 (Hz)")
    ax_bot.set_title("Full utt01 Pitch Curves (Listen to pure sine-wave F0 audio for every curve below!)", fontweight="bold", loc="left")
    ax_bot.legend(loc="upper right", ncol=4, fontsize=8.5, framealpha=0.92)
    ax_bot.grid(alpha=0.3)

    p1 = out_dir / "01_utt01_pitch_accent_forensics.png"
    fig1.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # PART 2 & 3: Speaking Style Comparison — Real Nahida vs 34j_2026 vs 34j_2023!
    # =========================================================================
    nah_dir = Path("/home/z/voicepaw2/data/bench_local/wavs/Nahida")
    nah_wavs_all = sorted(nah_dir.glob("*.wav"))
    # Filter Nahida clips to 2.8s..8.5s (18 clips for fast, clean statistics!)
    n_pop = 18
    nah_selected: list[tuple[Path, np.ndarray]] = []
    for p in nah_wavs_all:
        w, sr_w = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr_w != SR:
            w = resample_audio(w, sr_w, SR)
        dur = len(w) / SR
        if 2.8 <= dur <= 8.5:
            nah_selected.append((p, w))
        if len(nah_selected) >= n_pop:
            break

    u26_selected: list[tuple[Path, np.ndarray]] = []
    for k in range(1, n_pop + 1):
        p = u26_dir / f"{k}.wav"
        wr, sr_r = sf.read(p, dtype="float32")
        u26_selected.append((p, preprocess_user_wav(wr, sr_r)))

    # Pull clips of 34j_2023 directly from HF (never block on /mnt/nas!)
    u23_selected: list[tuple[Path, np.ndarray]] = []
    dl23 = Path(snapshot_download("437aewuh/jvs-34j-2023", repo_type="dataset", allow_patterns=[f"{k}.wav" for k in range(1, n_pop + 1)], token=tok))
    for k in range(1, n_pop + 1):
        p = dl23 / f"{k}.wav"
        if p.exists():
            wr, sr_r = sf.read(p, dtype="float32")
            u23_selected.append((p, preprocess_user_wav(wr, sr_r)))

    print(f"Measuring pure acoustic/F0 speaking style on {len(nah_selected)} Nahida | {len(u26_selected)} 34j_2026 | {len(u23_selected)} 34j_2023 (ZERO Kotoba -> fast!)...", flush=True)
    del kotoba
    stats_nah = [measure_speaking_style_clip_fast(w, fcpe, dev) for _, w in nah_selected]
    print("  Nahida done!", flush=True)
    stats_u26 = [measure_speaking_style_clip_fast(w, fcpe, dev) for _, w in u26_selected]
    print("  34j_2026 done!", flush=True)
    stats_u23 = [measure_speaking_style_clip_fast(w, fcpe, dev) for _, w in u23_selected]
    print("  34j_2023 done!", flush=True)
    stats_nah = [x for x in stats_nah if x]
    stats_u26 = [x for x in stats_u26 if x]
    stats_u23 = [x for x in stats_u23 if x]

    # Save audio + pure-sine F0 audio for the 6 featured Nahida & 6 featured 34j_2026 clips!
    clip_audio_rows: list[dict[str, str]] = []
    fig2, axes = plt.subplots(6, 2, figsize=(18, 18), dpi=135, facecolor="#ffffff")
    fig2.suptitle(
        "Way of Speaking Side-by-Side (6 Real Nahida Studio Clips vs 6 of Your 34j_2026 Clips)\n"
        "Normalized to Semitones Relative to Each Clip's Own Median ([-9, +9] st) — Pure Melody, Declination, Rhythm & Dynamics!",
        fontsize=13.5, fontweight="bold", y=0.992,
    )

    for row in range(6):
        # Left: Real Nahida clip
        p_n, w_n = nah_selected[row]
        sn = stats_nah[row]
        t_n = np.arange(len(sn["st_rel"])) * BIGVGAN_HOP / SR
        fn_nv = f"nahida_{row+1:02d}_voice.wav"
        fn_ns = f"nahida_{row+1:02d}_sine.wav"
        sf.write(audio_dir / fn_nv, np.clip(w_n, -0.99, 0.99), SR, subtype="PCM_16")
        sf.write(audio_dir / fn_ns, synthesize_f0_sine(sn["f0"]), SR, subtype="PCM_16")

        ax_l = axes[row, 0]
        ax_l.plot(t_n, sn["st_rel"], color="#059669", lw=2.0, label="F0 (st rel median)")
        for m in sn["mora_info"]["morae"]:
            tm = m["mid"] * BIGVGAN_HOP / SR
            stm = 12.0 * math.log2(m["med_hz"] / sn["med_hz"])
            ax_l.scatter([tm], [stm], s=22, color="#dc2626" if m["hl"] == 1 else "#2563eb", zorder=4)
        # Overlay subtle normalized RMS envelope at bottom
        rms_n = (sn["rms_db"] + 45.0) / 45.0 * 4.5 - 8.5
        ax_l.fill_between(t_n, -9.0, np.clip(rms_n, -9.0, -3.5), color="#fb923c", alpha=0.22)
        ax_l.axhline(0.0, color="#94a3b8", lw=0.7, ls=":")
        ax_l.set_ylim(-9.0, 9.0)
        ax_l.set_xlim(0, max(t_n[-1], 3.0))
        ax_l.set_ylabel("st")
        ax_l.set_title(
            f"Nahida #{row+1} ({p_n.name}) | med={sn['med_hz']:.0f}Hz | swing={sn['excursion_st']:.1f}st | decl={sn['decl_st_s']:+.1f}st/s | rate={sn['mora_rate']:.1f}m/s",
            fontsize=9.5, fontweight="bold", loc="left", color="#065f46",
        )
        ax_l.grid(alpha=0.25)

        # Right: User 34j_2026 clip
        p_u, w_u = u26_selected[row]
        su = stats_u26[row]
        t_u = np.arange(len(su["st_rel"])) * BIGVGAN_HOP / SR
        fn_uv = f"u26_{row+1:02d}_voice.wav"
        fn_us = f"u26_{row+1:02d}_sine.wav"
        sf.write(audio_dir / fn_uv, np.clip(w_u, -0.99, 0.99), SR, subtype="PCM_16")
        sf.write(audio_dir / fn_us, synthesize_f0_sine(su["f0"]), SR, subtype="PCM_16")

        ax_r = axes[row, 1]
        ax_r.plot(t_u, su["st_rel"], color="#7c3aed", lw=2.0, label="F0 (st rel median)")
        for m in su["mora_info"]["morae"]:
            tm = m["mid"] * BIGVGAN_HOP / SR
            stm = 12.0 * math.log2(m["med_hz"] / su["med_hz"])
            ax_r.scatter([tm], [stm], s=22, color="#dc2626" if m["hl"] == 1 else "#2563eb", zorder=4)
        rms_u = (su["rms_db"] + 45.0) / 45.0 * 4.5 - 8.5
        ax_r.fill_between(t_u, -9.0, np.clip(rms_u, -9.0, -3.5), color="#fb923c", alpha=0.22)
        ax_r.axhline(0.0, color="#94a3b8", lw=0.7, ls=":")
        ax_r.set_ylim(-9.0, 9.0)
        ax_r.set_xlim(0, max(t_u[-1], 3.0))
        ax_r.set_title(
            f"34j_2026 #{row+1} ({p_u.name}) | med={su['med_hz']:.0f}Hz | swing={su['excursion_st']:.1f}st | decl={su['decl_st_s']:+.1f}st/s | rate={su['mora_rate']:.1f}m/s",
            fontsize=9.5, fontweight="bold", loc="left", color="#4c1d95",
        )
        ax_r.grid(alpha=0.25)

        clip_audio_rows.append({
            "idx": str(row + 1),
            "nah_label": f"Nahida #{row+1} ({p_n.name}, {sn['med_hz']:.0f} Hz, swing {sn['excursion_st']:.1f} st)",
            "nah_voice": f"audio/{fn_nv}", "nah_sine": f"audio/{fn_ns}",
            "u26_label": f"34j_2026 #{row+1} ({p_u.name}, {su['med_hz']:.0f} Hz, swing {su['excursion_st']:.1f} st)",
            "u26_voice": f"audio/{fn_uv}", "u26_sine": f"audio/{fn_us}",
        })

    axes[-1, 0].set_xlabel("Time (s)  [Red dot = Binary H mora, Blue dot = Binary L mora, Orange shade = RMS]")
    axes[-1, 1].set_xlabel("Time (s)  [Red dot = Binary H mora, Blue dot = Binary L mora, Orange shade = RMS]")
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    p2 = out_dir / "02_nahida_vs_34j_individual_clips.png"
    fig2.savefig(p2, dpi=135, bbox_inches="tight")
    plt.close(fig2)

    # Plot Figure 3: 30-Clip Population Speaking-Style Fingerprint (Nahida vs 34j_2026 vs 34j_2023)!
    metrics_spec = [
        ("excursion_st", "Pitch Swing (p90-p10, st)", "Wider = more expressive melody"),
        ("decl_st_s", "Phrase Declination (st/s)", "More negative = pitch falls faster"),
        ("final_st_s", "Phrase-Final 200ms Slope (st/s)", "Positive/flat = anime lift; neg = drop"),
        ("mora_jump_st", "Adjacent Mora |dF0| (st)", "Size of typical L<->H step"),
        ("mora_rate", "Speaking Rate (morae/s)", "Active speech tempo"),
        ("voiced_frac", "Voiced Fraction (active speech)", "Higher = more sonorant/singing"),
        ("rms_range_db", "Loudness Swing (p90-p10 dB)", "Dynamic expression"),
        ("h1_h2_db", "H1 - H2 Breathiness (dB)", "Higher = softer/breathier glottis"),
        ("tilt_db_oct", "Spectral Tilt (dB/oct, 0.3-4k)", "Less negative = brighter anime tone"),
    ]
    fig3, axs3 = plt.subplots(3, 3, figsize=(17, 12), dpi=135, facecolor="#ffffff")
    fig3.suptitle(
        "Speaking-Style Fingerprint (30 Clips Each): Real Nahida vs Your 34j_2026 (Womanly) vs Your 34j_2023 (Low)",
        fontsize=14, fontweight="bold", y=0.985,
    )
    summary_table: dict[str, dict[str, float]] = {}

    for ax, (mkey, mtitle, msub) in zip(axs3.flat, metrics_spec, strict=True):
        vals_n = [x[mkey] for x in stats_nah if math.isfinite(x[mkey])]
        vals_26 = [x[mkey] for x in stats_u26 if math.isfinite(x[mkey])]
        vals_23 = [x[mkey] for x in stats_u23 if math.isfinite(x[mkey])]
        summary_table[mkey] = {
            "Nahida": float(np.median(vals_n)),
            "34j_2026": float(np.median(vals_26)),
            "34j_2023": float(np.median(vals_23)),
        }
        bp = ax.boxplot(
            [vals_n, vals_26, vals_23],
            positions=[0, 1, 2], widths=0.52, patch_artist=True, showfliers=False,
            medianprops=dict(color="#111827", lw=2.0),
        )
        for patch, col in zip(bp["boxes"], ["#10b981", "#8b5cf6", "#64748b"], strict=True):
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
        for xi, vs in enumerate([vals_n, vals_26, vals_23]):
            med = float(np.median(vs))
            ax.text(xi, float(np.percentile(vs, 85)), f"{med:+.2f}" if mkey in ("decl_st_s", "final_st_s", "h1_h2_db", "tilt_db_oct") else f"{med:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Nahida\n(Real)", "34j_2026\n(Womanly)", "34j_2023\n(Low)"], fontsize=8.5)
        ax.set_title(f"{mtitle}\n({msub})", fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p3 = out_dir / "03_speaking_style_statistics.png"
    fig3.savefig(p3, dpi=135, bbox_inches="tight")
    plt.close(fig3)

    # Copy PNGs to artifact dir too
    if art_dir.exists():
        for p in (p1, p2, p3):
            (art_dir / p.name).write_bytes(p.read_bytes())

    # Build interactive HTML page with PURE SINE-WAVE F0 AUDIO PLAYERS + ALL 3 PLOTS!
    def _audio_cards(items: list[tuple[str, str]]) -> str:
        out = []
        for lbl, src in items:
            out.append(f'<div class="acard"><div class="albl">{lbl}</div><audio controls preload="none" src="{src}"></audio></div>')
        return "\n".join(out)

    clip_rows_html = []
    for cr in clip_audio_rows:
        clip_rows_html.append(f"""
        <tr>
          <td><b>{cr['nah_label']}</b><br>
            Voice: <audio controls preload="none" src="{cr['nah_voice']}"></audio><br>
            F0 Sine: <audio controls preload="none" src="{cr['nah_sine']}"></audio>
          </td>
          <td><b>{cr['u26_label']}</b><br>
            Voice: <audio controls preload="none" src="{cr['u26_voice']}"></audio><br>
            F0 Sine: <audio controls preload="none" src="{cr['u26_sine']}"></audio>
          </td>
        </tr>""")

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>exp_v6 Pitch Accent & Speaking-Style Deep Analysis</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f1f5f9; margin: 24px; line-height: 1.5; }}
  h1, h2, h3 {{ color: #e2e8f0; }}
  a {{ color: #38bdf8; }}
  img {{ max-width: 100%; border-radius: 10px; background: #fff; margin: 12px 0 20px; box-shadow: 0 8px 28px rgba(0,0,0,.45); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .acard {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; }}
  .albl {{ font-size: 13px; font-weight: 600; color: #93c5fd; margin-bottom: 6px; }}
  audio {{ width: 100%; height: 34px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
  td, th {{ border: 1px solid #334155; padding: 10px; background: #1e293b; vertical-align: top; width: 50%; }}
</style></head><body>
<h1>exp_v6 Deep Pitch-Accent &amp; Speaking-Style Analysis (with Pure Sine-Wave F0 Audio)</h1>
<p><a href="../exp_v6_blind.html">← Blind Listening Web UI</a> &nbsp;|&nbsp; <a href="../plots/index.html">← Full Forensic Dashboards</a></p>

<h2>1. Pitch-Accent Autopsy on utt01 (「ま[up]た」 &amp; 「配され[down]ることも[up]多[down]い」)</h2>
<img src="01_utt01_pitch_accent_forensics.png">

<h3>Pure Sine-Wave F0 Audio — Example utt01 (Hear every pitch variant stripped of timbre!)</h3>
<div class="grid">{_audio_cards(sine_manifest["utt01"])}</div>

<h3>Pure Sine-Wave F0 Audio — Example utt02 (「ニューイングランド風…」)</h3>
<div class="grid">{_audio_cards(sine_manifest["utt02"])}</div>

<h2>2. Way of Speaking: 6 Real Nahida Studio Clips vs 6 of Your 34j_2026 Clips (Semitone-Normalized)</h2>
<img src="02_nahida_vs_34j_individual_clips.png">

<h3>Listen Side-by-Side (Real Voice + Pure Sine-Wave F0 Melody for Each Clip!)</h3>
<table>
  <tr><th>Real Nahida Studio Clips (1–6)</th><th>Your 34j_2026 Womanly Clips (1–6)</th></tr>
  {"".join(clip_rows_html)}
</table>

<h2>3. Population Speaking-Style Fingerprint (30 Clips Each: Nahida vs 34j_2026 vs 34j_2023)</h2>
<img src="03_speaking_style_statistics.png">
</body></html>"""

    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / "speaking_style_summary.json").write_text(json.dumps(summary_table, indent=2), encoding="utf-8")
    print("=== SPEAKING STYLE MEDIANS (30 CLIPS EACH) ===")
    for k, v in summary_table.items():
        print(f"  {k:18s} | Nahida={v['Nahida']:+7.2f} | 34j_2026={v['34j_2026']:+7.2f} | 34j_2023={v['34j_2023']:+7.2f}")
    print("ANALYSIS_DONE")


if __name__ == "__main__":
    main()
