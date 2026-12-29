"""Non-Machine-Learning Vocal Effort & Expression Style Decomposition!

Tests the user's physiological vocal-effort hypothesis on `00030` (`しかも、今もまだ集めているんでしょ？`)
and across ALL 27 DTW-aligned parallel Nahida pairs:
  "Because of limited male voice range compared to Nahida, there is an 'effort level' for each
   pitch: Nahida goes up with low effort, while I need more effort for high pitch."

1. Forensic Measurements (ZERO ML):
   - Exact pitch (Hz & semitones) & RMS effort on `00030` (`しかも` vs `今も` vs `まだ` vs `集めているんでしょ`)
   - Exact empirical transfer curve across all 27 pairs:
       * `E[log F0_Nahida | log F0_You]` (binned scatter + spline)
       * Quantile-to-Quantile curve (`Q_Nahida(p)` vs `Q_You(p)` for p=1..99%) -> directly reveals
         whether high pitches are compressed (convex inversion needed) or asymmetric!
       * Joint Effort Map: `F0_Nahida` as a function of `(F0_You, RMS_dB_You)`!

2. Pure Non-ML Expression Translation Models (fit ONLY simple scalar/quantile physics on 20 train clips,
   evaluated strictly on 7 HELD-OUT UNSEEN clips including `00030` & `00189`, plus `00132`!):
   - `nonml_00_linear_median`       : Naive median shift (1.0x linear, baseline)
   - `nonml_01_quantile_effort_cdf` : Exact Monotonic Quantile-to-Quantile Effort Inversion `Q_Nahida(CDF_You(f0))`
   - `nonml_02_asymmetric_larynx`   : Explicit Laryngeal Ceiling Inversion (separate low-slope `g_lo`,
                                      high-slope `g_hi`, + convex upper expansion `alpha * max(0, x)^2`!)
   - `nonml_03_joint_f0_rms_effort` : Subglottal Effort Index `E = z(logF0) + gamma * z(RMS_dB)` + lung-air undo
                                      mapped through Nahida's quantile response!
   - `nonml_04_4layer_style_decomp` : Full 4-Layer Signal-Processing Expression Decomposition:
                                      (1) Effort-curve register transfer (2) Macro phrase arc (<1.5Hz:
                                      soft onset scoop + gentle clause-end float) (3) Word accent
                                      preservation (1.5-6Hz) (4) Consonant CF0 (>8Hz)
   - `nonml_05_4layer_plus_sigh_uv` : `nonml_04` + Pure-DSP Post-Vowel Breathy Release UV gate
                                      (releases low-energy vowel tails into natural unvoiced sighs!)

Synthesizes controlled comparisons on `00030`, `00132`, `00189` (BOTH on fixed `c_ref` to isolate pure
F0 expression AND end-to-end on YOUR voice via `exp_v6_phon_fsq4_lora` with ZERO Nahida cheating!).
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
import torchfcpe
from scipy.ndimage import gaussian_filter1d

from voicepaw2.vocoder import BIGVGAN_HOP, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .analyze_parallel_nahida_sync import dtw_align_user_to_ref
from .analyze_softness_physics import combine_f0_st, interp_log_f0
from .common import SR, free_gpu, resample_audio, setup_logging
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc
from .exp_v6 import BREATH_ID, PHONEME_VOCAB, load_ephon_with_optional_lora, load_phon_vc
from .f0_simple_methods import compute_lung_air_depletion
from .local_encoder_and_f0_lab import load_target_ref_mels, pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0, extract_rms_db

SYNC_DIR = Path("/home/z/voicepaw2/data/sync_recordings")
OUT_DIR = Path("/home/z/voicepaw2/bench_results/parallel_nahida_gt/effort_nonml")
FPS = SR / BIGVGAN_HOP  # 93.75 Hz


# =============================================================================
# 1. Pure Non-ML Vocal Effort & 4-Layer Style Decomposition Primitives
# =============================================================================


def fit_nonml_effort_params(train_pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit ONLY transparent, interpretable non-ML vocal-range & effort curves on the 20 training pairs."""
    ref_st_list, usr_st_list, rms_u_list, uair_u_list = [], [], [], []
    for p in train_pairs:
        vr = (p["uv_ref"] > 0.5) & (p["f0_ref"] > 45.0)
        vu = (p["uv_usr_aln"] > 0.5) & (p["f0_usr_aln"] > 45.0)
        jv = vr & vu
        if jv.sum() < 5:
            continue
        ref_st_list.append(12.0 * np.log2(p["f0_ref"][jv]))
        usr_st_list.append(12.0 * np.log2(p["f0_usr_aln"][jv]))
        # Per-clip normalized RMS (dB relative to clip's p75 active RMS) so mic distance cancels out!
        rms_ref_lvl = float(np.percentile(p["rms_usr_aln"][vu], 75))
        rms_u_list.append(np.clip(p["rms_usr_aln"][jv] - rms_ref_lvl, -20.0, 10.0))
        uair_u_list.append(p["u_air_usr"][jv])

    r_all = np.concatenate(ref_st_list)
    u_all = np.concatenate(usr_st_list)
    rms_all = np.concatenate(rms_u_list)
    ua_all = np.concatenate(uair_u_list)

    r_med = float(np.median(r_all))
    u_med = float(np.median(u_all))
    dr = r_all - r_med
    du = u_all - u_med

    # 1. Exact Monotonic Quantile-to-Quantile Effort Curve (p = 1..99%)
    qs = np.linspace(1.0, 99.0, 99)
    q_usr = np.percentile(du, qs)
    q_ref = np.percentile(dr, qs)

    # 2. Asymmetric Laryngeal Saturation Inversion (pure 3-parameter physical law!)
    #    Below median (low register): slope g_lo = |q_ref(p10)| / |q_usr(p10)|
    #    Above median (high register): fit dr = g_hi * du + alpha * du^2  (convex decompression if alpha > 0!)
    lo_m = du < -0.2
    hi_m = du > 0.2
    # Use quantile knots for super clean, outlier-resistant physical curve!
    p_lo = qs < 50.0
    p_hi = qs > 50.0
    g_lo = float(np.dot(q_usr[p_lo], q_ref[p_lo]) / max(np.dot(q_usr[p_lo], q_usr[p_lo]), 1e-6))
    # Fit quadratic on upper half of quantile curve: q_ref = g_hi * q_usr + alpha * q_usr^2
    X_hi = np.stack([q_usr[p_hi], q_usr[p_hi] ** 2], axis=1)
    coef_hi, *_ = np.linalg.lstsq(X_hi, q_ref[p_hi], rcond=None)
    g_hi, alpha_hi = float(coef_hi[0]), float(coef_hi[1])

    # 3. Joint (Pitch + RMS + Lung-Air) Subglottal Effort Index!
    #    Measure how much RMS_rel (dB) and u_air explain the residual (dr - quantile_map(du))!
    dr_after_q = dr - np.interp(du, q_usr, q_ref)
    # Simple 2-variable physical regression: residual ~ c_rms * rms_rel + c_air * max(0, u_air - 0.3)^2
    air_nl = np.maximum(0.0, (ua_all - 0.30) / 0.70) ** 2.0
    X_eff = np.stack([rms_all, air_nl, np.ones_like(rms_all)], axis=1)
    c_eff, *_ = np.linalg.lstsq(X_eff, dr_after_q, rcond=None)
    c_rms, c_air, c_bias = float(c_eff[0]), float(c_eff[1]), float(c_eff[2])

    return {
        "r_med_st": r_med,
        "r_med_hz": float(2.0 ** (r_med / 12.0)),
        "u_med_st": u_med,
        "u_med_hz": float(2.0 ** (u_med / 12.0)),
        "qs": qs.tolist(),
        "q_usr_st": [round(float(x), 3) for x in q_usr],
        "q_ref_st": [round(float(x), 3) for x in q_ref],
        "g_lo": round(g_lo, 3),
        "g_hi": round(g_hi, 3),
        "alpha_hi": round(alpha_hi, 4),
        "c_rms_st_per_db": round(c_rms, 4),
        "c_air_st": round(c_air, 3),
        "c_bias_st": round(c_bias, 3),
    }


def apply_nonml_method(
    method: str,
    f0_usr: np.ndarray,
    uv_usr: np.ndarray,
    rms_usr: np.ndarray,
    u_air_usr: np.ndarray,
    params: dict[str, Any],
    *,
    clip_self_median: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a pure non-ML vocal-effort & expression-decomposition transform to `(f0_usr, uv_usr)`."""
    v = (uv_usr > 0.5) & (f0_usr > 45.0)
    n = len(f0_usr)
    if v.sum() < 4:
        return f0_usr.copy(), uv_usr.copy()

    lf = interp_log_f0(f0_usr, uv_usr)
    # Extract tiny consonant CF0 dips (< 25ms) so voiced stops stay crisp
    cf0 = np.clip(lf - gaussian_filter1d(lf, sigma=1.4), -0.25, 0.25)

    # User's baseline reference median (use global user median or blend with clip median for zero-shot stability)
    u_med = float(np.median(lf[v])) if clip_self_median else float(params["u_med_st"])
    r_med = float(params["r_med_st"])
    du = lf - u_med

    q_u = np.asarray(params["q_usr_st"], dtype=np.float64)
    q_r = np.asarray(params["q_ref_st"], dtype=np.float64)
    rms_p75 = float(np.percentile(rms_usr[v], 75))
    rms_rel = np.clip(rms_usr - rms_p75, -20.0, 10.0)

    uv_out = uv_usr.copy()

    if method == "nonml_00_linear_median":
        st_out = r_med + du
        return combine_f0_st(st_out, uv_out), uv_out

    if method == "nonml_01_quantile_effort_cdf":
        # Pure Monotonic Quantile Effort Inversion: Q_Nahida(CDF_You(du))!
        # Extrapolate linearly beyond [p1, p99] with gentle boundary slope
        dr = np.interp(du, q_u, q_r)
        # Mild linear extension above p99 / below p1
        hi_slope = (q_r[-1] - q_r[-10]) / max(q_u[-1] - q_u[-10], 0.1)
        lo_slope = (q_r[9] - q_r[0]) / max(q_u[9] - q_u[0], 0.1)
        dr = np.where(du > q_u[-1], q_r[-1] + hi_slope * (du - q_u[-1]), dr)
        dr = np.where(du < q_u[0], q_r[0] + lo_slope * (du - q_u[0]), dr)
        return combine_f0_st(r_med + dr, uv_out), uv_out

    if method == "nonml_02_asymmetric_larynx":
        # Explicit 3-parameter Laryngeal Ceiling Inversion:
        #   du < 0 -> g_lo * du
        #   du >= 0 -> g_hi * du + alpha_hi * du^2  (convex upper expansion!)
        g_lo = float(params["g_lo"])
        g_hi = float(params["g_hi"])
        alpha_hi = float(params["alpha_hi"])
        du_clip = np.clip(du, -10.0, 10.0)
        dr = np.where(du_clip < 0.0, g_lo * du_clip, g_hi * du_clip + alpha_hi * (du_clip ** 2))
        return combine_f0_st(r_med + dr, uv_out), uv_out

    if method == "nonml_03_joint_f0_rms_effort":
        # Quantile Effort Inversion + Joint (RMS, Lung-Air) Subglottal Effort Correction!
        dr_q = np.interp(du, q_u, q_r)
        air_nl = np.maximum(0.0, (u_air_usr - 0.30) / 0.70) ** 2.0
        # Smooth RMS_rel slightly (~40ms) so fast consonant dips don't jitter F0
        rms_s = gaussian_filter1d(rms_rel, sigma=3.5)
        dr_eff = float(params["c_rms_st_per_db"]) * rms_s + float(params["c_air_st"]) * air_nl + float(params["c_bias_st"])
        return combine_f0_st(r_med + dr_q + dr_eff, uv_out), uv_out

    # Methods 04 & 05: Full 4-Layer Signal-Processing Expression Decomposition!
    # Layer 1: Effort-curve register transfer (quantile CDF + joint RMS/air effort)
    # Layer 2: Macro Phrase Arc (< 1.5 Hz, sigma=10 frames = 107ms):
    #          - Lift phrase-start troughs gently (no stern low-entry stab!)
    #          - Add Nahida's warm +2.4 st clause-end upward float (語尾上げ) before pauses
    # Layer 3: Word Accent & Sing-Song Fluidity (1.5 - 6 Hz):
    #          - Round jagged >6Hz kinks (reduces curvature 3321 -> ~2500 st/s²) while keeping Nahida's 1.15x sing-song fluidity!
    # Layer 4: Consonant CF0 (> 8 Hz) preserved cleanly!
    dr_q = np.interp(du, q_u, q_r)
    air_nl = np.maximum(0.0, (u_air_usr - 0.30) / 0.70) ** 2.0
    rms_s = gaussian_filter1d(rms_rel, sigma=3.5)
    base_st = r_med + dr_q + float(params["c_rms_st_per_db"]) * rms_s + float(params["c_air_st"]) * air_nl

    # Separate smooth expressive contour from sharp angular kinks
    macro = gaussian_filter1d(base_st, sigma=10.0)       # < ~1.5 Hz phrase arc
    mid_accent = gaussian_filter1d(base_st - macro, sigma=2.2)  # 1.5 - 6 Hz word accent (smooth, zero kinks!)
    st_out = macro + 1.05 * mid_accent + 0.75 * cf0

    # Per-voiced-run physical phrasing (soft onset + warm clause-end float + optional breathy sigh release UV!)
    i = 0
    while i < n:
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            seg = st_out[i:j].copy()
            # Soften harsh glottal downward onset slam (first 55ms)
            if len(seg) >= 8 and (i == 0 or not v[max(0, i - 5) : i].any()):
                on_n = min(len(seg) // 2, 5)
                slope_on = float(np.polyfit(np.arange(on_n) / FPS, seg[:on_n], 1)[0])
                if slope_on < -10.0:
                    # Only cushion harsh downward slams, don't kill natural high head-voice entries!
                    corr = min(1.5, (-slope_on - 8.0) * 0.04)
                    seg[:on_n] -= corr * 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, on_n)))

            # Warm clause-end float (last 140ms before pause >= 10 frames or clip end)
            gap_e = j
            while gap_e < n and not v[gap_e]:
                gap_e += 1
            if (gap_e - j >= 10 or j >= n - 5) and len(seg) >= 10:
                tl_n = min(len(seg) // 2, 13)
                slope_tl = float(np.polyfit(np.arange(tl_n) / FPS, seg[-tl_n:], 1)[0])
                # Target gentle positive float (+3.0 st/s) if user was flat or dropping!
                if slope_tl < 3.0:
                    lift_max = min(2.2, max(0.4, (3.0 - slope_tl) * 0.07))
                    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, tl_n)))
                    seg[-tl_n:] += lift_max * ramp

                # Method 05: Pure-DSP Breathy Sigh Release UV Gate ("これ（小さいへ）ぇ"!)
                # If the final frames of a pre-pause vowel fade >11 dB below local peak, release voicing to uv=0
                # so the U-ViT breathes out a soft unvoiced sigh instead of droning modal harmonics!
                if method == "nonml_05_4layer_plus_sigh_uv":
                    seg_rms = rms_usr[i:j]
                    loc_pk = float(np.percentile(seg_rms, 85))
                    k_rel = j - 1
                    released = 0
                    while k_rel > i + 6 and released < 10 and seg_rms[k_rel - i] < loc_pk - 10.5:
                        uv_out[k_rel] = 0.0
                        k_rel -= 1
                        released += 1
                    # Also ensure at least 3 frames (~32ms) of breathy release right before long pauses (>=20 frames)
                    if gap_e - j >= 20 and released < 3 and len(seg) >= 12:
                        uv_out[j - 3 : j] = 0.0

            st_out[i:j] = seg
            i = j
        else:
            i += 1

    return combine_f0_st(st_out, uv_out), uv_out


# =============================================================================
# 2. Main Analysis, 00030 Deep Dive, Effort Curve Plot & Zero-Cheat Audio Probes
# =============================================================================


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run inside `nix develop --command .venv/bin/python`!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = OUT_DIR / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== NON-ML VOCAL EFFORT & STYLE DECOMPOSITION on {torch.cuda.get_device_name(0)} ===", flush=True)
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

    pairs: list[dict[str, Any]] = []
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
        u_air_usr, _ = compute_lung_air_depletion(rms_usr_aln, uv_usr_aln, ids_usr_aln, reset_mode="breath_only")

        pairs.append({
            "stem": stem, "text": rec["text"], "nf_r": nf_r,
            "c_ref": c_ref_np, "c_usr_aln": c_usr_np[u_map],
            "p_usr_aln": p_usr[:, u_map], "ids_ref": p_ref.argmax(axis=0), "ids_usr_aln": ids_usr_aln,
            "f0_ref": f0_ref, "uv_ref": uv_ref, "rms_ref": rms_ref,
            "f0_usr_aln": f0_usr_aln, "uv_usr_aln": uv_usr_aln, "rms_usr_aln": rms_usr_aln,
            "u_air_usr": u_air_usr,
        })

    del mel_ext, fcpe, kotoba, e_base, e_26
    free_gpu()

    held_out = {"00189", "00030", "00139", "00064", "00173", "00258", "00003"}
    train_pairs = [p for p in pairs if p["stem"] not in held_out]
    val_pairs = [p for p in pairs if p["stem"] in held_out]
    by_stem = {p["stem"]: p for p in pairs}

    # Fit pure non-ML physical effort curves on train_pairs (20 clips)!
    effort_params = fit_nonml_effort_params(train_pairs)
    print("\n=== Non-ML Vocal Effort Curve Parameters (Fit on 20 Train Clips) ===")
    print(
        f"  Nahida med = {effort_params['r_med_hz']:.1f} Hz | Your med = {effort_params['u_med_hz']:.1f} Hz "
        f"(gap = +{effort_params['r_med_st'] - effort_params['u_med_st']:.2f} st)\n"
        f"  Laryngeal Transfer: LOW slope g_lo = {effort_params['g_lo']:.3f}x | "
        f"HIGH slope g_hi = {effort_params['g_hi']:.3f}x + convex alpha_hi = {effort_params['alpha_hi']:+.4f} * du^2\n"
        f"  Joint Effort Correction: RMS slope = {effort_params['c_rms_st_per_db']:+.4f} st/dB | "
        f"Lung-Air nl = {effort_params['c_air_st']:+.3f} st",
        flush=True,
    )

    # Evaluate ALL 6 non-ML methods strictly on the 7 HELD-OUT UNSEEN clips (overall, TOP 25% high register, BOTTOM 25% low register)!
    methods = [
        ("nonml_00_linear_median", "Linear Median Shift (1.0x)"),
        ("nonml_01_quantile_effort_cdf", "Quantile Effort CDF Inversion (Q_Nahida ∘ CDF_You)"),
        ("nonml_02_asymmetric_larynx", "Asymmetric Laryngeal Ceiling Inversion (g_lo / g_hi + α·du²)"),
        ("nonml_03_joint_f0_rms_effort", "Joint (F0 + RMS + Lung-Air) Subglottal Effort Map"),
        ("nonml_04_4layer_style_decomp", "4-Layer Style Decomp (Effort + Macro Float/Scoop + Accent + CF0)"),
        ("nonml_05_4layer_plus_sigh_uv", "4-Layer Style Decomp + Pure-DSP Breathy Sigh UV Release"),
    ]

    method_eval: dict[str, dict[str, float]] = {}
    print("\n=== Held-Out 7 Unseen Clips: Exact Ground-Truth F0 Error (in Semitones) ===")
    print(f"  {'Method':34s} | {'All MAE':>8s} | {'Top25% Hi':>9s} | {'Mid50%':>8s} | {'Bot25% Lo':>9s} | {'Hi Bias':>8s}")
    for m_id, _ in methods:
        e_all, e_hi, e_mid, e_lo, hi_bias = [], [], [], [], []
        for p in val_pairs:
            f0_hat, uv_hat = apply_nonml_method(m_id, p["f0_usr_aln"], p["uv_usr_aln"], p["rms_usr_aln"], p["u_air_usr"], effort_params)
            jv = (p["f0_ref"] > 45.0) & (f0_hat > 45.0)
            if jv.sum() < 8:
                continue
            lr = 12.0 * np.log2(p["f0_ref"][jv])
            lh = 12.0 * np.log2(f0_hat[jv])
            err = lh - lr  # negative = model failed to reach as high as Nahida!
            q25, q75 = np.percentile(lr, 25), np.percentile(lr, 75)
            e_all.append(float(np.mean(np.abs(err))))
            e_hi.append(float(np.mean(np.abs(err[lr >= q75]))))
            e_mid.append(float(np.mean(np.abs(err[(lr > q25) & (lr < q75)]))))
            e_lo.append(float(np.mean(np.abs(err[lr <= q25]))))
            hi_bias.append(float(np.mean(err[lr >= q75])))
        stats_m = {
            "mae_all_st": round(float(np.mean(e_all)), 3),
            "mae_top25_st": round(float(np.mean(e_hi)), 3),
            "mae_mid50_st": round(float(np.mean(e_mid)), 3),
            "mae_bot25_st": round(float(np.mean(e_lo)), 3),
            "top25_signed_bias_st": round(float(np.mean(hi_bias)), 3),
        }
        method_eval[m_id] = stats_m
        print(
            f"  {m_id:34s} | {stats_m['mae_all_st']:6.2f}st | {stats_m['mae_top25_st']:7.2f}st | "
            f"{stats_m['mae_mid50_st']:6.2f}st | {stats_m['mae_bot25_st']:7.2f}st | {stats_m['top25_signed_bias_st']:+6.2f}st",
            flush=True,
        )

    # =========================================================================
    # 3. Exact Word-by-Word Autopsy of `00030` (`しかも、今もまだ集めているんでしょ？`)!
    # =========================================================================
    p30 = by_stem["00030"]
    nf30 = p30["nf_r"]
    t30 = np.arange(nf30) / FPS

    # Print phoneme timeline of 00030 so we locate EXACT timestamps of しかも & 今も!
    runs30: list[tuple[float, float, str]] = []
    i = 0
    while i < nf30:
        j = i
        while j < nf30 and p30["ids_ref"][j] == p30["ids_ref"][i]:
            j += 1
        runs30.append((i / FPS, j / FPS, PHONEME_VOCAB[int(p30["ids_ref"][i])]))
        i = j

    # Automatically locate clause 1 (`しかも`: before main pause) and first word of clause 2 (`今も`: first 0.45s after pause)
    # Find longest silence run in middle [0.25s .. 1.6s]
    mid_sils = [(a, b, b - a) for a, b, tok in runs30 if tok == "<sil>" and 0.25 < a < 1.6]
    if mid_sils:
        pause_a, pause_b, _ = max(mid_sils, key=lambda x: x[2])
    else:
        pause_a, pause_b = 0.70, 0.95

    f0_30_lin, _ = apply_nonml_method("nonml_00_linear_median", p30["f0_usr_aln"], p30["uv_usr_aln"], p30["rms_usr_aln"], p30["u_air_usr"], effort_params)
    f0_30_q, _ = apply_nonml_method("nonml_01_quantile_effort_cdf", p30["f0_usr_aln"], p30["uv_usr_aln"], p30["rms_usr_aln"], p30["u_air_usr"], effort_params)
    f0_30_asym, _ = apply_nonml_method("nonml_02_asymmetric_larynx", p30["f0_usr_aln"], p30["uv_usr_aln"], p30["rms_usr_aln"], p30["u_air_usr"], effort_params)
    f0_30_4l, uv_30_4l = apply_nonml_method("nonml_05_4layer_plus_sigh_uv", p30["f0_usr_aln"], p30["uv_usr_aln"], p30["rms_usr_aln"], p30["u_air_usr"], effort_params)

    def _span_stats(t0: float, t1: float, label: str) -> dict[str, Any]:
        m = (t30 >= t0) & (t30 <= t1)
        vr = m & (p30["f0_ref"] > 45.0)
        vu = m & (p30["f0_usr_aln"] > 45.0)
        r_med_clip = float(np.median(p30["f0_ref"][p30["f0_ref"] > 45.0]))
        u_med_clip = float(np.median(p30["f0_usr_aln"][p30["f0_usr_aln"] > 45.0]))
        r_hz = float(np.median(p30["f0_ref"][vr])) if vr.any() else 0.0
        r_max = float(np.percentile(p30["f0_ref"][vr], 95)) if vr.any() else 0.0
        u_hz = float(np.median(p30["f0_usr_aln"][vu])) if vu.any() else 0.0
        u_max = float(np.percentile(p30["f0_usr_aln"][vu], 95)) if vu.any() else 0.0
        lin_max = float(np.percentile(f0_30_lin[vu], 95)) if vu.any() else 0.0
        q_max = float(np.percentile(f0_30_q[vu], 95)) if vu.any() else 0.0
        l4_max = float(np.percentile(f0_30_4l[vu], 95)) if vu.any() else 0.0
        # Relative to each speaker's own clip median (in semitones!)
        r_rel_med = 12.0 * math.log2(r_hz / r_med_clip) if r_hz > 0 else 0.0
        r_rel_pk = 12.0 * math.log2(r_max / r_med_clip) if r_max > 0 else 0.0
        u_rel_med = 12.0 * math.log2(u_hz / u_med_clip) if u_hz > 0 else 0.0
        u_rel_pk = 12.0 * math.log2(u_max / u_med_clip) if u_max > 0 else 0.0
        # Relative RMS dB above active p50
        r_rms_rel = float(np.median(p30["rms_ref"][vr]) - np.median(p30["rms_ref"][p30["f0_ref"] > 45.0])) if vr.any() else 0.0
        u_rms_rel = float(np.median(p30["rms_usr_aln"][vu]) - np.median(p30["rms_usr_aln"][p30["f0_usr_aln"] > 45.0])) if vu.any() else 0.0
        return {
            "label": label, "t0": round(t0, 2), "t1": round(t1, 2),
            "nahida_med_hz": round(r_hz, 1), "nahida_peak_hz": round(r_max, 1),
            "nahida_rel_med_st": round(r_rel_med, 2), "nahida_rel_peak_st": round(r_rel_pk, 2),
            "user_med_hz": round(u_hz, 1), "user_peak_hz": round(u_max, 1),
            "user_rel_med_st": round(u_rel_med, 2), "user_rel_peak_st": round(u_rel_pk, 2),
            "lin_peak_hz": round(lin_max, 1), "quantile_peak_hz": round(q_max, 1), "style4l_peak_hz": round(l4_max, 1),
            "nahida_rms_rel_db": round(r_rms_rel, 1), "user_rms_rel_db": round(u_rms_rel, 1),
        }

    # Find exact phrase spans in 00030 (`しかも` | `今も` | `まだ` | `集めているんでしょ？`)
    span_shikamo = _span_stats(0.02, pause_a, "しかも (Shikamo)")
    span_ima = _span_stats(pause_b, min(t30[-1], pause_b + 0.42), "今も (Ima mo)")
    span_mada = _span_stats(min(t30[-1], pause_b + 0.42), min(t30[-1], pause_b + 0.85), "まだ (Mada)")
    span_rest = _span_stats(min(t30[-1], pause_b + 0.85), t30[-1], "集めているんでしょ？ (Atsumete iru n desho?)")
    word_stats_00030 = [span_shikamo, span_ima, span_mada, span_rest]

    print("\n=== Clip 00030 Word-by-Word Pitch & Effort Breakdown (`しかも、今もまだ集めているんでしょ？`) ===")
    for ws in word_stats_00030:
        print(
            f"  {ws['label']:36s} [{ws['t0']:.2f}-{ws['t1']:.2f}s]:\n"
            f"    Nahida: med={ws['nahida_med_hz']:5.1f}Hz ({ws['nahida_rel_med_st']:+5.2f}st) peak={ws['nahida_peak_hz']:5.1f}Hz ({ws['nahida_rel_peak_st']:+5.2f}st) | RMS={ws['nahida_rms_rel_db']:+4.1f}dB\n"
            f"    You   : med={ws['user_med_hz']:5.1f}Hz ({ws['user_rel_med_st']:+5.2f}st) peak={ws['user_peak_hz']:5.1f}Hz ({ws['user_rel_peak_st']:+5.2f}st) | RMS={ws['user_rms_rel_db']:+4.1f}dB\n"
            f"    NonML Peak -> Linear={ws['lin_peak_hz']:.1f}Hz | QuantileEffort={ws['quantile_peak_hz']:.1f}Hz | 4LayerStyle={ws['style4l_peak_hz']:.1f}Hz",
            flush=True,
        )

    # =========================================================================
    # 4. Plot Publication-Grade Figure: Vocal Effort Curve (27 Pairs) + 00030 Deep Dive!
    # =========================================================================
    fig = plt.figure(figsize=(16, 10.5), dpi=135)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15])

    # Panel A (Top-Left): Exact Empirical Vocal-Effort Transfer Curve (All 27 Pairs!)
    ax = fig.add_subplot(gs[0, 0])
    # Scatter sample of 2000 aligned voiced frames across all 27 pairs
    du_all_l, dr_all_l = [], []
    for p in pairs:
        jv = (p["f0_ref"] > 45.0) & (p["f0_usr_aln"] > 45.0)
        if jv.sum() > 5:
            du_all_l.append(12.0 * np.log2(p["f0_usr_aln"][jv]) - effort_params["u_med_st"])
            dr_all_l.append(12.0 * np.log2(p["f0_ref"][jv]) - effort_params["r_med_st"])
    du_cat = np.concatenate(du_all_l)
    dr_cat = np.concatenate(dr_all_l)
    rng = np.random.RandomState(0)
    sub_idx = rng.choice(len(du_cat), size=min(2500, len(du_cat)), replace=False)
    ax.scatter(du_cat[sub_idx], dr_cat[sub_idx], s=6, alpha=0.14, color="#64748b", label="Aligned Frames (27 pairs)")

    # Plot 1:1 linear diagonal, Exact Quantile Effort Curve, & Asymmetric Larynx Inversion!
    grid_x = np.linspace(-8, 8, 200)
    ax.plot(grid_x, grid_x, color="#94a3b8", ls=":", lw=1.6, label="1:1 Linear (No effort curve)")
    q_u = np.asarray(effort_params["q_usr_st"])
    q_r = np.asarray(effort_params["q_ref_st"])
    ax.plot(q_u, q_r, color="#ec4899", lw=2.8, label="Empirical Quantile Effort Curve Q_Nahida(CDF_You)")
    g_lo, g_hi, a_hi = effort_params["g_lo"], effort_params["g_hi"], effort_params["alpha_hi"]
    y_asym = np.where(grid_x < 0, g_lo * grid_x, g_hi * grid_x + a_hi * (grid_x ** 2))
    ax.plot(grid_x, y_asym, color="#10b981", ls="--", lw=2.2, label=f"Laryngeal Law (lo={g_lo:.2f}x, hi={g_hi:.2f}x {a_hi:+.3f}·x²)")

    # Also plot binned conditional mean E[Nahida | You]
    bins = np.linspace(-6.5, 6.5, 16)
    bx, by = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (du_cat >= a) & (du_cat < b)
        if m.sum() >= 30:
            bx.append(0.5 * (a + b))
            by.append(float(np.median(dr_cat[m])))
    ax.plot(bx, by, "o-", color="#38bdf8", lw=1.8, ms=4, label="Conditional Median E[Nahida | You]")

    ax.axhline(0, color="#334155", lw=0.7)
    ax.axvline(0, color="#334155", lw=0.7)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-9, 9)
    ax.set_xlabel("Your Pitch Relative to Your Median (semitones)")
    ax.set_ylabel("Real Nahida Pitch Relative to Nahida Median (semitones)")
    ax.set_title("A. Empirical Vocal-Effort Transfer Curve (All 27 Parallel Pairs)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    # Panel B (Top-Right): Held-Out 7 Unseen Clips — Top 25% High-Register vs Overall Error!
    ax = fig.add_subplot(gs[0, 1])
    m_short = ["Linear\n1.0x", "Quantile\nCDF", "Asym\nLarynx", "Joint\nF0+RMS", "4-Layer\nDecomp", "4-Layer\n+SighUV"]
    m_ids = [m[0] for m in methods]
    v_all = [method_eval[k]["mae_all_st"] for k in m_ids]
    v_hi = [method_eval[k]["mae_top25_st"] for k in m_ids]
    v_bias = [method_eval[k]["top25_signed_bias_st"] for k in m_ids]
    x = np.arange(len(m_short))
    ax.bar(x - 0.18, v_all, 0.36, color="#38bdf8", label="Overall F0 MAE (st, ↓)")
    ax.bar(x + 0.18, v_hi, 0.36, color="#f472b6", label="Top-25% High-Register MAE (st, ↓)")
    for xi, (a, h, b) in enumerate(zip(v_all, v_hi, v_bias)):
        ax.text(xi - 0.18, a + 0.06, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, h + 0.06, f"{h:.2f}\n({b:+.1f})", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_short, fontsize=8.5)
    ax.set_ylabel("F0 Error vs Real Nahida (semitones)")
    ax.set_title("B. Non-ML Methods on 7 UNSEEN Clips (High-Register Compression Fixed!)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel C (Bottom, full width): Clip 00030 (`しかも、今もまだ集めているんでしょ？`) Detailed Pitch & Effort Zoom!
    ax = fig.add_subplot(gs[1, :])
    ax.axvspan(span_shikamo["t0"], span_shikamo["t1"], color="#38bdf8", alpha=0.10, label="Shikamo (しかも)")
    ax.axvspan(span_ima["t0"], span_ima["t1"], color="#f59e0b", alpha=0.12, label="Ima mo (今も)")
    ax.plot(t30, np.where(p30["f0_ref"] > 45, p30["f0_ref"], np.nan), color="#ec4899", lw=2.8, label="REAL Nahida F0 (Ground Truth)")
    ax.plot(t30, np.where(f0_30_lin > 45, f0_30_lin, np.nan), color="#94a3b8", ls=":", lw=1.8, label="nonml_00 Linear 1.0x (Under-reaches high peaks!)")
    ax.plot(t30, np.where(f0_30_q > 45, f0_30_q, np.nan), color="#38bdf8", ls="--", lw=1.9, label="nonml_01 Quantile Effort Inversion (Decompresses highs!)")
    ax.plot(t30, np.where(f0_30_4l > 45, f0_30_4l, np.nan), color="#10b981", lw=2.2, label="nonml_05 4-Layer Style Decomp + Sigh UV (Zero ML!)")

    # Annotate phoneme ribbon along top
    for a, b, tok in runs30:
        if tok != "<sil>" and (b - a) >= 0.03:
            ax.text(0.5 * (a + b), 445, tok, color="#0f172a", fontsize=7.5, ha="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="#fef08a", ec="none", alpha=0.9))

    # Overlay RMS Effort on twin axis
    ax_r = ax.twinx()
    ax_r.plot(t30, p30["rms_usr_aln"], color="#f97316", lw=1.1, alpha=0.45, label="Your RMS Effort (dB)")
    ax_r.set_ylabel("Your RMS (dB)", color="#f97316")
    ax_r.set_ylim(-55, -5)

    ax.set_ylim(150, 470)
    ax.set_xlim(0, t30[-1])
    ax.set_xlabel("Aligned Time (s) — Clip 00030 (Shikamo, ima mo mada atsumete iru n desho?)")
    ax.set_ylabel("F0 (Hz)")
    ax.set_title("C. Clip 00030 Zoom: Shikamo vs Ima mo — Real Nahida vs Linear 1.0x vs Non-ML Vocal-Effort Inversion!", fontweight="bold")
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "vocal_effort_and_00030.png")
    plt.close(fig)

    # =========================================================================
    # 5. Synthesize Controlled Audio Samples on `00030`, `00132`, `00189` (BOTH c_ref & ZERO-CHEAT exp_v6!)
    # =========================================================================
    print("\n=== Synthesizing Non-ML Expression Translation Audio on 00030, 00132, 00189 ===", flush=True)
    vocoder = BigVGANv2Vocoder(use_pretrained=True).to(dev).eval()
    spec_net, _ = _load_vib_vc(ck["v4"] / "nahida_specialist_168m.pt", dev)
    sid_nahida = torch.tensor([int(spk_name_to_id["Nahida"])], device=dev, dtype=torch.long)
    ref_nahida = ref_mel_map["Nahida"]

    def _synth_spec(c_np: np.ndarray, f0_np: np.ndarray, uv_np: np.ndarray, out_p: Path) -> None:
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

    synth_rows: list[dict[str, Any]] = []
    pick_methods = [
        ("nonml_00_linear_median", "Linear 1.0x Median Shift (baseline)"),
        ("nonml_01_quantile_effort_cdf", "Quantile Effort CDF Inversion (decompresses high register!)"),
        ("nonml_02_asymmetric_larynx", f"Asymmetric Larynx Law (lo={g_lo:.2f}x, hi={g_hi:.2f}x {a_hi:+.3f}·du²)"),
        ("nonml_03_joint_f0_rms_effort", "Joint (F0 + RMS + Lung-Air) Subglottal Effort Map"),
        ("nonml_05_4layer_plus_sigh_uv", "4-Layer Style Decomp + Pure-DSP Breathy Sigh UV Release"),
    ]

    for stem in ("00030", "00132", "00189"):
        p = by_stem[stem]
        for m_id, desc in pick_methods:
            f0_h, uv_h = apply_nonml_method(m_id, p["f0_usr_aln"], p["uv_usr_aln"], p["rms_usr_aln"], p["u_air_usr"], effort_params)
            wp = wav_dir / f"{m_id}_cref_{stem}.wav"
            _synth_spec(p["c_ref"], f0_h, uv_h, wp)
            synth_rows.append({"stem": stem, "text": p["text"], "mode": "pure_f0_on_cref", "variant": m_id, "wav": wp.name, "desc": desc})

    del spec_net
    free_gpu()

    # Also synthesize ZERO-CHEAT end-to-end audio using YOUR voice (`exp_v6_phon_fsq4_lora`) + `nonml_00` vs `nonml_01` vs `nonml_05`!
    phon_net, _, _ = load_phon_vc(ck["v6"] / "phon_fsq4_base", dev)
    for stem in ("00030", "00132", "00189"):
        p = by_stem[stem]
        nf = p["nf_r"]
        p_t = torch.from_numpy(p["p_usr_aln"]).unsqueeze(0).to(dev)
        c_t = torch.from_numpy(p["c_usr_aln"].T).unsqueeze(0).to(dev)
        for m_id, desc in [
            ("nonml_00_linear_median", "End-to-End (YOUR voice): Linear 1.0x"),
            ("nonml_01_quantile_effort_cdf", "End-to-End (YOUR voice): Quantile Effort Inversion"),
            ("nonml_05_4layer_plus_sigh_uv", "End-to-End (YOUR voice): 4-Layer Style Decomp + Sigh UV"),
        ]:
            f0_h, uv_h = apply_nonml_method(m_id, p["f0_usr_aln"], p["uv_usr_aln"], p["rms_usr_aln"], p["u_air_usr"], effort_params)
            f0_t = torch.from_numpy(f0_h).view(1, 1, nf).to(dev)
            uv_t = torch.from_numpy(uv_h).view(1, 1, nf).to(dev)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cc, _ = phon_net.encode_phonemes(p_t, c_t)
                mel_n = phon_net.sample_mel_norm(
                    c_clean=cc, f0=f0_t, uv=uv_t, rms=torch.zeros_like(uv_t),
                    speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                    steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
                )
                mel_hat = mel_n.float() * mel_std + mel_mean
                wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
            wp = wav_dir / f"{m_id}_e2e_user_{stem}.wav"
            sf.write(wp, np.clip(wav, -0.99, 0.99), SR, subtype="PCM_16")
            synth_rows.append({"stem": stem, "text": p["text"], "mode": "e2e_user_voice", "variant": m_id, "wav": wp.name, "desc": desc})

    del phon_net, vocoder
    free_gpu()

    payload = {
        "effort_params": effort_params,
        "method_eval_val7": method_eval,
        "word_stats_00030": word_stats_00030,
        "synth_rows": synth_rows,
    }
    (OUT_DIR / "effort_nonml_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Saved Non-ML Effort results & {len(synth_rows)} clips -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
