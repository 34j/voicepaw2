"""Simple, transparent, zero-neural mathematical F0 transforms + interactive manual sculpting.

All transforms operate on frame-level F0 (93.75 Hz, BIGVGAN_HOP=256 @ 24 kHz) and preserve
exact Japanese word-level pitch accent (no Gaussian ringing, no 5-level deadzone!).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from voicepaw2.vocoder import BIGVGAN_HOP

from .common import SR
from .exp_v6 import BREATH_ID, PHONEME_VOCAB, SIL_ID

VOWEL_IDS = {PHONEME_VOCAB.index(v) for v in ("a", "i", "u", "e", "o", "N")}

TARGET_F0_DEFAULTS: dict[str, dict[str, float]] = {
    "Nahida": {"med_hz": 276.0, "std_log": 0.203, "floor_hz": 200.0, "ceil_hz": 370.0, "decl_st_s": -2.2},
    "Furina": {"med_hz": 265.0, "std_log": 0.215, "floor_hz": 185.0, "ceil_hz": 365.0, "decl_st_s": -2.3},
    "Klee": {"med_hz": 335.0, "std_log": 0.220, "floor_hz": 240.0, "ceil_hz": 460.0, "decl_st_s": -1.8},
    "Navia": {"med_hz": 245.0, "std_log": 0.200, "floor_hz": 170.0, "ceil_hz": 340.0, "decl_st_s": -2.5},
}


def find_breath_groups(uv: np.ndarray, phon_ids: np.ndarray | None = None, min_gap_frames: int = 14) -> list[tuple[int, int]]:
    """Split frame sequence into breath groups ONLY on true unvoiced gaps (`uv == 0`, >=150ms).

    CRITICAL: Never split while `uv == 1` (even if `phon_ids` predicts `<sil>` during a fading vowel
    tail), otherwise per-group slope/lift transforms create huge single-frame F0 cliffs mid-vowel!
    """
    n = len(uv)
    gap = uv <= 0.5

    groups: list[tuple[int, int]] = []
    cur_s = 0
    i = 0
    while i < n:
        if gap[i]:
            j = i
            while j < n and gap[j]:
                j += 1
            if (j - i) >= min_gap_frames:
                if i > cur_s:
                    groups.append((cur_s, i))
                cur_s = j
            i = j
        else:
            i += 1
    if cur_s < n:
        groups.append((cur_s, n))
    return groups if groups else [(0, n)]


def extract_mora_nuclei(
    f0_hz: np.ndarray,
    uv: np.ndarray,
    phon_ids: np.ndarray,
    *,
    step_thresh_st: float = 1.1,
) -> list[dict[str, Any]]:
    """Extract vowel/N mora nuclei + clean binary L(0)/H(1) tags per breath group (zero smearing!)."""
    nf = len(f0_hz)
    morae: list[dict[str, Any]] = []
    i = 0
    while i < nf:
        tok = int(phon_ids[i])
        if tok in VOWEL_IDS:
            j = i
            while j < nf and int(phon_ids[j]) == tok:
                j += 1
            seg = f0_hz[i:j]
            v = (seg > 45.0) & (uv[i:j] > 0.5)
            if (j - i) >= 2 and v.sum() >= 2:
                mhz = float(np.median(seg[v]))
                morae.append({
                    "start": i,
                    "end": j,
                    "mid": 0.5 * (i + j),
                    "time_s": float(0.5 * (i + j) * BIGVGAN_HOP / SR),
                    "phon": PHONEME_VOCAB[tok],
                    "src_hz": mhz,
                    "hl": 0,
                    "group": 0,
                })
            i = j
        else:
            i += 1

    # Assign breath groups
    groups: list[list[int]] = []
    for mi, m in enumerate(morae):
        if not groups:
            groups.append([mi])
            continue
        prev = morae[groups[-1][-1]]
        gap_ids = phon_ids[prev["end"] : m["start"]]
        has_br = bool(np.any(gap_ids == BREATH_ID))
        long_sil = (m["start"] - prev["end"]) >= 16 and bool(np.mean(gap_ids == SIL_ID) > 0.5)
        if has_br or long_sil:
            groups.append([mi])
        else:
            groups[-1].append(mi)

    for gi, grp in enumerate(groups):
        for mi in grp:
            morae[mi]["group"] = gi
        if len(grp) == 1:
            morae[grp[0]]["hl"] = 0
            continue
        vals = np.array([12.0 * math.log2(morae[k]["src_hz"] / 100.0) for k in grp], dtype=np.float64)
        ts = np.array([morae[k]["time_s"] for k in grp], dtype=np.float64)
        # Mild declination compensation ONLY on groups >= 5 morae (capped so short words like 'また' stay untouched!)
        if len(grp) >= 5 and (ts[-1] - ts[0]) > 0.55:
            slope = float(np.polyfit(ts, vals, 1)[0])
            decl = max(-3.0, min(0.0, slope))
            vals_d = vals - decl * (ts - ts[0]) * 0.55
        else:
            vals_d = vals.copy()

        med_g = float(np.median(vals_d))
        hl = (vals_d > med_g).astype(int)
        for ki in range(1, len(grp)):
            d = vals_d[ki] - vals_d[ki - 1]
            if d >= step_thresh_st:
                hl[ki] = 1
                if vals_d[ki - 1] <= med_g + 0.5:
                    hl[ki - 1] = 0
            elif d <= -step_thresh_st:
                hl[ki] = 0
                hl[ki - 1] = 1
        for ki, mi in enumerate(grp):
            morae[mi]["hl"] = int(hl[ki])

    return morae


def _soft_clamp_hz(f0: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Smooth tanh compression near floor/ceiling so pitch never hard-clips flat."""
    mid = math.sqrt(lo * hi)
    half_log = 0.5 * math.log(hi / max(lo, 1.0))
    lf = np.log(np.maximum(f0, 1.0))
    z = (lf - math.log(mid)) / max(half_log, 0.05)
    # Linear inside [-0.75, +0.75], smooth tanh saturation beyond
    z_out = np.where(np.abs(z) <= 0.75, z, np.sign(z) * (0.75 + 0.25 * np.tanh((np.abs(z) - 0.75) / 0.25)))
    return np.exp(math.log(mid) + z_out * half_log).astype(np.float32)


def compute_lung_air_depletion(
    rms_db: np.ndarray,
    uv: np.ndarray,
    phon_ids: np.ndarray | None = None,
    *,
    reset_mode: str = "breath_only",  # "breath_only" | "every_pause" | "whole_clip"
    energy_exp: float = 1.0,
    leaky_refill: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized cumulative used lung air `u(t) in [0, 1]` and local energy sag `sag_db(t) >= 0`.

    - `breath_only`: Resets lung air ONLY when `E_phon` detected a real `<breath>` inhalation
      (or an extreme unvoiced pause >= 550ms). A brief silent pause WITHOUT breathing (like
      `また -> 東寺`) does NOT refill the lungs!
    - `every_pause`: Resets on every unvoiced gap >= 150ms.
    - `whole_clip`: Single continuous depletion across the entire clip (no resets).
    - `leaky_refill > 0`: Uses continuous leaky-tank physics instead of hard 0..1 per-cycle reset,
      where `<breath>` refills by `min(1.0, refill_amount)` and speech burns air proportional to `RMS^energy_exp`.
    """
    nf = len(rms_db)
    v = uv > 0.5
    # Linear active energy above -55 dBFS floor
    e_lin = np.where(v, np.maximum(0.0, (10.0 ** (rms_db.astype(np.float64) / 20.0)) - 10.0 ** (-55.0 / 20.0)), 0.0)
    burn = e_lin ** float(max(0.25, energy_exp))

    # Smooth active RMS for energy-sag measurement (~65ms window, preserves syllable envelope without frame noise)
    rms_s = gaussian_filter1d(rms_db.astype(np.float64), sigma=2.5)
    if v.sum() >= 6:
        ref_db = float(np.percentile(rms_s[v], 75))
    else:
        ref_db = -20.0
    sag_db = np.where(v, np.clip(ref_db - rms_s, 0.0, 20.0), 0.0).astype(np.float32)

    # Identify inhale/reset intervals
    resets: list[tuple[int, int]] = []
    if reset_mode == "breath_only":
        # True `<breath>` runs (>=4 frames) OR very long unvoiced silence (>=52 frames ~550ms)
        if phon_ids is not None:
            is_br = phon_ids == BREATH_ID
            i = 0
            while i < nf:
                if is_br[i]:
                    j = i
                    while j < nf and is_br[j]:
                        j += 1
                    if (j - i) >= 4:
                        resets.append((i, j))
                    i = j
                else:
                    i += 1
        # Also catch extreme unvoiced pauses >= 550ms where mic missed a quiet breath
        i = 0
        while i < nf:
            if not v[i]:
                j = i
                while j < nf and not v[j]:
                    j += 1
                if (j - i) >= 52 and not any(not (j <= rs or i >= re) for rs, re in resets):
                    resets.append((i, j))
                i = j
            else:
                i += 1
        resets.sort()
    elif reset_mode == "every_pause":
        i = 0
        while i < nf:
            if not v[i]:
                j = i
                while j < nf and not v[j]:
                    j += 1
                if (j - i) >= 14:
                    resets.append((i, j))
                i = j
            else:
                i += 1
    # else "whole_clip" -> resets = []

    u = np.zeros((nf,), dtype=np.float64)
    if leaky_refill > 0.0:
        # Continuous leaky lung-tank physics: tank starts at 1.0 (full), drains proportional to burn,
        # refills smoothly during `<breath>` / reset spans!
        mean_burn_per_sec = float(np.mean(burn[v])) * (SR / BIGVGAN_HOP) if v.sum() >= 4 else 1.0
        # Calibrate so ~3.5s of average voiced speech drains ~85% of one lungful
        drain_rate = 0.85 / max(3.5 * mean_burn_per_sec, 1e-6)
        in_reset = np.zeros((nf,), dtype=bool)
        for rs, re in resets:
            in_reset[rs:re] = True
        tank = 1.0
        for fi in range(nf):
            if in_reset[fi]:
                tank = min(1.0, tank + float(leaky_refill) * 0.12)
            elif v[fi]:
                tank = max(0.0, tank - burn[fi] * drain_rate)
            u[fi] = 1.0 - tank
    else:
        # Clean per-breath-cycle cumulative used energy u(t) in [0, 1]
        # Build speech cycles separated strictly by reset spans (never mid-voiced!)
        bounds: list[tuple[int, int]] = []
        cur = 0
        for rs, re in resets:
            # Ensure we don't split inside voiced audio if breath label touches an edge
            while rs > cur and v[rs]:
                rs -= 1
            if rs > cur:
                bounds.append((cur, rs))
            cur = re
        if cur < nf:
            bounds.append((cur, nf))
        if not bounds:
            bounds = [(0, nf)]

        for bs, be in bounds:
            seg_b = burn[bs:be]
            tot = float(np.sum(seg_b))
            if tot > 1e-9:
                u[bs:be] = np.cumsum(seg_b) / tot
            else:
                u[bs:be] = 0.0

    return u.astype(np.float32), sag_db


def transform_f0_simple(
    f0_src: np.ndarray,
    uv_src: np.ndarray,
    phon_ids: np.ndarray | None = None,
    *,
    rms_db: np.ndarray | None = None,
    method: str = "lung_air_cumulative",
    target_med_hz: float = 276.0,
    shift_st: float = 13.0,
    swing_scale: float = 0.72,
    decl_undo_st_s: float = 2.5,
    tail_lift_st: float = 1.2,
    tail_ms: float = 220.0,
    smooth_ms: float = 14.0,
    floor_hz: float = 200.0,
    ceil_hz: float = 370.0,
    use_soft_clamp: bool = True,
    mora_hl_step_st: float = 3.8,
    mora_decl_st_s: float = -2.0,
    hybrid_mora_weight: float = 0.55,
    # New nonlinear lung-air & energy-coupled declination undo parameters!
    lung_reset_mode: str = "breath_only",
    air_lift_st: float = 3.5,
    air_knee: float = 0.25,
    air_power: float = 2.2,
    energy_sag_st_db: float = 0.14,
    sag_power: float = 1.5,
    energy_exp: float = 1.0,
    leaky_refill: float = 0.0,
    auto_decorr_ratio: float = 0.80,
    preserve_cf0: bool = True,
    anchor_deltas_st: list[dict[str, float]] | None = None,
) -> np.ndarray:
    """Apply a clean, transparent mathematical F0 transform (+ optional manual anchor-point deltas!).

    Supported `method` values:
      - `no_method`: return raw source F0 unchanged
      - `const_shift`: pure constant semitone shift (`+shift_st`)
      - `mean_std_match`: match log-F0 median to `target_med_hz` and scale swing by `swing_scale`
      - `decl_undo_tail_lift`: time-based per-pause declination undo + clause-final lift
      - `lung_air_cumulative`: cumulative used-energy lung depletion `u(t)^p`, reset ONLY on `<breath>`!
      - `energy_coupled_sag`: instantaneous low-energy F0 sag compensation (`+beta * energy_drop_dB`)
      - `subglottal_leaky_tank`: leaky lung-tank physics + instantaneous energy-sag hybrid
      - `adaptive_energy_regression`: automatic per-clip F0~[UsedAir, RMS_dB] decorrelation
      - `mora_2level_spline`: pure 2-level binary mora (L/H) PCHIP spline with gentle target declination
      - `hybrid_mora`: convex blend of `mora_2level_spline` and `decl_undo_tail_lift`
    """
    nf = len(f0_src)
    v = (f0_src > 45.0) & (uv_src > 0.5)
    if phon_ids is not None:
        v = v & (phon_ids != BREATH_ID)
    if v.sum() < 4:
        return np.zeros((nf,), dtype=np.float32)

    if method == "no_method":
        out = np.where(v, f0_src, 0.0).astype(np.float32)
    else:
        idx = np.arange(nf)
        lf_raw = np.log(np.maximum(f0_src, 40.0)).astype(np.float64)
        lf_interp = np.interp(idx, idx[v], lf_raw[v])
        # Extract raw consonant intrinsic micro-F0 perturbation (CF0: ~15-35ms voiced stop dips for /b/, /d/, /g/)!
        # Adding this back onto macro F0 transforms preserves crisp voiced stops without leaking macro male pitch!
        cf0_micro = np.clip(lf_interp - gaussian_filter1d(lf_interp, sigma=1.6), -0.25, 0.25)
        if smooth_ms > 0.0:
            sig = max(0.5, (smooth_ms / 1000.0) * SR / BIGVGAN_HOP / 2.355)
            lf_clean = gaussian_filter1d(lf_interp, sigma=sig)
        else:
            lf_clean = lf_interp.copy()

        src_med_log = float(np.median(lf_clean[v]))
        tgt_med_log = math.log(max(target_med_hz, 80.0))

        def _make_decl_undo_curve() -> np.ndarray:
            st_rel = (lf_clean - src_med_log) * (12.0 / math.log(2.0))
            st_out = st_rel * float(swing_scale)
            groups = find_breath_groups(v.astype(np.float32), phon_ids, min_gap_frames=14)
            tail_frames = max(4, int(round((tail_ms / 1000.0) * SR / BIGVGAN_HOP)))
            for gs, ge in groups:
                g_v = v[gs:ge]
                if g_v.sum() < 6:
                    continue
                t_loc = (np.arange(ge - gs) * BIGVGAN_HOP / SR).astype(np.float64)
                t_mid = float(np.mean(t_loc[g_v]))
                # 1) Linear declination undo centered at breath-group midpoint (preserves group mean!)
                if decl_undo_st_s != 0.0 and (t_loc[-1] - t_loc[0]) > 0.35:
                    # Estimate actual negative slope so we don't over-lift already-rising clauses
                    actual_slope = float(np.polyfit(t_loc[g_v], st_rel[gs:ge][g_v], 1)[0])
                    undo_eff = min(float(decl_undo_st_s), max(0.0, -actual_slope - 1.5)) if decl_undo_st_s > 0 else float(decl_undo_st_s)
                    st_out[gs:ge] += undo_eff * (t_loc - t_mid)
                # 2) Smooth raised-cosine lift over the final `tail_ms` of the clause (fixes -24 st/s cliff-dive!)
                if tail_lift_st != 0.0:
                    # Find last voiced frame in group
                    v_pos = np.where(g_v)[0]
                    last_v = int(v_pos[-1]) + 1
                    st_t = max(0, last_v - tail_frames)
                    span = last_v - st_t
                    if span >= 3:
                        u = np.linspace(0.0, 1.0, span)
                        ramp = 0.5 * (1.0 - np.cos(math.pi * u))
                        st_out[gs + st_t : gs + last_v] += float(tail_lift_st) * ramp
            # Recenter median onto target_med_hz
            st_out = st_out - float(np.median(st_out[v]))
            return np.exp(tgt_med_log + st_out * (math.log(2.0) / 12.0))

        def _make_mora_2level_curve() -> np.ndarray:
            if phon_ids is None:
                return _make_decl_undo_curve()
            morae = extract_mora_nuclei(f0_src, v.astype(np.float32), phon_ids)
            if len(morae) < 2:
                return _make_decl_undo_curve()
            # Group start times for gentle natural Nahida declination (-2.0 st/s)
            g_start: dict[int, float] = {}
            for m in morae:
                g_start.setdefault(m["group"], m["time_s"])
            xs = np.array([m["mid"] for m in morae], dtype=np.float64)
            ys_st = []
            half_step = 0.5 * float(mora_hl_step_st)
            for m in morae:
                dt = min(2.5, m["time_s"] - g_start[m["group"]])
                y = (+half_step if m["hl"] == 1 else -half_step) + float(mora_decl_st_s) * dt * 0.5
                ys_st.append(y)
            ys = np.array(ys_st, dtype=np.float64)
            ys = ys - float(np.median(ys))
            # Monotone PCHIP spline (zero overshoot / zero ringing!)
            interp = PchipInterpolator(xs, ys, extrapolate=True)
            st_curve = np.clip(interp(np.arange(nf, dtype=np.float64)), -10.0, 10.0)
            return np.exp(tgt_med_log + st_curve * (math.log(2.0) / 12.0))

        def _make_energy_lung_curve(mode_name: str) -> np.ndarray:
            st_rel = (lf_clean - src_med_log) * (12.0 / math.log(2.0))
            rms_use = rms_db if (rms_db is not None and len(rms_db) == nf) else np.where(v, -20.0, -60.0).astype(np.float32)
            use_leaky = float(leaky_refill) if mode_name == "subglottal_leaky_tank" else 0.0
            if mode_name == "subglottal_leaky_tank" and use_leaky <= 0.0:
                use_leaky = 0.85
            u_air, sag_db = compute_lung_air_depletion(
                rms_use, v.astype(np.float32), phon_ids,
                reset_mode=lung_reset_mode, energy_exp=energy_exp, leaky_refill=use_leaky,
            )

            # Nonlinear accelerating lung-air curve: zero lift while lungs are full (u < air_knee),
            # then accelerates nonlinearly (u_eff ** air_power) as lung air runs out!
            knee = float(np.clip(air_knee, 0.0, 0.75))
            u_eff = np.clip((u_air.astype(np.float64) - knee) / max(1.0 - knee, 0.05), 0.0, 1.0)
            air_curve = u_eff ** float(max(0.5, air_power))
            # Nonlinear accelerating instantaneous energy-sag curve (normalized at 10 dB for intuitive st/dB units)
            sp = float(max(0.5, sag_power))
            sag_curve = (np.clip(sag_db.astype(np.float64), 0.0, 20.0) / 10.0) ** sp * 10.0

            comp_st = np.zeros((nf,), dtype=np.float64)
            if mode_name == "lung_air_cumulative":
                comp_st = float(air_lift_st) * air_curve
            elif mode_name == "energy_coupled_sag":
                comp_st = float(energy_sag_st_db) * sag_curve
            elif mode_name == "subglottal_leaky_tank":
                comp_st = float(air_lift_st) * air_curve + float(energy_sag_st_db) * sag_curve
            elif mode_name == "adaptive_energy_regression":
                # Fit ridge linear regression on the nonlinear accelerating basis [air_curve, sag_curve]!
                # Only remove the NEGATIVE (sagging) component so we never suppress intentional rises!
                x1 = air_curve[v]
                x2 = sag_curve[v]
                X = np.stack([np.ones_like(x1), x1, x2], axis=1)
                y = st_rel[v]
                reg = np.diag([1e-6, 0.2, 1.0])
                coef = np.linalg.solve(X.T @ X + reg, X.T @ y)
                b_air = min(0.0, float(coef[1]))
                b_sag = min(0.0, float(coef[2]))
                comp_st = float(auto_decorr_ratio) * ((-b_air) * air_curve + (-b_sag) * sag_curve)

            st_corr = st_rel + comp_st
            # Compress pitch swing around corrected median so Nahida's natural 7.6 st range holds!
            st_corr = (st_corr - float(np.median(st_corr[v]))) * float(swing_scale)
            return np.exp(tgt_med_log + st_corr * (math.log(2.0) / 12.0))

        if method == "const_shift":
            hz = np.exp(lf_clean + float(shift_st) * (math.log(2.0) / 12.0))
        elif method == "mean_std_match":
            st_rel = (lf_clean - src_med_log) * (12.0 / math.log(2.0))
            hz = np.exp(tgt_med_log + st_rel * float(swing_scale) * (math.log(2.0) / 12.0))
        elif method == "decl_undo_tail_lift":
            hz = _make_decl_undo_curve()
        elif method in ("lung_air_cumulative", "energy_coupled_sag", "subglottal_leaky_tank", "adaptive_energy_regression"):
            hz = _make_energy_lung_curve(method)
        elif method == "mora_2level_spline":
            hz = _make_mora_2level_curve()
        elif method == "hybrid_mora":
            h_m = np.log(_make_mora_2level_curve())
            h_d = np.log(_make_decl_undo_curve())
            w = float(np.clip(hybrid_mora_weight, 0.0, 1.0))
            hz = np.exp(w * h_m + (1.0 - w) * h_d)
        else:
            raise ValueError(f"Unknown simple F0 method: {method}")

        if use_soft_clamp and method != "const_shift":
            hz = _soft_clamp_hz(hz, float(floor_hz), float(ceil_hz))
        # Preserve consonant CF0 micro-dips when macro curve was smoothed, compressed, or splined!
        if preserve_cf0 and method not in ("const_shift", "no_method"):
            # Only add back the portion of cf0_micro that was attenuated by swing_scale / smoothing / splining
            if method in ("mora_2level_spline", "hybrid_mora"):
                cf0_gain = 1.0 if method == "mora_2level_spline" else float(np.clip(hybrid_mora_weight + (1.0 - hybrid_mora_weight) * max(0.0, 1.0 - swing_scale), 0.0, 1.0))
            elif smooth_ms > 0.0:
                cf0_gain = 1.0
            else:
                cf0_gain = max(0.0, 1.0 - float(swing_scale))
            if cf0_gain > 0.01:
                hz = hz * np.exp(cf0_gain * cf0_micro)
        out = np.where(v, np.clip(hz, 60.0, 760.0), 0.0).astype(np.float32)

    # Apply interactive manual anchor-point deltas (semitone offsets sculpted by user in UI!)
    if anchor_deltas_st:
        pts = sorted(
            [(float(p["t"]), float(p["delta_st"])) for p in anchor_deltas_st if "t" in p and "delta_st" in p],
            key=lambda x: x[0],
        )
        if len(pts) >= 2:
            t_ax = np.arange(nf, dtype=np.float64) * BIGVGAN_HOP / SR
            xs = np.array([p[0] for p in pts], dtype=np.float64)
            ys = np.array([p[1] for p in pts], dtype=np.float64)
            # Deduplicate identical timestamps cleanly
            _, uniq = np.unique(xs, return_index=True)
            xs, ys = xs[uniq], ys[uniq]
            if len(xs) >= 2:
                delta_curve = np.interp(t_ax, xs, ys)
                out = np.where(v, np.clip(out * (2.0 ** (delta_curve / 12.0)), 60.0, 760.0), 0.0).astype(np.float32)

    return out


# Curated suite of simple zero-neural F0 presets for systematic A/B evaluation!
SIMPLE_F0_PRESETS: list[tuple[str, str, dict[str, Any]]] = [
    ("f0_01_const_shift_plus13st", "Pure +13 st Shift (100% original melody)", {"method": "const_shift", "shift_st": 13.0, "smooth_ms": 0.0, "use_soft_clamp": False}),
    ("f0_02_mean_std_match", "Log-F0 Median Match (276 Hz, swing 1.0x)", {"method": "mean_std_match", "target_med_hz": 276.0, "swing_scale": 1.0, "smooth_ms": 0.0, "use_soft_clamp": False}),
    ("f0_03_compressed_swing_065", "Swing Compress 0.65x (10.6st -> 6.9st)", {"method": "mean_std_match", "target_med_hz": 276.0, "swing_scale": 0.65, "smooth_ms": 14.0, "use_soft_clamp": True}),
    ("f0_04_decl_undo_tail_lift", "Declination Undo + Gentle Tail Lift (+1.2 st)", {"method": "decl_undo_tail_lift", "target_med_hz": 276.0, "swing_scale": 0.72, "decl_undo_st_s": 2.5, "tail_lift_st": 1.2, "tail_ms": 220.0, "smooth_ms": 14.0, "use_soft_clamp": False}),
    ("f0_05_decl_undo_soft_clamp", "Declination Undo + Gentle Lift + Soft [200,365]Hz", {"method": "decl_undo_tail_lift", "target_med_hz": 276.0, "swing_scale": 0.70, "decl_undo_st_s": 2.5, "tail_lift_st": 1.5, "tail_ms": 220.0, "smooth_ms": 16.0, "floor_hz": 200.0, "ceil_hz": 365.0, "use_soft_clamp": True}),
    ("f0_06_mora_2level_spline", "Pure 2-Level Binary Mora (L/H) PCHIP + CF0", {"method": "mora_2level_spline", "target_med_hz": 276.0, "mora_hl_step_st": 3.8, "mora_decl_st_s": -2.0, "use_soft_clamp": True}),
    ("f0_07_hybrid_mora_55_tempo", "Hybrid 55% 2-Level Mora + 45% DeclUndo + CF0", {"method": "hybrid_mora", "target_med_hz": 276.0, "swing_scale": 0.70, "decl_undo_st_s": 2.4, "tail_lift_st": 1.0, "mora_hl_step_st": 3.8, "hybrid_mora_weight": 0.55, "use_soft_clamp": True, "tempo_scale": 1.00}),
]
