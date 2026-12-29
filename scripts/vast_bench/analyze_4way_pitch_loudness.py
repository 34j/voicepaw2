"""Simultaneous 4-Variable Analysis of Pitch & Loudness:
`[F0_you, Loudness_you, F0_nahida, Loudness_nahida]` across all 27 DTW-aligned parallel pairs!

Computes & visualizes ALL relationships simultaneously (zero ML):
  1. Full 4x4 Correlation, Partial-Correlation, & Pairwise Density Matrix (all 6 pairs + 4 marginals)
  2. Shared `(Pitch_st, Loudness_dB)` 2D Phase-Space Overlay + Displacement Vector Field
     `(F0_you, L_you) -> (E[F0_nahida], E[L_nahida])`
  3. 2D Conditional Heatmaps (Iso-Effort Contours):
       - `E[F0_nahida | F0_you, L_you]` (do iso-pitch lines tilt with your loudness?)
       - `E[L_nahida  | F0_you, L_you]` (where does Nahida stay soft while you get loud?)
  4. Canonical Correlation Analysis (CCA) & 2x2 Linear Coupling Matrix decomposing the
     two independent physical modes linking `(F0_you, L_you) <-> (F0_nahida, L_nahida)`!
  5. Synchronized 4-Trace Time-Series on `00030` (`しかも、今も…`) & `00132` (`これ、あなたも…`)
     showing all 4 signals locked in time!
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
from scipy.stats import spearmanr

from voicepaw2.vocoder import BIGVGAN_HOP

from .analyze_parallel_nahida_sync import dtw_align_user_to_ref
from .common import SR, free_gpu, resample_audio, setup_logging
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor
from .exp_v6 import PHONEME_VOCAB, load_ephon_with_optional_lora
from .local_encoder_and_f0_lab import pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0, extract_rms_db

SYNC_DIR = Path("/home/z/voicepaw2/data/sync_recordings")
OUT_DIR = Path("/home/z/voicepaw2/bench_results/parallel_nahida_gt/pitch_loudness_4way")
FPS = SR / BIGVGAN_HOP  # 93.75 Hz


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Pearson correlation corr(x, y | z) controlling linearly for z."""
    zx = np.polyfit(z, x, 1)
    zy = np.polyfit(z, y, 1)
    rx = x - (zx[0] * z + zx[1])
    ry = y - (zy[0] * z + zy[1])
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== 4-WAY PITCH & LOUDNESS JOINT ANALYSIS (27 Parallel Pairs, {dev}) ===", flush=True)

    man = json.loads((SYNC_DIR / "sync_manifest.json").read_text(encoding="utf-8"))
    raw_pairs = [p for p in man["pairs"] if p["character"] == "Nahida"]
    ck = pull_local_models()

    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    e_base, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, None)
    e_26, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, ck["v6"] / "lora_34j_2026")

    fu_list, lu_list, fn_list, ln_list = [], [], [], []
    # Also track per-clip normalized versions (removing per-clip global register shift!)
    fu_clip_l, fn_clip_l = [], []
    focus_clips: dict[str, dict[str, Any]] = {}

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

        f0_u_aln = f0_usr[u_map]
        rms_u_aln = rms_usr[u_map]
        vr = f0_ref > 45.0
        vu = f0_u_aln > 45.0
        jv = vr & vu
        if jv.sum() < 10:
            continue

        # Smooth RMS slightly (32ms) so single-period ripple doesn't obscure loudness envelope
        rms_r_s = gaussian_filter1d(rms_ref.astype(np.float64), sigma=2.5)
        rms_u_s = gaussian_filter1d(rms_u_aln.astype(np.float64), sigma=2.5)
        # Normalize each clip's loudness relative to its own active voiced median (removes mic-distance variation!)
        l_r_rel = np.clip(rms_r_s - float(np.median(rms_r_s[vr])), -18.0, 12.0)
        l_u_rel = np.clip(rms_u_s - float(np.median(rms_u_s[vu])), -18.0, 12.0)

        st_r = 12.0 * np.log2(np.maximum(f0_ref, 45.0))
        st_u = 12.0 * np.log2(np.maximum(f0_u_aln, 45.0))

        fu_list.append(st_u[jv])
        lu_list.append(l_u_rel[jv])
        fn_list.append(st_r[jv])
        ln_list.append(l_r_rel[jv])
        fu_clip_l.append(st_u[jv] - float(np.median(st_u[vu])))
        fn_clip_l.append(st_r[jv] - float(np.median(st_r[vr])))

        if stem in ("00030", "00132"):
            focus_clips[stem] = {
                "text": rec["text"],
                "t": np.arange(nf_r) / FPS,
                "f0_u_st": np.where(vu, st_u - float(np.median(st_u[vu])), np.nan),
                "f0_n_st": np.where(vr, st_r - float(np.median(st_r[vr])), np.nan),
                "l_u_db": np.where(vu, l_u_rel, np.nan),
                "l_n_db": np.where(vr, l_r_rel, np.nan),
                "ids_ref": p_ref.argmax(axis=0),
            }

    del fcpe, kotoba, e_base, e_26
    free_gpu()

    # Global zero-centered pitch (relative to each speaker's global median across all 27 clips)
    fu_raw = np.concatenate(fu_list)
    fn_raw = np.concatenate(fn_list)
    Fu = fu_raw - float(np.median(fu_raw))   # Your Pitch (st)
    Fn = fn_raw - float(np.median(fn_raw))   # Nahida Pitch (st)
    Lu = np.concatenate(lu_list)             # Your Loudness (dB rel clip med)
    Ln = np.concatenate(ln_list)             # Nahida Loudness (dB rel clip med)
    Fu_c = np.concatenate(fu_clip_l)         # Within-clip Your Pitch
    Fn_c = np.concatenate(fn_clip_l)         # Within-clip Nahida Pitch

    n_frames = len(Fu)
    print(f"Total jointly-voiced aligned frames across 27 parallel clips: N = {n_frames}", flush=True)

    # =========================================================================
    # 1. Exact 4x4 Correlation Matrix, Partial Correlations, 2x2 Linear Map & CCA
    # =========================================================================
    names = ["F0_you (st)", "L_you (dB)", "F0_nahida (st)", "L_nahida (dB)"]
    M = np.stack([Fu, Lu, Fn, Ln], axis=1)  # (N, 4)
    M_clip = np.stack([Fu_c, Lu, Fn_c, Ln], axis=1)
    corr_mat = np.corrcoef(M.T)
    corr_clip = np.corrcoef(M_clip.T)
    spear_mat = np.array([[float(spearmanr(M[:, i], M[:, j]).statistic) for j in range(4)] for i in range(4)])

    # Partial correlations (removing confounders!)
    p_corr = {
        "r(F0_you, L_you) [intra-you]": round(float(corr_mat[0, 1]), 3),
        "r(F0_nahida, L_nahida) [intra-nahida]": round(float(corr_mat[2, 3]), 3),
        "r(F0_you, F0_nahida) [pitch-pitch]": round(float(corr_mat[0, 2]), 3),
        "r(F0_you, F0_nahida) [within-clip]": round(float(corr_clip[0, 2]), 3),
        "r(L_you, L_nahida) [loud-loud]": round(float(corr_mat[1, 3]), 3),
        "r(L_you, F0_nahida) [raw]": round(float(corr_mat[1, 2]), 3),
        "partial r(L_you, F0_nahida | F0_you)": round(partial_corr(Lu, Fn, Fu), 3),
        "r(F0_you, L_nahida) [raw]": round(float(corr_mat[0, 3]), 3),
        "partial r(F0_you, L_nahida | L_you)": round(partial_corr(Fu, Ln, Lu), 3),
        "partial r(F0_you, L_you | F0_nahida)": round(partial_corr(Fu, Lu, Fn), 3),
        "partial r(F0_nahida, L_nahida | F0_you)": round(partial_corr(Fn, Ln, Fu), 3),
    }

    # Exact 2x2 Linear Joint Prediction: [Fn, Ln] = [Fu, Lu, 1] @ B  (plus R² comparison: 1 var vs 2 vars!)
    X_u = np.stack([Fu, Lu, np.ones(n_frames)], axis=1)
    B_fn, *_ = np.linalg.lstsq(X_u, Fn, rcond=None)
    B_ln, *_ = np.linalg.lstsq(X_u, Ln, rcond=None)
    r2_fn_f_only = float(corr_mat[0, 2] ** 2)
    r2_fn_joint = float(1.0 - np.var(Fn - X_u @ B_fn) / np.var(Fn))
    r2_ln_l_only = float(corr_mat[1, 3] ** 2)
    r2_ln_joint = float(1.0 - np.var(Ln - X_u @ B_ln) / np.var(Ln))

    # Separate pitch-loudness coupling in LOW vs HIGH pitch halves for BOTH speakers!
    def _half_slopes(f_arr: np.ndarray, l_arr: np.ndarray) -> dict[str, float]:
        lo = f_arr < 0.0
        hi = f_arr >= 0.0
        # Slope of Loudness vs Pitch (dB per st) in low half vs high half!
        s_lo = float(np.polyfit(f_arr[lo], l_arr[lo], 1)[0])
        s_hi = float(np.polyfit(f_arr[hi], l_arr[hi], 1)[0])
        # Mean loudness in 4 pitch quartiles (Q1 lowest .. Q4 highest)
        qs = np.percentile(f_arr, [0, 25, 50, 75, 100])
        q_l = [round(float(np.mean(l_arr[(f_arr >= qs[i]) & (f_arr <= qs[i + 1])])), 2) for i in range(4)]
        # Also mean pitch in 4 loudness quartiles (Q1 quietest .. Q4 loudest)
        qls = np.percentile(l_arr, [0, 25, 50, 75, 100])
        q_f = [round(float(np.mean(f_arr[(l_arr >= qls[i]) & (l_arr <= qls[i + 1])])), 2) for i in range(4)]
        return {
            "dL_dF_low_db_per_st": round(s_lo, 3),
            "dL_dF_high_db_per_st": round(s_hi, 3),
            "mean_L_by_F0_quartile_db": q_l,
            "mean_F0_by_L_quartile_st": q_f,
            "std_F0_st": round(float(np.std(f_arr)), 2),
            "std_L_db": round(float(np.std(l_arr)), 2),
        }

    intra_you = _half_slopes(Fu, Lu)
    intra_nah = _half_slopes(Fn, Ln)

    # Exact 2D Canonical Correlation Analysis (CCA) between Z_you=[Fu, Lu] and Z_nah=[Fn, Ln]
    Zu = np.stack([(Fu - Fu.mean()) / Fu.std(), (Lu - Lu.mean()) / Lu.std()], axis=1)
    Zn = np.stack([(Fn - Fn.mean()) / Fn.std(), (Ln - Ln.mean()) / Ln.std()], axis=1)
    Suu = (Zu.T @ Zu) / n_frames
    Snn = (Zn.T @ Zn) / n_frames
    Sun = (Zu.T @ Zn) / n_frames
    # Whitening SVD
    eu_val, eu_vec = np.linalg.eigh(Suu)
    en_val, en_vec = np.linalg.eigh(Snn)
    Suu_mhalf = eu_vec @ np.diag(eu_val ** -0.5) @ eu_vec.T
    Snn_mhalf = en_vec @ np.diag(en_val ** -0.5) @ en_vec.T
    U_cca, S_cca, Vt_cca = np.linalg.svd(Suu_mhalf @ Sun @ Snn_mhalf)
    Wx = Suu_mhalf @ U_cca      # columns = canonical weights on [z(F0_you), z(L_you)]
    Wy = Snn_mhalf @ Vt_cca.T   # columns = canonical weights on [z(F0_nah), z(L_nah)]
    # Make first component positive on F0_you for readability
    for k in range(2):
        if Wx[0, k] < 0:
            Wx[:, k] *= -1
            Wy[:, k] *= -1

    stats_out = {
        "n_joint_voiced_frames": n_frames,
        "global_medians_hz": {
            "you_hz": round(float(2.0 ** (np.median(fu_raw) / 12.0)), 1),
            "nahida_hz": round(float(2.0 ** (np.median(fn_raw) / 12.0)), 1),
        },
        "corr_4x4": [[round(float(x), 3) for x in row] for row in corr_mat],
        "spearman_4x4": [[round(float(x), 3) for x in row] for row in spear_mat],
        "corr_4x4_within_clip": [[round(float(x), 3) for x in row] for row in corr_clip],
        "key_correlations": p_corr,
        "intra_speaker_physics": {"you": intra_you, "nahida": intra_nah},
        "linear_2x2_map": {
            "F0_nahida_eq": f"{B_fn[0]:+.3f}*F0_you {B_fn[1]:+.3f}*L_you {B_fn[2]:+.3f}",
            "L_nahida_eq": f"{B_ln[0]:+.3f}*F0_you {B_ln[1]:+.3f}*L_you {B_ln[2]:+.3f}",
            "R2_F0_from_F0_only": round(r2_fn_f_only, 3),
            "R2_F0_from_F0_and_L": round(r2_fn_joint, 3),
            "R2_L_from_L_only": round(r2_ln_l_only, 3),
            "R2_L_from_F0_and_L": round(r2_ln_joint, 3),
        },
        "cca_modes": [
            {
                "mode": k + 1,
                "canonical_corr": round(float(S_cca[k]), 3),
                "you_weights_[zF0, zL]": [round(float(Wx[0, k]), 3), round(float(Wx[1, k]), 3)],
                "nahida_weights_[zF0, zL]": [round(float(Wy[0, k]), 3), round(float(Wy[1, k]), 3)],
            }
            for k in range(2)
        ],
    }
    (OUT_DIR / "pitch_loudness_4way.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")

    # =========================================================================
    # 2. FIGURE 1 — 4-Variable Simultaneous Geometry (Phase Space + Vector Field + 2D Surfaces + Curves!)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=140)
    fig.suptitle(
        "Simultaneous 4-Variable Relationship: (Pitch_you, Loudness_you)  <-->  (Pitch_Nahida, Loudness_Nahida)  [27 Parallel Pairs, N=%d]" % n_frames,
        fontsize=13, fontweight="bold",
    )

    # Panel A (Top-Left): Shared 2D (Pitch, Loudness) Phase Space + Displacement Vector Field!
    ax = axes[0, 0]
    rng = np.random.RandomState(42)
    idx_s = rng.choice(n_frames, size=min(2200, n_frames), replace=False)
    ax.scatter(Fu[idx_s], Lu[idx_s], s=7, alpha=0.14, color="#38bdf8", label="YOU (F0_you, L_you)")
    ax.scatter(Fn[idx_s], Ln[idx_s], s=7, alpha=0.14, color="#ec4899", label="NAHIDA (F0_nahida, L_nahida)")

    # Plot intra-speaker conditional curves: E[Loudness | Pitch] for YOU vs NAHIDA!
    pbins = np.linspace(-6.5, 6.5, 14)
    px_u, py_u, px_n, py_n = [], [], [], []
    for a, b in zip(pbins[:-1], pbins[1:]):
        mu = (Fu >= a) & (Fu < b)
        mn = (Fn >= a) & (Fn < b)
        if mu.sum() >= 35:
            px_u.append(0.5 * (a + b))
            py_u.append(float(np.median(Lu[mu])))
        if mn.sum() >= 35:
            px_n.append(0.5 * (a + b))
            py_n.append(float(np.median(Ln[mn])))
    ax.plot(px_u, py_u, "o-", color="#0284c7", lw=2.8, ms=5, label="YOU curve: E[L_you | F0_you]")
    ax.plot(px_n, py_n, "s-", color="#db2777", lw=2.8, ms=5, label="NAHIDA curve: E[L_nah | F0_nah]")

    # Overlay 2D Displacement Vector Field: From each (F0_you, L_you) cell -> (E[F0_nah], E[L_nah])!
    gx = np.linspace(-5.0, 5.0, 6)
    gy = np.linspace(-7.0, 5.0, 5)
    for i in range(len(gx) - 1):
        for j in range(len(gy) - 1):
            m = (Fu >= gx[i]) & (Fu < gx[i + 1]) & (Lu >= gy[j]) & (Lu < gy[j + 1])
            if m.sum() >= 45:
                x0, y0 = float(np.mean(Fu[m])), float(np.mean(Lu[m]))
                x1, y1 = float(np.mean(Fn[m])), float(np.mean(Ln[m]))
                ax.annotate(
                    "", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.7, alpha=0.9),
                )
    # Dummy handle for arrows
    ax.plot([], [], color="#10b981", lw=2.0, label="Warp Arrows: (You) -> (Nahida) on SAME frames!")
    ax.axhline(0, color="#475569", lw=0.7, ls=":")
    ax.axvline(0, color="#475569", lw=0.7, ls=":")
    ax.set_xlim(-7.5, 8.0)
    ax.set_ylim(-11.0, 8.5)
    ax.set_xlabel("Pitch Relative to Global Median (semitones)")
    ax.set_ylabel("Loudness Relative to Active Clip Median (dB)")
    ax.set_title("A. Shared (Pitch, Loudness) Phase Space & Warp Field (You -> Nahida)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B (Top-Right): 2D Heatmap of E[F0_nahida | F0_you, L_you] (Tilted Contours = Joint Effort!)
    ax = axes[0, 1]
    bx = np.linspace(-6.0, 6.5, 16)
    by = np.linspace(-9.0, 6.5, 14)
    grid_fn = np.full((len(by) - 1, len(bx) - 1), np.nan)
    grid_ln = np.full((len(by) - 1, len(bx) - 1), np.nan)
    for iy in range(len(by) - 1):
        for ix in range(len(bx) - 1):
            m = (Fu >= bx[ix]) & (Fu < bx[ix + 1]) & (Lu >= by[iy]) & (Lu < by[iy + 1])
            if m.sum() >= 15:
                grid_fn[iy, ix] = float(np.median(Fn[m]))
                grid_ln[iy, ix] = float(np.median(Ln[m]))
    im1 = ax.imshow(
        grid_fn, origin="lower", aspect="auto",
        extent=[bx[0], bx[-1], by[0], by[-1]],
        cmap="RdYlBu_r", vmin=-5.5, vmax=5.5,
    )
    cbar1 = fig.colorbar(im1, ax=ax, label="Nahida Pitch F0_nahida (st rel med)")
    # Add text numbers in cells
    for iy in range(grid_fn.shape[0]):
        for ix in range(grid_fn.shape[1]):
            val = grid_fn[iy, ix]
            if math.isfinite(val):
                cx = 0.5 * (bx[ix] + bx[ix + 1])
                cy = 0.5 * (by[iy] + by[iy + 1])
                ax.text(cx, cy, f"{val:+.1f}", ha="center", va="center", fontsize=6.8,
                        color=("white" if abs(val) > 3.0 else "#0f172a"), fontweight="bold")
    ax.set_xlabel("Your Pitch F0_you (st)")
    ax.set_ylabel("Your Loudness L_you (dB)")
    ax.set_title(
        f"B. Surface E[F0_nahida | F0_you, L_you]  (F0_nah = {B_fn[0]:+.2f}·F0_u {B_fn[1]:+.2f}·L_u | R²={r2_fn_joint:.2f})"
    )

    # Panel C (Bottom-Left): 2D Heatmap of E[L_nahida | F0_you, L_you]!
    ax = axes[1, 0]
    im2 = ax.imshow(
        grid_ln, origin="lower", aspect="auto",
        extent=[bx[0], bx[-1], by[0], by[-1]],
        cmap="PuOr_r", vmin=-6.5, vmax=6.5,
    )
    fig.colorbar(im2, ax=ax, label="Nahida Loudness L_nahida (dB rel med)")
    for iy in range(grid_ln.shape[0]):
        for ix in range(grid_ln.shape[1]):
            val = grid_ln[iy, ix]
            if math.isfinite(val):
                cx = 0.5 * (bx[ix] + bx[ix + 1])
                cy = 0.5 * (by[iy] + by[iy + 1])
                ax.text(cx, cy, f"{val:+.1f}", ha="center", va="center", fontsize=6.8,
                        color=("white" if abs(val) > 3.5 else "#0f172a"), fontweight="bold")
    ax.set_xlabel("Your Pitch F0_you (st)")
    ax.set_ylabel("Your Loudness L_you (dB)")
    ax.set_title(
        f"C. Surface E[L_nahida | F0_you, L_you]  (L_nah = {B_ln[0]:+.2f}·F0_u {B_ln[1]:+.2f}·L_u | R²={r2_ln_joint:.2f})"
    )

    # Panel D (Bottom-Right): 4x4 Correlation Matrix + Direct Comparison of Pitch-Loudness Quartiles!
    ax = axes[1, 1]
    im3 = ax.imshow(corr_mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im3, ax=ax, label="Pearson Correlation r")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold")
    for i in range(4):
        for j in range(4):
            r_g = corr_mat[i, j]
            r_c = corr_clip[i, j]
            txt = f"r = {r_g:+.2f}\n(clip {r_c:+.2f})" if i != j else "1.00"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.5,
                    color=("white" if abs(r_g) > 0.55 else "#0f172a"), fontweight="bold")
    ax.set_title("D. Complete 4x4 Correlation Matrix (Global & Within-Clip)")

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(OUT_DIR / "pitch_loudness_4way_geometry.png")
    plt.close(fig)

    # =========================================================================
    # 3. FIGURE 2 — Synchronized 4-Trace Time-Series on 00030 & 00132 (See All 4 Live in Time!)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 8.8), dpi=135)
    fig.suptitle("All 4 Signals Locked in Time: Pitch (st) & Loudness (dB) for YOU vs REAL NAHIDA", fontsize=13, fontweight="bold")

    for col_i, (stem, label) in enumerate([("00030", "00030: Shikamo, ima mo mada atsumete iru n desho?"), ("00132", "00132: Kore, anata mo tsukaeru wa yo ne.")]):
        fc = focus_clips[stem]
        t = fc["t"]
        # Top row: Pitch (st relative to clip median)
        ax_p = axes[0, col_i]
        ax_p.axhline(0, color="#64748b", lw=0.7, ls=":")
        ax_p.plot(t, fc["f0_n_st"], color="#ec4899", lw=2.4, label="Nahida Pitch (st rel clip med)")
        ax_p.plot(t, fc["f0_u_st"], color="#38bdf8", lw=2.0, ls="--", label="Your Pitch (st rel clip med)")
        ax_p.set_ylim(-8.5, 9.5)
        ax_p.set_ylabel("Pitch (semitones)")
        ax_p.set_title(f"{label} — PITCH", fontsize=10, fontweight="bold")
        ax_p.legend(fontsize=8.5, loc="upper right")
        ax_p.grid(alpha=0.3)

        # Bottom row: Loudness (dB relative to clip median)
        ax_l = axes[1, col_i]
        ax_l.axhline(0, color="#64748b", lw=0.7, ls=":")
        ax_l.plot(t, fc["l_n_db"], color="#a855f7", lw=2.4, label="Nahida Loudness (dB rel clip med)")
        ax_l.plot(t, fc["l_u_db"], color="#f59e0b", lw=2.0, ls="--", label="Your Loudness (dB rel clip med)")
        # Highlight spots where YOUR loudness > Nahida loudness by +4 dB (you pushing effort while she stays gentle!)
        diff_l = fc["l_u_db"] - fc["l_n_db"]
        ax_l.fill_between(t, fc["l_n_db"], fc["l_u_db"], where=(diff_l > 3.0), color="#ef4444", alpha=0.22, label="You > Nahida by >3dB (Extra effort!)")
        ax_l.fill_between(t, fc["l_n_db"], fc["l_u_db"], where=(diff_l < -3.0), color="#10b981", alpha=0.20, label="Nahida > You by >3dB")
        ax_l.set_ylim(-14, 10)
        ax_l.set_xlabel("DTW-Aligned Time (s)")
        ax_l.set_ylabel("Loudness (dB)")
        ax_l.set_title(f"{label} — LOUDNESS (Notice where YOU push loud while Nahida stays gentle!)", fontsize=9.5)
        ax_l.legend(fontsize=8, loc="lower right")
        ax_l.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT_DIR / "pitch_loudness_4way_timeseries.png")
    plt.close(fig)

    print("\n=== 4-WAY PITCH & LOUDNESS QUANTITATIVE SUMMARY ===")
    print(json.dumps(stats_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
