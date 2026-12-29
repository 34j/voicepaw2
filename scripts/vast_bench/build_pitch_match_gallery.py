"""DTW-Aligned Pitch-Only Comparison Gallery (Me vs Ground Truth, Sorted Highest -> Lowest Match).

NO mel spectrograms — 100% clean, human-readable F0 pitch curves + Pitch-Only Voice & Pure Sine A/B!

For all 27 parallel shadowed Nahida clips:
  1. DTW-aligns Your recording onto Real Nahida's timeline (93.75 Hz).
  2. Ranks all 27 clips strictly by pitch match (`f0_corr` & `f0_mae_st`, zero manual F0 hacks —
     just pure clip-median pitch shift so you see the exact true shape difference!).
  3. Selects 9 well-spaced clips across the full quality spectrum (3 Best + 3 Mid + 3 Worst),
     strictly sorted from HIGHEST MATCH -> LOWEST MATCH.
  4. For each of the 9 clips, generates:
     - Clean F0-only comparison PNG (Real Nahida pink vs My DTW-aligned F0 cyan, shaded gap,
       phoneme ribbon, ZERO mel spectrogram!)
     - Pitch-Only Voice A/B (FIXED `c_nahida` so ONLY pitch differs!):
         * `gt_nahida`: Real studio Nahida WAV
         * `voice_pitch_gt`: `c_nahida + f0_nahida + uv_nahida`
         * `voice_pitch_me`: `c_nahida + f0_me_dtw_medshift + uv_me_dtw`
     - Pure Sine-Wave Pitch A/B:
         * `sine_pitch_gt`: Pure sine of Real Nahida F0
         * `sine_pitch_me`: Pure sine of My DTW-aligned F0
     - `src_me`: Your original shadowed recording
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

from voicepaw2.vocoder import BIGVGAN_HOP, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .analyze_parallel_nahida_sync import dtw_align_user_to_ref
from .analyze_speaking_style_and_pitch import synthesize_f0_sine
from .common import SR, free_gpu, resample_audio, setup_logging
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc
from .exp_v6 import PHONEME_VOCAB, load_ephon_with_optional_lora, load_phon_vc
from .local_encoder_and_f0_lab import load_target_ref_mels, pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0, extract_rms_db

SYNC_DIR = Path("/home/z/voicepaw2/data/sync_recordings")
OUT_DIR = Path("/home/z/voicepaw2/bench_results/parallel_nahida_gt/pitch_gallery")
FPS = SR / BIGVGAN_HOP  # 93.75 Hz


def median_shift_to_ref(f0_usr: np.ndarray, uv_usr: np.ndarray, f0_ref: np.ndarray, uv_ref: np.ndarray) -> np.ndarray:
    """Pure constant semitone shift aligning user's clip median F0 to THIS clip's Nahida median F0.

    Zero smoothing, zero swing warping, zero heuristics — isolates 100% pure pitch shape difference!
    """
    vr = (uv_ref > 0.5) & (f0_ref > 45.0)
    vu = (uv_usr > 0.5) & (f0_usr > 45.0)
    if vr.sum() < 3 or vu.sum() < 3:
        return np.zeros_like(f0_usr, dtype=np.float32)
    med_r = float(np.median(f0_ref[vr]))
    med_u = float(np.median(f0_usr[vu]))
    ratio = med_r / max(med_u, 1.0)
    return np.where(vu, np.clip(f0_usr * ratio, 100.0, 620.0), 0.0).astype(np.float32)


def plot_clean_f0_only(
    stem: str,
    rank_idx: int,
    tier_lbl: str,
    item: dict[str, Any],
    out_png: Path,
) -> None:
    """Crystal-clear, human-readable F0-ONLY comparison plot (ZERO mel spectrograms!)."""
    nf = item["nf_r"]
    t = np.arange(nf) / FPS
    f_r = item["f0_ref"]
    f_u = item["f0_usr_med"]
    uv_r = item["uv_ref"] > 0.5
    uv_u = item["uv_usr_aln"] > 0.5

    y_r = np.where(uv_r & (f_r > 45.0), f_r, np.nan)
    y_u = np.where(uv_u & (f_u > 45.0), f_u, np.nan)
    both = np.isfinite(y_r) & np.isfinite(y_u)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14.5, 6.2), dpi=135, sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0]},
    )

    # Dynamic clean Y limits covering both curves comfortably
    vals = np.concatenate([y_r[np.isfinite(y_r)], y_u[np.isfinite(y_u)]])
    y_lo = max(110.0, float(np.percentile(vals, 1)) - 30.0)
    y_hi = min(600.0, float(np.percentile(vals, 99)) + 45.0)

    # Top panel: Clean F0 Curves (Hz)
    ax1.fill_between(t, y_r, y_u, where=both & (y_u < y_r), color="#ef4444", alpha=0.18, label="Gap: My pitch is LOWER than Nahida")
    ax1.fill_between(t, y_r, y_u, where=both & (y_u > y_r), color="#f59e0b", alpha=0.18, label="Gap: My pitch is HIGHER than Nahida")
    # Subtle gray vertical stripes where I stay voiced while Nahida is unvoiced/sighing
    u_only = uv_u & (~uv_r)
    if u_only.any():
        ax1.fill_between(t, y_lo, y_hi, where=u_only, color="#64748b", alpha=0.12, label="UV mismatch: I stayed voiced where Nahida paused/sighed")

    ax1.plot(t, y_r, color="#ec4899", lw=2.8, label=f"Ground Truth Nahida F0 (med {item['med_ref_hz']:.0f} Hz, swing {item['swing_ref_st']:.1f} st)")
    ax1.plot(t, y_u, color="#0284c7", lw=2.2, ls="--", label=f"My DTW-Aligned F0 (shifted to {item['med_ref_hz']:.0f} Hz, swing {item['swing_usr_st']:.1f} st)")

    # Clean phoneme tokens along top of F0 plot
    ids = item["ids_ref"]
    i = 0
    while i < nf:
        j = i
        while j < nf and ids[j] == ids[i]:
            j += 1
        tok = PHONEME_VOCAB[int(ids[i])]
        if tok != "<sil>" and (j - i) >= 3:
            xm = 0.5 * (i + j) / FPS
            ax1.text(
                xm, y_hi - 14.0, tok, color="#0f172a", fontsize=7.5, ha="center", va="top", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="#fef08a", ec="none", alpha=0.90),
            )
        i = j

    ax1.set_ylim(y_lo, y_hi)
    ax1.set_xlim(0, t[-1])
    ax1.set_ylabel("Pitch F0 (Hz)", fontweight="bold")
    ax1.set_title(
        f"#{rank_idx} [{tier_lbl}] Clip {stem}  |  Pitch Corr r = {item['f0_corr']:+.3f}  |  Shape Error MAE = {item['f0_mae_st']:.2f} st  |  Match Score = {item['match_score']:.2f}",
        fontsize=11.5, fontweight="bold", loc="left",
    )
    ax1.legend(loc="lower right", ncol=2, fontsize=8.2, framealpha=0.92)
    ax1.grid(alpha=0.3)

    # Bottom panel: Signed Pitch Error (Me - Nahida, in Semitones)
    err_st = np.where(both, 12.0 * np.log2(np.maximum(y_u, 1.0) / np.maximum(y_r, 1.0)), np.nan)
    ax2.axhline(0.0, color="#0f172a", lw=1.0)
    ax2.axhspan(-1.5, 1.5, color="#10b981", alpha=0.12, label="Good Match Band (±1.5 st)")
    ax2.fill_between(t, 0.0, err_st, where=np.isfinite(err_st) & (err_st < 0), color="#ef4444", alpha=0.32)
    ax2.fill_between(t, 0.0, err_st, where=np.isfinite(err_st) & (err_st > 0), color="#f59e0b", alpha=0.32)
    ax2.plot(t, err_st, color="#334155", lw=1.5)
    ax2.set_ylim(-7.5, 7.5)
    ax2.set_ylabel("Me − Nahida (st)", fontweight="bold")
    ax2.set_xlabel("DTW-Aligned Time (seconds)")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run inside `nix develop --command .venv/bin/python`!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = OUT_DIR / "wavs"
    plot_dir = OUT_DIR / "plots"
    wav_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== BUILDING RANKED DTW PITCH-ONLY GALLERY on {torch.cuda.get_device_name(0)} ===", flush=True)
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

    all_items: list[dict[str, Any]] = []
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
        u_map, dtw_cost = dtw_align_user_to_ref(p_usr, p_ref, c_usr_np, c_ref_np, eu, er, est_lag_frames=est_lag_f)

        f0_usr_aln = f0_usr[u_map]
        uv_usr_aln = uv_usr[u_map]
        f0_usr_med = median_shift_to_ref(f0_usr_aln, uv_usr_aln, f0_ref, uv_ref)

        jv = (uv_ref > 0.5) & (uv_usr_aln > 0.5) & (f0_ref > 45.0) & (f0_usr_med > 45.0)
        if jv.sum() < 10:
            continue
        lr = 12.0 * np.log2(f0_ref[jv])
        lu = 12.0 * np.log2(f0_usr_med[jv])
        f0_corr = float(np.corrcoef(lr, lu)[0, 1])
        f0_mae = float(np.mean(np.abs(lu - lr)))
        within_15 = float(np.mean(np.abs(lu - lr) <= 1.5) * 100.0)
        # Composite pitch-shape match score (higher = closer shape match to Nahida!)
        match_score = f0_corr - 0.15 * f0_mae + 0.005 * within_15

        vr = (uv_ref > 0.5) & (f0_ref > 45.0)
        vu = (uv_usr_aln > 0.5) & (f0_usr_med > 45.0)
        sw_r = float(np.percentile(12.0 * np.log2(f0_ref[vr]), 90) - np.percentile(12.0 * np.log2(f0_ref[vr]), 10))
        sw_u = float(np.percentile(12.0 * np.log2(f0_usr_med[vu]), 90) - np.percentile(12.0 * np.log2(f0_usr_med[vu]), 10))

        all_items.append({
            "stem": stem, "text": rec["text"], "nf_r": nf_r,
            "w_ref": w_ref, "w_usr": w_usr,
            "c_ref": c_ref_np, "ids_ref": p_ref.argmax(axis=0),
            "f0_ref": f0_ref, "uv_ref": uv_ref,
            "f0_usr_med": f0_usr_med, "uv_usr_aln": uv_usr_aln,
            "med_ref_hz": round(float(np.median(f0_ref[vr])), 1),
            "med_usr_raw_hz": round(float(np.median(f0_usr_aln[vu])), 1),
            "swing_ref_st": round(sw_r, 2),
            "swing_usr_st": round(sw_u, 2),
            "f0_corr": round(f0_corr, 3),
            "f0_mae_st": round(f0_mae, 2),
            "within_15st_pct": round(within_15, 1),
            "match_score": round(match_score, 3),
            "dtw_cost": round(dtw_cost, 3),
        })

    del mel_ext, fcpe, kotoba, e_base, e_26
    free_gpu()

    # Sort ALL 27 clips strictly from HIGHEST MATCH -> LOWEST MATCH!
    all_items.sort(key=lambda x: x["match_score"], reverse=True)
    print("\n=== ALL 27 CLIPS SORTED BY PITCH MATCH (HIGHEST -> LOWEST) ===")
    for rank, it in enumerate(all_items, start=1):
        print(
            f"  #{rank:2d} {it['stem']} | score={it['match_score']:+.3f} | r={it['f0_corr']:+.3f} | "
            f"MAE={it['f0_mae_st']:4.2f}st | <=1.5st={it['within_15st_pct']:4.1f}% | "
            f"Nahida={it['med_ref_hz']:5.1f}Hz(sw {it['swing_ref_st']:.1f}) You={it['med_usr_raw_hz']:5.1f}Hz(sw {it['swing_usr_st']:.1f}) | {it['text']}"
        )

    # Select 9 well-spaced clips across the entire ranking:
    #   Top 3 (Best Match) + Middle 3 (Representative Mid, including 00030/00014 if near mid) + Bottom 3 (Worst Match)
    n_all = len(all_items)
    top_idx = [0, 1, 2]
    mid_idx = [n_all // 3, n_all // 2, (2 * n_all) // 3]
    bot_idx = [n_all - 3, n_all - 2, n_all - 1]
    picked_indices = sorted(set(top_idx + mid_idx + bot_idx))
    selected = []
    for pos, idx in enumerate(picked_indices):
        it = all_items[idx]
        tier = "TOP MATCH" if idx < 5 else ("MID MATCH" if idx < n_all - 5 else "LOW MATCH")
        selected.append((idx + 1, tier, it))

    # Plot 27-Clip Pitch-Match Leaderboard!
    fig, ax = plt.subplots(figsize=(14.5, 6.8), dpi=135)
    y = np.arange(n_all)
    stems_all = [f"#{i+1} {x['stem']}" for i, x in enumerate(all_items)]
    corrs_all = [x["f0_corr"] for x in all_items]
    maes_all = [x["f0_mae_st"] for x in all_items]
    sel_set = set(picked_indices)
    cols = ["#10b981" if i in sel_set and i < 5 else ("#38bdf8" if i in sel_set and i < n_all - 5 else ("#f43f5e" if i in sel_set else "#475569")) for i in range(n_all)]
    ax.barh(y, corrs_all, color=cols, alpha=0.9)
    for i, (r_v, m_v, w15) in enumerate(zip(corrs_all, maes_all, [x["within_15st_pct"] for x in all_items])):
        star = " ★ SELECTED" if i in sel_set else ""
        ax.text(max(0.02, r_v) + 0.012, i, f"r={r_v:+.2f} | MAE={m_v:.2f} st | ±1.5st={w15:.0f}%{star}", va="center", fontsize=7.8,
                fontweight=("bold" if i in sel_set else "normal"))
    ax.set_yticks(y)
    ax.set_yticklabels(stems_all, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.32)
    ax.set_xlabel("DTW-Aligned Pitch Shape Correlation r (Real Nahida vs My Voice)")
    ax.set_title("All 27 Shadowed Clips Sorted by Pitch Match (Highest → Lowest) — 9 Well-Spaced Clips Selected for Listening!", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pitch_leaderboard_27clips.png")
    plt.close(fig)

    # Synthesize Pitch-Only Voice (`voice_pitch_gt` vs `voice_pitch_me`, FIXED `c_nahida`!) + Pure Sine Waves!
    print(f"\n=== Synthesizing Pitch-Only Voice & Sine Waves for {len(selected)} Ranked Clips ===", flush=True)
    vocoder = BigVGANv2Vocoder(use_pretrained=True).to(dev).eval()
    spec_net, _ = _load_vib_vc(ck["v4"] / "nahida_specialist_168m.pt", dev)
    sid_nahida = torch.tensor([int(spk_name_to_id["Nahida"])], device=dev, dtype=torch.long)
    ref_nahida = ref_mel_map["Nahida"]

    def _synth_voice(c_np: np.ndarray, f0_np: np.ndarray, uv_np: np.ndarray, out_p: Path) -> None:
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

    gallery_rows: list[dict[str, Any]] = []
    for overall_rank, tier, it in selected:
        stem = it["stem"]
        # 1. Clean F0-only plot (NO mel spectrogram!)
        png_name = f"pitch_compare_{stem}.png"
        plot_clean_f0_only(stem, overall_rank, tier, it, plot_dir / png_name)

        # 2. Save real GT Nahida + original shadowed voice
        sf.write(wav_dir / f"gt_nahida_{stem}.wav", it["w_ref"], SR, subtype="PCM_16")
        sf.write(wav_dir / f"src_me_{stem}.wav", it["w_usr"], SR, subtype="PCM_16")

        # 3. Pitch-Only Voice A/B (100% identical Nahida `c_ref` — ONLY pitch differs!)
        _synth_voice(it["c_ref"], it["f0_ref"], it["uv_ref"], wav_dir / f"voice_pitch_gt_{stem}.wav")
        _synth_voice(it["c_ref"], it["f0_usr_med"], it["uv_usr_aln"], wav_dir / f"voice_pitch_me_{stem}.wav")

        # 4. Pure Sine-Wave Pitch A/B (exact melody with zero words!)
        sf.write(wav_dir / f"sine_pitch_gt_{stem}.wav", np.clip(synthesize_f0_sine(it["f0_ref"]), -0.99, 0.99), SR, subtype="PCM_16")
        sf.write(wav_dir / f"sine_pitch_me_{stem}.wav", np.clip(synthesize_f0_sine(it["f0_usr_med"]), -0.99, 0.99), SR, subtype="PCM_16")

        gallery_rows.append({
            "rank": overall_rank,
            "of_total": n_all,
            "tier": tier,
            "stem": stem,
            "text": it["text"],
            "f0_corr": it["f0_corr"],
            "f0_mae_st": it["f0_mae_st"],
            "within_15st_pct": it["within_15st_pct"],
            "match_score": it["match_score"],
            "med_ref_hz": it["med_ref_hz"],
            "med_usr_raw_hz": it["med_usr_raw_hz"],
            "swing_ref_st": it["swing_ref_st"],
            "swing_usr_st": it["swing_usr_st"],
            "plot_png": png_name,
            "wav_gt_nahida": f"gt_nahida_{stem}.wav",
            "wav_src_me": f"src_me_{stem}.wav",
            "wav_voice_pitch_gt": f"voice_pitch_gt_{stem}.wav",
            "wav_voice_pitch_me": f"voice_pitch_me_{stem}.wav",
            "wav_sine_pitch_gt": f"sine_pitch_gt_{stem}.wav",
            "wav_sine_pitch_me": f"sine_pitch_me_{stem}.wav",
        })
        print(f"  Built #{overall_rank:2d} [{tier:9s}] {stem} (r={it['f0_corr']:+.3f}, MAE={it['f0_mae_st']:.2f}st)", flush=True)

    del spec_net, vocoder
    free_gpu()

    payload = {
        "total_clips": n_all,
        "leaderboard": [
            {k: x[k] for k in ("stem", "text", "f0_corr", "f0_mae_st", "within_15st_pct", "match_score", "med_ref_hz", "swing_ref_st", "swing_usr_st")}
            for x in all_items
        ],
        "selected": gallery_rows,
    }
    (OUT_DIR / "pitch_gallery.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Saved Ranked Pitch-Only Gallery ({len(gallery_rows)} clips) -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
