"""Comprehensive forensic plotting for exp_v6 (2 examples of 34j_2026 -> Nahida).

Audits:
  1. TorchFCPE source pitch detection accuracy vs narrowband harmonics + WORLD Harvest (+ SwiftF0).
  2. Pitch shift trajectories across all methods (No Method / Linear / Fujisaki-0.5 / WordAccentFlowF0 v2 /
     actual synthesized outputs) relative to Real Nahida's studio F0 band.
  3. Phoneme + <breath> firewall (Zero-Shot vs Self LoRA vs Joint LoRA) & breath-group a_word/a_phrase.
  4. Other effects: BigVGAN mel spectrograms, <breath> keep vs mute zoom, LTAS spectral/formant shift
     vs Real Nahida, RMS decoupling, and Urhythmic duration warping.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pyworld
import soundfile as sf
import torch
import torchfcpe
from huggingface_hub import snapshot_download

from voicepaw2.vocoder import BIGVGAN_HOP, BigVGANMelSpectrogram

from .common import SR, hf_token, resample_audio
from .exp_v3 import compute_f0_speaker_stats, fujisaki_breath_pitch_convert, norm_kotoba
from .exp_v4 import BatchedKotobaExtractor
from .exp_v5 import preprocess_user_wav
from .exp_v6 import (
    BREATH_ID,
    PHONEME_VOCAB,
    SIL_ID,
    WordAccentFlowF0V2,
    apply_urhythmic_warp,
    extract_breath_group_accent,
    load_ephon_with_optional_lora,
    load_safe_model,
)

# Nahida studio stats from Genshin 97-spk meta (speaker_id=0)
NAHIDA_STATS = {
    "log_mean": 5.6203,
    "log_std": 0.2026,
    "quantiles": [
        5.6203 - 1.64 * 0.2026,
        5.6203 - 1.28 * 0.2026,
        5.6203 - 0.67 * 0.2026,
        5.6203,
        5.6203 + 0.67 * 0.2026,
        5.6203 + 1.28 * 0.2026,
        5.6203 + 1.64 * 0.2026,
    ],
}


def extract_fcpe_f0(fcpe: Any, wav_24k: np.ndarray, nf: int, device: torch.device) -> np.ndarray:
    w16 = resample_audio(wav_24k, SR, 16_000)
    f0 = fcpe.infer(
        torch.from_numpy(w16).float().view(1, -1, 1).to(device),
        sr=16_000,
        decoder_mode="local_argmax",
        threshold=0.006,
        f0_min=55.0,
        f0_max=900.0,
        interp_uv=False,
        output_interp_target_length=nf,
    )
    return f0.squeeze().float().cpu().numpy().astype(np.float32)


def extract_harvest_f0(wav_24k: np.ndarray, nf: int) -> np.ndarray:
    frame_period = 1000.0 * BIGVGAN_HOP / SR  # 10.6667 ms
    f0_h, _ = pyworld.harvest(wav_24k.astype(np.float64), SR, f0_floor=55.0, f0_ceil=850.0, frame_period=frame_period)
    if len(f0_h) != nf:
        idx = np.clip(np.round(np.linspace(0, max(0, len(f0_h) - 1), nf)).astype(int), 0, max(0, len(f0_h) - 1))
        f0_h = f0_h[idx]
    return f0_h.astype(np.float32)


def extract_rms_db(wav_24k: np.ndarray, nf: int) -> np.ndarray:
    vals = []
    for i in range(nf):
        seg = wav_24k[i * BIGVGAN_HOP : (i + 1) * BIGVGAN_HOP]
        r = float(np.sqrt(np.mean(seg ** 2) + 1e-10)) if len(seg) > 0 else 1e-5
        vals.append(20.0 * np.log10(max(r, 1e-5)))
    return np.asarray(vals, dtype=np.float32)


def compute_ltas(wav_24k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Active-speech LTAS (exclude silence frames below -45 dBFS)
    S = np.abs(librosa.stft(wav_24k, n_fft=2048, hop_length=256)) ** 2
    frame_e = S.mean(axis=0)
    mask = frame_e > (np.percentile(frame_e, 95) * 1e-3)
    if mask.sum() < 5:
        mask = np.ones_like(frame_e, dtype=bool)
    avg_pow = S[:, mask].mean(axis=1)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    db = 10.0 * np.log10(avg_pow + 1e-12)
    # Normalize by mean energy in 100-6000 Hz so spectral tilt / formants compare cleanly
    ref_m = (freqs >= 100.0) & (freqs <= 6000.0)
    db = db - float(np.mean(db[ref_m]))
    return freqs, db


def find_nahida_ref_wav(gallery_dir: Path) -> Path | None:
    html = (gallery_dir / "exp_v6_blind.html").read_text(encoding="utf-8")
    # Find target audio linked to Nahida cards
    m = re.search(r"TARGET VOICE.*?audio/(clip_[a-f0-9]+\.wav)", html, re.S)
    if m:
        p = gallery_dir / "audio" / m.group(1)
        if p.exists():
            return p
    return None


def audit_fcpe(f0_fcpe: np.ndarray, f0_harv: np.ndarray) -> dict[str, float]:
    vf = f0_fcpe > 45.0
    vh = f0_harv > 45.0
    both = vf & vh
    if both.sum() == 0:
        return {"both_pct": 0.0, "med_abs_st": 99.0, "oct_jump_pct": 100.0, "fcpe_only_pct": 0.0, "harv_only_pct": 0.0}
    st_diff = 12.0 * np.log2(f0_fcpe[both] / f0_harv[both])
    return {
        "voiced_fcpe_pct": float(100.0 * vf.mean()),
        "voiced_harv_pct": float(100.0 * vh.mean()),
        "both_voiced_frames": int(both.sum()),
        "med_abs_st": float(np.median(np.abs(st_diff))),
        "p90_abs_st": float(np.percentile(np.abs(st_diff), 90)),
        "oct_err_pct": float(100.0 * (np.abs(st_diff) > 6.0).mean()),
        "fcpe_only_pct": float(100.0 * (vf & ~vh).mean()),
        "harv_only_pct": float(100.0 * (~vf & vh).mean()),
        "st_diff": st_diff,
    }


def make_example_dashboard(
    *,
    utt_num: int,
    gt_text: str,
    src_wav: np.ndarray,
    wavs_by_sys: dict[str, np.ndarray],
    nahida_ref_wav: np.ndarray | None,
    user_f0_stats: dict[str, Any],
    nahida_f0_stats: dict[str, Any],
    dur_nahida: list[float],
    fcpe: Any,
    kotoba: BatchedKotobaExtractor,
    mel_ext: BigVGANMelSpectrogram,
    e_zs: Any,
    e_26: Any,
    e_jn: Any,
    f0_gen: WordAccentFlowF0V2,
    device: torch.device,
    out_png: Path,
) -> dict[str, Any]:
    nf = len(src_wav) // BIGVGAN_HOP
    t_ax = np.arange(nf) * BIGVGAN_HOP / SR

    # 1. Source F0: TorchFCPE vs WORLD Harvest
    f0_fcpe = extract_fcpe_f0(fcpe, src_wav, nf, device)
    uv_src = (f0_fcpe > 45.0).astype(np.float32)
    f0_harv = extract_harvest_f0(src_wav, nf)
    fcpe_stats = audit_fcpe(f0_fcpe, f0_harv)

    # 2. E_phon Zero-Shot vs Self LoRA vs Joint LoRA
    c_raw = kotoba.extract_batch([src_wav], batch_size=1)[0]
    c_t = norm_kotoba(c_raw, nf).unsqueeze(0).to(device)
    with torch.no_grad():
        p_zs = e_zs.predict_simplex(c_t, tau=0.5, top_k=4)
        p_26 = e_26.predict_simplex(c_t, tau=0.5, top_k=4)
        p_jn = e_jn.predict_simplex(c_t, tau=0.5, top_k=4)

    ids_zs = p_zs[0].argmax(dim=0).cpu().numpy()
    ids_26 = p_26[0].argmax(dim=0).cpu().numpy()
    ids_jn = p_jn[0].argmax(dim=0).cpu().numpy()
    conf_zs = p_zs[0].max(dim=0).values.cpu().numpy()
    conf_26 = p_26[0].max(dim=0).values.cpu().numpy()

    # 3. Breath-group accent decomposition + Pitch conversion methods
    bs_mask = (ids_26 == SIL_ID) | (ids_26 == BREATH_ID)
    aw, ap = extract_breath_group_accent(f0_fcpe, uv_src, bs_mask)

    f0_lin = fujisaki_breath_pitch_convert(f0_fcpe, uv_src, user_f0_stats, nahida_f0_stats, strength=0.0)
    f0_fuj = fujisaki_breath_pitch_convert(f0_fcpe, uv_src, user_f0_stats, nahida_f0_stats, strength=0.5)

    is_br = ids_26 == BREATH_ID
    uv_eff = np.where(is_br, 0.0, uv_src).astype(np.float32)
    with torch.no_grad():
        z_out = f0_gen.sample_z(
            a_word=torch.from_numpy(aw).view(1, 1, nf).to(device),
            a_phrase=torch.from_numpy(ap).view(1, 1, nf).to(device),
            uv=torch.from_numpy(uv_eff).view(1, 1, nf).to(device),
            p_tilde=p_26,
            spk_id=torch.tensor([0], device=device),
            steps=12,
            cfg_scale=1.6,
            seed=42,
        )[0, 0].float().cpu().numpy()
    lm, ls = float(nahida_f0_stats["log_mean"]), float(nahida_f0_stats["log_std"])
    f0_flow = np.where(uv_eff > 0.5, np.clip(np.exp(z_out * ls + lm), 135.0, 760.0), 0.0).astype(np.float32)

    # Extract actual F0 from synthesized WAVs
    synth_f0: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, w in wavs_by_sys.items():
        nfk = max(1, len(w) // BIGVGAN_HOP)
        tk = np.arange(nfk) * BIGVGAN_HOP / SR
        synth_f0[k] = (tk, extract_fcpe_f0(fcpe, w, nfk, device))

    # Extract BigVGAN log-mels for visual comparison
    def _mel(w: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return mel_ext(torch.from_numpy(w).float().unsqueeze(0).to(device))[0].cpu().numpy()

    mel_src = _mel(src_wav)
    mel_v4 = _mel(wavs_by_sys["01_expv4_cont_flowf0v2"])
    mel_pure = _mel(wavs_by_sys["03_pure_phon_1to1_lora"])
    mel_fsq4 = _mel(wavs_by_sys["05_phon_fsq4_1to1_lora"])
    mel_ur = _mel(wavs_by_sys["06_pure_phon_1to1_urhythmic"])

    # Urhythmic theoretical warp duration info
    p_ur, _, _, _ = apply_urhythmic_warp(p_26, aw, ap, uv_src, dur_nahida, alpha=0.5)
    ur_ratio = p_ur.shape[-1] / max(1, nf)

    # ---- BUILD 6-ROW PUBLICATION FIGURE ----
    fig = plt.figure(figsize=(18, 22), dpi=140, facecolor="#ffffff")
    gs = gridspec.GridSpec(6, 2, height_ratios=[1.25, 1.25, 1.05, 1.0, 1.45, 1.25], hspace=0.40, wspace=0.18)

    fig.suptitle(
        f"exp_v6 Full Forensic Dashboard — 34j_2026 -> Nahida (Example utt{utt_num:02d})\n"
        f"Source Dur: {t_ax[-1]:.2f}s | Urhythmic Dur: {len(wavs_by_sys['06_pure_phon_1to1_urhythmic'])/SR:.2f}s ({ur_ratio:.2f}x) | "
        f"FCPE vs Harvest: med |dF0|={fcpe_stats['med_abs_st']:.2f} st, p90={fcpe_stats['p90_abs_st']:.2f} st, oct-err(>6st)={fcpe_stats['oct_err_pct']:.1f}%",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )

    def _mask_zero(arr: np.ndarray) -> np.ndarray:
        out = arr.astype(np.float32).copy()
        out[out < 45.0] = np.nan
        return out

    # --- ROW 0 (full width): Source Narrowband Spectrogram (0-800 Hz) + TorchFCPE vs WORLD Harvest ---
    ax0 = fig.add_subplot(gs[0, :])
    S_nb = np.abs(librosa.stft(src_wav, n_fft=2048, hop_length=BIGVGAN_HOP))
    S_db = librosa.amplitude_to_db(S_nb, ref=np.max, top_db=65.0)
    freqs_nb = librosa.fft_frequencies(sr=SR, n_fft=2048)
    f_mask = freqs_nb <= 800.0
    t_stft = np.arange(S_db.shape[1]) * BIGVGAN_HOP / SR
    ax0.imshow(
        S_db[f_mask],
        origin="lower",
        aspect="auto",
        extent=[0, t_stft[-1], 0, 800.0],
        cmap="magma",
        vmin=-60,
        vmax=0,
    )
    ax0.plot(t_ax, _mask_zero(f0_fcpe), color="#00f5d4", lw=2.2, label=f"TorchFCPE (med={np.median(f0_fcpe[uv_src>0.5]):.1f} Hz, voiced={fcpe_stats['voiced_fcpe_pct']:.0f}%)")
    ax0.plot(t_ax, _mask_zero(f0_harv), color="#ffb703", lw=1.5, ls="--", label=f"WORLD Harvest ref (voiced={fcpe_stats['voiced_harv_pct']:.0f}%)")
    # Highlight <breath> spans detected by E_phon + LoRA
    br_idx = np.where(is_br)[0]
    if len(br_idx) > 0:
        i = 0
        first_br = True
        while i < len(ids_26):
            if is_br[i]:
                j = i
                while j < len(ids_26) and is_br[j]:
                    j += 1
                ax0.axvspan(t_ax[i], t_ax[min(j - 1, nf - 1)], color="#38bdf8", alpha=0.25, label="<breath> detected" if first_br else None)
                first_br = False
                i = j
            else:
                i += 1
    ax0.set_xlim(0, t_ax[-1])
    ax0.set_ylim(0, 750)
    ax0.set_ylabel("Freq (Hz)")
    ax0.set_title("1. TorchFCPE Accuracy Audit: Source Narrowband Harmonics (0-750 Hz, n_fft=2048) + TorchFCPE vs WORLD Harvest", fontweight="bold", loc="left")
    ax0.legend(loc="upper right", fontsize=9, framealpha=0.88)
    ax0.grid(alpha=0.2, color="white")

    # --- ROW 1 (full width): Pitch Shift Comparison Across ALL Methods + Actual Synthesized Output F0 ---
    ax1 = fig.add_subplot(gs[1, :])
    nah_p10 = float(np.exp(nahida_f0_stats["log_mean"] - 1.28 * nahida_f0_stats["log_std"]))
    nah_p90 = float(np.exp(nahida_f0_stats["log_mean"] + 1.28 * nahida_f0_stats["log_std"]))
    nah_med = float(np.exp(nahida_f0_stats["log_mean"]))
    ax1.axhspan(nah_p10, nah_p90, color="#a7f3d0", alpha=0.35, label=f"Real Nahida p10-p90 ({nah_p10:.0f}-{nah_p90:.0f} Hz, med {nah_med:.0f} Hz)")
    ax1.axhline(nah_med, color="#059669", ls=":", lw=1.0, alpha=0.7)

    ax1.plot(t_ax, _mask_zero(f0_fcpe), color="#64748b", lw=1.8, label=f"No Method (Source 34j_2026: med {np.median(f0_fcpe[uv_src>0.5]):.0f} Hz)")
    ax1.plot(t_ax, _mask_zero(f0_lin), color="#3b82f6", lw=1.5, ls=":", label=f"Linear Shift (0.0): med {np.median(f0_lin[uv_src>0.5]):.0f} Hz")
    ax1.plot(t_ax, _mask_zero(f0_fuj), color="#f97316", lw=1.6, ls="--", label=f"Fujisaki-0.5 (pred): med {np.median(f0_fuj[uv_src>0.5]):.0f} Hz")
    if "t4_01_fujisaki_05" in synth_f0:
        tk, fk = synth_f0["t4_01_fujisaki_05"]
        ax1.plot(tk, _mask_zero(fk), color="#ea580c", lw=1.2, alpha=0.75, label=f"Synthesized Fujisaki-0.5 (actual WAV FCPE)")
    ax1.plot(t_ax, _mask_zero(f0_flow), color="#10b981", lw=2.3, label=f"WordAccentFlowF0 v2 (pred): med {np.median(f0_flow[uv_eff>0.5]):.0f} Hz")
    tk_p, fk_p = synth_f0["03_pure_phon_1to1_lora"]
    ax1.plot(tk_p, _mask_zero(fk_p), color="#7c3aed", lw=1.6, alpha=0.85, label=f"Synth 03_pure_phon_1to1_lora (actual WAV: med {np.median(fk_p[fk_p>45]):.0f} Hz)")
    tk_u, fk_u = synth_f0["06_pure_phon_1to1_urhythmic"]
    ax1.plot(tk_u, _mask_zero(fk_u), color="#ec4899", lw=1.3, ls="-.", alpha=0.75, label=f"Synth 06_urhythmic (warped timeline: {tk_u[-1]:.2f}s)")

    ax1.set_xlim(0, max(t_ax[-1], tk_u[-1]))
    ax1.set_ylim(60, 480)
    ax1.set_ylabel("F0 (Hz)")
    ax1.set_title("2. Pitch Conversion Comparison: No Method vs Linear vs Fujisaki-0.5 vs WordAccentFlowF0 v2 vs Actual Synthesized WAVs", fontweight="bold", loc="left")
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.9)
    ax1.grid(alpha=0.3)

    # --- ROW 2 (full width): Breath-Group F0 Decomposition (a_phrase 3-lvl + a_word 5-lvl) ---
    ax2 = fig.add_subplot(gs[2, :])
    ax2.step(t_ax, ap, where="mid", color="#2563eb", lw=1.8, label="a_phrase (3-level breath-group macro contour: -1 / 0 / +1)")
    ax2.step(t_ax, aw, where="mid", color="#e11d48", lw=1.5, alpha=0.9, label="a_word (5-level declination-free word accent: -1.5 / -0.65 / 0 / +0.65 / +1.5)")
    # Mark breath/silence resets
    i = 0
    first_br = True
    while i < len(ids_26):
        if is_br[i]:
            j = i
            while j < len(ids_26) and is_br[j]:
                j += 1
            ax2.axvspan(t_ax[i], t_ax[min(j - 1, nf - 1)], color="#38bdf8", alpha=0.35, label="<breath> reset" if first_br else None)
            first_br = False
            i = j
        else:
            i += 1
    ax2.axhline(0, color="#94a3b8", lw=0.8)
    ax2.set_xlim(0, t_ax[-1])
    ax2.set_ylim(-1.85, 1.85)
    ax2.set_ylabel("Quantized Level")
    ax2.set_title("3. Breath-Group Accent Decomposition (Input to Speaker-Free WordAccentFlowF0 v2)", fontweight="bold", loc="left")
    ax2.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.9)
    ax2.grid(alpha=0.3)

    # --- ROW 3 (full width): Phoneme + <breath> Firewall (Zero-Shot vs Self LoRA vs Joint LoRA) ---
    ax3 = fig.add_subplot(gs[3, :])
    ax3.plot(t_ax, conf_zs, color="#94a3b8", lw=1.3, ls="--", label=f"Zero-Shot E_phon Top-1 Conf (mean={conf_zs.mean():.3f})")
    ax3.plot(t_ax, conf_26, color="#0f766e", lw=1.7, label=f"+ lora_34j_2026 Top-1 Conf (mean={conf_26.mean():.3f})")
    # Mark frames where LoRA changed predicted phoneme!
    diff_mask = ids_zs != ids_26
    diff_pct = 100.0 * diff_mask.mean()
    ax3.scatter(t_ax[diff_mask], np.full(diff_mask.sum(), 0.12), s=10, color="#ef4444", marker="|", label=f"LoRA phoneme correction ({diff_pct:.1f}% frames)")
    # Annotate phoneme runs for first ~3.8s cleanly!
    i = 0
    ann_y = 0.35
    while i < nf and t_ax[i] <= min(t_ax[-1], 4.5):
        tok = PHONEME_VOCAB[int(ids_26[i])]
        j = i
        while j < nf and ids_26[j] == ids_26[i]:
            j += 1
        mid_t = 0.5 * (t_ax[i] + t_ax[min(j - 1, nf - 1)])
        if (j - i) >= 3 or tok == "<breath>":
            col = "#0284c7" if tok == "<breath>" else ("#64748b" if tok == "<sil>" else "#111827")
            lbl_s = "BR" if tok == "<breath>" else ("_" if tok == "<sil>" else tok)
            ax3.text(mid_t, ann_y, lbl_s, ha="center", va="center", fontsize=7.5, color=col, fontweight="bold" if tok == "<breath>" else "normal")
            ann_y = 0.50 if ann_y == 0.35 else 0.35
        i = j
    ax3.set_xlim(0, t_ax[-1])
    ax3.set_ylim(0.0, 1.08)
    ax3.set_ylabel("Top-1 Prob")
    ax3.set_title("4. Hard Phoneme+<breath> Firewall (Top-4 Simplex, tau=0.5): Confidence, LoRA Corrections & Phoneme Ribbon (0-4.5s)", fontweight="bold", loc="left")
    ax3.legend(loc="lower right", ncol=3, fontsize=8.5, framealpha=0.9)
    ax3.grid(alpha=0.25)

    # --- ROW 4 (2 columns): BigVGAN 100-Band Mel Spectrogram Comparison (Source vs Pure-Phon vs FSQ4 vs ExpV4) ---
    ax4l = fig.add_subplot(gs[4, 0])
    # Stack Source (bottom) and 03_pure_phon_1to1_lora (top) with white separator!
    m_len = min(mel_src.shape[1], mel_pure.shape[1])
    sep = np.full((3, m_len), 0.0, dtype=np.float32)
    comb_l = np.vstack([mel_src[:, :m_len], sep, mel_pure[:, :m_len]])
    ax4l.imshow(comb_l, origin="lower", aspect="auto", extent=[0, m_len * BIGVGAN_HOP / SR, 0, 203], cmap="viridis", vmin=-11.5, vmax=0.5)
    ax4l.axhline(101.5, color="white", lw=1.5)
    ax4l.text(0.08, 12, "SOURCE: 34j_2026 (male formants)", color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=2))
    ax4l.text(0.08, 114, "CONVERTED: 03_pure_phon_1to1_lora (Nahida)", color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=2))
    ax4l.set_xlabel("Time (s)")
    ax4l.set_ylabel("Mel Bin (0-100 each)")
    ax4l.set_title("5a. BigVGAN Mel Shift: Source vs Pure-Phoneme 1-to-1 LoRA", fontweight="bold", loc="left")

    ax4r = fig.add_subplot(gs[4, 1])
    if "t4_02_flowf0_v2_keep_breath" in wavs_by_sys and "t4_03_flowf0_v2_mute_breath" in wavs_by_sys:
        mel_kb = _mel(wavs_by_sys["t4_02_flowf0_v2_keep_breath"])
        mel_mb = _mel(wavs_by_sys["t4_03_flowf0_v2_mute_breath"])
        m_len2 = min(mel_kb.shape[1], mel_mb.shape[1])
        comb_r = np.vstack([mel_kb[:, :m_len2], np.full((3, m_len2), 0.0), mel_mb[:, :m_len2]])
        ax4r.imshow(comb_r, origin="lower", aspect="auto", extent=[0, m_len2 * BIGVGAN_HOP / SR, 0, 203], cmap="viridis", vmin=-11.5, vmax=0.5)
        ax4r.axhline(101.5, color="white", lw=1.5)
        ax4r.text(0.08, 12, "KEEP <breath> (02_flowf0_v2_keep_breath)", color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=2))
        ax4r.text(0.08, 114, "MUTE <breath> (03_flowf0_v2_mute_breath)", color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=2))
        ax4r.set_title("5b. <breath> Toggle Effect: Keep Breath vs Mute to <sil>", fontweight="bold", loc="left")
    else:
        m_len2 = min(mel_v4.shape[1], mel_fsq4.shape[1])
        comb_r = np.vstack([mel_v4[:, :m_len2], np.full((3, m_len2), 0.0), mel_fsq4[:, :m_len2]])
        ax4r.imshow(comb_r, origin="lower", aspect="auto", extent=[0, m_len2 * BIGVGAN_HOP / SR, 0, 203], cmap="viridis", vmin=-11.5, vmax=0.5)
        ax4r.axhline(101.5, color="white", lw=1.5)
        ax4r.text(0.08, 12, "01_expv4_cont_flowf0v2 (Continuous Baseline)", color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=2))
        ax4r.text(0.08, 114, "05_phon_fsq4_1to1_lora (Phoneme + 4-bit FSQ)", color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, pad=2))
        ax4r.set_title("5b. Mel Comparison: Continuous exp_v4 vs Phoneme+4bit-FSQ", fontweight="bold", loc="left")
    ax4r.set_xlabel("Time (s)")
    ax4r.set_ylabel("Mel Bin (0-100 each)")

    # --- ROW 5 (2 columns): Other Effects -> LTAS Formant/Tilt Shift vs Real Nahida + RMS Energy Decoupling ---
    ax5l = fig.add_subplot(gs[5, 0])
    fr, db_src = compute_ltas(src_wav)
    _, db_v4 = compute_ltas(wavs_by_sys["01_expv4_cont_flowf0v2"])
    _, db_p = compute_ltas(wavs_by_sys["03_pure_phon_1to1_lora"])
    _, db_f = compute_ltas(wavs_by_sys["05_phon_fsq4_1to1_lora"])
    from scipy.ndimage import gaussian_filter1d

    ax5l.plot(fr / 1000.0, gaussian_filter1d(db_src, 3), color="#64748b", lw=1.8, label="Source 34j_2026 (chest resonance <300 Hz!)")
    if nahida_ref_wav is not None:
        _, db_nah = compute_ltas(nahida_ref_wav)
        ax5l.plot(fr / 1000.0, gaussian_filter1d(db_nah, 3), color="#059669", lw=2.3, ls="--", label="REAL Nahida Studio Ref")
    ax5l.plot(fr / 1000.0, gaussian_filter1d(db_v4, 3), color="#f97316", lw=1.5, alpha=0.85, label="01_expv4_cont_flowf0v2")
    ax5l.plot(fr / 1000.0, gaussian_filter1d(db_p, 3), color="#7c3aed", lw=2.0, label="03_pure_phon_1to1_lora")
    ax5l.plot(fr / 1000.0, gaussian_filter1d(db_f, 3), color="#0284c7", lw=1.5, ls=":", label="05_phon_fsq4_1to1_lora")
    ax5l.axvspan(0.08, 0.28, color="#fecaca", alpha=0.35, label="Male chest band (80-280 Hz)")
    ax5l.set_xlim(0, 9.0)
    ax5l.set_ylim(-32, 18)
    ax5l.set_xlabel("Frequency (kHz)")
    ax5l.set_ylabel("Normalized Power (dB)")
    ax5l.set_title("6a. Spectral Envelope / Formant Shift (LTAS vs REAL Nahida)", fontweight="bold", loc="left")
    ax5l.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax5l.grid(alpha=0.3)

    ax5r = fig.add_subplot(gs[5, 1])
    rms_src = extract_rms_db(src_wav, nf)
    w_p = wavs_by_sys["03_pure_phon_1to1_lora"]
    nf_p = len(w_p) // BIGVGAN_HOP
    rms_p = extract_rms_db(w_p, nf_p)
    w_v4 = wavs_by_sys["01_expv4_cont_flowf0v2"]
    nf_v4 = len(w_v4) // BIGVGAN_HOP
    rms_v4 = extract_rms_db(w_v4, nf_v4)
    w_ur = wavs_by_sys["06_pure_phon_1to1_urhythmic"]
    nf_ur = len(w_ur) // BIGVGAN_HOP
    rms_ur = extract_rms_db(w_ur, nf_ur)

    ax5r.plot(t_ax, gaussian_filter1d(rms_src, 2), color="#64748b", lw=1.6, label="Source 34j_2026 RMS (dBFS)")
    ax5r.plot(np.arange(nf_v4) * BIGVGAN_HOP / SR, gaussian_filter1d(rms_v4, 2), color="#f97316", lw=1.4, alpha=0.85, label="01_expv4_cont RMS (Zero-RMS)")
    ax5r.plot(np.arange(nf_p) * BIGVGAN_HOP / SR, gaussian_filter1d(rms_p, 2), color="#7c3aed", lw=1.8, label="03_pure_phon_1to1_lora RMS (Zero-RMS)")
    ax5r.plot(np.arange(nf_ur) * BIGVGAN_HOP / SR, gaussian_filter1d(rms_ur, 2), color="#ec4899", lw=1.3, ls="-.", alpha=0.85, label=f"06_urhythmic RMS (dur {len(w_ur)/SR:.2f}s vs {t_ax[-1]:.2f}s)")
    ax5r.set_xlim(0, max(t_ax[-1], len(w_ur) / SR))
    ax5r.set_ylim(-65, -4)
    ax5r.set_xlabel("Time (s)")
    ax5r.set_ylabel("Frame RMS (dBFS)")
    ax5r.set_title("6b. Energy Envelope (Zero-RMS Dynamics) & Urhythmic Timing Shift", fontweight="bold", loc="left")
    ax5r.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax5r.grid(alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "utt_num": utt_num,
        "fcpe_stats": {k: v for k, v in fcpe_stats.items() if k != "st_diff"},
        "st_diff": fcpe_stats.get("st_diff", np.array([])),
        "src_f0_voiced": f0_fcpe[uv_src > 0.5],
        "lin_f0_voiced": f0_lin[uv_src > 0.5],
        "fuj_f0_voiced": f0_fuj[uv_src > 0.5],
        "flow_f0_voiced": f0_flow[uv_eff > 0.5],
        "synth_pure_f0_voiced": fk_p[fk_p > 45.0],
        "f0_fcpe": f0_fcpe,
        "f0_harv": f0_harv,
        "src_wav": src_wav,
        "t_ax": t_ax,
        "is_br": is_br,
    }


def make_fcpe_zoom_and_distribution_plot(ex1: dict[str, Any], ex2: dict[str, Any], out_png: Path) -> None:
    fig = plt.figure(figsize=(17, 10), dpi=140, facecolor="#ffffff")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.2, 1.0], hspace=0.34, wspace=0.22)
    fig.suptitle(
        "TorchFCPE High-Resolution Harmonic Zoom (0.0-2.6s) & Pitch-Shift Distribution Across Methods",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    for col, ex in enumerate([ex1, ex2]):
        ax = fig.add_subplot(gs[0, col])
        w = ex["src_wav"]
        S_nb = np.abs(librosa.stft(w, n_fft=2048, hop_length=BIGVGAN_HOP))
        S_db = librosa.amplitude_to_db(S_nb, ref=np.max, top_db=60.0)
        freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
        fm = freqs <= 650.0
        t_stft = np.arange(S_db.shape[1]) * BIGVGAN_HOP / SR
        ax.imshow(S_db[fm], origin="lower", aspect="auto", extent=[0, t_stft[-1], 0, 650.0], cmap="magma", vmin=-55, vmax=0)
        t_ax = ex["t_ax"]
        f_fcpe = np.where(ex["f0_fcpe"] > 45, ex["f0_fcpe"], np.nan)
        f_harv = np.where(ex["f0_harv"] > 45, ex["f0_harv"], np.nan)
        ax.plot(t_ax, f_fcpe, color="#00f5d4", lw=2.4, label="TorchFCPE (H1)")
        ax.plot(t_ax, f_fcpe * 2.0, color="#00f5d4", lw=1.0, ls=":", alpha=0.65, label="2x TorchFCPE (H2 check!)")
        ax.plot(t_ax, f_harv, color="#ffb703", lw=1.6, ls="--", label="WORLD Harvest (H1 ref)")
        ax.set_xlim(0.0, min(2.6, t_ax[-1]))
        ax.set_ylim(40, 620)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        st = ex["fcpe_stats"]
        ax.set_title(
            f"utt{ex['utt_num']:02d} Zoom (0-2.6s): med|dF0|={st['med_abs_st']:.2f} st | oct-err={st['oct_err_pct']:.1f}% | FCPE-only={st['fcpe_only_pct']:.1f}%",
            fontweight="bold",
            fontsize=10,
            loc="left",
        )
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.88)
        ax.grid(alpha=0.22, color="white")

    # Bottom-left: TorchFCPE - WORLD Harvest error histogram (semitones)
    ax_bl = fig.add_subplot(gs[1, 0])
    all_err = np.concatenate([ex1["st_diff"], ex2["st_diff"]])
    bins = np.linspace(-14, 14, 57)
    ax_bl.hist(all_err, bins=bins, color="#0ea5e9", edgecolor="#0369a1", alpha=0.82)
    ax_bl.axvline(0.0, color="#111827", lw=1.4, ls="--")
    ax_bl.axvline(-1.0, color="#ef4444", lw=1.0, ls=":", label="+-1 semitone band")
    ax_bl.axvline(1.0, color="#ef4444", lw=1.0, ls=":")
    within_1st = 100.0 * (np.abs(all_err) <= 1.0).mean()
    within_2st = 100.0 * (np.abs(all_err) <= 2.0).mean()
    ax_bl.set_xlabel("TorchFCPE - WORLD Harvest (semitones)")
    ax_bl.set_ylabel("Voiced Frames")
    ax_bl.set_title(f"TorchFCPE vs Harvest Agreement: {within_1st:.1f}% within +-1 st | {within_2st:.1f}% within +-2 st", fontweight="bold", loc="left")
    ax_bl.legend(loc="upper right", fontsize=9)
    ax_bl.grid(alpha=0.3)

    # Bottom-right: Pitch Distribution Shift across methods (combined utt01 + utt02)
    ax_br = fig.add_subplot(gs[1, 1])
    groups = [
        ("No Method\n(Source)", np.concatenate([ex1["src_f0_voiced"], ex2["src_f0_voiced"]]), "#64748b"),
        ("Linear\n(0.0)", np.concatenate([ex1["lin_f0_voiced"], ex2["lin_f0_voiced"]]), "#3b82f6"),
        ("Fujisaki\n(0.5)", np.concatenate([ex1["fuj_f0_voiced"], ex2["fuj_f0_voiced"]]), "#f97316"),
        ("FlowF0 v2\n(pred)", np.concatenate([ex1["flow_f0_voiced"], ex2["flow_f0_voiced"]]), "#10b981"),
        ("Synth WAV\n(Pure LoRA)", np.concatenate([ex1["synth_pure_f0_voiced"], ex2["synth_pure_f0_voiced"]]), "#7c3aed"),
    ]
    nah_p10 = float(np.exp(NAHIDA_STATS["log_mean"] - 1.28 * NAHIDA_STATS["log_std"]))
    nah_p90 = float(np.exp(NAHIDA_STATS["log_mean"] + 1.28 * NAHIDA_STATS["log_std"]))
    nah_med = float(np.exp(NAHIDA_STATS["log_mean"]))
    ax_br.axhspan(nah_p10, nah_p90, color="#a7f3d0", alpha=0.40, label=f"Real Nahida p10-p90 ({nah_p10:.0f}-{nah_p90:.0f} Hz)")
    ax_br.axhline(nah_med, color="#059669", ls="--", lw=1.2, label=f"Real Nahida med ({nah_med:.0f} Hz)")

    bp = ax_br.boxplot(
        [g[1] for g in groups],
        positions=range(len(groups)),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111827", lw=2.0),
    )
    for patch, (_, vals, col) in zip(bp["boxes"], groups, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for i, (_, vals, _) in enumerate(groups):
        ax_br.text(i, float(np.percentile(vals, 90)) + 10, f"med {np.median(vals):.0f}\nIQR {np.percentile(vals,75)-np.percentile(vals,25):.0f}", ha="center", va="bottom", fontsize=8)
    ax_br.set_xticks(range(len(groups)))
    ax_br.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax_br.set_ylim(60, 440)
    ax_br.set_ylabel("F0 (Hz)")
    ax_br.set_title("Voiced F0 Distribution Shift vs Real Nahida Target Band", fontweight="bold", loc="left")
    ax_br.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    ax_br.grid(axis="y", alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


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
                "exp_v6/checkpoints/phoneme_dur_stats.json",
                "exp_v6/wavs/user_2026_womanly_utt01_to_Nahida*",
                "exp_v6/wavs/user_2026_womanly_utt02_to_Nahida*",
                "exp_v6/wavs/t4_prosody_34j_2026_to_Nahida*",
            ],
            token=tok,
        )
    )
    ck = dl / "exp_v6/checkpoints"
    wav_root = dl / "exp_v6/wavs"
    dur_stats = json.loads((ck / "phoneme_dur_stats.json").read_text())

    # Compute exact user 34j_2026 F0 stats over 20 clips (same distribution as exp_v5/v6!)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    mel_ext = BigVGANMelSpectrogram().to(dev).eval()

    user_dir = Path("/home/z/voicepaw2/data/jvs_34j_2026")
    f0_list, uv_list = [], []
    for k in range(1, 21):
        wr, sr_r = sf.read(user_dir / f"{k}.wav", dtype="float32")
        wc = preprocess_user_wav(wr, sr_r)
        nf_k = len(wc) // BIGVGAN_HOP
        fk = extract_fcpe_f0(fcpe, wc, nf_k, dev)
        f0_list.append(fk)
        uv_list.append((fk > 45.0).astype(np.float32))
    user_stats = compute_f0_speaker_stats(f0_list, uv_list)

    e_zs, _ = load_ephon_with_optional_lora(ck / "ephon_46cls", dev, None)
    e_26, _ = load_ephon_with_optional_lora(ck / "ephon_46cls", dev, ck / "lora_34j_2026")
    e_jn, _ = load_ephon_with_optional_lora(ck / "ephon_46cls", dev, ck / "lora_34j_joint")

    sd_f0, meta_f0, _ = load_safe_model(ck / "word_accent_flow_f0_v2")
    f0_gen = WordAccentFlowF0V2(
        int(meta_f0["num_speakers"]),
        num_phonemes=int(meta_f0["num_phonemes"]),
        dim=int(meta_f0["dim"]),
        num_layers=int(meta_f0["num_layers"]),
    ).to(dev)
    f0_gen.load_state_dict(sd_f0, strict=True)
    f0_gen.eval()

    gal_dir = Path("/home/z/voicepaw2/bench_results/exp_v6/gallery")
    nah_ref_p = find_nahida_ref_wav(gal_dir)
    nah_ref_wav = None
    if nah_ref_p is not None:
        nr, sr_n = sf.read(nah_ref_p, dtype="float32")
        nah_ref_wav = resample_audio(nr, sr_n, SR) if sr_n != SR else nr

    plots_dir = gal_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    art_dir = Path("/home/z/.pi/agent/antigravity-bridge/acp-homes/acp-home-38522-qvpbVx/antigravity-cli/brain/5f41cdbd-0dac-4a75-aa0b-55e8c5399c2d")

    prompts = Path("/home/z/voicepaw2/data/jvs_parallel100_prompts.txt").read_text(encoding="utf-8").splitlines()
    results = []
    for utt_num in (1, 2):
        wr, sr_r = sf.read(user_dir / f"{utt_num}.wav", dtype="float32")
        src_w = preprocess_user_wav(wr, sr_r)
        wavs_by_sys: dict[str, np.ndarray] = {}
        for sys_k in (
            "01_expv4_cont_flowf0v2",
            "02_pure_phon_zeroshot",
            "03_pure_phon_1to1_lora",
            "04_pure_phon_1to1_joint_lora",
            "05_phon_fsq4_1to1_lora",
            "06_pure_phon_1to1_urhythmic",
        ):
            wp = wav_root / f"user_2026_womanly_utt{utt_num:02d}_to_Nahida_{sys_k}.wav"
            w_s, sr_s = sf.read(wp, dtype="float32")
            wavs_by_sys[sys_k] = resample_audio(w_s, sr_s, SR) if sr_s != SR else w_s
        if utt_num == 1:
            for t4_k in ("01_fujisaki_05", "02_flowf0_v2_keep_breath", "03_flowf0_v2_mute_breath"):
                wp = wav_root / f"t4_prosody_34j_2026_to_Nahida_{t4_k}.wav"
                w_s, sr_s = sf.read(wp, dtype="float32")
                wavs_by_sys[f"t4_{t4_k}"] = resample_audio(w_s, sr_s, SR) if sr_s != SR else w_s

        out_p = plots_dir / f"0{utt_num}_utt{utt_num:02d}_34j_2026_to_nahida_full.png"
        ex = make_example_dashboard(
            utt_num=utt_num,
            gt_text=prompts[utt_num - 1] if utt_num - 1 < len(prompts) else "",
            src_wav=src_w,
            wavs_by_sys=wavs_by_sys,
            nahida_ref_wav=nah_ref_wav,
            user_f0_stats=user_stats,
            nahida_f0_stats=NAHIDA_STATS,
            dur_nahida=dur_stats["Nahida"],
            fcpe=fcpe,
            kotoba=kotoba,
            mel_ext=mel_ext,
            e_zs=e_zs,
            e_26=e_26,
            e_jn=e_jn,
            f0_gen=f0_gen,
            device=dev,
            out_png=out_p,
        )
        results.append(ex)
        if art_dir.exists():
            shutil.copy2(out_p, art_dir / out_p.name)
        print(f"Saved {out_p} | FCPE audit: {ex['fcpe_stats']}")

    zoom_p = plots_dir / "03_fcpe_and_pitch_zoom_audit.png"
    make_fcpe_zoom_and_distribution_plot(results[0], results[1], zoom_p)
    if art_dir.exists():
        shutil.copy2(zoom_p, art_dir / zoom_p.name)
    print(f"Saved {zoom_p}")

    # Also write a tiny index.html inside plots/ so the user can view all 3 PNGs at http://127.0.0.1:8771/plots/
    (plots_dir / "index.html").write_text(
        """<!doctype html><html><head><meta charset="utf-8"><title>exp_v6 Forensic Plots (34j_2026 -> Nahida)</title>
        <style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#f1f5f9;margin:20px}
        img{max-width:100%;border-radius:8px;margin:12px 0 32px;background:#fff;box-shadow:0 6px 24px rgba(0,0,0,.4)}
        a{color:#38bdf8}</style></head><body>
        <h1>exp_v6 Forensic Plots — 34j_2026 → Nahida (utt01 &amp; utt02)</h1>
        <p><a href="../exp_v6_blind.html">← Back to Blind Listening Web UI</a></p>
        <h2>3. TorchFCPE Harmonic Zoom &amp; Pitch-Shift Distributions</h2>
        <img src="03_fcpe_and_pitch_zoom_audit.png">
        <h2>1. Example utt01 — Full 6-Panel Forensic Dashboard</h2>
        <img src="01_utt01_34j_2026_to_nahida_full.png">
        <h2>2. Example utt02 — Full 6-Panel Forensic Dashboard</h2>
        <img src="02_utt02_34j_2026_to_nahida_full.png">
        </body></html>""",
        encoding="utf-8",
    )
    print("PLOTS_DONE")


if __name__ == "__main__":
    main()
