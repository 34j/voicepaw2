"""Forensic Ground-Truth Analysis, Leave-One-Clip-Out Stitching & Parallel Overfit Ladder
on 27 Real Parallel `(34j_shadowing, Real_Nahida)` Ground-Truth Studio Pairs!

Runs locally on RTX 4070 SUPER (~3 minutes total):
  1. Bleed check + Exact Frame-Level DTW Alignment (93.75 Hz) on all 27 parallel pairs
  2. Ground-Truth Forensic Autopsy:
     - Exact F0 residual (You vs Real Nahida on the EXACT same sentences!): offset, swing ratio,
       lung-air depletion slope, energy-sag slope, and how close Lung-Air F0 gets to Oracle Nahida F0
     - Exact Kotoba-v2 content gap: raw cosine sim, global vector shift, per-phoneme shift,
       Linear Ridge map (train 20 -> test 7), Conv-MLP map (train 20 -> test 7), LOCO Franken-Stitch
     - Exact E_phon phoneme agreement & top phoneme confusion matrix (You vs Real Nahida)
  3. 9-Rung Controlled Synthesis & Overfit Ladder (tested on 2 UNSEEN held-out clips + 2 OVERFIT seen clips):
     - 00_gt_real_nahida                     (Real studio Nahida WAV)
     - 01_oracle_vocoder_gt_mel              (Real Nahida Mel -> BigVGAN-v2 ceiling)
     - 02_oracle_nahida_c_and_f0             (Decoder ceiling: Real c_nahida + Real f0_nahida -> U-ViT)
     - 03_probe_user_c_plus_oracle_f0        (Isolates pure Content gap: aligned c_user + REAL f0_nahida)
     - 04_probe_oracle_c_plus_sculpted_f0    (Isolates pure F0 gap: REAL c_nahida + sculpted f0_user)
     - 05_parallel_ridge_kotoba              (0.2s Ridge W*c_user+b trained on 20 pairs + sculpted F0)
     - 06_parallel_convmlp_kotoba_and_f0     (Conv-MLP mapping c_user+p+f0+rms -> c_nahida+f0_nahida)
     - 07_loco_franken_stitch_plus_mlp_f0    (Honest Leave-One-Clip-Out Nahida Stitch + Conv-MLP F0)
     - 08_direct_parallel_uvit_overfit       (Direct Flow-Matching fine-tune of demasc+c_proj+f0_proj on 20 pairs!)
  4. Saves 4-Judge scores, diagnostic plots, and audio for interactive listening in Studio Tab 6!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchfcpe
from safetensors.torch import load_file as st_load_file

from voicepaw2.vocoder import BIGVGAN_HOP, BIGVGAN_N_MELS, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .common import SR, FourJudgeEvaluator, free_gpu, resample_audio, setup_logging
from .crazy_ideas_lab import BANK_DIR, FrankenTargetRetriever, build_or_load_target_bank
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc, sample_sway_t
from .exp_v5 import preprocess_user_wav
from .exp_v6 import BREATH_ID, NUM_PHONEMES, PHONEME_VOCAB, load_ephon_with_optional_lora, load_phon_vc
from .f0_simple_methods import TARGET_F0_DEFAULTS, compute_lung_air_depletion, transform_f0_simple
from .local_encoder_and_f0_lab import load_target_ref_mels, pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0, extract_rms_db
from .qgate import band_forensics

SYNC_DIR = Path("/home/z/voicepaw2/data/sync_recordings")
OUT_DIR = Path("/home/z/voicepaw2/bench_results/parallel_nahida_gt")


# =============================================================================
# 1. Exact Frame-Level DTW Alignment (Phoneme + Speaker-Invariant Kotoba Delta)
# =============================================================================


def dtw_align_user_to_ref(
    p_usr: np.ndarray,  # (46, Tu)
    p_ref: np.ndarray,  # (46, Tr)
    c_usr: np.ndarray,  # (Tu, 1280)
    c_ref: np.ndarray,  # (Tr, 1280)
    env_usr: np.ndarray,  # (Tu,)
    env_ref: np.ndarray,  # (Tr,)
    est_lag_frames: int = 0,
) -> tuple[np.ndarray, float]:
    """Exact monotonic DTW mapping each reference frame `r in 0..Tr-1` to user frame `u(r) in 0..Tu-1`.

    Uses a combined speaker-invariant frame cost:
      - 0.55 * (1 - cosine(p_ref[r], p_usr[u]))  (46-class phoneme posterior agreement)
      - 0.25 * (1 - cosine(delta_c_ref[r], delta_c_usr[u]))  (speaker-invariant temporal derivative)
      - 0.20 * |env_ref[r] - env_usr[u]|  (normalized amplitude envelope)
    Plus a mild Sakoe-Chiba band around the coarse lag estimate so alignment stays rock-solid!
    """
    tr = p_ref.shape[1]
    tu = p_usr.shape[1]

    # Normalized phoneme vectors (Tr, 46) & (Tu, 46)
    pr = p_ref.T.astype(np.float32)
    pu = p_usr.T.astype(np.float32)
    pr /= np.maximum(np.linalg.norm(pr, axis=1, keepdims=True), 1e-6)
    pu /= np.maximum(np.linalg.norm(pu, axis=1, keepdims=True), 1e-6)
    cost_p = 1.0 - (pr @ pu.T)  # (Tr, Tu)

    # Speaker-invariant Kotoba temporal delta (cancels static male-vs-female vocal tract!)
    dr = np.roll(c_ref, -2, axis=0) - np.roll(c_ref, 2, axis=0)
    du = np.roll(c_usr, -2, axis=0) - np.roll(c_usr, 2, axis=0)
    dr /= np.maximum(np.linalg.norm(dr, axis=1, keepdims=True), 1e-6)
    du /= np.maximum(np.linalg.norm(du, axis=1, keepdims=True), 1e-6)
    cost_d = 1.0 - (dr @ du.T)

    er = env_ref[:, None].astype(np.float32)
    eu = env_usr[None, :].astype(np.float32)
    cost_e = np.abs(er - eu)

    cost = 0.55 * cost_p + 0.25 * cost_d + 0.20 * cost_e  # (Tr, Tu)

    # Allow free start in user audio (due to shadowing lag) within [max(0, lag-60), min(Tu-1, lag+60)]
    dp = np.full((tr, tu), 1e9, dtype=np.float32)
    bp = np.zeros((tr, tu), dtype=np.int8)  # 0: diag (r-1, u-1), 1: up (r-1, u), 2: left (r, u-1)

    s_lo = max(0, est_lag_frames - 65)
    s_hi = min(tu - 1, max(est_lag_frames + 65, 80))
    dp[0, s_lo : s_hi + 1] = cost[0, s_lo : s_hi + 1]
    # Small preference for starting near est_lag_frames
    for u in range(s_lo, s_hi + 1):
        dp[0, u] += 0.002 * abs(u - max(0, est_lag_frames))

    # Mild step penalties encourage 1:1 diagonal flow while still allowing local stretching
    for r in range(tr):
        # Band around expected diagonal
        u_center = r + max(0, est_lag_frames)
        u_lo = max(0, u_center - 110)
        u_hi = min(tu - 1, u_center + 110)
        if r > 0:
            c_row = cost[r]
            for u in range(u_lo, u_hi + 1):
                best = dp[r - 1, u] + c_row[u] * 1.12  # vertical (repeat user frame)
                bdir = 1
                if u > 0:
                    v_diag = dp[r - 1, u - 1] + c_row[u]
                    if v_diag < best:
                        best = v_diag
                        bdir = 0
                    v_left = dp[r, u - 1] + c_row[u] * 1.12  # horizontal (skip user frame)
                    if v_left < best:
                        best = v_left
                        bdir = 2
                dp[r, u] = best
                bp[r, u] = bdir
        else:
            for u in range(s_lo + 1, s_hi + 1):
                v_left = dp[0, u - 1] + cost[0, u] * 1.12
                if v_left < dp[0, u]:
                    dp[0, u] = v_left
                    bp[0, u] = 2

    # Free end in user audio (since user recording has +1.0s trailing tail)
    u_end = int(np.argmin(dp[tr - 1]))
    total_cost = float(dp[tr - 1, u_end]) / max(tr, 1)

    # Backtrack to get u_for_r[r] for every reference frame r
    r, u = tr - 1, u_end
    u_lists: list[list[int]] = [[] for _ in range(tr)]
    while r >= 0 and u >= 0:
        u_lists[r].append(u)
        if r == 0:
            break
        d = int(bp[r, u])
        if d == 0:
            r -= 1
            u -= 1
        elif d == 1:
            r -= 1
        else:
            u -= 1

    u_map = np.zeros(tr, dtype=np.int32)
    for ri in range(tr):
        if u_lists[ri]:
            u_map[ri] = int(np.median(u_lists[ri]))
        elif ri > 0:
            u_map[ri] = u_map[ri - 1]
    return u_map, total_cost


def check_headphone_bleed(ref_wav: np.ndarray, usr_wav: np.ndarray, lag_ms: float) -> dict[str, float]:
    """Check whether any headphone bleed from ref_wav leaked into usr_wav at t=0 (before human lag)."""
    sr = SR
    lag_s = int(max(0.0, lag_ms) * sr / 1000.0)
    # Find where ref speech starts (> -30 dB)
    hop = 240
    ref_rms = np.array([float(np.sqrt(np.mean(ref_wav[i : i + hop] ** 2) + 1e-12)) for i in range(0, len(ref_wav) - hop, hop)])
    act = np.where(ref_rms > np.max(ref_rms) * 0.15)[0]
    if len(act) == 0 or lag_s < int(0.06 * sr):
        return {"bleed_snr_db": 99.0, "pre_speech_rms_db": -96.0, "active_speech_rms_db": -30.0}
    s0 = int(act[0] * hop)
    # Window in user audio during ref's first 80ms of speech (BEFORE human reaction lag!)
    w_len = min(int(0.08 * sr), max(240, lag_s - int(0.02 * sr)))
    if s0 + w_len >= len(usr_wav):
        return {"bleed_snr_db": 99.0, "pre_speech_rms_db": -96.0, "active_speech_rms_db": -30.0}
    pre_seg = usr_wav[s0 : s0 + w_len]
    act_s = min(len(usr_wav) - w_len, s0 + lag_s)
    act_seg = usr_wav[act_s : act_s + min(int(0.5 * sr), len(usr_wav) - act_s)]
    pre_rms = float(np.sqrt(np.mean(pre_seg ** 2) + 1e-12))
    act_rms = float(np.sqrt(np.mean(act_seg ** 2) + 1e-12))
    pre_db = 20.0 * math.log10(pre_rms)
    act_db = 20.0 * math.log10(act_rms)
    return {
        "bleed_snr_db": round(act_db - pre_db, 1),
        "pre_speech_rms_db": round(pre_db, 1),
        "active_speech_rms_db": round(act_db, 1),
    }


# =============================================================================
# 2. Small Parallel Translators: Ridge Map & Conv-MLP (Kotoba + F0)
# =============================================================================


class ParallelKotobaF0Translator(nn.Module):
    """Lightweight Conv-Residual translator trained directly on parallel `(user -> real Nahida)` frames!

    Maps `(c_user [1280], p_user [46], f0_sculpted_log [1], uv [1], rms_norm [1], u_air [1])`
    -> `(c_nahida_hat [1280], delta_f0_st [1])`!
    """

    def __init__(self, c_dim: int = 1280, p_dim: int = NUM_PHONEMES, hidden: int = 384) -> None:
        super().__init__()
        in_dim = c_dim + p_dim + 4
        self.in_norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden, 5, padding=2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(hidden, hidden, 5, padding=2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
        )
        self.c_head = nn.Conv1d(hidden, c_dim, 1)
        self.f0_head = nn.Conv1d(hidden, 1, 1)
        nn.init.zeros_(self.c_head.weight)
        nn.init.zeros_(self.c_head.bias)
        nn.init.zeros_(self.f0_head.weight)
        nn.init.zeros_(self.f0_head.bias)

    def forward(self, c_u: torch.Tensor, p_u: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # c_u: (B, 1280, T), p_u: (B, 46, T), aux: (B, 4, T)
        x = torch.cat([c_u, p_u, aux], dim=1)
        x = self.in_norm(x.transpose(1, 2)).transpose(1, 2)
        h = self.net(x)
        c_hat = c_u + self.c_head(h)
        # Re-normalize per frame to match Kotoba norm_kotoba scale
        c_hat = F.layer_norm(c_hat.transpose(1, 2), (c_hat.shape[1],)).transpose(1, 2)
        df0_st = 6.0 * torch.tanh(self.f0_head(h))  # bounded +/- 6 st residual on top of sculpted F0
        return c_hat, df0_st


def build_aux_tensor(f0_sc: np.ndarray, uv: np.ndarray, rms_db: np.ndarray, u_air: np.ndarray) -> torch.Tensor:
    lf = np.where((uv > 0.5) & (f0_sc > 45.0), np.log2(np.maximum(f0_sc, 45.0) / 276.0), 0.0).astype(np.float32)
    rn = np.clip((rms_db + 35.0) / 20.0, -2.0, 2.0).astype(np.float32)
    arr = np.stack([lf, uv.astype(np.float32), rn, u_air.astype(np.float32)], axis=0)
    return torch.from_numpy(arr).unsqueeze(0)  # (1, 4, T)


def fit_ridge_kotoba_map(
    train_pairs: list[dict[str, Any]],
    lam: float = 250.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Closed-form Ridge Regression `c_nahida ≈ c_user @ W + b` + per-phoneme mean shifts!"""
    x_list = [p["c_usr_aln"] for p in train_pairs]  # (T, 1280)
    y_list = [p["c_ref"] for p in train_pairs]
    ph_list = [p["ids_usr_aln"] for p in train_pairs]

    X = np.concatenate(x_list, axis=0).astype(np.float64)  # (N, 1280)
    Y = np.concatenate(y_list, axis=0).astype(np.float64)
    PH = np.concatenate(ph_list, axis=0)

    delta_global = (Y - X).mean(axis=0).astype(np.float32)
    delta_phon: dict[int, np.ndarray] = {}
    for ph in range(NUM_PHONEMES):
        m = PH == ph
        if m.sum() >= 8:
            delta_phon[ph] = (Y[m] - X[m]).mean(axis=0).astype(np.float32)
        else:
            delta_phon[ph] = delta_global

    # Center & solve (X^T X + lam I) W = X^T Y
    x_mu = X.mean(axis=0, keepdims=True)
    y_mu = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mu
    Yc = Y - y_mu
    A = Xc.T @ Xc + lam * np.eye(X.shape[1], dtype=np.float64)
    B = Xc.T @ Yc
    W = np.linalg.solve(A, B).astype(np.float32)
    b = (y_mu - x_mu @ W).squeeze(0).astype(np.float32)
    return W, b, delta_global, delta_phon


def apply_ridge(c: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = c @ W + b
    # Match norm_kotoba frame-wise standardization
    mu = out.mean(axis=-1, keepdims=True)
    sd = np.maximum(out.std(axis=-1, keepdims=True), 1e-5)
    return ((out - mu) / sd).astype(np.float32)


# =============================================================================
# 3. Main Forensic Analysis + 9-Rung Ground-Truth Overfit Ladder
# =============================================================================


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run inside `nix develop --command .venv/bin/python`!"
    print(f"=== PARALLEL NAHIDA GROUND-TRUTH AUTOPSY & OVERFIT LADDER on {torch.cuda.get_device_name(0)} ===", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = OUT_DIR / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((SYNC_DIR / "sync_manifest.json").read_text(encoding="utf-8"))
    raw_pairs = [p for p in man["pairs"] if p["character"] == "Nahida"]
    assert len(raw_pairs) >= 10, f"Expected >=10 Nahida sync pairs, got {len(raw_pairs)}"
    print(f"Found {len(raw_pairs)} parallel Nahida studio pairs!", flush=True)

    ck = pull_local_models()
    phon_net, phon_meta, phon_extra = load_phon_vc(ck["v6"] / "phon_fsq4_base", torch.device("cpu"))
    mel_mean = phon_extra["mel_mean"].float().to(dev)
    mel_std = phon_extra["mel_std"].float().to(dev)
    spk_name_to_id = phon_meta["spk_name_to_id"]
    del phon_net
    free_gpu()

    # =========================================================================
    # Step 1: Extract Kotoba, TorchFCPE, E_phon, Mel, RMS, Bleed & Exact DTW on ALL 27 pairs!
    # =========================================================================
    print("=== Step 1: Extracting Features & Running Exact Frame-Level DTW on all 27 pairs ===", flush=True)
    mel_ext = BigVGANMelSpectrogram().to(dev).eval()
    ref_mel_map, tgt_judge_wavs, _ = load_target_ref_mels(mel_ext, mel_mean, mel_std, dev)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    e_base, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, None)
    e_26, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, ck["v6"] / "lora_34j_2026")

    pairs: list[dict[str, Any]] = []
    for rec in raw_pairs:
        stem = rec["stem"]
        # Load real studio Nahida (ref)
        wr_ref, sr_ref = sf.read(rec["ref_wav"], dtype="float32")
        if wr_ref.ndim > 1:
            wr_ref = wr_ref.mean(axis=1)
        w_ref = resample_audio(wr_ref, sr_ref, SR) if sr_ref != SR else wr_ref.astype(np.float32)
        w_ref = np.clip(w_ref, -0.99, 0.99)

        # Load user shadow recording (preserve timing, light DC+peak norm via resample only — NO trim before bleed check!)
        wr_usr, sr_usr = sf.read(rec["user_wav"], dtype="float32")
        if wr_usr.ndim > 1:
            wr_usr = wr_usr.mean(axis=1)
        w_usr_raw = resample_audio(wr_usr, sr_usr, SR) if sr_usr != SR else wr_usr.astype(np.float32)
        bleed = check_headphone_bleed(w_ref, w_usr_raw, float(rec.get("est_offset_ms", 180.0)))

        # Normalize user amplitude gently (-20 dBFS active RMS) without changing timestamps!
        w_usr = w_usr_raw - float(np.mean(w_usr_raw))
        peak = float(np.max(np.abs(w_usr)))
        if peak > 1e-4:
            w_usr = (w_usr * (0.75 / peak)).astype(np.float32)

        nf_r = len(w_ref) // BIGVGAN_HOP
        nf_u = len(w_usr) // BIGVGAN_HOP
        c_list = kotoba.extract_batch([w_ref, w_usr], batch_size=2)
        c_ref_t = norm_kotoba(c_list[0], nf_r).unsqueeze(0).to(dev)  # (1, 1280, Tr)
        c_usr_t = norm_kotoba(c_list[1], nf_u).unsqueeze(0).to(dev)  # (1, 1280, Tu)

        with torch.no_grad():
            f0_ref = extract_fcpe_f0(fcpe, w_ref, nf_r, dev)
            f0_usr = extract_fcpe_f0(fcpe, w_usr, nf_u, dev)
            uv_ref = (f0_ref > 45.0).astype(np.float32)
            uv_usr = (f0_usr > 45.0).astype(np.float32)
            rms_ref = extract_rms_db(w_ref, nf_r)
            rms_usr = extract_rms_db(w_usr, nf_u)

            p_ref = e_base.predict_simplex(c_ref_t, tau=0.5, top_k=4)[0].cpu().numpy()  # (46, Tr)
            p_usr = e_26.predict_simplex(c_usr_t, tau=0.5, top_k=4)[0].cpu().numpy()    # (46, Tu)

            m_ref = mel_ext(torch.from_numpy(w_ref).float().unsqueeze(0).to(dev))[0]
            if m_ref.shape[-1] >= nf_r:
                m_ref = m_ref[:, :nf_r]
            else:
                m_ref = F.pad(m_ref, (0, nf_r - m_ref.shape[-1]), mode="replicate")
            mel_ref_norm = ((m_ref - mel_mean) / mel_std).cpu().numpy()  # (100, Tr)

        # Envelopes for DTW
        er = np.clip((rms_ref + 50.0) / 40.0, 0.0, 1.0)
        eu = np.clip((rms_usr + 50.0) / 40.0, 0.0, 1.0)
        est_lag_f = int(round(float(rec.get("est_offset_ms", 180.0)) * SR / (1000.0 * BIGVGAN_HOP)))

        c_ref_np = c_ref_t[0].transpose(0, 1).cpu().numpy().astype(np.float32)  # (Tr, 1280)
        c_usr_np = c_usr_t[0].transpose(0, 1).cpu().numpy().astype(np.float32)  # (Tu, 1280)

        u_map, dtw_cost = dtw_align_user_to_ref(p_usr, p_ref, c_usr_np, c_ref_np, eu, er, est_lag_frames=est_lag_f)

        # Warp user features onto exact reference timeline (length Tr)!
        c_usr_aln = c_usr_np[u_map]         # (Tr, 1280)
        p_usr_aln = p_usr[:, u_map]         # (46, Tr)
        f0_usr_aln = f0_usr[u_map]          # (Tr,)
        uv_usr_aln = uv_usr[u_map]          # (Tr,)
        rms_usr_aln = rms_usr[u_map]        # (Tr,)
        ids_ref = p_ref.argmax(axis=0)
        ids_usr_aln = p_usr_aln.argmax(axis=0)

        # Lung-Air sculpted F0 on aligned user audio
        u_air_usr, _ = compute_lung_air_depletion(rms_usr_aln, uv_usr_aln, ids_usr_aln, reset_mode="breath_only")
        u_air_ref, _ = compute_lung_air_depletion(rms_ref, uv_ref, ids_ref, reset_mode="breath_only")
        f0_usr_medshift = transform_f0_simple(
            f0_usr_aln, uv_usr_aln, ids_usr_aln, rms_db=rms_usr_aln,
            method="mean_std_match", target_med_hz=TARGET_F0_DEFAULTS["Nahida"]["med_hz"],
            swing_scale=1.0, use_soft_clamp=False, preserve_cf0=True,
        )
        f0_usr_sculpted = transform_f0_simple(
            f0_usr_aln, uv_usr_aln, ids_usr_aln, rms_db=rms_usr_aln,
            method="lung_air_cumulative", target_med_hz=TARGET_F0_DEFAULTS["Nahida"]["med_hz"],
            swing_scale=0.74, air_lift_st=2.8, air_knee=0.35, air_power=2.2,
            use_soft_clamp=True, preserve_cf0=True,
        )

        # Compute per-clip alignment diagnostics
        cos_raw = float(np.mean(np.sum(c_usr_aln * c_ref_np, axis=1) / (np.linalg.norm(c_usr_aln, axis=1) * np.linalg.norm(c_ref_np, axis=1) + 1e-8)))
        phon_acc = float(np.mean(ids_usr_aln == ids_ref))
        jv = (f0_ref > 45.0) & (f0_usr_aln > 45.0)
        f0_mae_med = float(np.mean(np.abs(12.0 * np.log2(f0_ref[jv] / np.maximum(f0_usr_medshift[jv], 1.0))))) if jv.sum() > 5 else 9.9
        f0_mae_sc = float(np.mean(np.abs(12.0 * np.log2(f0_ref[jv] / np.maximum(f0_usr_sculpted[jv], 1.0))))) if jv.sum() > 5 else 9.9
        f0_r_dtw = float(np.corrcoef(np.log2(f0_ref[jv]), np.log2(f0_usr_aln[jv]))[0, 1]) if jv.sum() > 8 else 0.0

        pairs.append({
            "stem": stem,
            "text": rec["text"],
            "ref_wav_path": rec["ref_wav"],
            "usr_wav_path": rec["user_wav"],
            "w_ref": w_ref,
            "w_usr": w_usr,
            "nf_r": nf_r,
            "u_map": u_map,
            "dtw_cost": round(dtw_cost, 3),
            "bleed": bleed,
            "c_ref": c_ref_np,
            "c_usr_aln": c_usr_aln,
            "p_ref": p_ref,
            "p_usr_aln": p_usr_aln,
            "ids_ref": ids_ref,
            "ids_usr_aln": ids_usr_aln,
            "mel_ref_norm": mel_ref_norm,
            "f0_ref": f0_ref,
            "uv_ref": uv_ref,
            "f0_usr_aln": f0_usr_aln,
            "uv_usr_aln": uv_usr_aln,
            "f0_usr_medshift": f0_usr_medshift,
            "f0_usr_sculpted": f0_usr_sculpted,
            "rms_ref": rms_ref,
            "rms_usr_aln": rms_usr_aln,
            "u_air_ref": u_air_ref,
            "u_air_usr": u_air_usr,
            "cos_raw": cos_raw,
            "phon_acc": phon_acc,
            "f0_mae_med": f0_mae_med,
            "f0_mae_sc": f0_mae_sc,
            "f0_r_dtw": f0_r_dtw,
            "rec_meta": rec,
        })
        print(
            f"  [{stem}] Tr={nf_r:3d} | DTW_cost={dtw_cost:.3f} | phon_acc={phon_acc*100:4.1f}% | "
            f"cos_raw={cos_raw:.3f} | F0_r={f0_r_dtw:+.2f} MAE(med={f0_mae_med:.2f}st, lung={f0_mae_sc:.2f}st) | "
            f"bleed_SNR={bleed['bleed_snr_db']:+.1f}dB",
            flush=True,
        )

    del mel_ext, fcpe, kotoba, e_base, e_26
    free_gpu()

    # =========================================================================
    # Step 2: Train/Held-Out Split (20 Train / 7 Held-Out Unseen) + Forensic Stats!
    # =========================================================================
    # Hold out 7 well-spread clips including 2 high-sync clips (`00189`, `00030`) for listening eval!
    held_out_stems = {"00189", "00030", "00139", "00064", "00173", "00258", "00003"}
    train_pairs = [p for p in pairs if p["stem"] not in held_out_stems]
    val_pairs = [p for p in pairs if p["stem"] in held_out_stems]
    eval_listen_stems = [
        ("UNSEEN_00189", "00189", "unseen"),
        ("UNSEEN_00030", "00030", "unseen"),
        ("OVERFIT_00014", "00014", "overfit_train"),
        ("OVERFIT_00132", "00132", "overfit_train"),
    ]
    pair_by_stem = {p["stem"]: p for p in pairs}

    # Global acoustic forensic comparisons across ALL 27 aligned clips!
    all_jv_f0_ref, all_jv_f0_usr, all_uair_ref, all_uair_usr, all_rms_ref, all_rms_usr = [], [], [], [], [], []
    all_ids_ref, all_ids_usr = [], []
    for p in pairs:
        jv = (p["f0_ref"] > 45.0) & (p["f0_usr_aln"] > 45.0)
        if jv.sum() > 5:
            all_jv_f0_ref.append(p["f0_ref"][jv])
            all_jv_f0_usr.append(p["f0_usr_aln"][jv])
            all_uair_ref.append(p["u_air_ref"][jv])
            all_uair_usr.append(p["u_air_usr"][jv])
            all_rms_ref.append(p["rms_ref"][jv])
            all_rms_usr.append(p["rms_usr_aln"][jv])
        all_ids_ref.append(p["ids_ref"])
        all_ids_usr.append(p["ids_usr_aln"])

    f0_r_cat = np.concatenate(all_jv_f0_ref)
    f0_u_cat = np.concatenate(all_jv_f0_usr)
    st_diff = 12.0 * np.log2(f0_r_cat / f0_u_cat)
    med_shift_st = float(np.median(st_diff))
    swing_ref_st = float(np.percentile(12.0 * np.log2(f0_r_cat), 90) - np.percentile(12.0 * np.log2(f0_r_cat), 10))
    swing_usr_st = float(np.percentile(12.0 * np.log2(f0_u_cat), 90) - np.percentile(12.0 * np.log2(f0_u_cat), 10))

    # Measure exact lung-air F0 drop slope on SAME sentences!
    ua_r = np.concatenate(all_uair_ref)
    ua_u = np.concatenate(all_uair_usr)
    lr_c = 12.0 * np.log2(f0_r_cat / np.median(f0_r_cat))
    lu_c = 12.0 * np.log2(f0_u_cat / np.median(f0_u_cat))
    slope_air_ref = float(np.polyfit(ua_r, lr_c, 1)[0])
    slope_air_usr = float(np.polyfit(ua_u, lu_c, 1)[0])
    rm_r = np.concatenate(all_rms_ref)
    rm_u = np.concatenate(all_rms_usr)
    slope_rms_ref = float(np.polyfit(rm_r, lr_c, 1)[0])
    slope_rms_usr = float(np.polyfit(rm_u, lu_c, 1)[0])

    # Top phoneme confusions (ignoring <sil>=0)
    ir_all = np.concatenate(all_ids_ref)
    iu_all = np.concatenate(all_ids_usr)
    non_sil = (ir_all != 0) & (iu_all != 0)
    phon_acc_nonsil = float(np.mean(ir_all[non_sil] == iu_all[non_sil]))
    conf_counts: dict[tuple[str, str], int] = {}
    for a, b in zip(ir_all[non_sil], iu_all[non_sil]):
        if a != b:
            k = (PHONEME_VOCAB[int(a)], PHONEME_VOCAB[int(b)])
            conf_counts[k] = conf_counts.get(k, 0) + 1
    top_conf = sorted(conf_counts.items(), key=lambda x: -x[1])[:10]

    # =========================================================================
    # Step 3: Fit Ridge Map (0.2s) + Train Parallel Conv-MLP (15s) + Honest LOCO Franken-Stitch!
    # =========================================================================
    print("=== Step 3: Fitting Ridge Kotoba Map & Training Parallel Conv-MLP (20 train / 7 held-out) ===", flush=True)
    W_ridge, b_ridge, delta_global, delta_phon = fit_ridge_kotoba_map(train_pairs, lam=280.0)

    # Train ParallelKotobaF0Translator on 20 train pairs (~12s on RTX 4070 SUPER!)
    translator = ParallelKotobaF0Translator().to(dev)
    opt_tr = torch.optim.AdamW(translator.parameters(), lr=8e-4, weight_decay=2e-2)
    train_tensors = []
    for p in train_pairs:
        c_u = torch.from_numpy(p["c_usr_aln"].T).unsqueeze(0).to(dev)
        c_r = torch.from_numpy(p["c_ref"].T).unsqueeze(0).to(dev)
        p_u = torch.from_numpy(p["p_usr_aln"]).unsqueeze(0).to(dev)
        aux = build_aux_tensor(p["f0_usr_sculpted"], p["uv_usr_aln"], p["rms_usr_aln"], p["u_air_usr"]).to(dev)
        jv = torch.from_numpy(((p["f0_ref"] > 45.0) & (p["f0_usr_sculpted"] > 45.0)).astype(np.float32)).view(1, 1, -1).to(dev)
        tgt_df0 = torch.from_numpy(
            np.where(
                (p["f0_ref"] > 45.0) & (p["f0_usr_sculpted"] > 45.0),
                np.clip(12.0 * np.log2(np.maximum(p["f0_ref"], 1.0) / np.maximum(p["f0_usr_sculpted"], 1.0)), -6.0, 6.0),
                0.0,
            ).astype(np.float32)
        ).view(1, 1, -1).to(dev)
        train_tensors.append((c_u, c_r, p_u, aux, jv, tgt_df0))

    translator.train()
    t_mlp = time.perf_counter()
    for ep in range(120):
        perm = np.random.RandomState(42 + ep).permutation(len(train_tensors))
        for idx in perm:
            c_u, c_r, p_u, aux, jv, tgt_df0 = train_tensors[idx]
            # Mild Gaussian noise regularization on input Kotoba so it generalizes beyond 20 clips
            c_in = c_u + 0.08 * torch.randn_like(c_u)
            c_hat, df0 = translator(c_in, p_u, aux)
            loss_c = (1.0 - F.cosine_similarity(c_hat, c_r, dim=1)).mean() + 0.25 * F.l1_loss(c_hat, c_r)
            loss_f0 = (F.smooth_l1_loss(df0, tgt_df0, reduction="none") * jv).sum() / (jv.sum() + 1.0)
            loss = loss_c + 0.35 * loss_f0
            opt_tr.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(translator.parameters(), 2.0)
            opt_tr.step()
    translator.eval()
    print(f"  Trained ParallelConvMLP in {time.perf_counter() - t_mlp:.1f}s!", flush=True)

    # Honest Leave-One-Clip-Out (LOCO) Franken-Nahida Retrieval (strictly excluding each clip's own GT WAV!)
    nahida_bank = build_or_load_target_bank("Nahida", dev, ck["v6"] / "ephon_46cls", mel_mean, mel_std, max_clips=220)
    bank_meta = json.loads((BANK_DIR / "nahida_bank.meta.json").read_text(encoding="utf-8"))
    clip_name_to_cid = {Path(nm).stem: i for i, nm in enumerate(bank_meta["clip_names"])}
    retriever = FrankenTargetRetriever(nahida_bank, dev)

    # Evaluate Kotoba & F0 translation quality across ALL 20 train & 7 held-out clips!
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)))

    split_metrics: dict[str, dict[str, list[float]]] = {
        "train20": {k: [] for k in ("cos_raw", "cos_global", "cos_phon", "cos_ridge", "cos_mlp", "cos_loco_stitch", "f0_mae_med", "f0_mae_lung", "f0_mae_mlp")},
        "val7_unseen": {k: [] for k in ("cos_raw", "cos_global", "cos_phon", "cos_ridge", "cos_mlp", "cos_loco_stitch", "f0_mae_med", "f0_mae_lung", "f0_mae_mlp")},
    }
    pred_cache: dict[str, dict[str, Any]] = {}

    with torch.no_grad():
        for p in pairs:
            sp = "val7_unseen" if p["stem"] in held_out_stems else "train20"
            c_u = p["c_usr_aln"]
            c_r = p["c_ref"]
            c_glob = c_u + delta_global[None, :]
            c_ph = np.stack([c_u[i] + delta_phon[int(p["ids_usr_aln"][i])] for i in range(len(c_u))], axis=0)
            c_rdg = apply_ridge(c_u, W_ridge, b_ridge)

            c_u_t = torch.from_numpy(c_u.T).unsqueeze(0).to(dev)
            p_u_t = torch.from_numpy(p["p_usr_aln"]).unsqueeze(0).to(dev)
            aux_t = build_aux_tensor(p["f0_usr_sculpted"], p["uv_usr_aln"], p["rms_usr_aln"], p["u_air_usr"]).to(dev)
            c_mlp_t, df0_t = translator(c_u_t, p_u_t, aux_t)
            c_mlp = c_mlp_t[0].transpose(0, 1).cpu().numpy().astype(np.float32)
            df0_np = df0_t[0, 0].cpu().numpy()
            f0_mlp = np.where(
                (p["uv_usr_aln"] > 0.5) & (p["f0_usr_sculpted"] > 45.0),
                np.clip(p["f0_usr_sculpted"] * (2.0 ** (df0_np / 12.0)), 140.0, 520.0),
                0.0,
            ).astype(np.float32)

            # Honest Leave-One-Clip-Out Franken-Nahida retrieval (exclude own clip_id from bank!)
            excl_cid = clip_name_to_cid.get(p["stem"], -1)
            # Temporarily mask out excl_cid frames from bucket_idx for honest LOCO!
            orig_buckets = retriever.bucket_idx
            if excl_cid >= 0:
                new_buckets = {}
                for ph_k, b_t in orig_buckets.items():
                    keep_m = torch.from_numpy(retriever.clip_ids_np[b_t.cpu().numpy()] != excl_cid).to(dev)
                    new_buckets[ph_k] = b_t[keep_m] if keep_m.any() else b_t
                retriever.bucket_idx = new_buckets
            st_res = retriever.retrieve(c_u_t, p_u_t, top_k=8, viterbi_candidates=40, cont_bonus=0.40)
            retriever.bucket_idx = orig_buckets
            c_loco = st_res["c_knn"][0].transpose(0, 1).cpu().numpy().astype(np.float32)

            jv = (p["f0_ref"] > 45.0) & (p["f0_usr_aln"] > 45.0)
            mae_mlp = float(np.mean(np.abs(12.0 * np.log2(p["f0_ref"][jv] / np.maximum(f0_mlp[jv], 1.0))))) if jv.sum() > 5 else 9.9

            sm = split_metrics[sp]
            sm["cos_raw"].append(_cos(c_u, c_r))
            sm["cos_global"].append(_cos(c_glob, c_r))
            sm["cos_phon"].append(_cos(c_ph, c_r))
            sm["cos_ridge"].append(_cos(c_rdg, c_r))
            sm["cos_mlp"].append(_cos(c_mlp, c_r))
            sm["cos_loco_stitch"].append(_cos(c_loco, c_r))
            sm["f0_mae_med"].append(p["f0_mae_med"])
            sm["f0_mae_lung"].append(p["f0_mae_sc"])
            sm["f0_mae_mlp"].append(mae_mlp)

            pred_cache[p["stem"]] = {
                "c_ridge": c_rdg,
                "c_mlp": c_mlp,
                "c_loco": c_loco,
                "f0_mlp": f0_mlp,
            }

    del retriever, nahida_bank, translator, train_tensors
    free_gpu()

    print("\n=== Kotoba & F0 Ground-Truth Alignment Summary ===")
    for sp in ("train20", "val7_unseen"):
        sm = split_metrics[sp]
        print(
            f"  [{sp:11s}] Kotoba cos -> Raw={np.mean(sm['cos_raw']):.3f} | +Global={np.mean(sm['cos_global']):.3f} | "
            f"+PhonMean={np.mean(sm['cos_phon']):.3f} | Ridge={np.mean(sm['cos_ridge']):.3f} | "
            f"ConvMLP={np.mean(sm['cos_mlp']):.3f} | LOCO-Stitch={np.mean(sm['cos_loco_stitch']):.3f} || "
            f"F0 MAE -> MedShift={np.mean(sm['f0_mae_med']):.2f}st | LungAir={np.mean(sm['f0_mae_lung']):.2f}st | ConvMLP={np.mean(sm['f0_mae_mlp']):.2f}st",
            flush=True,
        )

    # =========================================================================
    # Step 4: 9-Rung Controlled Synthesis Ladder (2 UNSEEN + 2 OVERFIT clips)
    # =========================================================================
    print("\n=== Step 4: Synthesizing 9-Rung Ground-Truth Ladder on RTX 4070 SUPER ===", flush=True)
    vocoder = BigVGANv2Vocoder(use_pretrained=True).to(dev).eval()
    spec_net, _ = _load_vib_vc(ck["v4"] / "nahida_specialist_168m.pt", dev)
    sid_nahida = torch.tensor([int(spk_name_to_id["Nahida"])], device=dev, dtype=torch.long)
    ref_nahida = ref_mel_map["Nahida"]

    def _vocode(mel_n: torch.Tensor, out_p: Path) -> np.ndarray:
        mel_hat = mel_n.float() * mel_std + mel_mean
        with torch.no_grad():
            wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        wav = np.clip(wav, -0.99, 0.99)
        sf.write(out_p, wav, SR, subtype="PCM_16")
        return wav

    def _run_spec(net: nn.Module, c_np: np.ndarray, f0_np: np.ndarray, uv_np: np.ndarray, out_p: Path) -> None:
        nf = len(f0_np)
        c_t = torch.from_numpy(c_np.T).unsqueeze(0).to(dev)
        f0_t = torch.from_numpy(f0_np).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(uv_np).view(1, 1, nf).to(dev)
        rms_t = torch.zeros_like(uv_t)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, _ = net.purify_content(c_t)
            mel_n = net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        _vocode(mel_n, out_p)

    records: list[dict[str, Any]] = []

    def _add(sys_n: str, tag: str, split: str, p: dict[str, Any], wp: Path, note: str) -> None:
        records.append({
            "pair_key": f"{tag}_Nahida_{p['stem']}",
            "split": split,
            "stem": p["stem"],
            "system": sys_n,
            "src_wav": str(wav_dir / f"src_user_{p['stem']}.wav"),
            "ref_wav": str(wav_dir / f"00_gt_real_nahida_{p['stem']}.wav"),
            "wav_path": str(wp),
            "gt_text": p["text"],
            "note": note,
        })

    # Rungs 00..07 using frozen `nahida_specialist_168m`
    for tag, stem, split in eval_listen_stems:
        p = pair_by_stem[stem]
        pr = pred_cache[stem]
        # Save clean copies of user & GT ref WAVs into wav_dir
        sf.write(wav_dir / f"src_user_{stem}.wav", p["w_usr"], SR, subtype="PCM_16")
        gt_p = wav_dir / f"00_gt_real_nahida_{stem}.wav"
        sf.write(gt_p, p["w_ref"], SR, subtype="PCM_16")
        _add("00_gt_real_nahida", tag, split, p, gt_p, "Real studio Nahida recording (Ground Truth!)")

        # 01: Vocoder ceiling
        wp01 = wav_dir / f"01_oracle_vocoder_gt_mel_{stem}.wav"
        _vocode(torch.from_numpy(p["mel_ref_norm"]).unsqueeze(0).to(dev), wp01)
        _add("01_oracle_vocoder_gt_mel", tag, split, p, wp01, "Real Nahida Mel -> BigVGAN-v2 (Vocoder Ceiling)")

        # 02: Decoder ceiling (Real c_nahida + Real f0_nahida)
        wp02 = wav_dir / f"02_oracle_nahida_c_and_f0_{stem}.wav"
        _run_spec(spec_net, p["c_ref"], p["f0_ref"], p["uv_ref"], wp02)
        _add("02_oracle_nahida_c_and_f0", tag, split, p, wp02, "U-ViT Ceiling: Real c_nahida + Real f0_nahida")

        # 03: Pure Content-Gap Probe (Your DTW-aligned c_user + REAL f0_nahida)
        wp03 = wav_dir / f"03_probe_user_c_plus_oracle_f0_{stem}.wav"
        _run_spec(spec_net, p["c_usr_aln"], p["f0_ref"], p["uv_ref"], wp03)
        _add("03_probe_user_c_plus_oracle_f0", tag, split, p, wp03, "Content-Gap Probe: Your raw c_user + REAL Nahida F0")

        # 04: Pure F0-Gap Probe (REAL c_nahida + Your Lung-Air Sculpted F0)
        wp04 = wav_dir / f"04_probe_oracle_c_plus_sculpted_f0_{stem}.wav"
        _run_spec(spec_net, p["c_ref"], p["f0_usr_sculpted"], p["uv_usr_aln"], wp04)
        _add("04_probe_oracle_c_plus_sculpted_f0", tag, split, p, wp04, "F0-Gap Probe: REAL Nahida Kotoba + Your Sculpted F0")

        # 05: Closed-Form Parallel Ridge Map in Kotoba space + Sculpted F0
        wp05 = wav_dir / f"05_parallel_ridge_kotoba_{stem}.wav"
        _run_spec(spec_net, pr["c_ridge"], p["f0_usr_sculpted"], p["uv_usr_aln"], wp05)
        _add("05_parallel_ridge_kotoba", tag, split, p, wp05, "0.2s Ridge Map (W*c_user+b on 20 pairs) + Sculpted F0")

        # 06: Parallel Conv-MLP Translator (c_user -> c_nahida AND f0_user -> f0_nahida!)
        wp06 = wav_dir / f"06_parallel_convmlp_kotoba_and_f0_{stem}.wav"
        _run_spec(spec_net, pr["c_mlp"], pr["f0_mlp"], p["uv_usr_aln"], wp06)
        _add("06_parallel_convmlp_kotoba_and_f0", tag, split, p, wp06, "Conv-MLP Parallel Translator (Kotoba + F0) on 20 pairs")

        # 07: Honest LOCO Franken-Nahida Stitching + Conv-MLP F0
        wp07 = wav_dir / f"07_loco_franken_stitch_plus_mlp_f0_{stem}.wav"
        _run_spec(spec_net, pr["c_loco"], pr["f0_mlp"], p["uv_usr_aln"], wp07)
        _add("07_loco_franken_stitch_plus_mlp_f0", tag, split, p, wp07, "Leave-One-Clip-Out Nahida Stitch (219 other clips) + MLP F0")

    # =========================================================================
    # Rung 08: Direct Ground-Truth Parallel Flow-Matching Overfit/Fine-Tune (350 steps on 20 pairs!)
    # Freezes 12-layer U-ViT backbone (keeps real Nahida timbre intact!) and adapts ONLY
    # `demasc` + `c_proj` + `f0_proj` directly from `(c_user_aln, f0_usr_sculpted) -> REAL mel_nahida`!
    # =========================================================================
    print("=== Rung 08: Direct Ground-Truth Parallel Flow-Matching Adaptation (demasc + c_proj + f0_proj, 350 steps) ===", flush=True)
    for param in spec_net.parameters():
        param.requires_grad_(False)
    adapt_params = list(spec_net.demasc.parameters()) + list(spec_net.c_proj.parameters()) + list(spec_net.f0_proj.parameters())
    for param in adapt_params:
        param.requires_grad_(True)
    opt_fm = torch.optim.AdamW(adapt_params, lr=2e-4, weight_decay=1e-2)

    fm_train_items = []
    for p in train_pairs:
        nf = p["nf_r"]
        fm_train_items.append({
            "c_u": torch.from_numpy(p["c_usr_aln"].T).unsqueeze(0).to(dev),
            "c_r": torch.from_numpy(p["c_ref"].T).unsqueeze(0).to(dev),
            "mel": torch.from_numpy(p["mel_ref_norm"]).unsqueeze(0).to(dev),
            "f0": torch.from_numpy(p["f0_usr_sculpted"]).view(1, 1, nf).to(dev),
            "uv": torch.from_numpy(p["uv_usr_aln"]).view(1, 1, nf).to(dev),
            "rms": torch.zeros((1, 1, nf), device=dev),
        })

    spec_net.train()
    t_ft = time.perf_counter()
    rng = np.random.RandomState(123)
    for step in range(1, 351):
        it = fm_train_items[int(rng.randint(0, len(fm_train_items)))]
        opt_fm.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Align purified content directly toward Nahida's purified content + flow matching to REAL Nahida Mel!
            c_clean_u, _ = spec_net.purify_content(it["c_u"])
            with torch.no_grad():
                c_clean_r, _ = spec_net.purify_content(it["c_r"])
            fc, sc, rk = spec_net._encode_cond(
                c_clean=c_clean_u, f0=it["f0"], uv=it["uv"], rms=it["rms"],
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida, drop_rms_infer=True,
            )
            x1 = it["mel"]
            t = sample_sway_t(1, dev, s=-0.8)
            x0 = torch.randn_like(x1)
            tv = t.view(1, 1, 1)
            x_t = (1.0 - (1.0 - spec_net.sigma_min) * tv) * x0 + tv * x1
            v_tgt = x1 - (1.0 - spec_net.sigma_min) * x0
            v_pred = spec_net.forward_v(x_t, t, fc, sc, rk)
            loss_fm = F.mse_loss(v_pred, v_tgt)
            loss_aln = (1.0 - F.cosine_similarity(c_clean_u, c_clean_r, dim=1)).mean() + 0.25 * F.l1_loss(c_clean_u, c_clean_r)
            loss = loss_fm + 0.5 * loss_aln
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapt_params, 2.0)
        opt_fm.step()
        if step in (1, 100, 200, 350):
            print(f"  [DirectParallelFM] step {step:3d}/350 | fm={loss_fm.item():.4f} aln={loss_aln.item():.4f} ({time.perf_counter()-t_ft:.1f}s)", flush=True)

    spec_net.eval()
    for tag, stem, split in eval_listen_stems:
        p = pair_by_stem[stem]
        wp08 = wav_dir / f"08_direct_parallel_uvit_overfit_{stem}.wav"
        _run_spec(spec_net, p["c_usr_aln"], p["f0_usr_sculpted"], p["uv_usr_aln"], wp08)
        _add("08_direct_parallel_uvit_overfit", tag, split, p, wp08, "Direct Parallel FM Fine-Tune (demasc+c_proj+f0_proj on 20 GT pairs)")

    del spec_net, vocoder, fm_train_items
    free_gpu()

    # =========================================================================
    # Step 5: 4-Judge Evaluation on ALL 36 Synthesized Clips!
    # =========================================================================
    print(f"\n=== Step 5: 4-Judge Evaluation on {len(records)} clips ===", flush=True)
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    judges = FourJudgeEvaluator(device=dev)
    judges.register_target_speaker("Nahida", tgt_judge_wavs["Nahida"])
    for i, rec in enumerate(records):
        ws, sr_s = sf.read(rec["src_wav"], dtype="float32")
        if sr_s != SR:
            ws = resample_audio(ws, sr_s, SR)
        wc, sr_c = sf.read(rec["wav_path"], dtype="float32")
        if sr_c != SR:
            wc = resample_audio(wc, sr_c, SR)
        m = judges.evaluate_pair(src_wav_24k=ws, conv_wav_24k=wc, target_speaker="Nahida", gt_text=rec["gt_text"])
        m.update(band_forensics(wc, mel_ext_cpu))
        rec["metrics"] = m
        if (i + 1) % 12 == 0 or (i + 1) == len(records):
            print(f"  Scored {i + 1} / {len(records)}", flush=True)
    judges.unload_gpu_judges()
    free_gpu()

    # =========================================================================
    # Step 6: Save Forensic JSON, Markdown Summary & Diagnostic Figures!
    # =========================================================================
    forensics = {
        "num_pairs": len(pairs),
        "num_train": len(train_pairs),
        "num_val_unseen": len(val_pairs),
        "mean_dtw_cost": round(float(np.mean([p["dtw_cost"] for p in pairs])), 3),
        "mean_bleed_snr_db": round(float(np.mean([p["bleed"]["bleed_snr_db"] for p in pairs if p["bleed"]["bleed_snr_db"] < 90])), 1),
        "mean_phon_acc_all_pct": round(float(np.mean([p["phon_acc"] for p in pairs])) * 100.0, 1),
        "phon_acc_nonsil_pct": round(phon_acc_nonsil * 100.0, 1),
        "top_phoneme_confusions": [{"ref": a, "user": b, "frames": int(c)} for (a, b), c in top_conf],
        "f0_med_shift_st": round(med_shift_st, 2),
        "f0_swing_ref_st": round(swing_ref_st, 2),
        "f0_swing_usr_st": round(swing_usr_st, 2),
        "f0_air_slope_ref_st": round(slope_air_ref, 2),
        "f0_air_slope_usr_st": round(slope_air_usr, 2),
        "f0_rms_slope_ref_st_per_db": round(slope_rms_ref, 3),
        "f0_rms_slope_usr_st_per_db": round(slope_rms_usr, 3),
        "split_metrics": {
            sp: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for sp, d in split_metrics.items()
        },
        "per_clip": [
            {
                "stem": p["stem"], "text": p["text"], "split": ("val" if p["stem"] in held_out_stems else "train"),
                "dtw_cost": p["dtw_cost"], "phon_acc_pct": round(p["phon_acc"] * 100.0, 1),
                "cos_raw": round(p["cos_raw"], 3), "f0_r_dtw": round(p["f0_r_dtw"], 3),
                "f0_mae_med_st": round(p["f0_mae_med"], 2), "f0_mae_lung_st": round(p["f0_mae_sc"], 2),
                "bleed_snr_db": p["bleed"]["bleed_snr_db"],
            }
            for p in pairs
        ],
    }
    (OUT_DIR / "forensics.json").write_text(json.dumps(forensics, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown Summary
    systems = sorted({r["system"] for r in records})
    lines = [
        "# Parallel Nahida Ground-Truth Forensic Autopsy & Overfit Ladder (27 Parallel Pairs)",
        "",
        "## 1. Acoustic Ground-Truth Autopsy (All 27 Exact-Sentence Parallel Pairs)",
        f"- **Headphone Bleed Check:** Mean active-speech vs pre-lag SNR = **`+{forensics['mean_bleed_snr_db']} dB`** (clean mic capture!)",
        f"- **DTW Alignment & Phoneme Agreement:** Non-silence exact 46-class phoneme match = **`{forensics['phon_acc_nonsil_pct']}%`** (`{forensics['mean_phon_acc_all_pct']}%` all frames).",
        f"- **Exact Same-Sentence F0 Physics:**",
        f"  - Median pitch gap: Nahida is **`+{med_shift_st:.2f} st`** above your shadowing voice.",
        f"  - Pitch swing (p90−p10): Real Nahida **`{swing_ref_st:.2f} st`** vs Your Shadowing **`{swing_usr_st:.2f} st`** (ratio = **`{swing_ref_st/max(swing_usr_st,0.1):.2f}×`**).",
        f"  - Lung-air depletion F0 drop: Real Nahida **`{slope_air_ref:+.2f} st/clip`** vs Your Shadowing **`{slope_air_usr:+.2f} st/clip`**.",
        f"  - Instantaneous RMS→F0 slope: Real Nahida **`{slope_rms_ref:+.3f} st/dB`** vs Your Shadowing **`{slope_rms_usr:+.3f} st/dB`**.",
        "- **Kotoba-v2 Content Gap (Cosine Sim to Real Nahida on Exact Aligned Frames):**",
        f"  - **Held-Out 7 Unseen Clips:** Raw `{forensics['split_metrics']['val7_unseen']['cos_raw']:.3f}` → +Global Shift `{forensics['split_metrics']['val7_unseen']['cos_global']:.3f}` → +Phoneme Shift `{forensics['split_metrics']['val7_unseen']['cos_phon']:.3f}` → **Ridge `{forensics['split_metrics']['val7_unseen']['cos_ridge']:.3f}`** → **Conv-MLP `{forensics['split_metrics']['val7_unseen']['cos_mlp']:.3f}`** → LOCO Stitch `{forensics['split_metrics']['val7_unseen']['cos_loco_stitch']:.3f}`.",
        f"  - **Train 20 Clips (Overfit):** Raw `{forensics['split_metrics']['train20']['cos_raw']:.3f}` → **Ridge `{forensics['split_metrics']['train20']['cos_ridge']:.3f}`** → **Conv-MLP `{forensics['split_metrics']['train20']['cos_mlp']:.3f}`**.",
        f"- **F0 MAE vs Exact Ground-Truth Nahida F0 (Held-Out 7 Unseen Clips):** Median-Shift `{forensics['split_metrics']['val7_unseen']['f0_mae_med']:.2f} st` → Lung-Air `{forensics['split_metrics']['val7_unseen']['f0_mae_lung']:.2f} st` → **Parallel Conv-MLP `{forensics['split_metrics']['val7_unseen']['f0_mae_mlp']:.2f} st`**!",
        "",
        "## 2. 9-Rung Ground-Truth Synthesis & Overfit Ladder (Unseen vs Overfit-Train)",
        "",
        "| Rung / System | UNSEEN Sim Tgt (↑) | UNSEEN Anti-Male (↑) | UNSEEN CER % (↓) | OVERFIT Sim Tgt (↑) | OVERFIT Anti-Male (↑) | OVERFIT CER % (↓) | flat 1-4k (↓) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sys_n in systems:
        su = [r for r in records if r["system"] == sys_n and r["split"] == "unseen"]
        so = [r for r in records if r["system"] == sys_n and r["split"] == "overfit_train"]
        sa = su + so
        def _a(grp: list[dict[str, Any]], k: str) -> float:
            vs = [float(x["metrics"].get(k, float("nan"))) for x in grp]
            vs = [v for v in vs if math.isfinite(v)]
            return float(np.mean(vs)) if vs else float("nan")
        lines.append(
            f"| `{sys_n}` | **{_a(su,'sim_tgt'):.3f}** | **{_a(su,'anti_male_margin'):+.3f}** | **{_a(su,'cer')*100:.1f}%** | "
            f"**{_a(so,'sim_tgt'):.3f}** | **{_a(so,'anti_male_margin'):+.3f}** | **{_a(so,'cer')*100:.1f}%** | {_a(sa,'flat_1_4k'):.3f} |"
        )
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)

    # =========================================================================
    # Step 7: Plot 2 Publication-Quality Diagnostic Figures!
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=135)

    # Panel A: Kotoba Translation Cosine Similarity (Train vs Held-Out Unseen)
    ax = axes[0, 0]
    labels = ["Raw User", "+Global\nShift", "+Phoneme\nShift", "Ridge\n(Linear)", "Conv-MLP\n(Parallel)", "LOCO\nStitch"]
    keys = ["cos_raw", "cos_global", "cos_phon", "cos_ridge", "cos_mlp", "cos_loco_stitch"]
    x = np.arange(len(labels))
    v_tr = [forensics["split_metrics"]["train20"][k] for k in keys]
    v_va = [forensics["split_metrics"]["val7_unseen"][k] for k in keys]
    ax.bar(x - 0.18, v_tr, 0.36, label="Train 20 (Overfit)", color="#38bdf8", alpha=0.85)
    ax.bar(x + 0.18, v_va, 0.36, label="Held-Out 7 (Unseen)", color="#10b981", alpha=0.92)
    for xi, (a, b) in enumerate(zip(v_tr, v_va)):
        ax.text(xi - 0.18, a + 0.012, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, b + 0.012, f"{b:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Cosine Sim to Real Nahida Kotoba")
    ax.set_title("A. How Much of the Kotoba Gap Is Linear vs Nonlinear? (27 GT Pairs)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel B: 9-Rung Ladder (Unseen vs Overfit Anti-Male & CER)
    ax = axes[0, 1]
    short_n = [s.split("_", 1)[0] + "_" + "_".join(s.split("_")[1:3]) for s in systems]
    am_u = [float(np.mean([r["metrics"]["anti_male_margin"] for r in records if r["system"] == s and r["split"] == "unseen"])) for s in systems]
    am_o = [float(np.mean([r["metrics"]["anti_male_margin"] for r in records if r["system"] == s and r["split"] == "overfit_train"])) for s in systems]
    cer_u = [float(np.mean([r["metrics"]["cer"] for r in records if r["system"] == s and r["split"] == "unseen"])) * 100.0 for s in systems]
    y = np.arange(len(systems))
    ax.barh(y - 0.18, am_u, 0.35, color="#10b981", label="Unseen Anti-Male Margin")
    ax.barh(y + 0.18, am_o, 0.35, color="#a78bfa", alpha=0.85, label="Overfit-Train Anti-Male")
    for yi, (au, cu) in enumerate(zip(am_u, cer_u)):
        ax.text(au + 0.015, yi - 0.18, f"{au:+.2f} (CER {cu:.0f}%)", va="center", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(short_n, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Anti-Male Margin = Sim(Nahida) − Sim(User)")
    ax.set_title("B. 9-Rung Ground-Truth Ceiling & Overfit Ladder")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    # Panel C: Exact Ground-Truth F0 Overlay on Unseen Clip `00189`
    ax = axes[1, 0]
    p0 = pair_by_stem["00189"]
    t_ax = np.arange(p0["nf_r"]) * BIGVGAN_HOP / SR
    ax.plot(t_ax, np.where(p0["f0_ref"] > 45, p0["f0_ref"], np.nan), color="#ec4899", lw=2.3, label="REAL Nahida F0 (Ground Truth)")
    ax.plot(t_ax, np.where(p0["f0_usr_medshift"] > 45, p0["f0_usr_medshift"], np.nan), color="#94a3b8", ls=":", lw=1.6, label=f"User Median-Shift ({p0['f0_mae_med']:.2f} st MAE)")
    ax.plot(t_ax, np.where(p0["f0_usr_sculpted"] > 45, p0["f0_usr_sculpted"], np.nan), color="#38bdf8", lw=1.7, label=f"User Lung-Air Sculpted ({p0['f0_mae_sc']:.2f} st MAE)")
    f0_m0 = pred_cache["00189"]["f0_mlp"]
    ax.plot(t_ax, np.where(f0_m0 > 45, f0_m0, np.nan), color="#10b981", lw=1.9, label="Parallel Conv-MLP F0 (Unseen!)")
    ax.set_ylim(140, 440)
    ax.set_xlabel("Time (s) — Unseen Clip 00189")
    ax.set_ylabel("F0 (Hz)")
    ax.set_title(f"C. Exact F0 Tracking vs Real Nahida (Unseen 00189: {p0['text']})")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # Panel D: Top Phoneme Confusions (Real Nahida vs Your Shadowing)
    ax = axes[1, 1]
    if top_conf:
        lbls = [f"{a} → {b}" for (a, b), _ in top_conf]
        cnts = [c for _, c in top_conf]
        ax.barh(np.arange(len(lbls)), cnts, color="#f59e0b", alpha=0.88)
        ax.set_yticks(np.arange(len(lbls)))
        ax.set_yticklabels(lbls, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Confused Frames Across 27 Aligned Clips")
        ax.set_title(f"D. Top Phoneme Mismatches (Real Nahida → Your Voice) | Overall={phon_acc_nonsil*100:.1f}%")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "parallel_gt_autopsy.png")
    plt.close(fig)
    print(f"=== Saved figure -> {OUT_DIR / 'parallel_gt_autopsy.png'} ===", flush=True)


if __name__ == "__main__":
    main()
