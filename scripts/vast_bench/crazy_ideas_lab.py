"""Crazy Ideas Lab (Local RTX 4070 SUPER — Zero Training, Maximum Weirdness!).

Builds a persistent 220-clip Real Nahida Studio Bank (`nahida_bank.safetensors`, ~90k frames at 93.75 Hz)
and tests 8 wild, zero-training voice conversion ideas head-to-head against our reigning baselines
on `34j_2026` (utt01, utt02) & `34j_2023` (utt01, utt02) -> `Nahida` with IDENTICAL clean F0:

  Baselines:
    00_base_expv4_specialist     — exp_v4 Continuous `nahida_specialist_168m` (zero-RMS)
    01_base_expv6_phon_fsq4_lora — exp_v6 46-class Phoneme + 4-bit FSQ + 1-to-1 LoRA (current champ)

  8 Crazy Ideas:
    02_crazy_franken_kotoba_knn  — User's Idea! Phoneme-Gated + Triphone + Delta-Trajectory kNN stitching
                                   of 100% REAL Nahida Kotoba vectors -> `nahida_specialist_168m`
    03_crazy_viterbi_utau_kotoba — Neural UTAU! Phoneme-Gated Viterbi DP stealing WHOLE contiguous
                                   multi-frame real Nahida clips -> `nahida_specialist_168m`
    04_crazy_franken_mel_sdedit  — Audio SDEdit! Stitch REAL Nahida Mel Spectrogram frames via Viterbi
                                   and start Flow Matching halfway (t0=0.42) to weld seams + re-pitch!
    05_crazy_neg_prompt_cfg      — Stable-Diffusion Negative Prompting for VC! Inside `massive_base_95spk`:
                                   v = v_Nahida + 0.6*(v_Nahida - v_uncond) + 0.55*(v_Nahida - v_Neuvillette)
    06_crazy_coarse_to_fine_ode  — eDiff-I Dual-Brain ODE Swap: t in [0, 0.50] Franken-Kotoba locks
                                   100% Nahida vocal tract; t in [0.50, 1.0] raw Kotoba sharpens consonants!
    07_crazy_2pass_telephone     — 2-Pass Audio Telephone: 34j -> exp_v6 female audio -> re-extract Kotoba
                                   from female audio -> `nahida_specialist_168m` Pass 2!
    08_crazy_franken_negcfg_mix  — Mad-Scientist Combo: Viterbi Franken-Kotoba (early) + 2-Pass detail (late)
                                   + Negative-Prompt Anti-Male CFG (-Neuvillette)!
    09_crazy_franken_nahida_f0   — Stitched Real-Nahida Micro-F0: grafts real Nahida local vowel/onset F0
                                   from Viterbi-stitched clips onto source H/L pitch accent backbone!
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
import torch.nn.functional as F
import torchfcpe
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

from voicepaw2.vocoder import BIGVGAN_HOP, BIGVGAN_N_MELS, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .common import DEFAULT_HF_REPO, SR, FourJudgeEvaluator, free_gpu, hf_token, resample_audio, setup_logging
from .exp_v3 import norm_kotoba, sway_time_schedule
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc
from .exp_v5 import preprocess_user_wav
from .exp_v6 import BREATH_ID, NUM_PHONEMES, load_ephon_with_optional_lora, load_phon_vc
from .f0_simple_methods import TARGET_F0_DEFAULTS, transform_f0_simple
from .local_encoder_and_f0_lab import load_target_ref_mels, pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0
from .qgate import band_forensics

BANK_DIR = Path("/home/z/voicepaw2/data/bench_local/banks")
OUT_DIR = Path("/home/z/voicepaw2/bench_results/crazy_ideas_lab")


# =============================================================================
# 1. Persistent 220-clip Real Studio Target Bank (`nahida_bank.safetensors`)
# =============================================================================


def build_or_load_target_bank(
    target: str,
    dev: torch.device,
    ephon_path: Path,
    mel_mean: torch.Tensor,
    mel_std: torch.Tensor,
    *,
    max_clips: int = 220,
    rebuild: bool = False,
) -> dict[str, torch.Tensor]:
    """Extract and cache ALL studio frames of `target` as a pickle-free `.safetensors` bank."""
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    bank_path = BANK_DIR / f"{target.lower()}_bank.safetensors"
    meta_path = BANK_DIR / f"{target.lower()}_bank.meta.json"
    if bank_path.exists() and meta_path.exists() and not rebuild:
        print(f"[Bank] Loaded cached {bank_path} ({bank_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return st_load_file(str(bank_path), device="cpu")

    wav_dir = Path(f"/home/z/voicepaw2/data/bench_local/wavs/{target}")
    wav_paths = sorted(wav_dir.glob("*.wav"))[:max_clips]
    assert wav_paths, f"No wavs found in {wav_dir}"
    print(f"[Bank] Building {target} studio bank from {len(wav_paths)} clips on {dev}...", flush=True)
    t0 = time.perf_counter()

    mel_ext = BigVGANMelSpectrogram().to(dev).eval()
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    ephon, _ = load_ephon_with_optional_lora(ephon_path, dev, None)

    wavs: list[np.ndarray] = []
    names: list[str] = []
    for p in wav_paths:
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = resample_audio(w, sr, SR)
        if len(w) < BIGVGAN_HOP * 16:
            continue
        w = np.clip(w, -0.99, 0.99).astype(np.float32)
        wavs.append(w)
        names.append(p.name)

    # Batched Kotoba extraction (super fast on RTX 4070 SUPER!)
    c_raw_list = kotoba.extract_batch(wavs, batch_size=8)

    all_c: list[torch.Tensor] = []
    all_mel: list[torch.Tensor] = []
    all_f0: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_pids: list[torch.Tensor] = []
    all_prev_pids: list[torch.Tensor] = []
    all_next_pids: list[torch.Tensor] = []
    all_pconf: list[torch.Tensor] = []
    all_cids: list[torch.Tensor] = []
    all_fids: list[torch.Tensor] = []

    mm = mel_mean.float().to(dev)
    ms = mel_std.float().to(dev)

    with torch.no_grad():
        for cid, (w, c_raw) in enumerate(zip(wavs, c_raw_list)):
            nf = len(w) // BIGVGAN_HOP
            c_t = norm_kotoba(c_raw, nf).unsqueeze(0).to(dev)  # (1, 1280, nf)
            p_simp = ephon.predict_simplex(c_t, tau=0.5, top_k=4)[0]  # (46, nf)
            pconf, pids = p_simp.max(dim=0)  # (nf,)
            m = mel_ext(torch.from_numpy(w).float().unsqueeze(0).to(dev))[0]  # (100, T_m)
            if m.shape[-1] >= nf:
                m = m[:, :nf]
            else:
                m = F.pad(m, (0, nf - m.shape[-1]), mode="replicate")
            m_norm = (m - mm) / ms  # (100, nf)

            f0 = extract_fcpe_f0(fcpe, w, nf, dev)
            uv = (f0 > 45.0).astype(np.float32)

            # Compute segment-level prev/next phoneme ID (true triphone context, ignoring self-repeats!)
            pids_np = pids.cpu().numpy().astype(np.int16)
            prev_p, next_p = compute_triphone_neighbors(pids_np)

            all_c.append(c_t[0].transpose(0, 1).to(torch.float16).cpu())  # (nf, 1280)
            all_mel.append(m_norm.transpose(0, 1).to(torch.float16).cpu())  # (nf, 100)
            all_f0.append(f0.astype(np.float32))
            all_uv.append(uv.astype(np.float32))
            all_pids.append(torch.from_numpy(pids_np).to(torch.int16))
            all_prev_pids.append(torch.from_numpy(prev_p).to(torch.int16))
            all_next_pids.append(torch.from_numpy(next_p).to(torch.int16))
            all_pconf.append(pconf.to(torch.float16).cpu())
            all_cids.append(torch.full((nf,), cid, dtype=torch.int16))
            all_fids.append(torch.arange(nf, dtype=torch.int32))

    f0_cat = np.concatenate(all_f0)
    uv_cat = np.concatenate(all_uv)
    med_f0 = float(np.median(f0_cat[f0_cat > 45.0])) if (f0_cat > 45.0).any() else 285.0
    f0_rel_st = np.where(
        f0_cat > 45.0,
        12.0 * np.log2(np.maximum(f0_cat, 1.0) / med_f0),
        0.0,
    ).astype(np.float32)

    bank = {
        "c_tgt": torch.cat(all_c, dim=0).contiguous(),          # (N, 1280) fp16
        "mel_tgt": torch.cat(all_mel, dim=0).contiguous(),      # (N, 100) fp16
        "f0_hz": torch.from_numpy(f0_cat).to(torch.float16),    # (N,) fp16
        "f0_rel_st": torch.from_numpy(f0_rel_st).to(torch.float16),  # (N,) fp16
        "uv": torch.from_numpy(uv_cat).to(torch.float16),       # (N,) fp16
        "p_ids": torch.cat(all_pids, dim=0).contiguous(),       # (N,) int16
        "prev_p": torch.cat(all_prev_pids, dim=0).contiguous(), # (N,) int16
        "next_p": torch.cat(all_next_pids, dim=0).contiguous(), # (N,) int16
        "p_conf": torch.cat(all_pconf, dim=0).contiguous(),     # (N,) fp16
        "clip_ids": torch.cat(all_cids, dim=0).contiguous(),    # (N,) int16
        "frame_ids": torch.cat(all_fids, dim=0).contiguous(),   # (N,) int32
    }
    st_save_file(bank, str(bank_path))
    meta = {
        "target": target,
        "num_clips": len(wavs),
        "num_frames": int(bank["c_tgt"].shape[0]),
        "duration_s": round(float(bank["c_tgt"].shape[0]) * BIGVGAN_HOP / SR, 1),
        "median_f0_hz": round(med_f0, 2),
        "clip_names": names,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del mel_ext, fcpe, kotoba, ephon
    free_gpu()
    print(
        f"[Bank] Built {target} bank: {meta['num_clips']} clips, {meta['num_frames']} frames "
        f"({meta['duration_s']}s, med F0={meta['median_f0_hz']} Hz) in {time.perf_counter() - t0:.1f}s -> {bank_path}",
        flush=True,
    )
    return bank


def compute_triphone_neighbors(pids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each frame t, find the immediate previous & next DIFFERENT phoneme ID in the utterance."""
    n = len(pids)
    prev_p = np.zeros(n, dtype=np.int16)
    next_p = np.zeros(n, dtype=np.int16)
    if n == 0:
        return prev_p, next_p
    # Run-length encode
    starts = [0]
    for i in range(1, n):
        if pids[i] != pids[i - 1]:
            starts.append(i)
    starts.append(n)
    num_runs = len(starts) - 1
    for r in range(num_runs):
        a, b = starts[r], starts[r + 1]
        pp = int(pids[starts[r - 1]]) if r > 0 else 0
        np_ = int(pids[starts[r + 1]]) if r + 1 < num_runs else 0
        prev_p[a:b] = pp
        next_p[a:b] = np_
    return prev_p, next_p


# =============================================================================
# 2. Phoneme-Gated Franken-Kotoba Retriever (kNN + Viterbi Neural UTAU!)
# =============================================================================


class FrankenTargetRetriever:
    """Fast GPU Phoneme-Gated Triphone + Speaker-Invariant Delta-Trajectory Retriever.

    Why it beats vanilla kNN-VC & KMeans:
      1. Hard Phoneme Gate (via 1-to-1 LoRA `ephon_46cls`): `/n/` ONLY matches real Nahida `/n/`.
      2. Speaker-Invariant Delta Matching: `[c[t-3] - c[t], c[t+3] - c[t]]` cancels out speaker bias
         completely while preserving exact coarticulation trajectory!
      3. Per-Phoneme Mean-Centered Center Feature: removes the male-vs-female vocal-tract offset
         even inside the same vowel!
      4. Triphone Context Bonus: strongly prefers real Nahida frames with the SAME `(prev_p, cur_p, next_p)`.
      5. Optional Viterbi DP ("Neural UTAU"): adds a continuity bonus when frame `j_t == j_{t-1} + 1`
         so it grabs whole continuous real-Nahida diphone/mora snippets!
    """

    def __init__(self, bank: dict[str, torch.Tensor], dev: torch.device) -> None:
        self.dev = dev
        c = bank["c_tgt"].float()  # (N, 1280)
        n = c.shape[0]
        self.n = n
        self.c_tgt = bank["c_tgt"].to(dev)        # fp16 (N, 1280)
        self.mel_tgt = bank["mel_tgt"].to(dev)    # fp16 (N, 100)
        self.f0_hz = bank["f0_hz"].float().numpy()
        self.f0_rel_st = bank["f0_rel_st"].float().numpy()
        self.uv = bank["uv"].float().numpy()
        self.p_ids_np = bank["p_ids"].numpy().astype(np.int32)
        self.prev_p = bank["prev_p"].to(dev)
        self.next_p = bank["next_p"].to(dev)
        self.p_conf = bank["p_conf"].float().to(dev)
        self.clip_ids_np = bank["clip_ids"].numpy().astype(np.int32)
        self.frame_ids_np = bank["frame_ids"].numpy().astype(np.int32)

        # Build speaker-invariant temporal-delta & phoneme-centered matching vectors on GPU!
        cids = bank["clip_ids"]
        idx = torch.arange(n)
        idx_m = (idx - 3).clamp(min=0)
        idx_p = (idx + 3).clamp(max=n - 1)
        idx_m = torch.where(cids[idx_m] == cids, idx_m, idx)
        idx_p = torch.where(cids[idx_p] == cids, idx_p, idx)

        d_left = F.normalize(c[idx_m] - c, dim=-1)
        d_right = F.normalize(c[idx_p] - c, dim=-1)

        # Per-phoneme mean-centered `c` (removes Nahida's static per-phoneme timbre mean during lookup)
        c_centered = c.clone()
        self.bucket_idx: dict[int, torch.Tensor] = {}
        for ph in range(NUM_PHONEMES):
            mask = (bank["p_ids"] == ph)
            if mask.any():
                ids_ph = torch.nonzero(mask, as_tuple=False).squeeze(1)
                self.bucket_idx[ph] = ids_ph.to(dev)
                mu = c[ids_ph].mean(dim=0, keepdim=True)
                c_centered[ids_ph] = c[ids_ph] - mu
        c_cent_n = F.normalize(c_centered, dim=-1)

        # Store compact fp16 lookup features on GPU (~3 * 220MB -> wait, keep compact: store normalized center + delta!)
        # Wait: 90k * 1280 * 2 bytes = 230 MB each -> 3 * 230 = 690 MB VRAM (easy on 12.5 GB RTX 4070 SUPER!)
        self.feat_cent = c_cent_n.to(torch.float16).to(dev)
        self.feat_dl = d_left.to(torch.float16).to(dev)
        self.feat_dr = d_right.to(torch.float16).to(dev)

    @torch.inference_mode()
    def retrieve(
        self,
        c_src_bct: torch.Tensor,
        p_src_bpt: torch.Tensor,
        *,
        top_k: int = 8,
        viterbi_candidates: int = 40,
        cont_bonus: float = 0.42,
        stretch_bonus: float = 0.22,
        temp: float = 0.08,
    ) -> dict[str, Any]:
        """Run BOTH Phoneme-Gated kNN AND Viterbi Neural UTAU in a single fast GPU pass!"""
        c = c_src_bct[0].transpose(0, 1).float()  # (T, 1280)
        t_len = c.shape[0]
        p_simp = p_src_bpt[0].float().cpu()  # (46, T)
        pids_np = p_simp.argmax(dim=0).numpy().astype(np.int32)
        prev_src, next_src = compute_triphone_neighbors(pids_np)

        # Source matching features: phoneme-centered + speaker-invariant left/right deltas!
        c_cent = c.clone()
        for ph in np.unique(pids_np):
            mask = torch.from_numpy(pids_np == ph)
            if mask.sum() >= 3:
                c_cent[mask] = c[mask] - c[mask].mean(dim=0, keepdim=True)
            else:
                c_cent[mask] = c[mask] - c.mean(dim=0, keepdim=True)
        idx = torch.arange(t_len)
        dl = F.normalize(c[(idx - 3).clamp(min=0)] - c, dim=-1).to(torch.float16).to(self.dev)
        dr = F.normalize(c[(idx + 3).clamp(max=t_len - 1)] - c, dim=-1).to(torch.float16).to(self.dev)
        fc = F.normalize(c_cent, dim=-1).to(torch.float16).to(self.dev)

        c_knn = torch.zeros((t_len, 1280), device=self.dev, dtype=torch.float32)
        mel_knn = torch.zeros((t_len, BIGVGAN_N_MELS), device=self.dev, dtype=torch.float32)

        # Store top-M candidates per frame for exact Viterbi DP
        m_cand = viterbi_candidates
        cand_idx = np.zeros((t_len, m_cand), dtype=np.int32)
        cand_score = np.full((t_len, m_cand), -1e4, dtype=np.float32)

        # Group source frames by phoneme for blazing-fast batched GPU matmul!
        for ph in np.unique(pids_np):
            src_pos = np.where(pids_np == ph)[0]
            b_idx = self.bucket_idx.get(int(ph))
            if b_idx is None or len(b_idx) < 4:
                # Rare fallback: use silence/all frames
                b_idx = self.bucket_idx.get(0, torch.arange(min(4096, self.n), device=self.dev))
            pos_t = torch.from_numpy(src_pos).to(self.dev)

            # Cosine similarity on (center + left delta + right delta)
            s_cent = (fc[pos_t] @ self.feat_cent[b_idx].T).float()
            s_dl = (dl[pos_t] @ self.feat_dl[b_idx].T).float()
            s_dr = (dr[pos_t] @ self.feat_dr[b_idx].T).float()
            score = 0.35 * s_cent + 0.325 * s_dl + 0.325 * s_dr

            # Triphone context bonus + confidence bonus!
            sp = torch.from_numpy(prev_src[src_pos]).to(self.dev).unsqueeze(1)  # (S, 1)
            sn = torch.from_numpy(next_src[src_pos]).to(self.dev).unsqueeze(1)
            bp = self.prev_p[b_idx].unsqueeze(0)  # (1, B)
            bn = self.next_p[b_idx].unsqueeze(0)
            score = score + 0.25 * (sp == bp).float() + 0.25 * (sn == bn).float()
            score = score + 0.08 * self.p_conf[b_idx].unsqueeze(0)

            k_use = min(max(top_k, m_cand), score.shape[1])
            vals, loc = torch.topk(score, k=k_use, dim=1)
            glob = b_idx[loc]  # (S, k_use)

            # Softmax-weighted top-k kNN average (100% real Nahida vectors!)
            kk = min(top_k, k_use)
            w_knn = torch.softmax(vals[:, :kk] / temp, dim=1)  # (S, kk)
            g_knn = glob[:, :kk]
            c_knn[pos_t] = torch.einsum("sk,skd->sd", w_knn, self.c_tgt[g_knn].float())
            mel_knn[pos_t] = torch.einsum("sk,skd->sd", w_knn, self.mel_tgt[g_knn].float())

            # Save top-M for Viterbi
            km = min(m_cand, k_use)
            cand_idx[src_pos, :km] = glob[:, :km].cpu().numpy()
            cand_score[src_pos, :km] = vals[:, :km].cpu().numpy()

        # Exact Viterbi DP over top-M candidates per frame!
        dp = np.full((t_len, m_cand), -1e9, dtype=np.float32)
        back = np.zeros((t_len, m_cand), dtype=np.int16)
        dp[0] = cand_score[0]

        for t in range(1, t_len):
            prev_g = cand_idx[t - 1]  # (M,)
            cur_g = cand_idx[t]       # (M,)
            # Check exact frame-to-frame continuation inside the SAME real Nahida clip!
            # Note: since frames are concatenated in clip order, `cur_g == prev_g + 1` AND same clip_id!
            prev_c = self.clip_ids_np[prev_g][:, None]  # (M, 1)
            cur_c = self.clip_ids_np[cur_g][None, :]    # (1, M)
            diff = cur_g[None, :] - prev_g[:, None]     # (M, M)
            same_clip = (prev_c == cur_c)

            trans = np.zeros((m_cand, m_cand), dtype=np.float32)
            trans[same_clip & (diff == 1)] = cont_bonus
            trans[same_clip & ((diff == 0) | (diff == 2))] = stretch_bonus
            trans[same_clip & ((diff == 3) | (diff == -1))] = 0.08

            tot = dp[t - 1][:, None] + trans  # (M, M)
            best_prev = tot.argmax(axis=0)    # (M,)
            dp[t] = tot[best_prev, np.arange(m_cand)] + cand_score[t]
            back[t] = best_prev

        path = np.zeros(t_len, dtype=np.int32)
        m_cur = int(dp[-1].argmax())
        for t in range(t_len - 1, -1, -1):
            path[t] = cand_idx[t, m_cur]
            m_cur = int(back[t, m_cur])

        path_t = torch.from_numpy(path).long().to(self.dev)
        c_vit_raw = self.c_tgt[path_t].float()  # (T, 1280)
        mel_vit = self.mel_tgt[path_t].float()  # (T, 100)

        # Light 3-frame Gaussian feather ONLY at jump seams so Kotoba stays crisp while jumps don't click!
        c_vit = c_vit_raw.clone()
        jumps = np.zeros(t_len, dtype=bool)
        for t in range(1, t_len):
            is_cont = (self.clip_ids_np[path[t]] == self.clip_ids_np[path[t - 1]]) and (0 <= path[t] - path[t - 1] <= 2)
            if not is_cont:
                jumps[t] = True
                # Gentle 25% kNN feather right on the 1-frame splice seam
                c_vit[t] = 0.70 * c_vit_raw[t] + 0.30 * c_knn[t]
                c_vit[t - 1] = 0.75 * c_vit_raw[t - 1] + 0.25 * c_knn[t - 1]

        # Contiguous chunk statistics!
        chunk_lens: list[int] = []
        run = 1
        for t in range(1, t_len):
            if jumps[t]:
                chunk_lens.append(run)
                run = 1
            else:
                run += 1
        chunk_lens.append(run)

        triphone_exact = float(
            np.mean(
                (self.p_ids_np[path] == pids_np)
                & (self.prev_p[path_t].cpu().numpy() == prev_src)
                & (self.next_p[path_t].cpu().numpy() == next_src)
            )
        )
        phon_exact = float(np.mean(self.p_ids_np[path] == pids_np))

        return {
            "c_knn": c_knn.transpose(0, 1).unsqueeze(0),           # (1, 1280, T)
            "c_viterbi": c_vit.transpose(0, 1).unsqueeze(0),       # (1, 1280, T)
            "mel_knn": mel_knn.transpose(0, 1).unsqueeze(0),       # (1, 100, T)
            "mel_viterbi": mel_vit.transpose(0, 1).unsqueeze(0),   # (1, 100, T)
            "path": path,
            "clip_ids": self.clip_ids_np[path],
            "frame_ids": self.frame_ids_np[path],
            "jumps": jumps,
            "f0_rel_st": self.f0_rel_st[path],
            "uv_tgt": self.uv[path],
            "stats": {
                "phon_exact_pct": round(phon_exact * 100.0, 1),
                "triphone_exact_pct": round(triphone_exact * 100.0, 1),
                "num_chunks": len(chunk_lens),
                "mean_chunk_frames": round(float(np.mean(chunk_lens)), 2),
                "mean_chunk_ms": round(float(np.mean(chunk_lens)) * BIGVGAN_HOP / SR * 1000.0, 1),
                "max_chunk_frames": int(np.max(chunk_lens)),
                "unique_nahida_clips": int(len(np.unique(self.clip_ids_np[path]))),
            },
        }


# =============================================================================
# 3. Crazy ODE Samplers (SDEdit Mel Weld, Negative-Prompt CFG, Coarse-to-Fine Swap)
# =============================================================================


@torch.inference_mode()
def sample_sdedit_mel(
    net: torch.nn.Module,
    *,
    mel_init_norm: torch.Tensor,
    c_clean: torch.Tensor,
    f0: torch.Tensor,
    uv: torch.Tensor,
    speaker_id: torch.Tensor,
    ref_mel_norm: torch.Tensor,
    t_start: float = 0.42,
    steps: int = 16,
    cfg_scale: float = 1.6,
    seed: int = 42,
) -> torch.Tensor:
    """Audio SDEdit! Start rectified-flow ODE at `t_start` from stitched REAL Nahida mel + noise."""
    bsz, _, t_len = c_clean.shape
    device = c_clean.device
    rms = torch.zeros_like(uv)
    fc_c, sc_c, rk_c = net._encode_cond(
        c_clean=c_clean, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
        ref_mel_norm=ref_mel_norm, force_uncond=False, drop_rms_infer=True,
    )
    fc_u, sc_u, rk_u = net._encode_cond(
        c_clean=c_clean, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
        ref_mel_norm=None, force_uncond=True,
    )
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randn((bsz, BIGVGAN_N_MELS, t_len), device=device, generator=g, dtype=torch.float32)
    sigma_min = getattr(net, "sigma_min", 1e-4)
    # Rectified-flow interpolation to t_start from real stitched Nahida mel!
    x = (1.0 - (1.0 - sigma_min) * t_start) * x0 + t_start * mel_init_norm.float()

    ts_all = sway_time_schedule(steps=steps, s=-1.0)
    ts = [t_start] + [t for t in ts_all if t > t_start + 1e-4]
    if ts[-1] < 1.0 - 1e-4:
        ts.append(1.0)

    def _vel(cur_x: torch.Tensor, t_val: float) -> torch.Tensor:
        tv = torch.full((bsz,), t_val, device=device)
        vc = net.forward_v(cur_x, tv, fc_c, sc_c, rk_c)
        vu = net.forward_v(cur_x, tv, fc_u, sc_u, rk_u)
        return vu + cfg_scale * (vc - vu)

    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v1 = _vel(x, t0)
        v2 = _vel(x + 0.5 * dt * v1, t0 + 0.5 * dt)
        x = x + dt * v2
    return x


@torch.inference_mode()
def sample_negative_prompt_cfg(
    net: torch.nn.Module,
    *,
    c_clean_pos: torch.Tensor,
    c_clean_neg: torch.Tensor | None,
    f0: torch.Tensor,
    uv: torch.Tensor,
    pos_speaker_id: torch.Tensor,
    neg_speaker_id: torch.Tensor,
    ref_mel_pos: torch.Tensor,
    ref_mel_neg: torch.Tensor | None = None,
    steps: int = 16,
    cfg_scale: float = 1.6,
    neg_scale: float = 0.55,
    seed: int = 42,
) -> torch.Tensor:
    """Stable-Diffusion-style Negative Prompting for VC: actively repel deep-male velocity!"""
    bsz, _, t_len = c_clean_pos.shape
    device = c_clean_pos.device
    rms = torch.zeros_like(uv)
    fc_p, sc_p, rk_p = net._encode_cond(
        c_clean=c_clean_pos, f0=f0, uv=uv, rms=rms, speaker_id=pos_speaker_id,
        ref_mel_norm=ref_mel_pos, force_uncond=False, drop_rms_infer=True,
    )
    fc_n, sc_n, rk_n = net._encode_cond(
        c_clean=(c_clean_neg if c_clean_neg is not None else c_clean_pos),
        f0=f0, uv=uv, rms=rms, speaker_id=neg_speaker_id,
        ref_mel_norm=ref_mel_neg, force_uncond=False, drop_rms_infer=True,
    )
    fc_u, sc_u, rk_u = net._encode_cond(
        c_clean=c_clean_pos, f0=f0, uv=uv, rms=rms, speaker_id=pos_speaker_id,
        ref_mel_norm=None, force_uncond=True,
    )
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bsz, BIGVGAN_N_MELS, t_len), device=device, generator=g, dtype=torch.float32)
    ts = sway_time_schedule(steps=steps, s=-1.0)

    def _vel(cur_x: torch.Tensor, t_val: float) -> torch.Tensor:
        tv = torch.full((bsz,), t_val, device=device)
        vp = net.forward_v(cur_x, tv, fc_p, sc_p, rk_p)
        vu = net.forward_v(cur_x, tv, fc_u, sc_u, rk_u)
        vn = net.forward_v(cur_x, tv, fc_n, sc_n, rk_n)
        # Apply negative-prompt repulsion mainly during coarse-to-mid timbre formation (t < 0.80)
        nw = neg_scale * (1.0 if t_val < 0.70 else max(0.0, (0.90 - t_val) / 0.20))
        return vu + cfg_scale * (vp - vu) + nw * (vp - vn)

    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v1 = _vel(x, t0)
        v2 = _vel(x + 0.5 * dt * v1, t0 + 0.5 * dt)
        x = x + dt * v2
    return x


@torch.inference_mode()
def sample_coarse_to_fine_swap(
    net: torch.nn.Module,
    *,
    c_clean_coarse: torch.Tensor,
    c_clean_fine: torch.Tensor,
    f0: torch.Tensor,
    uv: torch.Tensor,
    speaker_id: torch.Tensor,
    ref_mel_norm: torch.Tensor,
    swap_t: float = 0.50,
    steps: int = 16,
    cfg_scale: float = 1.6,
    neg_speaker_id: torch.Tensor | None = None,
    neg_scale: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    """eDiff-I for Voice Conversion!
    Early ODE steps (`t < swap_t`): use 100% male-free Franken-Kotoba to lock Nahida vocal tract & formants.
    Late ODE steps (`t >= swap_t`): swap to fine continuous/2-pass Kotoba to carve crisp consonants!
    """
    bsz, _, t_len = c_clean_coarse.shape
    device = c_clean_coarse.device
    rms = torch.zeros_like(uv)
    fc_1, sc_1, rk_1 = net._encode_cond(
        c_clean=c_clean_coarse, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
        ref_mel_norm=ref_mel_norm, force_uncond=False, drop_rms_infer=True,
    )
    fc_2, sc_2, rk_2 = net._encode_cond(
        c_clean=c_clean_fine, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
        ref_mel_norm=ref_mel_norm, force_uncond=False, drop_rms_infer=True,
    )
    fc_u, sc_u, rk_u = net._encode_cond(
        c_clean=c_clean_coarse, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
        ref_mel_norm=None, force_uncond=True,
    )
    neg_cond = None
    if neg_speaker_id is not None and neg_scale > 1e-4:
        neg_cond = net._encode_cond(
            c_clean=c_clean_fine, f0=f0, uv=uv, rms=rms, speaker_id=neg_speaker_id,
            ref_mel_norm=None, force_uncond=False, drop_rms_infer=True,
        )

    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bsz, BIGVGAN_N_MELS, t_len), device=device, generator=g, dtype=torch.float32)
    ts = sway_time_schedule(steps=steps, s=-1.0)

    def _vel(cur_x: torch.Tensor, t_val: float) -> torch.Tensor:
        tv = torch.full((bsz,), t_val, device=device)
        if t_val < swap_t:
            vc = net.forward_v(cur_x, tv, fc_1, sc_1, rk_1)
        else:
            vc = net.forward_v(cur_x, tv, fc_2, sc_2, rk_2)
        vu = net.forward_v(cur_x, tv, fc_u, sc_u, rk_u)
        out = vu + cfg_scale * (vc - vu)
        if neg_cond is not None and t_val < 0.70:
            vn = net.forward_v(cur_x, tv, *neg_cond)
            out = out + neg_scale * (vc - vn)
        return out

    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v1 = _vel(x, t0)
        v2 = _vel(x + 0.5 * dt * v1, t0 + 0.5 * dt)
        x = x + dt * v2
    return x


def build_franken_nahida_f0(
    f0_sculpted: np.ndarray,
    uv: np.ndarray,
    nahida_f0_rel_st: np.ndarray,
    nahida_uv: np.ndarray,
    jumps: np.ndarray,
    *,
    blend: float = 0.55,
) -> np.ndarray:
    """Graft REAL Nahida local micro-F0 & vowel curve from Viterbi-stitched clips onto source H/L backbone!"""
    n = len(f0_sculpted)
    # Extract local within-chunk Nahida contour (zero-mean per contiguous Viterbi chunk!)
    local_st = np.zeros(n, dtype=np.float32)
    starts = [0] + list(np.where(jumps)[0]) + [n]
    for a, b in zip(starts[:-1], starts[1:]):
        seg_uv = nahida_uv[a:b] > 0.5
        if seg_uv.sum() >= 3:
            seg_st = nahida_f0_rel_st[a:b].copy()
            med = float(np.median(seg_st[seg_uv]))
            local_st[a:b] = np.where(seg_uv, np.clip(seg_st - med, -3.5, 3.5), 0.0)
    # Smooth chunk boundaries gently (~30ms) while preserving crisp intra-chunk Nahida curves
    k = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float32)
    local_st = np.convolve(np.pad(local_st, 2, mode="edge"), k, mode="valid")
    out = f0_sculpted.copy()
    v = (uv > 0.5) & (f0_sculpted > 45.0)
    out[v] = np.clip(f0_sculpted[v] * (2.0 ** (blend * local_st[v] / 12.0)), 140.0, 520.0)
    return out.astype(np.float32)


# =============================================================================
# 4. Main Benchmark Runner & Diagnostic Plots
# =============================================================================


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run inside `nix develop --command .venv/bin/python`!"
    print(f"=== CRAZY IDEAS LAB on {torch.cuda.get_device_name(0)} ===", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = OUT_DIR / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    tok = hf_token()
    ck = pull_local_models()
    prompts: dict[int, str] = {}
    for idx, ln in enumerate(Path("/home/z/voicepaw2/data/jvs_parallel100_prompts.txt").read_text(encoding="utf-8").splitlines(), start=1):
        prompts[idx] = ln.split(":", 1)[1].strip() if ":" in ln else ln.strip()

    dl23 = Path(snapshot_download("437aewuh/jvs-34j-2023", repo_type="dataset", allow_patterns=["1.wav", "2.wav"], token=tok))
    u26_dir = Path("/home/z/voicepaw2/data/jvs_34j_2026")

    # Load phon_net first just for mel_mean / mel_std / spk_name_to_id
    phon_net, phon_meta, phon_extra = load_phon_vc(ck["v6"] / "phon_fsq4_base", dev)
    mel_mean = phon_extra["mel_mean"].float().to(dev)
    mel_std = phon_extra["mel_std"].float().to(dev)
    spk_name_to_id = phon_meta["spk_name_to_id"]
    del phon_net
    free_gpu()

    # Step 0: Build or load 220-clip Real Nahida Studio Bank!
    nahida_bank = build_or_load_target_bank("Nahida", dev, ck["v6"] / "ephon_46cls", mel_mean, mel_std, max_clips=220)

    # Step 1: Pre-extract 4 source clips (34j_2026 & 34j_2023 utt01 & utt02)
    mel_ext = BigVGANMelSpectrogram().to(dev).eval()
    ref_mel, tgt_judge_wavs, ref_single_wav = load_target_ref_mels(mel_ext, mel_mean, mel_std, dev)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    e_26, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, ck["v6"] / "lora_34j_2026")
    e_23, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, ck["v6"] / "lora_34j_2023")

    src_clips: list[dict[str, Any]] = []
    for spk, sdir, e_lora in [("34j_2026", u26_dir, e_26), ("34j_2023", dl23, e_23)]:
        for utt in (1, 2):
            wr, sr_r = sf.read(sdir / f"{utt}.wav", dtype="float32")
            w = preprocess_user_wav(wr, sr_r)
            sp = wav_dir / f"src_{spk}_utt{utt:02d}.wav"
            sf.write(sp, w, SR, subtype="PCM_16")
            nf = len(w) // BIGVGAN_HOP
            c_raw = kotoba.extract_batch([w], batch_size=1)[0]
            c_t = norm_kotoba(c_raw, nf).unsqueeze(0).to(dev)
            with torch.no_grad():
                f0 = extract_fcpe_f0(fcpe, w, nf, dev)
                uv = (f0 > 45.0).astype(np.float32)
                p_lora = e_lora.predict_simplex(c_t, tau=0.5, top_k=4).cpu()
                ids = p_lora[0].argmax(dim=0).numpy()
                # Compute RMS dB for clean lung-air declination undo F0
                w_pad = np.pad(w, (BIGVGAN_HOP, BIGVGAN_HOP))
                rms_f = np.array(
                    [float(np.sqrt(np.mean(w_pad[i * BIGVGAN_HOP : i * BIGVGAN_HOP + BIGVGAN_HOP * 2] ** 2) + 1e-10)) for i in range(nf)],
                    dtype=np.float32,
                )
                rms_db = (20.0 * np.log10(np.maximum(rms_f, 1e-6))).astype(np.float32)
                # Use clean lung_air_cumulative F0 (identical across ideas 00..08!)
                f0_clean = transform_f0_simple(
                    f0, uv, ids,
                    method="lung_air_cumulative",
                    target_med_hz=TARGET_F0_DEFAULTS["Nahida"]["med_hz"],
                    swing_scale=0.72,
                    rms_db=rms_db,
                    air_lift_st=2.8,
                    air_knee=0.35,
                    air_power=2.2,
                    preserve_cf0=True,
                )
                uv_clean = np.where(ids == BREATH_ID, 0.0, uv).astype(np.float32)
            src_clips.append({
                "spk": spk, "utt": utt, "wav_path": str(sp), "text": prompts.get(utt, ""),
                "nf": nf, "c_t": c_t.cpu(), "f0_src": f0, "f0_clean": f0_clean, "uv_clean": uv_clean,
                "p_lora": p_lora, "ids": ids,
            })

    del e_26, e_23, fcpe, mel_ext
    free_gpu()

    # Step 2: Run Phoneme-Gated Franken-Nahida Retrieval (kNN + Viterbi Neural UTAU!) on all 4 clips
    print("=== Running Phoneme-Gated Franken-Nahida Retrieval (kNN + Viterbi UTAU) ===", flush=True)
    retriever = FrankenTargetRetriever(nahida_bank, dev)
    stitch_results: dict[str, dict[str, Any]] = {}
    for cl in src_clips:
        key = f"{cl['spk']}_utt{cl['utt']:02d}"
        t_r = time.perf_counter()
        res = retriever.retrieve(cl["c_t"], cl["p_lora"], top_k=8, viterbi_candidates=48, cont_bonus=0.42)
        dt_ms = (time.perf_counter() - t_r) * 1000.0
        # Move retrieved tensors to CPU to keep VRAM super clean
        res["c_knn"] = res["c_knn"].cpu()
        res["c_viterbi"] = res["c_viterbi"].cpu()
        res["mel_viterbi"] = res["mel_viterbi"].cpu()
        res["stats"]["retrieve_ms"] = round(dt_ms, 1)
        stitch_results[key] = res
        print(f"  [{key}] retrieved in {dt_ms:.1f}ms | {res['stats']}", flush=True)

    del retriever, nahida_bank
    free_gpu()

    # Load BigVGAN-v2 vocoder
    vocoder = BigVGANv2Vocoder(use_pretrained=True).to(dev).eval()
    tgt = "Nahida"
    sid_nahida = torch.tensor([int(spk_name_to_id["Nahida"])], device=dev, dtype=torch.long)
    sid_neuv = torch.tensor([int(spk_name_to_id["Neuvillette"])], device=dev, dtype=torch.long)
    ref_nahida = ref_mel["Nahida"]

    def _vocode(mel_n: torch.Tensor, out_p: Path) -> np.ndarray:
        mel_hat = mel_n.float() * mel_std + mel_mean
        with torch.no_grad():
            wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        wav = np.clip(wav, -0.99, 0.99)
        sf.write(out_p, wav, SR, subtype="PCM_16")
        return wav

    records: list[dict[str, Any]] = []

    def _add(sys_n: str, cl: dict[str, Any], wp: Path, rtf: float, note: str = "") -> None:
        records.append({
            "pair_key": f"{cl['spk']}_to_Nahida_utt{cl['utt']:02d}",
            "tier": f"{cl['spk']}_to_Nahida",
            "system": sys_n,
            "src_speaker": cl["spk"],
            "tgt_speaker": "Nahida",
            "src_wav": cl["wav_path"],
            "wav_path": str(wp),
            "gt_text": cl["text"],
            "rtf": rtf,
            "note": note,
        })

    # =========================================================================
    # Model Pass A: exp_v6 Phoneme+FSQ4+LoRA (Baseline 01 + Pass 1 for 2-Pass Telephone!)
    # =========================================================================
    print("=== Pass A: Baseline 01 (exp_v6 Phoneme+FSQ4+LoRA) + Re-extract Pass-1 Kotoba ===", flush=True)
    phon_net, _, _ = load_phon_vc(ck["v6"] / "phon_fsq4_base", dev)
    pass1_c_map: dict[str, torch.Tensor] = {}
    for cl in src_clips:
        key = f"{cl['spk']}_utt{cl['utt']:02d}"
        nf = cl["nf"]
        f0_t = torch.from_numpy(cl["f0_clean"]).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(cl["uv_clean"]).view(1, 1, nf).to(dev)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, _ = phon_net.encode_phonemes(cl["p_lora"].to(dev), cl["c_t"].to(dev))
            mel_n = phon_net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=torch.zeros_like(uv_t),
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        wp = wav_dir / f"01_base_expv6_phon_fsq4_lora_{key}.wav"
        w1 = _vocode(mel_n, wp)
        rtf = (time.perf_counter() - t0) / max(len(w1) / SR, 1e-3)
        _add("01_base_expv6_phon_fsq4_lora", cl, wp, rtf, "Current champ: 46-cls Phoneme + 4-bit FSQ + LoRA")

        # Re-extract Kotoba from the FEMALE Pass-1 output for Idea #7 (2-Pass Audio Telephone)!
        c1_raw = kotoba.extract_batch([w1], batch_size=1)[0]
        pass1_c_map[key] = norm_kotoba(c1_raw, nf).unsqueeze(0).cpu()

    del phon_net, kotoba
    free_gpu()

    # =========================================================================
    # Model Pass B: exp_v4 `nahida_specialist_168m` (Baselines + Franken kNN + Viterbi + SDEdit + Coarse-to-Fine + 2-Pass + Franken-F0!)
    # =========================================================================
    print("=== Pass B: Running Franken-Kotoba, Viterbi UTAU, Mel SDEdit, Coarse-to-Fine, 2-Pass, Franken-F0 ===", flush=True)
    spec_net, _ = _load_vib_vc(ck["v4"] / "nahida_specialist_168m.pt", dev)

    for cl in src_clips:
        key = f"{cl['spk']}_utt{cl['utt']:02d}"
        nf = cl["nf"]
        st = stitch_results[key]
        f0_t = torch.from_numpy(cl["f0_clean"]).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(cl["uv_clean"]).view(1, 1, nf).to(dev)
        rms_t = torch.zeros_like(uv_t)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc_raw, _ = spec_net.purify_content(cl["c_t"].to(dev))
            cc_knn, _ = spec_net.purify_content(st["c_knn"].to(dev))
            cc_vit, _ = spec_net.purify_content(st["c_viterbi"].to(dev))
            cc_p1, _ = spec_net.purify_content(pass1_c_map[key].to(dev))

        # 00: Baseline exp_v4 Specialist (raw source Kotoba)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = spec_net.sample_mel_norm(
                c_clean=cc_raw, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        wp = wav_dir / f"00_base_expv4_specialist_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("00_base_expv4_specialist", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "Raw source Kotoba -> nahida_specialist")

        # 02: CRAZY IDEA #1 — Phoneme-Gated kNN Franken-Kotoba (User's exact idea!)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = spec_net.sample_mel_norm(
                c_clean=cc_knn, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        wp = wav_dir / f"02_crazy_franken_kotoba_knn_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("02_crazy_franken_kotoba_knn", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "100% Real Nahida Kotoba kNN (phoneme+triphone+delta gated)")

        # 03: CRAZY IDEA #2 — Phoneme-Gated Viterbi Contiguous-Chunk Neural UTAU!
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = spec_net.sample_mel_norm(
                c_clean=cc_vit, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        wp = wav_dir / f"03_crazy_viterbi_utau_kotoba_{key}.wav"
        w = _vocode(mel_n, wp)
        _add(
            "03_crazy_viterbi_utau_kotoba", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3),
            f"Neural UTAU: avg chunk {st['stats']['mean_chunk_ms']}ms ({st['stats']['num_chunks']} splices)",
        )

        # 04: CRAZY IDEA #3 — Direct Real-Nahida Mel Stitching + Flow-Matching SDEdit Welding (t0=0.40)!
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = sample_sdedit_mel(
                spec_net, mel_init_norm=st["mel_viterbi"].to(dev),
                c_clean=cc_vit, f0=f0_t, uv=uv_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                t_start=0.40, steps=16, cfg_scale=1.6, seed=42,
            )
        wp = wav_dir / f"04_crazy_franken_mel_sdedit_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("04_crazy_franken_mel_sdedit", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "Audio SDEdit t0=0.40 from real stitched Nahida Mel")

        # 06: CRAZY IDEA #5 — Coarse-to-Fine eDiff-I ODE Swap (t<0.50 Franken-Kotoba -> t>=0.50 Raw Kotoba!)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = sample_coarse_to_fine_swap(
                spec_net, c_clean_coarse=cc_knn, c_clean_fine=cc_raw,
                f0=f0_t, uv=uv_t, speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                swap_t=0.50, steps=16, cfg_scale=1.6, seed=42,
            )
        wp = wav_dir / f"06_crazy_coarse_to_fine_ode_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("06_crazy_coarse_to_fine_ode", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "t<0.50 Franken-Nahida formants -> t>=0.50 Raw Kotoba crispness")

        # 07: CRAZY IDEA #6 — 2-Pass Audio Telephone (Kotoba re-extracted from female Pass-1!)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = spec_net.sample_mel_norm(
                c_clean=cc_p1, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        wp = wav_dir / f"07_crazy_2pass_telephone_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("07_crazy_2pass_telephone", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "2-Pass: 34j -> exp_v6 female audio -> re-extract Kotoba -> specialist")

        # 09: CRAZY IDEA #8 — Stitched Real-Nahida Micro-F0 Transfer!
        f0_franken = build_franken_nahida_f0(cl["f0_clean"], cl["uv_clean"], st["f0_rel_st"], st["uv_tgt"], st["jumps"], blend=0.55)
        f0_fr_t = torch.from_numpy(f0_franken).view(1, 1, nf).to(dev)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = spec_net.sample_mel_norm(
                c_clean=cc_vit, f0=f0_fr_t, uv=uv_t, rms=rms_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        wp = wav_dir / f"09_crazy_franken_nahida_f0_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("09_crazy_franken_nahida_f0", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "Viterbi Franken-Kotoba + Real Nahida local micro-F0 curves grafted!")

    del spec_net
    free_gpu()

    # =========================================================================
    # Model Pass C: `massive_base_95spk` for Negative-Prompt Anti-Male CFG (`+Nahida - Neuvillette`) & Mad-Scientist Combo!
    # =========================================================================
    print("=== Pass C: Running Negative-Prompt Anti-Male CFG (-Neuvillette) & Mad-Scientist Combo ===", flush=True)
    base_net, _ = _load_vib_vc(ck["v4"] / "massive_base_95spk.pt", dev)

    for cl in src_clips:
        key = f"{cl['spk']}_utt{cl['utt']:02d}"
        nf = cl["nf"]
        st = stitch_results[key]
        f0_t = torch.from_numpy(cl["f0_clean"]).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(cl["uv_clean"]).view(1, 1, nf).to(dev)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc_raw, _ = base_net.purify_content(cl["c_t"].to(dev))
            cc_vit, _ = base_net.purify_content(st["c_viterbi"].to(dev))
            cc_p1, _ = base_net.purify_content(pass1_c_map[key].to(dev))

        # 05: CRAZY IDEA #4 — Negative-Prompt Anti-Male CFG (`+Nahida - 0.55 * Neuvillette`) on RAW Kotoba!
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = sample_negative_prompt_cfg(
                base_net, c_clean_pos=cc_raw, c_clean_neg=cc_raw,
                f0=f0_t, uv=uv_t, pos_speaker_id=sid_nahida, neg_speaker_id=sid_neuv,
                ref_mel_pos=ref_nahida, ref_mel_neg=None,
                steps=16, cfg_scale=1.6, neg_scale=0.55, seed=42,
            )
        wp = wav_dir / f"05_crazy_neg_prompt_cfg_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("05_crazy_neg_prompt_cfg", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "Raw Kotoba + Negative Prompt CFG: +Nahida - 0.55*Neuvillette")

        # 08: CRAZY IDEA #7 — Mad-Scientist Combo (Viterbi Franken early + 2-Pass detail late + Anti-Male Neg-CFG!)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_n = sample_coarse_to_fine_swap(
                base_net, c_clean_coarse=cc_vit, c_clean_fine=cc_p1,
                f0=f0_t, uv=uv_t, speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                swap_t=0.52, steps=16, cfg_scale=1.6,
                neg_speaker_id=sid_neuv, neg_scale=0.35, seed=42,
            )
        wp = wav_dir / f"08_crazy_franken_negcfg_mix_{key}.wav"
        w = _vocode(mel_n, wp)
        _add("08_crazy_franken_negcfg_mix", cl, wp, (time.perf_counter() - t0) / max(len(w) / SR, 1e-3), "Combo: Viterbi Franken (t<0.52) + 2-Pass (t>=0.52) - 0.35*Neuvillette")

    del base_net, vocoder
    free_gpu()

    # =========================================================================
    # Step 3: 4-Judge Quantitative Evaluation
    # =========================================================================
    print(f"=== Running 4-Judge Evaluation on {len(records)} synthesized clips ===", flush=True)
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
        if (i + 1) % 10 == 0 or (i + 1) == len(records):
            print(f"  Scored {i + 1} / {len(records)}", flush=True)
    judges.unload_gpu_judges()
    free_gpu()

    # Save JSON + Markdown Summary
    (OUT_DIR / "results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    stitch_stats_json = {k: v["stats"] for k, v in stitch_results.items()}
    (OUT_DIR / "stitch_stats.json").write_text(json.dumps(stitch_stats_json, indent=2), encoding="utf-8")

    # Aggregate & print table
    systems = sorted({r["system"] for r in records})
    lines = [
        "# Crazy Ideas Lab — Local RTX 4070 SUPER Results (Zero Training!)",
        "",
        "All systems tested on **identical clean lung-air sculpted F0** (except `09_crazy_franken_nahida_f0` which grafts real Nahida micro-F0 curves).",
        "",
        "## Overall (34j_2026 + 34j_2023 -> Nahida)",
        "",
        "| System | Sim Tgt (↑) | Sim Src (↓) | Anti-Male Margin (↑) | CER % (↓) | flat 1-4k (↓) | 2026 Tgt / Margin / CER | 2023 Tgt / Margin / CER |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    agg_rows: list[dict[str, Any]] = []
    for sys_n in systems:
        sub = [r for r in records if r["system"] == sys_n]
        s26 = [r for r in sub if r["src_speaker"] == "34j_2026"]
        s23 = [r for r in sub if r["src_speaker"] == "34j_2023"]
        def _avg(grp: list[dict[str, Any]], k: str) -> float:
            vs = [float(x["metrics"].get(k, float("nan"))) for x in grp]
            vs = [v for v in vs if math.isfinite(v)]
            return float(np.mean(vs)) if vs else float("nan")

        avg_tgt = _avg(sub, "sim_tgt")
        avg_src = _avg(sub, "sim_src")
        avg_m = _avg(sub, "anti_male_margin")
        avg_cer = _avg(sub, "cer") * 100.0
        avg_flat = _avg(sub, "flat_1_4k")
        t26, m26, c26 = _avg(s26, "sim_tgt"), _avg(s26, "anti_male_margin"), _avg(s26, "cer") * 100.0
        t23, m23, c23 = _avg(s23, "sim_tgt"), _avg(s23, "anti_male_margin"), _avg(s23, "cer") * 100.0
        lines.append(
            f"| `{sys_n}` | **{avg_tgt:.3f}** | {avg_src:.3f} | **{avg_m:+.3f}** | **{avg_cer:.1f}%** | {avg_flat:.3f} | "
            f"{t26:.3f} / {m26:+.3f} / {c26:.1f}% | {t23:.3f} / {m23:+.3f} / {c23:.1f}% |"
        )
        agg_rows.append({"system": sys_n, "sim_tgt": avg_tgt, "sim_src": avg_src, "margin": avg_m, "cer": avg_cer})

    lines += ["", "## Franken-Nahida Viterbi Stitch Statistics", ""]
    for k, st_d in stitch_stats_json.items():
        lines.append(f"- `{k}`: {st_d}")
    (OUT_DIR / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    # =========================================================================
    # Step 4: Diagnostic Plots (Trade-off Scatter + Viterbi Splice Timeline!)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=140)
    ax = axes[0]
    for r in agg_rows:
        is_base = r["system"].startswith("00_") or r["system"].startswith("01_")
        col = "#94a3b8" if is_base else "#38bdf8"
        mk = "s" if is_base else "o"
        ax.scatter(r["cer"], r["margin"], s=110, c=col, marker=mk, edgecolors="#0f172a", zorder=4)
        ax.annotate(
            r["system"].replace("_crazy_", "_").replace("_base_", "_"),
            (r["cer"], r["margin"]),
            textcoords="offset points", xytext=(6, 4), fontsize=8.5,
        )
    ax.set_xlabel("Whisper CER % (lower = crisper Japanese pronunciation)")
    ax.set_ylabel("Anti-Male Margin = Sim(Nahida) − Sim(Source) (higher = more female)")
    ax.set_title("Crazy Ideas Lab: Anti-Male Femininity vs Pronunciation Clarity")
    ax.grid(True, alpha=0.3)

    # Plot 2: Franken-Nahida Viterbi Splice Map on 34j_2026_utt01!
    ax2 = axes[1]
    sr0 = stitch_results["34j_2026_utt01"]
    t_ax = np.arange(len(sr0["clip_ids"])) * BIGVGAN_HOP / SR
    ax2.scatter(t_ax, sr0["clip_ids"], c=sr0["clip_ids"] % 20, cmap="tab20", s=10, alpha=0.9)
    jump_t = t_ax[sr0["jumps"]]
    for jt in jump_t[::2]:
        ax2.axvline(jt, color="#f43f5e", alpha=0.14, lw=0.7)
    ax2.set_xlabel("Time (s) — 34j_2026 utt01")
    ax2.set_ylabel("Retrieved Real Nahida Studio Clip ID (0..219)")
    st0 = sr0["stats"]
    ax2.set_title(
        f"Neural UTAU Splice Map (Phon={st0['phon_exact_pct']}%, Triphone={st0['triphone_exact_pct']}%, "
        f"Avg Chunk={st0['mean_chunk_ms']}ms, {st0['unique_nahida_clips']} Nahida clips)"
    )
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "crazy_ideas_overview.png")
    plt.close(fig)
    print(f"=== Saved plot -> {OUT_DIR / 'crazy_ideas_overview.png'} ===", flush=True)


if __name__ == "__main__":
    main()
