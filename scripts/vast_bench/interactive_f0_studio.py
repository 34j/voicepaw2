"""Interactive Local CUDA F0 Sculptor & Anti-Male Encoder Studio (port 8772).

Runs on local RTX 4070 SUPER inside `nix develop`:
  - Tab 1: Interactive Manual F0 Sculptor (live sliders + click/drag pitch anchor curve +
           instant Pure Sine F0 audio + <1s GPU voice synthesis + saved manual takes!)
  - Tab 2: Controlled Anti-Male Encoder Showdown (Fixed Clean F0 — ZERO broken pitch generator)
  - Tab 3: 7 Simple Mathematical F0 Method Trials (Voice + Pure Sine F0 + F0 curve plot)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchfcpe
from huggingface_hub import snapshot_download

from voicepaw2.vocoder import BIGVGAN_HOP, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .analyze_speaking_style_and_pitch import synthesize_f0_sine
from .common import DEFAULT_HF_REPO, SR, free_gpu, hf_token, resample_audio
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc
from .exp_v5 import _load_discrete_vc, preprocess_user_wav
from .exp_v6 import (
    BREATH_ID,
    PHONEME_VOCAB,
    load_ephon_with_optional_lora,
    load_phon_vc,
    mute_breath_in_simplex,
)
from .f0_simple_methods import (
    SIMPLE_F0_PRESETS,
    TARGET_F0_DEFAULTS,
    compute_lung_air_depletion,
    extract_mora_nuclei,
    transform_f0_simple,
)
from .crazy_ideas_lab import (
    OUT_DIR as CRAZY_DIR,
    FrankenTargetRetriever,
    build_or_load_target_bank,
    sample_coarse_to_fine_swap,
    sample_negative_prompt_cfg,
    sample_sdedit_mel,
)
from .local_encoder_and_f0_lab import load_target_ref_mels, pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0, extract_rms_db

LAB_DIR = Path("/home/z/voicepaw2/bench_results/exp_v6_local_lab")
EXP_V6_GAL_DIR = Path("/home/z/voicepaw2/bench_results/exp_v6/gallery")
PARALLEL_GT_DIR = Path("/home/z/voicepaw2/bench_results/parallel_nahida_gt")
SAVED_TAKES_DIR = LAB_DIR / "manual_takes"


def wav_to_bytes(wav: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav, -0.99, 0.99).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class LocalStudioEngine:
    """Thread-safe GPU synthesis engine keeping ~1.6 GB VRAM resident on RTX 4070 SUPER."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Studio] Initializing on {self.dev} ({torch.cuda.get_device_name(0) if self.dev.type == 'cuda' else 'CPU'})...", flush=True)
        self.ck = pull_local_models()
        self.mel_ext = BigVGANMelSpectrogram().to(self.dev).eval()
        self.vocoder = BigVGANv2Vocoder(use_pretrained=True).eval()
        # Pre-load vocoder & phon_net onto CPU RAM so idle VRAM stays ~0.1 GiB and peak stays <1.3 GiB!
        self.vocoder.load(torch.device("cpu"))
        self.phon_net, self.phon_meta, phon_extra = load_phon_vc(self.ck["v6"] / "phon_fsq4_base", torch.device("cpu"))
        self.phon_net = self.phon_net.to(dtype=torch.bfloat16)
        self.mel_mean = phon_extra["mel_mean"].float().to(self.dev)
        self.mel_std = phon_extra["mel_std"].float().to(self.dev)
        self.spk_name_to_id: dict[str, int] = self.phon_meta["spk_name_to_id"]
        self.ref_mel, _, self.ref_single_wav = load_target_ref_mels(self.mel_ext, self.mel_mean, self.mel_std, self.dev)
        self.ref_mel = {k: v.cpu() for k, v in self.ref_mel.items()}
        # Load 8 diverse real studio target reference samples per speaker (for rich listening + selectable mel prompts!)
        self.target_ref_bank: dict[str, list[dict[str, Any]]] = {}
        bench_root = Path("/home/z/voicepaw2/data/bench_local/wavs")
        for tgt in ("Nahida", "Furina", "Klee"):
            tdir = bench_root / tgt
            entries: list[dict[str, Any]] = []
            if tdir.exists():
                cands = []
                for p in sorted(tdir.glob("*.wav")):
                    info = sf.info(p)
                    if 2.4 <= info.duration <= 8.0:
                        cands.append((p, float(info.duration)))
                # Pick 8 well-spaced clips across varied durations (short, medium, long!)
                cands.sort(key=lambda x: x[1])
                if len(cands) > 8:
                    idxs = np.linspace(0, len(cands) - 1, 8).round().astype(int)
                    picked = [cands[i] for i in idxs]
                else:
                    picked = cands[:8]
                for k_i, (p, dur_s) in enumerate(picked):
                    wr, sr_r = sf.read(p, dtype="float32")
                    if wr.ndim > 1:
                        wr = wr.mean(axis=1)
                    w24 = resample_audio(wr, sr_r, SR) if sr_r != SR else wr.astype(np.float32)
                    with torch.no_grad():
                        m = self.mel_ext(torch.from_numpy(w24).float().unsqueeze(0).to(self.dev))[0]
                        m_norm = ((m[:, : min(m.shape[-1], 320)] - self.mel_mean) / self.mel_std).unsqueeze(0).cpu()
                    entries.append({
                        "idx": k_i, "name": p.name, "path": str(p),
                        "dur_s": round(dur_s, 2), "mel_norm": m_norm,
                    })
            self.target_ref_bank[tgt] = entries

        # Lazy cache for legacy encoders & Franken target bank (keeps idle VRAM <2 GB)
        self._legacy_key: str | None = None
        self._legacy_net: torch.nn.Module | None = None
        self._franken_tgt: str | None = None
        self._franken_ret: FrankenTargetRetriever | None = None
        self._franken_cache: dict[tuple[str, str], dict[str, Any]] = {}

        # Pre-extract source clips once (34j_2026 1..5, 34j_2023 1..3, Neuvillette, Dainsleif)
        self.clips: dict[str, dict[str, Any]] = {}
        self._prepare_clips()
        self.mel_ext.to("cpu")
        free_gpu()
        SAVED_TAKES_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[Studio] Ready! {len(self.clips)} source clips pre-extracted (idle VRAM offloaded to CPU).", flush=True)

    def _prepare_clips(self) -> None:
        tok = hf_token()
        fcpe = torchfcpe.spawn_bundled_infer_model(device=str(self.dev))
        kotoba = BatchedKotobaExtractor(device=self.dev)
        e_zs, _ = load_ephon_with_optional_lora(self.ck["v6"] / "ephon_46cls", self.dev, None)
        e_26, _ = load_ephon_with_optional_lora(self.ck["v6"] / "ephon_46cls", self.dev, self.ck["v6"] / "lora_34j_2026")
        e_23, _ = load_ephon_with_optional_lora(self.ck["v6"] / "ephon_46cls", self.dev, self.ck["v6"] / "lora_34j_2023")
        e_jn, _ = load_ephon_with_optional_lora(self.ck["v6"] / "ephon_46cls", self.dev, self.ck["v6"] / "lora_34j_joint")

        prompts: dict[int, str] = {}
        for idx, ln in enumerate(Path("/home/z/voicepaw2/data/jvs_parallel100_prompts.txt").read_text(encoding="utf-8").splitlines(), start=1):
            prompts[idx] = ln.split(":", 1)[1].strip() if ":" in ln else ln.strip()

        u26_dir = Path("/home/z/voicepaw2/data/jvs_34j_2026")
        dl23 = Path(snapshot_download("437aewuh/jvs-34j-2023", repo_type="dataset", allow_patterns=["1.wav", "2.wav", "3.wav"], token=tok))

        plan: list[tuple[str, str, Path, str, Any, bool]] = []
        for u in (1, 2, 3, 4, 5):
            if (u26_dir / f"{u}.wav").exists():
                plan.append((f"34j_2026_utt{u:02d}", f"34j_2026 (Womanly) — utt{u:02d}", u26_dir / f"{u}.wav", prompts.get(u, ""), e_26, True))
        for u in (1, 2, 3):
            if (dl23 / f"{u}.wav").exists():
                plan.append((f"34j_2023_utt{u:02d}", f"34j_2023 (Low Voice) — utt{u:02d}", dl23 / f"{u}.wav", prompts.get(u, ""), e_23, True))
        for spk in ("Neuvillette", "Dainsleif"):
            sdir = Path("/home/z/voicepaw2/data/bench_local/wavs") / spk
            if sdir.exists():
                ws = sorted(sdir.glob("*.wav"))
                if ws:
                    plan.append((f"genshin_{spk.lower()}", f"Genshin {spk} (Deep Male)", ws[0], f"Genshin {spk} sample", e_zs, False))

        for cid, label, wp, txt, e_self, is_user in plan:
            wr, sr_r = sf.read(wp, dtype="float32")
            if is_user:
                w = preprocess_user_wav(wr, sr_r)
            else:
                if wr.ndim > 1:
                    wr = wr.mean(axis=1)
                w = resample_audio(wr, sr_r, SR) if sr_r != SR else wr.astype(np.float32)
            nf = max(4, len(w) // BIGVGAN_HOP)
            c_raw = kotoba.extract_batch([w], batch_size=1)[0]
            c_t = norm_kotoba(c_raw, nf).unsqueeze(0).to(self.dev)
            with torch.no_grad():
                f0 = extract_fcpe_f0(fcpe, w, nf, self.dev)
                uv = (f0 > 45.0).astype(np.float32)
                rms_db = extract_rms_db(w, nf)
                p_zs = e_zs.predict_simplex(c_t, tau=0.5, top_k=4).cpu()
                p_self = e_self.predict_simplex(c_t, tau=0.5, top_k=4).cpu()
                p_jn = e_jn.predict_simplex(c_t, tau=0.5, top_k=4).cpu() if is_user else p_zs

            ids = p_self[0].argmax(dim=0).numpy()
            morae = extract_mora_nuclei(f0, uv, ids)
            # Compact phoneme runs for canvas ribbon
            runs = []
            i = 0
            while i < nf:
                j = i
                while j < nf and ids[j] == ids[i]:
                    j += 1
                runs.append({
                    "tok": PHONEME_VOCAB[int(ids[i])],
                    "t0": round(float(i * BIGVGAN_HOP / SR), 3),
                    "t1": round(float(j * BIGVGAN_HOP / SR), 3),
                })
                i = j

            self.clips[cid] = {
                "id": cid, "label": label, "text": txt, "wav": w, "nf": nf,
                "dur_s": round(float(nf * BIGVGAN_HOP / SR), 3),
                "c_t": c_t.cpu(), "f0": f0, "uv": uv, "rms_db": rms_db,
                "p_zs": p_zs, "p_self": p_self, "p_jn": p_jn,
                "ids": ids, "morae": morae, "runs": runs,
                "src_med_hz": round(float(np.median(f0[uv > 0.5])) if (uv > 0.5).any() else 130.0, 1),
            }

        del fcpe, kotoba, e_zs, e_26, e_23, e_jn
        free_gpu()

    def _get_franken_retriever(self, tgt: str) -> FrankenTargetRetriever:
        if self._franken_tgt == tgt and self._franken_ret is not None:
            return self._franken_ret
        self._franken_ret = None
        free_gpu()
        bank = build_or_load_target_bank(tgt, self.dev, self.ck["v6"] / "ephon_46cls", self.mel_mean, self.mel_std, max_clips=220)
        self._franken_ret = FrankenTargetRetriever(bank, self.dev)
        self._franken_tgt = tgt
        return self._franken_ret

    def _get_franken_stitch(self, clip_id: str, tgt: str) -> dict[str, Any]:
        ck = (clip_id, tgt)
        if ck in self._franken_cache:
            return self._franken_cache[ck]
        cl = self.clips[clip_id]
        # Temporarily unload legacy net before loading 1.6 GB target bank so VRAM stays <2.5 GB!
        self._legacy_net = None
        self._legacy_key = None
        free_gpu()
        ret = self._get_franken_retriever(tgt)
        # Pre-stitch ALL loaded clips for this target in one shot (~0.6s total!) then free the 1.6 GB bank!
        for cid_i, cl_i in self.clips.items():
            if (cid_i, tgt) in self._franken_cache:
                continue
            res = ret.retrieve(cl_i["c_t"], cl_i["p_self"], top_k=8, viterbi_candidates=48, cont_bonus=0.42)
            self._franken_cache[(cid_i, tgt)] = {
                "c_knn": res["c_knn"].cpu(),
                "c_viterbi": res["c_viterbi"].cpu(),
                "mel_viterbi": res["mel_viterbi"].cpu(),
                "stats": res["stats"],
            }
        self._franken_ret = None
        self._franken_tgt = None
        free_gpu()
        return self._franken_cache[ck]

    def _get_legacy_net(self, enc: str, tgt: str) -> torch.nn.Module:
        key = f"{enc}:{tgt}"
        if self._legacy_key == key and self._legacy_net is not None:
            return self._legacy_net
        self._legacy_net = None
        free_gpu()
        cpu = torch.device("cpu")
        if enc in ("expv4_cont_specialist", "crazy_franken_kotoba_knn", "crazy_viterbi_utau_kotoba", "crazy_franken_mel_sdedit", "crazy_coarse_to_fine_ode") and tgt in ("Nahida", "Furina"):
            p = self.ck["v4"] / f"{tgt.lower()}_specialist_168m.pt"
            net, _ = _load_vib_vc(p, cpu)
        elif enc in ("expv4_cont_base", "crazy_neg_prompt_cfg"):
            net, _ = _load_vib_vc(self.ck["v4"] / "massive_base_95spk.pt", cpu)
        elif enc == "expv5_fsq1000_base":
            net, _ = _load_discrete_vc(self.ck["v5"] / "fsq1000_25hz_base.pt", cpu)
        else:
            net, _ = _load_vib_vc(self.ck["v4"] / "massive_base_95spk.pt", cpu)
        net = net.eval().to(dtype=torch.bfloat16)
        self._legacy_key = key
        self._legacy_net = net
        return net

    def compute_f0_and_telemetry(self, clip_id: str, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cl = self.clips[clip_id]
        method = str(params.get("method", "lung_air_cumulative"))
        lung_reset = str(params.get("lung_reset_mode", "breath_only"))
        energy_exp = float(params.get("energy_exp", 1.0))
        leaky = float(params.get("leaky_refill", 0.0))
        if method == "subglottal_leaky_tank" and leaky <= 0.0:
            leaky = 0.85
        tgt_med = float(params.get("target_med_hz", 276.0))
        f0_out = transform_f0_simple(
            cl["f0"], cl["uv"], cl["ids"],
            rms_db=cl["rms_db"],
            method=method,
            target_med_hz=tgt_med,
            shift_st=float(params.get("shift_st", 13.0)),
            swing_scale=float(params.get("swing_scale", 0.70)),
            decl_undo_st_s=float(params.get("decl_undo_st_s", 2.5)),
            tail_lift_st=float(params.get("tail_lift_st", 1.2)),
            tail_ms=float(params.get("tail_ms", 220.0)),
            smooth_ms=float(params.get("smooth_ms", 14.0)),
            floor_hz=float(params.get("floor_hz", 200.0)),
            ceil_hz=float(params.get("ceil_hz", 365.0)),
            use_soft_clamp=bool(params.get("use_soft_clamp", True)),
            mora_hl_step_st=float(params.get("mora_hl_step_st", 3.8)),
            mora_decl_st_s=float(params.get("mora_decl_st_s", -2.0)),
            hybrid_mora_weight=float(params.get("hybrid_mora_weight", 0.55)),
            lung_reset_mode=lung_reset,
            air_lift_st=float(params.get("air_lift_st", 3.5)),
            air_knee=float(params.get("air_knee", 0.25)),
            air_power=float(params.get("air_power", 2.2)),
            energy_sag_st_db=float(params.get("energy_sag_st_db", 0.14)),
            sag_power=float(params.get("sag_power", 1.5)),
            energy_exp=energy_exp,
            leaky_refill=leaky,
            auto_decorr_ratio=float(params.get("auto_decorr_ratio", 0.80)),
            preserve_cf0=bool(params.get("preserve_cf0", True)),
            anchor_deltas_st=params.get("anchors"),
        )
        uv_eff = np.where(cl["ids"] == BREATH_ID, 0.0, cl["uv"]).astype(np.float32)
        u_air, sag_db = compute_lung_air_depletion(
            cl["rms_db"], uv_eff, cl["ids"],
            reset_mode=lung_reset, energy_exp=energy_exp,
            leaky_refill=leaky if method == "subglottal_leaky_tank" else 0.0,
        )
        # Exact net pitch adjustment (semitones) caused by EVERYTHING OTHER THAN target median shift!
        v = (cl["f0"] > 45.0) & (f0_out > 45.0)
        delta_non_med = np.full_like(f0_out, np.nan, dtype=np.float32)
        if v.any():
            src_med = float(np.median(cl["f0"][v]))
            f0_med_only = cl["f0"] * (tgt_med / max(src_med, 1.0))
            delta_non_med[v] = (12.0 * np.log2(np.maximum(f0_out[v], 1.0) / np.maximum(f0_med_only[v], 1.0))).astype(np.float32)
        return f0_out, uv_eff, u_air, sag_db, delta_non_med, cl["rms_db"]

    def compute_f0(self, clip_id: str, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        f0_out, uv_eff, _, _, _, _ = self.compute_f0_and_telemetry(clip_id, params)
        return f0_out, uv_eff

    def synthesize_sine(self, clip_id: str, params: dict[str, Any]) -> bytes:
        f0_out, uv_eff = self.compute_f0(clip_id, params)
        tempo = float(params.get("tempo_scale", 1.0))
        if abs(tempo - 1.0) > 0.01:
            new_n = max(8, int(round(len(f0_out) / tempo)))
            grid = np.linspace(0, len(f0_out) - 1, new_n)
            f0_out = np.where(np.interp(grid, np.arange(len(uv_eff)), uv_eff) >= 0.5, np.interp(grid, np.arange(len(f0_out)), f0_out), 0.0).astype(np.float32)
        return wav_to_bytes(synthesize_f0_sine(f0_out))

    def synthesize_voice(self, clip_id: str, params: dict[str, Any]) -> tuple[bytes, float]:
        cl = self.clips[clip_id]
        tgt = str(params.get("target", "Nahida"))
        enc = str(params.get("encoder", "expv6_pure_phon_lora"))
        mute_br = bool(params.get("mute_breath", False))
        tempo = float(params.get("tempo_scale", 1.0))
        steps = int(params.get("steps", 16))
        ref_idx = params.get("ref_idx", None)
        ref_mel_u = self.ref_mel[tgt].to(self.dev)
        if ref_idx is not None and tgt in self.target_ref_bank:
            bank = self.target_ref_bank[tgt]
            ri = int(ref_idx)
            if 0 <= ri < len(bank):
                ref_mel_u = bank[ri]["mel_norm"].to(self.dev)
        f0_out, uv_eff = self.compute_f0(clip_id, params)

        with self.lock:
            t0 = time.perf_counter()
            if enc.startswith("expv6_"):
                p_sel = cl["p_zs"] if "zeroshot" in enc else (cl["p_jn"] if "joint" in enc else cl["p_self"])
                p_u = p_sel.to(self.dev)
                if mute_br:
                    p_u = mute_breath_in_simplex(p_u)
                c_u = cl["c_t"].to(self.dev) if "fsq4" in enc else None
                f0_u, uv_u = f0_out, uv_eff
                if abs(tempo - 1.0) > 0.01:
                    new_n = max(8, int(round(p_u.shape[-1] / tempo)))
                    p_u = F.interpolate(p_u.float(), size=new_n, mode="linear", align_corners=False)
                    if c_u is not None:
                        c_u = F.interpolate(c_u.float(), size=new_n, mode="linear", align_corners=False)
                    grid = np.linspace(0, len(f0_u) - 1, new_n)
                    uv_u = (np.interp(grid, np.arange(len(uv_u)), uv_u) >= 0.5).astype(np.float32)
                    f0_u = np.where(uv_u > 0.5, np.interp(grid, np.arange(len(f0_u)), f0_u), 0.0).astype(np.float32)
                nf = p_u.shape[-1]
                f0_t = torch.from_numpy(f0_u).view(1, 1, nf).to(self.dev)
                uv_t = torch.from_numpy(uv_u).view(1, 1, nf).to(self.dev)
                sid = torch.tensor([int(self.spk_name_to_id[tgt])], device=self.dev, dtype=torch.long)
                try:
                    self.phon_net.to(self.dev)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
                        cc, _ = self.phon_net.encode_phonemes(p_u, c_u)
                        mel_n = self.phon_net.sample_mel_norm(
                            c_clean=cc, f0=f0_t, uv=uv_t, rms=torch.zeros_like(uv_t),
                            speaker_id=sid, ref_mel_norm=ref_mel_u,
                            steps=steps, cfg_scale=1.6, drop_rms_infer=True, seed=42,
                        )
                finally:
                    self.phon_net.to("cpu")
                    free_gpu()
            elif enc.startswith("crazy_"):
                st = self._get_franken_stitch(clip_id, tgt) if ("franken" in enc or "viterbi" in enc or "coarse" in enc) else None
                net = self._get_legacy_net(enc, tgt)
                c_raw_u = cl["c_t"].to(self.dev)
                f0_u, uv_u = f0_out, uv_eff
                def _stretch(ten: torch.Tensor) -> torch.Tensor:
                    if abs(tempo - 1.0) > 0.01:
                        new_n = max(8, int(round(ten.shape[-1] / tempo)))
                        return F.interpolate(ten.float(), size=new_n, mode="linear", align_corners=False)
                    return ten
                c_raw_u = _stretch(c_raw_u)
                if abs(tempo - 1.0) > 0.01:
                    new_n = c_raw_u.shape[-1]
                    grid = np.linspace(0, len(f0_u) - 1, new_n)
                    uv_u = (np.interp(grid, np.arange(len(uv_u)), uv_u) >= 0.5).astype(np.float32)
                    f0_u = np.where(uv_u > 0.5, np.interp(grid, np.arange(len(f0_u)), f0_u), 0.0).astype(np.float32)
                nf = c_raw_u.shape[-1]
                f0_t = torch.from_numpy(f0_u).view(1, 1, nf).to(self.dev)
                uv_t = torch.from_numpy(uv_u).view(1, 1, nf).to(self.dev)
                sid = torch.tensor([int(self.spk_name_to_id[tgt])], device=self.dev, dtype=torch.long)
                try:
                    net.to(self.dev)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
                        if enc == "crazy_franken_kotoba_knn":
                            cc, _ = net.purify_content(_stretch(st["c_knn"].to(self.dev)))
                            mel_n = net.sample_mel_norm(c_clean=cc, f0=f0_t, uv=uv_t, rms=torch.zeros_like(uv_t), speaker_id=sid, ref_mel_norm=ref_mel_u, steps=steps, cfg_scale=1.6, drop_rms_infer=True, seed=42)
                        elif enc == "crazy_viterbi_utau_kotoba":
                            cc, _ = net.purify_content(_stretch(st["c_viterbi"].to(self.dev)))
                            mel_n = net.sample_mel_norm(c_clean=cc, f0=f0_t, uv=uv_t, rms=torch.zeros_like(uv_t), speaker_id=sid, ref_mel_norm=ref_mel_u, steps=steps, cfg_scale=1.6, drop_rms_infer=True, seed=42)
                        elif enc == "crazy_franken_mel_sdedit":
                            cc, _ = net.purify_content(_stretch(st["c_viterbi"].to(self.dev)))
                            m_init = _stretch(st["mel_viterbi"].to(self.dev))
                            mel_n = sample_sdedit_mel(net, mel_init_norm=m_init, c_clean=cc, f0=f0_t, uv=uv_t, speaker_id=sid, ref_mel_norm=ref_mel_u, t_start=0.40, steps=steps, cfg_scale=1.6, seed=42)
                        elif enc == "crazy_coarse_to_fine_ode":
                            cc_c, _ = net.purify_content(_stretch(st["c_knn"].to(self.dev)))
                            cc_f, _ = net.purify_content(c_raw_u)
                            mel_n = sample_coarse_to_fine_swap(net, c_clean_coarse=cc_c, c_clean_fine=cc_f, f0=f0_t, uv=uv_t, speaker_id=sid, ref_mel_norm=ref_mel_u, swap_t=0.50, steps=steps, cfg_scale=1.6, seed=42)
                        elif enc == "crazy_neg_prompt_cfg":
                            cc, _ = net.purify_content(c_raw_u)
                            sid_neg = torch.tensor([int(self.spk_name_to_id["Neuvillette"])], device=self.dev, dtype=torch.long)
                            mel_n = sample_negative_prompt_cfg(net, c_clean_pos=cc, c_clean_neg=cc, f0=f0_t, uv=uv_t, pos_speaker_id=sid, neg_speaker_id=sid_neg, ref_mel_pos=ref_mel_u, ref_mel_neg=None, steps=steps, cfg_scale=1.6, neg_scale=0.55, seed=42)
                finally:
                    net.to("cpu")
                    free_gpu()
            else:
                net = self._get_legacy_net(enc, tgt)
                c_u = cl["c_t"].to(self.dev)
                f0_u, uv_u = f0_out, uv_eff
                if abs(tempo - 1.0) > 0.01:
                    new_n = max(8, int(round(c_u.shape[-1] / tempo)))
                    c_u = F.interpolate(c_u.float(), size=new_n, mode="linear", align_corners=False)
                    grid = np.linspace(0, len(f0_u) - 1, new_n)
                    uv_u = (np.interp(grid, np.arange(len(uv_u)), uv_u) >= 0.5).astype(np.float32)
                    f0_u = np.where(uv_u > 0.5, np.interp(grid, np.arange(len(f0_u)), f0_u), 0.0).astype(np.float32)
                nf = c_u.shape[-1]
                f0_t = torch.from_numpy(f0_u).view(1, 1, nf).to(self.dev)
                uv_t = torch.from_numpy(uv_u).view(1, 1, nf).to(self.dev)
                sid = torch.tensor([int(self.spk_name_to_id[tgt])], device=self.dev, dtype=torch.long)
                try:
                    net.to(self.dev)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
                        cc, _ = net.purify_content(c_u)
                        mel_n = net.sample_mel_norm(
                            c_clean=cc, f0=f0_t, uv=uv_t, rms=torch.zeros_like(uv_t),
                            speaker_id=sid, ref_mel_norm=ref_mel_u,
                            steps=steps, cfg_scale=1.6, drop_rms_infer=True, seed=42,
                        )
                finally:
                    net.to("cpu")
                    free_gpu()

            mel_hat = (mel_n.float() * self.mel_std + self.mel_mean).detach()
            del mel_n
            try:
                if self.vocoder._model is not None:
                    self.vocoder._model.to(self.dev)
                with torch.no_grad():
                    wav = self.vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
            finally:
                if self.vocoder._model is not None:
                    self.vocoder._model.to("cpu")
                del mel_hat
                free_gpu()
            dt = time.perf_counter() - t0
            return wav_to_bytes(wav), dt


STUDIO_HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>voicepaw2 — Interactive Local CUDA F0 Sculptor & Anti-Male Encoder Studio</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --txt:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#10b981; --warn:#f59e0b; }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--txt); margin: 0; padding: 18px 24px; line-height: 1.45; }
  h1 { margin: 0 0 6px; font-size: 20px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 14px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 10px; flex-wrap: wrap; }
  .tabbtn { background: var(--card); color: var(--txt); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .tabbtn.active { background: #0284c7; border-color: #38bdf8; }
  .panel { display: none; }
  .panel.active { display: block; }
  .row { display: flex; gap: 14px; flex-wrap: wrap; align-items: stretch; margin-bottom: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; flex: 1; min-width: 280px; }
  .ctrl-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(205px, 1fr)); gap: 10px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 3px; }
  select, input[type=range] { width: 100%; }
  select { background: #0f172a; color: var(--txt); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 13px; }
  .val { color: var(--accent); font-weight: 700; float: right; }
  button { background: #0284c7; color: #fff; border: none; border-radius: 8px; padding: 9px 14px; font-weight: 600; font-size: 13px; cursor: pointer; }
  button:hover { filter: brightness(1.12); }
  button.sec { background: #334155; }
  button.ok { background: #059669; }
  button.warn { background: #d97706; }
  canvas { width: 100%; background: #0b1120; border: 1px solid var(--border); border-radius: 8px; display: block; }
  #f0Canvas { height: 280px; cursor: crosshair; }
  #deltaCanvas, #energyCanvas { height: 155px; margin-top: 8px; }
  .sublbl { font-size: 11px; color: var(--muted); margin: 8px 0 3px; display: flex; justify-content: space-between; }
  audio { width: 100%; height: 36px; margin-top: 4px; }
  .status { font-size: 12px; color: #a7f3d0; margin-left: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th, td { border: 1px solid var(--border); padding: 8px; text-align: left; }
  th { background: #0f172a; color: var(--accent); }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 700; background: #0f172a; border: 1px solid var(--border); margin-right: 4px; }
  .take-item { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-top: 8px; }
  .chip-row { display: flex; gap: 5px; flex-wrap: wrap; margin: 6px 0; }
  .chip { background: #0f172a; color: #cbd5e1; border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 11px; cursor: pointer; font-weight: 600; }
  .chip.active { background: #059669; border-color: #34d399; color: #fff; }
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 12px; margin-top: 10px; }
  .fig-grid-wide { display: grid; grid-template-columns: 1fr; gap: 14px; margin-top: 10px; }
  .fig-card { background: #0b1120; border: 1px solid var(--border); border-radius: 9px; padding: 12px; }
  .fig-card h4 { margin: 0 0 6px; font-size: 13.5px; color: #38bdf8; }
  .fig-card .desc { font-size: 12px; color: #cbd5e1; margin-top: 8px; line-height: 1.5; }
  .fig-card svg { width: 100%; height: auto; display: block; border-radius: 6px; background: #0f172a; }
</style>
</head>
<body>
<h1>voicepaw2 — Interactive Local CUDA F0 Sculptor &amp; Anti-Male Encoder Studio</h1>
<div class="sub">Running locally on <b>RTX 4070 SUPER (CUDA via flake.nix)</b> · Pure Sine-Wave F0 (~50ms) · Full 176M U-ViT + BigVGAN-v2 (~0.8s)</div>

<div class="tabs">
  <button class="tabbtn active" onclick="showTab('studio', this)">1. Interactive Manual F0 Sculptor (GPU Live)</button>
  <button class="tabbtn" onclick="showTab('enc', this)">2. Anti-Male Encoder Showdown (Fixed Clean F0)</button>
  <button class="tabbtn" onclick="showTab('f0lab', this)">3. My 7 Simple F0 Trials (Voice + Pure Sine)</button>
  <button class="tabbtn" onclick="showTab('figs', this)">4. All Model &amp; F0 Figures (Cheat-Sheet)</button>
  <button class="tabbtn" onclick="showTab('crazy', this)">5. Crazy Ideas Lab (Franken-Nahida &amp; Wild ODEs!)</button>
  <button class="tabbtn" onclick="showTab('pgt', this)">6. Parallel Nahida GT Overfit &amp; Autopsy (27 Clips!)</button>
</div>

<!-- ================= TAB 1: INTERACTIVE MANUAL F0 SCULPTOR ================= -->
<div id="tab_studio" class="panel active">
  <div class="row">
    <div class="card" style="flex: 2;">
      <div class="ctrl-grid">
        <div>
          <label>Source Clip</label>
          <select id="clipSel" onchange="loadClip()"></select>
        </div>
        <div>
          <label>Target Voice</label>
          <select id="tgtSel" onchange="onTargetChange()">
            <option value="Nahida">Nahida (276 Hz)</option>
            <option value="Furina">Furina (265 Hz)</option>
            <option value="Klee">Klee (335 Hz)</option>
          </select>
        </div>
        <div>
          <label>Anti-Male Encoder (Reusable!)</label>
          <select id="encSel" onchange="renderActiveFigures()">
            <option value="expv6_pure_phon_lora">exp_v6 Pure-Phoneme + Source LoRA</option>
            <option value="expv6_phon_fsq4_lora">exp_v6 Phoneme + 4-bit FSQ + Source LoRA</option>
            <option value="crazy_coarse_to_fine_ode">★ CRAZY: eDiff-I Swap (Franken-Target t&lt;0.5 → Raw t≥0.5) [11.3% CER!]</option>
            <option value="crazy_franken_kotoba_knn">★ CRAZY: Franken-Target kNN (100% Real Target Kotoba, Phoneme Gated)</option>
            <option value="crazy_viterbi_utau_kotoba">★ CRAZY: Neural UTAU Viterbi Contiguous-Chunk Target Stitching</option>
            <option value="crazy_franken_mel_sdedit">★ CRAZY: Audio SDEdit (Real Stitched Target Mel welded at t0=0.40)</option>
            <option value="crazy_neg_prompt_cfg">★ CRAZY: Negative-Prompt Anti-Male CFG (+Target − 0.55×Neuvillette)</option>
            <option value="expv6_pure_phon_joint">exp_v6 Pure-Phoneme + Joint 2023+2026 LoRA</option>
            <option value="expv6_pure_phon_zeroshot">exp_v6 Pure-Phoneme Zero-Shot (No LoRA)</option>
            <option value="expv4_cont_specialist">exp_v4 Continuous VIB Specialist</option>
            <option value="expv5_fsq1000_base">exp_v5 Hard FSQ-1000 25Hz (Unsupervised)</option>
          </select>
        </div>
        <div>
          <label>F0 Method Preset (Energy / Lung-Air &amp; Simple)</label>
          <select id="presetSel" onchange="applyPreset()">
            <option value="lung_cum">★ Lung-Air Depletion (Nonlinear u^p, &lt;breath&gt;-Reset)</option>
            <option value="leaky_tank">★ Subglottal Leaky Lung Tank + Energy Sag</option>
            <option value="energy_sag">★ Instantaneous Energy-Sag Lift (dB^q)</option>
            <option value="auto_reg">★ Auto Energy+Air Decorrelation (Per-Clip Fit)</option>
            <option value="compress">Swing Compress 0.65x</option>
            <option value="meanstd">Log-F0 Median Match (swing 1.0x)</option>
            <option value="decl_undo_soft">Time-Based Declination Undo + Soft Clamp</option>
            <option value="const13">Pure +13 st Shift (100% original contour)</option>
            <option value="mora2">Pure 2-Level Binary Mora (L/H) Spline</option>
            <option value="hybrid">Hybrid 55% 2-Level Mora + DeclUndo</option>
            <option value="raw">No Method (Raw Source F0)</option>
          </select>
        </div>
      </div>
      <div id="clipText" style="margin-top:10px; font-size:13px; color:#fde68a;"></div>
    </div>

    <div class="card" style="flex: 1.25;">
      <label>Reference Source Audio</label>
      <audio id="srcAudio" controls></audio>
      <div style="display:flex; justify-content:space-between; align-items:center; margin-top:8px;">
        <label style="margin:0;">Real <span id="tgtRefLbl">Nahida</span> Studio Samples (8 clips — click to play!)</label>
        <label style="margin:0; font-size:11px; color:#a7f3d0;"><input id="c_useref" type="checkbox" checked> Use as mel prompt</label>
      </div>
      <div id="tgtRefChips" class="chip-row"></div>
      <audio id="tgtAudio" controls></audio>
    </div>
  </div>

  <!-- Live Active Encoder + Active F0 Method Visual Diagram Strip -->
  <div class="row" id="activeFigStrip" style="margin-bottom:14px;">
    <div class="fig-card" style="flex:1.85; min-width:520px;" id="activeEncFig"></div>
    <div class="fig-card" style="flex:1; min-width:320px;" id="activeF0Fig"></div>
  </div>

  <div class="card" style="margin-bottom:14px;">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
      <div><b>Interactive Pitch Canvas</b> <span style="font-size:12px; color:#94a3b8;">(Click to add anchor · Drag orange dots up/down to sculpt F0 in semitones · Right-click dot to remove)</span></div>
      <div style="display:flex; gap:6px; flex-wrap:wrap;">
        <button class="sec" onclick="autoPlaceAnchors()">Auto-Place Clause Anchors</button>
        <button class="sec" onclick="clearAnchors()">Reset Anchors</button>
      </div>
    </div>
    <div class="sublbl"><span><b>Subplot 1: Pitch Trajectory (Hz)</b> — Gray = Source · Green = Converted F0 · Shaded = Target p10–p90 · Blue = &lt;breath&gt;</span><span>Click/drag orange dots to sculpt</span></div>
    <canvas id="f0Canvas" width="1400" height="280"></canvas>
    <div class="sublbl"><span><b>Subplot 2: Accumulated Pitch Adjustment (Excluding Target Median Shift, in Semitones)</b> — Net ΔF0 from swing compression + lung-air/energy lift + soft clamp + manual anchors</span><span>0.0 st = pure median shift</span></div>
    <canvas id="deltaCanvas" width="1400" height="155"></canvas>
    <div class="sublbl"><span><b>Subplot 3: Energy &amp; Cumulative Used Lung Air</b> — Purple Fill = Used Lung Air (0–100%, resets on &lt;breath&gt;) · Cyan = Frame RMS (dBFS) · Yellow = Energy Sag (dB below active ref)</span><span>Aligned in time</span></div>
    <canvas id="energyCanvas" width="1400" height="155"></canvas>
    <div style="margin-top:12px;" class="ctrl-grid">
      <div><label>Target Median Hz <span class="val" id="v_med">276</span></label><input id="s_med" type="range" min="180" max="400" step="2" value="276" oninput="updateCurve()"></div>
      <div><label>Swing Scale <span class="val" id="v_swing">0.72</span></label><input id="s_swing" type="range" min="0.25" max="1.35" step="0.05" value="0.72" oninput="updateCurve()"></div>
      <div><label>Lung Reset Mode</label>
        <select id="s_lreset" onchange="updateCurve()">
          <option value="breath_only">Real &lt;breath&gt; Only (No reset on silent pause!)</option>
          <option value="every_pause">Every Pause (&gt;=150ms)</option>
          <option value="whole_clip">Whole Clip (Single Lungful)</option>
        </select>
      </div>
      <div><label>Lung Air Lift (st) <span class="val" id="v_alift">4.0</span></label><input id="s_alift" type="range" min="0.0" max="9.0" step="0.2" value="4.0" oninput="updateCurve()"></div>
      <div><label>Air Knee (full-lung flat %) <span class="val" id="v_aknee">0.25</span></label><input id="s_aknee" type="range" min="0.00" max="0.65" step="0.05" value="0.25" oninput="updateCurve()"></div>
      <div><label>Air Nonlinearity (p: u^p) <span class="val" id="v_apow">2.2</span></label><input id="s_apow" type="range" min="0.6" max="4.0" step="0.1" value="2.2" oninput="updateCurve()"></div>
      <div><label>Energy-Sag Lift (st/dB) <span class="val" id="v_esag">0.15</span></label><input id="s_esag" type="range" min="0.00" max="0.50" step="0.01" value="0.15" oninput="updateCurve()"></div>
      <div><label>Energy-Sag Nonlinearity (q) <span class="val" id="v_spow">1.5</span></label><input id="s_spow" type="range" min="0.8" max="2.8" step="0.1" value="1.5" oninput="updateCurve()"></div>
      <div><label>Air Burn Exp (RMS^γ) <span class="val" id="v_eexp">1.0</span></label><input id="s_eexp" type="range" min="0.5" max="2.5" step="0.1" value="1.0" oninput="updateCurve()"></div>
      <div><label>Leaky Tank Refill / Auto Ratio <span class="val" id="v_lref">0.85</span></label><input id="s_lref" type="range" min="0.20" max="1.40" step="0.05" value="0.85" oninput="updateCurve()"></div>
      <div><label>Time DeclUndo (st/s) <span class="val" id="v_decl">2.5</span></label><input id="s_decl" type="range" min="-2.0" max="6.0" step="0.2" value="2.5" oninput="updateCurve()"></div>
      <div><label>Clause-End Lift (st) <span class="val" id="v_tail">1.2</span></label><input id="s_tail" type="range" min="-4.0" max="7.0" step="0.2" value="1.2" oninput="updateCurve()"></div>
      <div><label>Micro-Smooth (ms) <span class="val" id="v_sm">12</span></label><input id="s_sm" type="range" min="0" max="45" step="2" value="12" oninput="updateCurve()"></div>
      <div><label>Mora L↔H Step (st) <span class="val" id="v_mstep">3.8</span></label><input id="s_mstep" type="range" min="1.0" max="6.5" step="0.2" value="3.8" oninput="updateCurve()"></div>
      <div><label>Tempo / Shift <span class="val" id="v_tempo">1.00</span></label><input id="s_tempo" type="range" min="0.85" max="1.25" step="0.02" value="1.00" oninput="updateCurve()"></div>
      <div><label>Options &amp; Overlays</label>
        <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:11px; margin-top:4px;">
          <label><input id="c_clamp" type="checkbox" checked onchange="updateCurve()"> Soft Clamp</label>
          <label><input id="c_cf0" type="checkbox" checked onchange="updateCurve()"> Keep CF0</label>
          <label><input id="c_mute" type="checkbox"> Mute &lt;breath&gt;</label>
        </div>
      </div>
    </div>

    <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:14px;">
      <button class="warn" onclick="playSine()">🔊 Synthesize Pure Sine F0 (~50ms)</button>
      <button class="ok" onclick="synthVoice()">✨ Synthesize Converted Voice on GPU (~0.8s)</button>
      <button class="sec" onclick="saveTake()">💾 Save Manual Snapshot</button>
      <span id="studioStatus" class="status"></span>
    </div>

    <div class="row" style="margin-top:12px; margin-bottom:0;">
      <div style="flex:1;"><label>Live Pure Sine-Wave F0 Preview</label><audio id="sineOut" controls></audio></div>
      <div style="flex:1;"><label>Live Synthesized Voice Output</label><audio id="voiceOut" controls></audio></div>
    </div>
  </div>

  <div class="card">
    <b>Saved Manual Sculpted Snapshots</b>
    <div id="savedTakes"></div>
  </div>
</div>

<!-- ================= TAB 2: CONTROLLED ENCODER SHOWDOWN ================= -->
<div id="tab_enc" class="panel">
  <div class="card" style="margin-bottom:14px;">
    <b>Controlled Anti-Male Encoder Strategy Comparison (100% IDENTICAL Clean F0 — ZERO Broken Pitch Generator!)</b>
    <div class="sub" style="margin-bottom:0;">Every encoder receives the exact same clean mathematical F0 (`Declination Undo + Tail Lift + Soft Clamp`) so you can isolate purely how well each encoder erases male timbre while preserving Japanese pronunciation (`ニューイングランド` vs `リューイングランド`).</div>
  </div>
  <div id="encSummary"></div>
  <div id="encCards"></div>
</div>

<!-- ================= TAB 3: 7 SIMPLE F0 METHOD TRIALS ================= -->
<div id="tab_f0lab" class="panel">
  <div class="card" style="margin-bottom:14px;">
    <b>My 7 Simple Zero-Neural Mathematical F0 Trials (Fixed Encoder: `exp_v6 Pure-Phoneme + Source LoRA`)</b>
    <img src="/lab/simple_f0_methods_plot.png" style="max-width:100%; border-radius:8px; margin-top:10px; background:#fff;" onerror="this.style.display='none'">
  </div>
  <div id="f0Summary"></div>
  <div id="f0Cards"></div>
</div>

<!-- ================= TAB 4: ALL MODEL & F0 FIGURES (CHEAT-SHEET) ================= -->
<div id="tab_figs" class="panel">
  <div class="card" style="margin-bottom:14px;">
    <b>All Anti-Male Encoder &amp; ODE Architectures (Exact Tensor Dimensions, Frame Rates &amp; Submodels)</b>
    <div id="allEncFigs" class="fig-grid-wide"></div>
  </div>
  <div class="card" style="margin-bottom:14px;">
    <b>All F0 Conversion Methods &amp; Physics Formulas (Visual Cheat-Sheet)</b>
    <div id="allF0Figs" class="fig-grid"></div>
  </div>
  <div class="card">
    <b>Saved Forensic Reference Figures (Nahida vs 34j Speaking Style &amp; Pitch Autopsy)</b>
    <div style="margin-top:10px;">
      <div style="font-size:13px; color:#93c5fd; font-weight:700;">1. Way of Speaking: 6 Real Nahida Studio Clips vs 6 of Your 34j_2026 Clips</div>
      <img src="/exp_v6_gal/analysis/02_nahida_vs_34j_individual_clips.png" style="max-width:100%; border-radius:8px; margin:6px 0 18px; background:#fff;" onerror="this.style.display='none'">
      <div style="font-size:13px; color:#93c5fd; font-weight:700;">2. Speaking-Style Population Fingerprint (Real Nahida vs 34j_2026 vs 34j_2023)</div>
      <img src="/exp_v6_gal/analysis/03_speaking_style_statistics.png" style="max-width:100%; border-radius:8px; margin:6px 0 18px; background:#fff;" onerror="this.style.display='none'">
      <div style="font-size:13px; color:#93c5fd; font-weight:700;">3. Pitch-Accent Autopsy on utt01 (Why 5-level Gaussian Failed vs 2-Level Mora)</div>
      <img src="/exp_v6_gal/analysis/01_utt01_pitch_accent_forensics.png" style="max-width:100%; border-radius:8px; margin:6px 0 6px; background:#fff;" onerror="this.style.display='none'">
    </div>
  </div>
</div>

<!-- ================= TAB 5: CRAZY IDEAS LAB ================= -->
<div id="tab_crazy" class="panel">
  <div class="card" style="margin-bottom:14px;">
    <b>Crazy Ideas Lab — Zero-Training Non-Parametric Stitching &amp; Wild ODE Hacks (Local RTX 4070 SUPER)</b>
    <div class="sub" style="margin-bottom:8px;">Tests your idea (<b>Phoneme-Gated Real-Nahida Kotoba Stitching from 220 clips / 156,087 frames</b>) plus Neural UTAU Viterbi chunks, Audio SDEdit Mel Welding, Negative-Prompt Anti-Male CFG (<code>+Nahida − Neuvillette</code>), eDiff-I Coarse-to-Fine ODE Swap, 2-Pass Telephone, and Stitched Real-Nahida Micro-F0 — all on <b>identical clean lung-air F0</b>!</div>
    <img src="/crazy/crazy_ideas_overview.png" style="max-width:100%; border-radius:8px; margin-top:6px; background:#fff;" onerror="this.style.display='none'">
  </div>
  <div id="crazySummary"></div>
  <div id="crazyCards"></div>
</div>

<!-- ================= TAB 6: PARALLEL NAHIDA GT OVERFIT & AUTOPSY ================= -->
<div id="tab_pgt" class="panel">
  <div class="card" style="margin-bottom:14px;">
    <b>Parallel Nahida Ground-Truth Forensic Autopsy &amp; 9-Rung Overfit Ladder (27 Shadowed Clips, Frame-Exact DTW!)</b>
    <div class="sub" style="margin-bottom:8px;">Per-clip brain/shadowing delay &amp; local tempo drift are aligned frame-by-frame via 46-class Phoneme + Speaker-Invariant Kotoba-Delta DTW (<b>98.3% exact non-silence phoneme match!</b>). Compares <b>20-clip train (Overfit)</b> vs <b>7-clip held-out (Unseen)</b> across Oracle Ceilings, Content-vs-F0 Probes, Ridge, Conv-MLP, LOCO Stitching, and <b>Direct Parallel Flow-Matching Fine-Tuning</b>!</div>
    <img src="/pgt/parallel_gt_autopsy.png" style="max-width:100%; border-radius:8px; margin-top:6px; background:#fff;" onerror="this.style.display='none'">
  </div>
  <div id="pgtAutopsy"></div>
  <div id="pgtPitchGallery"></div>
  <div id="pgtCube"></div>
  <div id="pgtPhysics"></div>
  <div id="pgtSummary"></div>
  <div id="pgtCards"></div>
</div>

<script>
let CLIPS = [];
let CUR_CLIP = null;
let CUR_F0 = [];
let CUR_UAIR = [];
let CUR_SAG = [];
let CUR_DELTA = [];
let CUR_RMS = [];
let CUR_REF_IDX = 0;
let CUR_REF_LIST = [];
let ANCHORS = []; // [{t, delta_st}]
let DRAG_IDX = -1;
let CURRENT_METHOD = "lung_air_cumulative";
let TARGET_DEFAULTS = {
  Nahida: {med:276, floor:200, ceil:370},
  Furina: {med:265, floor:185, ceil:365},
  Klee:   {med:335, floor:240, ceil:460},
};

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tabbtn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab_' + name).classList.add('active');
  btn.classList.add('active');
}

function getParams() {
  const tgt = document.getElementById('tgtSel').value;
  const td = TARGET_DEFAULTS[tgt] || TARGET_DEFAULTS.Nahida;
  return {
    target: tgt,
    encoder: document.getElementById('encSel').value,
    method: CURRENT_METHOD,
    target_med_hz: parseFloat(document.getElementById('s_med').value),
    swing_scale: parseFloat(document.getElementById('s_swing').value),
    lung_reset_mode: document.getElementById('s_lreset').value,
    air_lift_st: parseFloat(document.getElementById('s_alift').value),
    air_knee: parseFloat(document.getElementById('s_aknee').value),
    air_power: parseFloat(document.getElementById('s_apow').value),
    energy_sag_st_db: parseFloat(document.getElementById('s_esag').value),
    sag_power: parseFloat(document.getElementById('s_spow').value),
    energy_exp: parseFloat(document.getElementById('s_eexp').value),
    leaky_refill: parseFloat(document.getElementById('s_lref').value),
    auto_decorr_ratio: parseFloat(document.getElementById('s_lref').value),
    decl_undo_st_s: parseFloat(document.getElementById('s_decl').value),
    tail_lift_st: parseFloat(document.getElementById('s_tail').value),
    smooth_ms: parseFloat(document.getElementById('s_sm').value),
    mora_hl_step_st: parseFloat(document.getElementById('s_mstep').value),
    tempo_scale: parseFloat(document.getElementById('s_tempo').value),
    shift_st: 13.0,
    floor_hz: td.floor,
    ceil_hz: td.ceil,
    use_soft_clamp: document.getElementById('c_clamp').checked,
    preserve_cf0: document.getElementById('c_cf0').checked,
    mute_breath: document.getElementById('c_mute').checked,
    ref_idx: document.getElementById('c_useref')?.checked ? CUR_REF_IDX : null,
    anchors: ANCHORS,
  };
}

// ===== VISUAL MODEL & F0 ARCHITECTURE FIGURES (FULL MULTI-ROW SCHEMATICS WITH EXACT TENSOR SHAPES!) =====
function escXml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function archSvg(spec) {
  // Full 2-row engineering pipeline schematic:
  // Row 1 (y=16..106): Encoder / Feature-Firewall / Retrieval chain (5..6 nodes, exact shapes on every arrow!)
  // Row 2 (y=138..224): Shared 176M U-ViT Flow-Matching + Side Conditioning (F0, RMS=0, RefMel, SpkEmb) + BigVGAN-v2!
  // Footer (y=242..294): Exact math / ODE formula + information firewall notes
  const W = 980, H = 296;
  const r1 = spec.row1 || [];
  const r2 = spec.row2 || [
    {t:'c_proj (Conv1d)', s:'1280→768 (k1,k3)', s2:'frame_cond [1,T,768]', bg:'#1e3a5f', bd:'#38bdf8', out:'sum + F0'},
    {t:'Side Cond Bus', s:'F0+UV: 2→384→768', s2:'RMS=0 (BLOCKED!)', bg:'#0f3d2e', bd:'#10b981', out:'[1,T,768]'},
    {t:'RefMel & SpkEmb', s:'Ref [1,100,≤320]→[≤40,768]', s2:'Spk(256→768)+t(768)', bg:'#312e81', bd:'#818cf8', out:'XAttn+AdaLN'},
    {t:'12L U-ViT (176M)', s:'d=768, 12h, skip i↔11-i', s2:'x_t [1,100,T]→v [1,100,T]', bg:'#3b1f5c', bd:'#a855f7', out:'16-step Heun'},
    {t:'BigVGAN-v2 24k', s:'mel_hat [1,100,T]', s2:'256× upsample → wav', bg:'#1e293b', bd:'#64748b', out:''},
  ];
  let els = '';

  const drawRow = (nodes, yTop, rowLabel, labelColor) => {
    const n = nodes.length;
    const xStart = 12, xEnd = W - 12;
    const gap = 58;
    const bw = Math.floor((xEnd - xStart - gap * (n - 1)) / n);
    const bh = 68;
    els += `<text x="14" y="${yTop - 5}" fill="${labelColor}" font-size="9.5" font-weight="700">${escXml(rowLabel)}</text>`;
    nodes.forEach((nd, i) => {
      const x = xStart + i * (bw + gap);
      const dash = nd.dashed ? ' stroke-dasharray="4,3"' : '';
      els += `<rect x="${x}" y="${yTop}" width="${bw}" height="${bh}" rx="7" fill="${nd.bg}" stroke="${nd.bd}" stroke-width="1.6"${dash}/>`;
      els += `<text x="${x + bw/2}" y="${yTop + 18}" fill="#f8fafc" font-size="10.5" font-weight="700" text-anchor="middle">${escXml(nd.t)}</text>`;
      els += `<text x="${x + bw/2}" y="${yTop + 36}" fill="#cbd5e1" font-size="8.8" text-anchor="middle">${escXml(nd.s || '')}</text>`;
      if (nd.s2) {
        els += `<text x="${x + bw/2}" y="${yTop + 53}" fill="${nd.s2c || '#93c5fd'}" font-size="8.5" font-weight="600" text-anchor="middle">${escXml(nd.s2)}</text>`;
      }
      if (i < n - 1) {
        const ax = x + bw + 2, bx = x + bw + gap - 2, my = yTop + bh / 2;
        const ac = nd.ac || '#94a3b8';
        const adash = nd.adash ? ' stroke-dasharray="4,2"' : '';
        els += `<line x1="${ax}" y1="${my}" x2="${bx}" y2="${my}" stroke="${ac}" stroke-width="1.8"${adash}/>`;
        els += `<polygon points="${bx},${my} ${bx-6},${my-4} ${bx-6},${my+4}" fill="${ac}"/>`;
        if (nd.out) {
          els += `<text x="${(ax+bx)/2}" y="${my - 7}" fill="${ac}" font-size="8.2" font-weight="700" text-anchor="middle">${escXml(nd.out)}</text>`;
        }
        if (nd.out2) {
          els += `<text x="${(ax+bx)/2}" y="${my + 13}" fill="#94a3b8" font-size="7.8" text-anchor="middle">${escXml(nd.out2)}</text>`;
        }
      }
    });
    return {bw, gap, xStart, bh};
  };

  drawRow(r1, 22, spec.row1Title || 'STAGE 1 — CONTENT EXTRACTION & SPEAKER-INFORMATION FIREWALL (93.75 Hz = hop 256 @ 24 kHz)', '#38bdf8');
  // Connector arrow from end of Row 1 down to start of Row 2!
  const midY = 111;
  els += `<path d="M ${W - 70} 90 L ${W - 70} ${midY} L 76 ${midY} L 76 136" fill="none" stroke="${spec.bridgeColor || '#34d399'}" stroke-width="2" stroke-dasharray="5,3"/>`;
  els += `<polygon points="76,138 72,130 80,130" fill="${spec.bridgeColor || '#34d399'}"/>`;
  els += `<rect x="330" y="101" width="320" height="19" rx="4" fill="#0f172a" stroke="${spec.bridgeColor || '#34d399'}" stroke-width="1"/>`;
  els += `<text x="490" y="114" fill="${spec.bridgeColor || '#34d399'}" font-size="9.5" font-weight="700" text-anchor="middle">${escXml(spec.bridgeLabel || 'c_clean [1, 1280, T @ 93.75 Hz]  →  Decoder')}</text>`;

  drawRow(r2, 138, spec.row2Title || 'STAGE 2 — ZERO-RMS 176M FLOW-MATCHING U-ViT DECODER & BIGVGAN-V2 VOCODER', '#c084fc');

  // Footer box with exact equations & firewall breakdown
  els += `<rect x="12" y="218" width="${W - 24}" height="68" rx="7" fill="#0b1120" stroke="#334155" stroke-width="1"/>`;
  els += `<text x="22" y="236" fill="#fde68a" font-size="10" font-weight="700">Math / Tensor Contract: ${escXml(spec.formula || '')}</text>`;
  els += `<text x="22" y="255" fill="#a7f3d0" font-size="9.5">Passed → ${escXml(spec.passed || '')}</text>`;
  els += `<text x="22" y="274" fill="#fca5a5" font-size="9.5">Blocked / Trade-off → ${escXml(spec.blocked || '')}</text>`;

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${els}</svg>`;
}

const ENC_SPECS = {
  expv6_pure_phon_lora: {
    title: 'exp_v6 Pure-Phoneme Firewall + 1.4MB Source LoRA (46-Class Hard Bottleneck)',
    svg: archSvg({
      row1: [
        {t:'Source Audio', s:'24kHz → 16kHz', s2:'wav [1, 24000·s]', bg:'#1e293b', bd:'#475569', out:'16kHz', out2:'resampled'},
        {t:'Kotoba-Whisper v2', s:'Frozen 168M Enc', s2:'interp→93.75Hz', bg:'#1e293b', bd:'#64748b', out:'[1,1280,T]', out2:'RMSNorm'},
        {t:'E_phon + Source LoRA', s:'6× Conformer d=512, 8h', s2:'+50 LoRA r=16 (1.4MB)', bg:'#064e3b', bd:'#10b981', out:'[1,46,T]', out2:'logits', ac:'#34d399'},
        {t:'Top-4 Simplex Gate', s:'softmax(logits / 0.5)', s2:'44 phon+<sil>+<br>', bg:'#0f3d2e', bd:'#34d399', out:'p_tilde', out2:'[1,46,T]', ac:'#34d399'},
        {t:'phon_proj (Conv1d)', s:'46→768 (k=5) → SiLU', s2:'768→1280 (k=3) + Norm', bg:'#1e3a5f', bd:'#38bdf8', out:'', ac:'#38bdf8'},
      ],
      bridgeLabel: 'c_clean [1, 1280, T]  (100% reconstructed from 46-d simplex — ZERO raw Kotoba bypass!)',
      bridgeColor: '#34d399',
      formula: 'p_tilde = Top4(softmax(E_phon(c_raw; W + B·A) / 0.5)) ∈ Δ^45  |  c_clean = RMSNorm(Conv(46→768→1280)(p_tilde))',
      passed: 'Exact Japanese 44 phonemes + <sil> + <breath> probabilities (97.6% Genshin acc + 34j LoRA fixes /n/ vs /r/ & plosives).',
      blocked: '100% of continuous 1280-d male vocal-tract formants & chest resonance are erased at the 46-class simplex wall. Source RMS = 0.',
    }),
    desc: 'Strictest anti-male information firewall: zero continuous skip from male Kotoba. Source LoRA (1.4 MB) adapts only E_phon to your pronunciation while keeping the 176M U-ViT trained on 100% real studio target voices.',
  },
  expv6_phon_fsq4_lora: {
    title: 'exp_v6 Phoneme Firewall + 4-bit (16-Code) FSQ Prosody Side-Branch + Source LoRA',
    svg: archSvg({
      row1: [
        {t:'Kotoba-Whisper v2', s:'Frozen 168M Enc', s2:'c_raw [1,1280,T]', bg:'#1e293b', bd:'#64748b', out:'split ×2', out2:'[1,1280,T]'},
        {t:'Branch A: E_phon+LoRA', s:'6L Conformer d=512', s2:'→ Top-4 p_tilde [1,46,T]', bg:'#064e3b', bd:'#10b981', out:'[1,46,T]', out2:'phon_proj', ac:'#34d399'},
        {t:'Branch B: 4-bit FSQ', s:'Conv 1280→256 (s2×2)', s2:'4 dims ∈ {-1,+1} @23.4Hz', bg:'#4c1d3d', bd:'#f472b6', out:'16 codes', out2:'4 bits/43ms', ac:'#f472b6'},
        {t:'FSQ Decoder + Sum', s:'Conv 4→256→1280', s2:'lin-up + zero-init + 50%drop', bg:'#4c1d3d', bd:'#f472b6', out:'h_A + h_B', out2:'RMSNorm', ac:'#38bdf8'},
        {t:'c_clean Out', s:'Phoneme + 4-bit Nuance', s2:'[1, 1280, T @ 93.75Hz]', bg:'#1e3a5f', bd:'#38bdf8', out:''},
      ],
      bridgeLabel: 'c_clean = RMSNorm(phon_proj(p_tilde [1,46,T]) + fsq4_dec(z_q [1,4,T/4]))  →  [1, 1280, T]',
      bridgeColor: '#f472b6',
      formula: 'z_q = sign(tanh(Conv_s4(c_raw))) ∈ {-1,+1}^4 (16 discrete codes @ 23.4 Hz, 4× slower than mel)  |  Trained w/ 50% branch dropout + GRL',
      passed: '46-class phonemes + 4 bits per 43ms of non-phonemic speaking texture (whisper, emphasis, breathiness, laugh).',
      blocked: 'High-dim male formants cannot fit in 4 bits @ 23 Hz (and GRL + male-ify KL punish any speaker cue). Slight leak possible vs Pure-Phoneme.',
    }),
    desc: 'Best overall exp_v6 controlled-lab balance (Sim Tgt 0.805 on 34j_2026, CER 12.9% / 18.7%): keeps phonemic precision while adding subtle 4-bit speaking nuance.',
  },
  expv6_pure_phon_joint: {
    title: 'exp_v6 Pure-Phoneme Firewall + Joint 2023↔2026 DTW-Aligned Source LoRA',
    svg: archSvg({
      row1: [
        {t:'34j_2023 OR 34j_2026', s:'Low OR Womanly Take', s2:'wav [1, 24000·s]', bg:'#1e293b', bd:'#475569', out:'Kotoba-v2', out2:'[1,1280,T]'},
        {t:'E_phon + Joint LoRA', s:'6L Conformer d=512', s2:'Trained on 2023+2026', bg:'#064e3b', bd:'#34d399', out:'DTW KL', out2:'mode-inv', ac:'#34d399'},
        {t:'Top-4 Simplex Gate', s:'Same p_tilde for both', s2:'2023 & 2026 voices!', bg:'#0f3d2e', bd:'#10b981', out:'[1,46,T]', out2:'46 classes', ac:'#34d399'},
        {t:'phon_proj (Conv1d)', s:'46→768→1280 + Norm', s2:'c_clean [1,1280,T]', bg:'#1e3a5f', bd:'#38bdf8', out:''},
      ],
      bridgeLabel: 'c_clean [1, 1280, T]  — Mode-invariant across your 2023 low voice & 2026 womanly voice!',
      bridgeColor: '#34d399',
      formula: 'L_joint = L_CTC(2023) + L_CTC(2026) + λ·KL(p_2023(t) || p_2026(DTW(t))) + L_Genshin_replay',
      passed: 'Consistent Japanese phoneme posteriors regardless of whether you speak in your natural deep voice (2023) or womanly voice (2026).',
      blocked: 'Zero continuous Kotoba bypass; zero source RMS. Slightly softer than mode-specific LoRA on extreme 2026 quirks.',
    }),
    desc: 'Uses phoneme-synchronous DTW alignment between your parallel 2023 & 2026 JVS takes to force identical phoneme predictions across vocal modes.',
  },
  expv6_pure_phon_zeroshot: {
    title: 'exp_v6 Pure-Phoneme Firewall (Zero-Shot Base E_phon — No Source LoRA)',
    svg: archSvg({
      row1: [
        {t:'Any Speaker Audio', s:'Unseen Male / Female', s2:'wav [1, 24000·s]', bg:'#1e293b', bd:'#475569', out:'Kotoba-v2', out2:'[1,1280,T]'},
        {t:'Base E_phon (41MB)', s:'6L Conformer d=512, 8h', s2:'97.6% on 97 Genshin', bg:'#1e3a5f', bd:'#38bdf8', out:'[1,46,T]', out2:'no LoRA', ac:'#38bdf8'},
        {t:'Top-4 Simplex Gate', s:'τ=0.5, top_k=4', s2:'p_tilde [1,46,T]', bg:'#0f3d2e', bd:'#10b981', out:'[1,46,T]', out2:'46 classes', ac:'#34d399'},
        {t:'phon_proj (Conv1d)', s:'46→768→1280 + Norm', s2:'c_clean [1,1280,T]', bg:'#1e3a5f', bd:'#38bdf8', out:''},
      ],
      bridgeLabel: 'c_clean [1, 1280, T]  — Pure zero-shot speaker-free phoneme stream',
      bridgeColor: '#38bdf8',
      formula: 'Trained on 58,862 Genshin clips (Viterbi CTC + WORLD deep-male-ify KL + 97-spk GRL); ZERO 34j fine-tuning.',
      passed: 'Universal zero-shot Japanese phonemes + <breath> for any unseen speaker (Neuvillette, Dainsleif, you).',
      blocked: 'All continuous male timbre blocked. Without 1.4MB Source LoRA, mic/accent mismatch can cause slightly higher CER on personal speech.',
    }),
    desc: 'Zero-shot reference baseline showing how much the 1.4 MB 1-to-1 Source LoRA sharpens pronunciation on your own voice.',
  },
  expv4_cont_specialist: {
    title: 'exp_v4 Continuous VIB-DeMasc Specialist (192-d Bottleneck + Residual Skip Leak)',
    svg: archSvg({
      row1: [
        {t:'Kotoba-Whisper v2', s:'Frozen 168M Enc', s2:'c_raw [1,1280,T]', bg:'#1e293b', bd:'#64748b', out:'[1,1280,T]', out2:'93.75Hz'},
        {t:'VIB Down (Conv1d)', s:'1280→192 (k1)→192 (k3)', s2:'RMSNorm(192) + N(0,0.12)', bg:'#5c2b16', bd:'#f97316', out:'z [1,192,T]', out2:'continuous', ac:'#fb923c'},
        {t:'VIB Up (Conv1d)', s:'SiLU → 192→1280 (k1)', s2:'[1,1280,T]', bg:'#5c2b16', bd:'#f97316', out:'sum', out2:'+res·c_raw', ac:'#f87171', adash:true},
        {t:'Residual Skip LEAK!', s:'c_clean = Norm(up + α·c_raw)', s2:'α ≈ 0.25–0.40 RAW SKIP', bg:'#7f1d1d', bd:'#ef4444', dashed:true, out:'[1,1280,T]', out2:'has male bias', ac:'#f87171'},
        {t:'Target Specialist U-ViT', s:'Fine-tuned on 100%', s2:'Real Target Studio Clips', bg:'#3b1f5c', bd:'#a855f7', out:''},
      ],
      bridgeLabel: 'c_clean [1, 1280, T]  — High acoustic fidelity, BUT 192-d continuous + raw skip leaks male vocal-tract cues!',
      bridgeColor: '#f97316',
      formula: 'c_clean = RMSNorm(Conv(192→1280)(VIB(c_raw)) + res_scale · c_raw)  |  Trained w/ WORLD pitch-shift invariance + 97-spk GRL',
      passed: 'Full continuous coarticulation, consonant bursts, and subtle nuances (crisp pronunciation).',
      blocked: 'Residual skip + 192-d continuous floats still smuggle male formant spacing & breathy chest timbre into the U-ViT (Anti-Male +0.596).',
    }),
    desc: 'Our exp_v4 continuous specialist (fine-tuned 176M U-ViT on real Nahida/Furina studio clips). Great decoder weights — which is why feeding it 100% real-Nahida stitched Kotoba in our Crazy Ideas Lab works so amazingly!',
  },
  expv5_fsq1000_base: {
    title: 'exp_v5 Hard FSQ-1000 Unsupervised Bottleneck (Zero-Skip Discrete, N≈R Bug)',
    svg: archSvg({
      row1: [
        {t:'Kotoba-Whisper v2', s:'Frozen 168M Enc', s2:'c_raw [1,1280,T]', bg:'#1e293b', bd:'#64748b', out:'[1,1280,T]', out2:'93.75Hz'},
        {t:'FSQ Enc (Stride 2)', s:'Conv 1280→384 (s2)→384', s2:'→ 4 scalar dims @46.9Hz', bg:'#5c1c1c', bd:'#ef4444', out:'[1,4,T/2]', out2:'46.9Hz', ac:'#f87171'},
        {t:'Hard FSQ [8,5,5,5]', s:'1,000 discrete codes', s2:'9.97 bits/frame, NO SKIP', bg:'#7f1d1d', bd:'#ef4444', out:'q [1,4,T/2]', out2:'unsupervised', ac:'#f87171'},
        {t:'FSQ Dec + Upsample', s:'Conv 4→384→384→1280', s2:'lin-interp → [1,1280,T]', bg:'#5c1c1c', bd:'#ef4444', out:''},
      ],
      bridgeLabel: 'c_clean [1, 1280, T]  — Zero continuous leak, BUT unsupervised quantization conflated Japanese /nʲ/ (ニュ) with /ɾʲ/ (リュ)!',
      bridgeColor: '#ef4444',
      formula: 'z_q = Round_STE(tanh(z) · [8,5,5,5]/2)  (1,000 codes, NO phoneme supervision, NO residual skip)',
      passed: 'Coarse acoustic clusters without continuous male timbre.',
      blocked: 'Continuous male timbre blocked, BUT unsupervised Euclidean distance in Kotoba space collapsed distinct Japanese consonants (CER ~29%).',
    }),
    desc: 'Legacy exp_v5 ablation proving WHY unsupervised discretization breaks Japanese consonants — motivating supervised 46-class phonemes in exp_v6 and phoneme-gated retrieval in the Crazy Lab.',
  },
  crazy_franken_kotoba_knn: {
    title: '★ CRAZY #1: Franken-Target kNN (Phoneme + Triphone + Speaker-Invariant Δ Stitching)',
    svg: archSvg({
      row1: [
        {t:'Source Kotoba + E_phon', s:'c_src [1,1280,T]', s2:'+ LoRA p_ids [T] (0..45)', bg:'#064e3b', bd:'#10b981', out:'Hard Gate', out2:'same phon!', ac:'#34d399'},
        {t:'Δ-Trajectory Features', s:'c_cent = c − μ_phon', s2:'Δ_L=c(t−3)−c, Δ_R=c(t+3)−c', bg:'#1e3a5f', bd:'#38bdf8', out:'3×1280 cos', out2:'spk cancels!', ac:'#38bdf8'},
        {t:'220-Clip Target Bank', s:'156,087 Real Frames', s2:'c_tgt [156k,1280] fp16', bg:'#4a1d6a', bd:'#c084fc', out:'+0.25 prev/next', out2:'triphone bonus', ac:'#c084fc'},
        {t:'Top-8 Softmax Avg', s:'τ=0.08 over Top-8', s2:'100% REAL Target Vecs!', bg:'#064e3b', bd:'#34d399', out:'c_knn', out2:'[1,1280,T]', ac:'#34d399'},
        {t:'Specialist VIB+U-ViT', s:'nahida_specialist 168M', s2:'NEVER sees male Kotoba!', bg:'#3b1f5c', bd:'#a855f7', out:''},
      ],
      bridgeLabel: 'c_knn [1, 1280, T]  — EVERY vector came from a real studio Nahida clip! (99–100% phon match, 70ms GPU)',
      bridgeColor: '#34d399',
      formula: 'S(t,j) = 0.35·cos(c̃_t,c̃_j) + 0.325·cos(ΔL_t,ΔL_j) + 0.325·cos(ΔR_t,ΔR_j) + 0.25·(I[prev]+I[next])  s.t. φ_j == φ_t',
      passed: '100% genuine target-speaker Kotoba vectors with exact Japanese phonemes + coarticulation transitions (13.2% CER — beats raw Kotoba 15.1%!).',
      blocked: 'ZERO male Kotoba vectors enter the decoder! Static male offset cancels inside ΔL/ΔR & per-phoneme mean centering.',
    }),
    desc: 'Your exact idea, supercharged with a hard 46-class LoRA phoneme gate + triphone context + speaker-invariant temporal-delta matching over 27.7 minutes (156,087 frames) of real Nahida studio recordings.',
  },
  crazy_viterbi_utau_kotoba: {
    title: '★ CRAZY #2: Neural UTAU (Phoneme-Gated Viterbi Contiguous-Chunk Stitching)',
    svg: archSvg({
      row1: [
        {t:'LoRA Phoneme Gate', s:'Same-phoneme buckets', s2:'Top-48 cands/frame', bg:'#064e3b', bd:'#10b981', out:'[T, 48]', out2:'cands+scores', ac:'#34d399'},
        {t:'Viterbi DP Trellis', s:'T × 48 exact DP', s2:'Same clip j_t=j_{t-1}+1: +0.42', bg:'#7c2d12', bd:'#f97316', out:'optimal path', out2:'j*[0..T-1]', ac:'#fb923c'},
        {t:'Real Target Snippets', s:'Avg 8–9 frames (~85ms)', s2:'Max 35 frames (373ms!)', bg:'#1e3a5f', bd:'#38bdf8', out:'c_tgt[j*]', out2:'seam feather', ac:'#38bdf8'},
        {t:'1-Frame Seam Feather', s:'At jump seams only:', s2:'0.70·c_vit + 0.30·c_knn', bg:'#4a1d6a', bd:'#c084fc', out:'c_vit', out2:'[1,1280,T]', ac:'#c084fc'},
        {t:'Specialist U-ViT', s:'Neural Seam-Welder', s2:'Renders stitched Kotoba', bg:'#3b1f5c', bd:'#a855f7', out:''},
      ],
      bridgeLabel: 'c_viterbi [1, 1280, T]  — Whole 80–370ms continuous real-Nahida recordings woven together (73% exact triphones!)',
      bridgeColor: '#fb923c',
      formula: 'DP[t,m] = Score(t,m) + max_p(DP[t−1,p] + 0.42·I[same_clip & Δj=1] + 0.22·I[same_clip & Δj∈{0,2}])',
      passed: 'Genuine continuous multi-frame target diphones/moras with real target coarticulation; stronger Anti-Male (+0.655, Sim Src 0.087) than frame kNN.',
      blocked: 'Zero male Kotoba enters decoder. Occasional jump seams can add slight CER (16.1% vs 13.2% kNN) if a rare triphone forces a splice.',
    }),
    desc: 'Classic concatenative UTAU / unit-selection synthesis reborn in 1280-d Kotoba space, with our 176M Flow-Matching U-ViT acting as a seamless neural seam-welder and pitch renderer.',
  },
  crazy_coarse_to_fine_ode: {
    title: '★ CRAZY #3: eDiff-I Coarse-to-Fine Dual-Conditioning ODE Swap (Pareto Champion!)',
    svg: archSvg({
      row1: [
        {t:'Source + Bank', s:'c_raw [1,1280,T]', s2:'c_knn [1,1280,T] (Real Tgt)', bg:'#1e293b', bd:'#64748b', out:'2 conds', out2:'both [1,1280,T]'},
        {t:'VIB Purify (Both)', s:'cc_coarse = VIB(c_knn)', s2:'cc_fine = VIB(c_raw)', bg:'#1e3a5f', bd:'#38bdf8', out:'fc_1 & fc_2', out2:'[1,T,768]', ac:'#38bdf8'},
        {t:'ODE Early: t ∈ [0, 0.5)', s:'Uses cc_coarse (Franken)', s2:'Locks 100% Female Formants!', bg:'#064e3b', bd:'#10b981', out:'x_{0.5}', out2:'[1,100,T]', ac:'#34d399'},
        {t:'SWAP @ t = 0.50!', s:'Switch frame_cond', s2:'fc_1 → fc_2 mid-trajectory', bg:'#78350f', bd:'#f59e0b', out:'x_{0.5}', out2:'same noise', ac:'#fbbf24'},
        {t:'ODE Late: t ∈ [0.5, 1.0]', s:'Uses cc_fine (Raw Kotoba)', s2:'Carves Razor Consonants!', bg:'#3b1f5c', bd:'#a855f7', out:''},
      ],
      row2: [
        {t:'Early Steps (0..7)', s:'v(x_t, t, fc_Franken)', s2:'Sets F1/F2/F3 & Timbre', bg:'#064e3b', bd:'#10b981', out:'x_0.5', ac:'#34d399'},
        {t:'Late Steps (8..15)', s:'v(x_t, t, fc_Raw)', s2:'Sharpens /b/,/k/,/n/,/s/', bg:'#1e3a5f', bd:'#38bdf8', out:'mel_norm', ac:'#38bdf8'},
        {t:'Side Cond (Shared)', s:'Sculpted F0 + RMS=0', s2:'RefMel + Target SpkEmb', bg:'#312e81', bd:'#818cf8', out:'CFG=1.6'},
        {t:'BigVGAN-v2 24k', s:'mel_hat [1,100,T]', s2:'→ wav [1, 256·T]', bg:'#1e293b', bd:'#64748b', out:''},
      ],
      bridgeLabel: 'Dual-Brain ODE: Early steps lock 100% real-Nahida vocal tract geometry; late steps carve crisp source articulation!',
      bridgeColor: '#fbbf24',
      formula: 'v_t = v(x_t, t | c_Franken_Nahida) for t < 0.50;   v_t = v(x_t, t | c_raw) for t ≥ 0.50   (16-step Heun ODE, sway s=-1.0)',
      passed: 'Pareto King: matches exp_v6 Anti-Male (+0.676, beats exp_v6 on deep 2023: +0.696!) while cutting CER almost in half (18.3% → 11.3%!).',
      blocked: 'Male coarse formant structure is completely overwritten in t∈[0, 0.5) before raw Kotoba is allowed to add fine consonant detail.',
    }),
    desc: 'Inspired by eDiff-I image diffusion: speaker gender & vocal-tract geometry are determined in early ODE steps (t<0.5), while crisp consonant articulation is finalized in late ODE steps (t≥0.5). Zero training!',
  },
  crazy_franken_mel_sdedit: {
    title: '★ CRAZY #4: Audio SDEdit (Direct Real-Target Mel Stitching + Halfway ODE Weld @ t0=0.40)',
    svg: archSvg({
      row1: [
        {t:'Viterbi Target Path', s:'Same j*[0..T-1] from', s2:'220-Clip Target Bank', bg:'#064e3b', bd:'#10b981', out:'index', out2:'[T]', ac:'#34d399'},
        {t:'REAL Target Mel!', s:'mel_vit = mel_tgt[j*]', s2:'[1, 100, T] REAL audio!', bg:'#7c2d12', bd:'#f97316', out:'[1,100,T]', out2:'has seams', ac:'#fb923c'},
        {t:'Rectified Noise @ t0', s:'x_0.4 = 0.6·ε + 0.4·mel_vit', s2:'Injects real harmonics!', bg:'#4a1d6a', bd:'#c084fc', out:'x_{0.40}', out2:'start state', ac:'#c084fc'},
        {t:'ODE Weld t: 0.4→1.0', s:'Specialist U-ViT + F0', s2:'Re-pitches & melts seams!', bg:'#3b1f5c', bd:'#a855f7', out:'mel_norm', out2:'[1,100,T]', ac:'#38bdf8'},
        {t:'BigVGAN-v2 24k', s:'mel_hat [1,100,T]', s2:'→ wav [1, 256·T]', bg:'#1e293b', bd:'#64748b', out:''},
      ],
      bridgeLabel: 'Starts Flow-Matching ODE 40% already inside REAL studio Nahida Mel Spectrogram space (+0.708 Anti-Male!)',
      bridgeColor: '#c084fc',
      formula: 'x_{t0} = (1 − (1−σ_min)·t0)·ε + t0·mel_viterbi_Nahida  (t0=0.40)  →  Heun ODE t: 0.40 → 1.0 guided by c_viterbi + sculpted F0',
      passed: 'Real Nahida studio harmonic texture, formant brightness & breathiness directly in mel space — beat exp_v6 on BOTH Anti-Male (+0.708) & CER (16.6%)!',
      blocked: 'Starting at t0=0.40 leaves slightly higher high-band grain (flat 1-4k = 0.097) from raw mel jump discontinuities.',
    }),
    desc: 'Audio SDEdit: instead of generating from pure Gaussian noise at t=0, stitches real studio Nahida mel spectrograms and lets the Flow-Matching ODE re-pitch them and weld every seam.',
  },
  crazy_neg_prompt_cfg: {
    title: '★ CRAZY #5: Negative-Prompt Anti-Male CFG (+Target − 0.55×Neuvillette inside 95-Spk U-ViT)',
    svg: archSvg({
      row1: [
        {t:'Raw Source Kotoba', s:'c_raw [1,1280,T]', s2:'→ massive_base_95spk VIB', bg:'#1e293b', bd:'#64748b', out:'cc [1,1280,T]', out2:'3 evals/step'},
        {t:'v_pos (Target)', s:'spk = Target (Nahida)', s2:'+ Target RefMel [≤40,768]', bg:'#064e3b', bd:'#10b981', out:'+1.6·(v_p−v_u)', out2:'pull target', ac:'#34d399'},
        {t:'v_neg (Deep Male!)', s:'spk = Neuvillette (93Hz)', s2:'ref_mel = null_ref', bg:'#7f1d1d', bd:'#ef4444', out:'+0.55·(v_p−v_n)', out2:'REPEL MALE!', ac:'#f87171'},
        {t:'v_uncond (Null)', s:'null_spk + null_ref', s2:'f0=0, rms=0', bg:'#334155', bd:'#94a3b8', out:'combine', out2:'t < 0.90', ac:'#94a3b8'},
        {t:'Guided Velocity v*', s:'16-step Heun ODE', s2:'mel_norm [1,100,T]', bg:'#3b1f5c', bd:'#a855f7', out:''},
      ],
      bridgeLabel: 'Stable-Diffusion Negative Prompting for Voice Conversion — ZERO training, 8.6% CER & 0.042 cleanest flat 1-4k on 34j_2026!',
      bridgeColor: '#f87171',
      formula: 'v*(x_t, t) = v_uncond + 1.6·(v_Nahida − v_uncond) + w(t)·0.55·(v_Nahida − v_Neuvillette)   [w(t)=1 for t<0.7, ramps to 0 by t=0.9]',
      passed: 'Lowest CER (8.6%) and cleanest audio (flat 0.042) of ALL 10 systems on 34j_2026, with +0.685 Anti-Male!',
      blocked: 'On raw deep-male 34j_2023 without Franken-stitching, raw Kotoba male leak overwhelms repulsion alone (combine with Franken early steps for +0.721 record!).',
    }),
    desc: 'Exploits the fact that massive_base_95spk learned BOTH anime females AND deep males (Neuvillette, Zhongli) in one U-ViT: actively subtracts the deep-male velocity field at every ODE step!',
  },
};

function curveSvg(pathD, xLbl, yLbl, formula, color) {
  return `<svg viewBox="0 0 540 92" xmlns="http://www.w3.org/2000/svg">
    <rect x="10" y="10" width="155" height="72" rx="6" fill="#0b1120" stroke="#334155"/>
    <line x1="26" y1="68" x2="154" y2="68" stroke="#475569" stroke-width="1"/>
    <line x1="26" y1="68" x2="26" y2="18" stroke="#475569" stroke-width="1"/>
    <path d="${pathD}" fill="none" stroke="${color}" stroke-width="2.5"/>
    <text x="90" y="79" fill="#94a3b8" font-size="8.5" text-anchor="middle">${xLbl}</text>
    <text x="20" y="45" fill="#94a3b8" font-size="8.5" text-anchor="middle" transform="rotate(-90 20 45)">${yLbl}</text>
    <text x="178" y="34" fill="#f8fafc" font-size="11.5" font-weight="700">${formula}</text>
    <text x="178" y="54" fill="#a7f3d0" font-size="10">+ Keep Consonant CF0 (raw − smooth35ms micro-dips)</text>
    <text x="178" y="72" fill="#94a3b8" font-size="9.5">Preserves voiced stops (/b/,/d/,/g/) while reshaping macro melody.</text>
  </svg>`;
}

const F0_SPECS = {
  lung_air_cumulative: {
    title: '★ Lung-Air Depletion (Nonlinear u^p, <breath>-Reset)',
    svg: curveSvg('M 26 66 L 62 66 Q 112 65 152 20', 'Used Lung Air u(t)', '+ΔF0 (st)', 'ΔF0(t) = +G · max(0, (u(t)−knee)/(1−knee))^p', '#c084fc'),
    desc: 'Integrates voiced RMS^γ per breath cycle (resets ONLY on <breath>, NOT silent pauses like また→東寺). Flat while lungs are full, accelerates nonlinearly as air runs out.',
  },
  subglottal_leaky_tank: {
    title: '★ Subglottal Leaky Lung Tank + Energy Sag Hybrid',
    svg: curveSvg('M 26 66 Q 68 58 92 28 L 98 62 Q 130 56 152 22', 'Time (refills on <br>)', '+ΔF0 (st)', 'ΔF0 = G·u_tank^p + β·(sag_dB/10)^q·10', '#38bdf8'),
    desc: 'Continuous lung tank drains with vocal energy & partially refills during <breath>, combined with nonlinear low-energy sag compensation.',
  },
  energy_coupled_sag: {
    title: '★ Instantaneous Energy-Sag Lift (dB^q)',
    svg: curveSvg('M 26 66 Q 92 64 152 22', 'RMS Drop Below p75 (dB)', '+ΔF0 (st)', 'ΔF0(t) = +β · (max(0, E_p75 − E(t))/10)^q · 10', '#fbbf24'),
    desc: 'Time-independent: lifts ONLY low-energy air-starved syllables proportionally to loudness dip^q (your measured slope is +0.15 st/dB vs Nahida +0.08).',
  },
  adaptive_energy_regression: {
    title: '★ Auto Energy+Air Decorrelation (Per-Clip Ridge Fit)',
    svg: curveSvg('M 26 65 C 70 62 110 46 152 24', 'Combined [u^p, sag^q]', '+ΔF0 (st)', 'Fit F0 ~ b1·u^p + b2·sag^q; cancel ratio·min(0, b)', '#34d399'),
    desc: 'Automatically measures how steeply THIS clip drops with lung air & energy, and cancels only the negative (sagging) slope.',
  },
  mean_std_match: {
    title: 'Swing Compress / Log-F0 Median Match',
    svg: curveSvg('M 26 62 L 152 26', 'Source log-F0', 'Target F0', 'log F0_out = log(Med) + swing · (log F0 − src_med)', '#2dd4bf'),
    desc: 'Cleanest baseline: shifts median to Target Hz and scales pitch excursion by Swing Scale (0.65–0.75x brings your 10.6 st swing to Nahida’s 7.6 st).',
  },
  decl_undo_tail_lift: {
    title: 'Time-Based Declination Undo + Clause-End Lift',
    svg: curveSvg('M 26 60 L 122 44 Q 140 36 152 22', 'Clause Time t', '+ΔF0 (st)', 'ΔF0 = undo·(t − t_mid) + tail_lift·cos_ramp(last 220ms)', '#f97316'),
    desc: 'Undoes linear time declination inside each unvoiced-separated clause + gentle raised-cosine lift on the final 220ms.',
  },
  const_shift: {
    title: 'Pure Constant Semitone Shift (+N st)',
    svg: curveSvg('M 26 44 L 152 44', 'Time', '+ΔF0 (st)', 'F0_out(t) = F0_src(t) · 2^(shift_st / 12)', '#94a3b8'),
    desc: 'Zero shape modification: shifts every voiced frame by a constant interval. Preserves 100% of original melody (can spike >410 Hz).',
  },
  mora_2level_spline: {
    title: 'Pure 2-Level Binary Mora (L / H) PCHIP Spline',
    svg: curveSvg('M 26 60 L 56 60 L 62 28 L 106 28 L 112 60 L 152 60', 'Vowel Mora Nuclei', 'L / H', 'Extract binary L/H per vowel -> ±step/2 PCHIP + CF0', '#fb7185'),
    desc: 'Replaces source F0 with clean Japanese binary L/H mora pitch + gentle -2.0 st/s Nahida declination + consonant CF0 dips.',
  },
  hybrid_mora: {
    title: 'Hybrid 55% 2-Level Binary Mora + 45% DeclUndo',
    svg: curveSvg('M 26 58 Q 62 32 94 34 T 152 54', 'Time', 'F0', 'log F0 = 0.55·log(Mora2Lvl) + 0.45·log(DeclUndo)', '#a78bfa'),
    desc: 'Blends binary Japanese mora clarity with natural continuous source expressiveness.',
  },
  no_method: {
    title: 'No Method (Raw Source F0 Unchanged)',
    svg: curveSvg('M 26 64 L 152 64', 'Time', 'ΔF0 = 0', 'F0_out(t) = F0_src(t)  (raw male pitch)', '#64748b'),
    desc: 'Passes raw source F0 straight to the decoder so you can hear pure vocal-tract / timbre conversion without any pitch shift.',
  },
};

function renderActiveFigures() {
  const encKey = document.getElementById('encSel').value;
  const es = ENC_SPECS[encKey] || ENC_SPECS.expv6_pure_phon_lora;
  document.getElementById('activeEncFig').innerHTML = `<h4>Active Encoder: ${es.title}</h4>${es.svg}<div class="desc">${es.desc}</div>`;
  const fs = F0_SPECS[CURRENT_METHOD] || F0_SPECS.lung_air_cumulative;
  document.getElementById('activeF0Fig').innerHTML = `<h4>Active F0 Model: ${fs.title}</h4>${fs.svg}<div class="desc">${fs.desc}</div>`;
}

function renderCheatSheetTab() {
  document.getElementById('allEncFigs').innerHTML = Object.values(ENC_SPECS)
    .map(es => `<div class="fig-card"><h4>${es.title}</h4>${es.svg}<div class="desc">${es.desc}</div></div>`).join('');
  document.getElementById('allF0Figs').innerHTML = Object.values(F0_SPECS)
    .map(fs => `<div class="fig-card"><h4>${fs.title}</h4>${fs.svg}<div class="desc">${fs.desc}</div></div>`).join('');
}

function selectTargetRef(idx, autoplay) {
  const tgt = document.getElementById('tgtSel').value;
  CUR_REF_IDX = idx;
  document.querySelectorAll('#tgtRefChips .chip').forEach((el, i) => el.classList.toggle('active', i === idx));
  const au = document.getElementById('tgtAudio');
  au.src = `/api/target_ref?target=${encodeURIComponent(tgt)}&idx=${idx}`;
  if (autoplay) au.play();
}

async function onTargetChange() {
  const tgt = document.getElementById('tgtSel').value;
  document.getElementById('tgtRefLbl').textContent = tgt;
  document.getElementById('s_med').value = (TARGET_DEFAULTS[tgt] || TARGET_DEFAULTS.Nahida).med;
  const r = await fetch('/api/target_refs?target=' + encodeURIComponent(tgt));
  CUR_REF_LIST = await r.json();
  const box = document.getElementById('tgtRefChips');
  box.innerHTML = CUR_REF_LIST.map((item, i) =>
    `<button type="button" class="chip ${i===0?'active':''}" onclick="selectTargetRef(${i}, true)" title="${item.name}">#${i+1} (${item.dur_s}s)</button>`
  ).join('');
  selectTargetRef(0, false);
  updateCurve();
}

function applyPreset() {
  const p = document.getElementById('presetSel').value;
  const set = (id, v) => { document.getElementById(id).value = v; };
  if (p === 'lung_cum')       { CURRENT_METHOD = 'lung_air_cumulative'; set('s_swing', 0.72); set('s_alift', 4.0); set('s_aknee', 0.25); set('s_apow', 2.2); set('s_sm', 12); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'leaky_tank'){ CURRENT_METHOD = 'subglottal_leaky_tank'; set('s_swing', 0.72); set('s_alift', 3.4); set('s_aknee', 0.20); set('s_apow', 2.2); set('s_esag', 0.14); set('s_spow', 1.5); set('s_lref', 0.85); set('s_sm', 12); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'energy_sag'){ CURRENT_METHOD = 'energy_coupled_sag'; set('s_swing', 0.72); set('s_esag', 0.20); set('s_spow', 1.6); set('s_sm', 12); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'auto_reg')  { CURRENT_METHOD = 'adaptive_energy_regression'; set('s_swing', 0.74); set('s_aknee', 0.20); set('s_apow', 2.0); set('s_spow', 1.5); set('s_lref', 0.85); set('s_sm', 12); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'decl_undo_soft') { CURRENT_METHOD = 'decl_undo_tail_lift'; set('s_swing', 0.70); set('s_decl', 2.5); set('s_tail', 1.2); set('s_sm', 14); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'compress')  { CURRENT_METHOD = 'mean_std_match'; set('s_swing', 0.65); set('s_sm', 10); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'const13')   { CURRENT_METHOD = 'const_shift'; set('s_sm', 0); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = false; }
  else if (p === 'meanstd')   { CURRENT_METHOD = 'mean_std_match'; set('s_swing', 1.00); set('s_sm', 0); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = false; }
  else if (p === 'mora2')     { CURRENT_METHOD = 'mora_2level_spline'; set('s_mstep', 3.8); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'hybrid')    { CURRENT_METHOD = 'hybrid_mora'; set('s_mstep', 3.8); set('s_swing', 0.70); set('s_decl', 2.4); set('s_tail', 1.0); set('s_tempo', 1.00); document.getElementById('c_clamp').checked = true; }
  else if (p === 'raw')       { CURRENT_METHOD = 'no_method'; }
  renderActiveFigures();
  updateCurve();
}

async function loadClip() {
  const cid = document.getElementById('clipSel').value;
  const r = await fetch('/api/clip_info?clip=' + encodeURIComponent(cid));
  CUR_CLIP = await r.json();
  ANCHORS = [];
  document.getElementById('clipText').textContent = 'Transcript: ' + (CUR_CLIP.text || '') + `  (${CUR_CLIP.dur_s}s, source med ${CUR_CLIP.src_med_hz} Hz)`;
  document.getElementById('srcAudio').src = '/api/src_wav?clip=' + encodeURIComponent(cid);
  await updateCurve();
}

let _curveTimer = null;
async function updateCurve() {
  syncSliderLabels();
  if (!CUR_CLIP) return;
  clearTimeout(_curveTimer);
  _curveTimer = setTimeout(async () => {
    const r = await fetch('/api/preview_f0', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({clip: CUR_CLIP.id, params: getParams()}),
    });
    const d = await r.json();
    CUR_F0 = d.f0;
    CUR_UAIR = d.u_air || [];
    CUR_SAG = d.sag_db || [];
    CUR_DELTA = d.delta_non_med_st || [];
    CUR_RMS = d.rms_db || [];
    drawCanvas();
  }, 40);
}

function autoPlaceAnchors() {
  if (!CUR_CLIP) return;
  ANCHORS = [];
  const dur = CUR_CLIP.dur_s;
  const n = Math.min(14, Math.max(6, Math.round(dur / 0.6)));
  for (let i = 0; i <= n; i++) {
    ANCHORS.push({t: +(dur * i / n).toFixed(3), delta_st: 0.0});
  }
  updateCurve();
}

function clearAnchors() {
  ANCHORS = [];
  updateCurve();
}

function drawBreathSpans(ctx, W, H, dur, topPad, botPad) {
  const xOf = t => 56 + (t / dur) * (W - 76);
  for (const run of CUR_CLIP.runs) {
    if (run.tok === '<breath>') {
      ctx.fillStyle = 'rgba(56,189,248,0.20)';
      ctx.fillRect(xOf(run.t0), topPad, Math.max(2, xOf(run.t1) - xOf(run.t0)), H - topPad - botPad);
    }
  }
}

function drawCanvas() {
  if (!CUR_CLIP) return;
  const dur = CUR_CLIP.dur_s;
  const xOf = (t, W) => 56 + (t / dur) * (W - 76);

  // ===== SUBPLOT 1: PURE PITCH (Hz) =====
  const cvs = document.getElementById('f0Canvas');
  const ctx = cvs.getContext('2d');
  const W = cvs.width, H = cvs.height;
  ctx.clearRect(0, 0, W, H);
  const minHz = 60, maxHz = 460;
  const yOf = hz => H - 24 - ((hz - minHz) / (maxHz - minHz)) * (H - 48);

  const td = TARGET_DEFAULTS[document.getElementById('tgtSel').value] || TARGET_DEFAULTS.Nahida;
  ctx.fillStyle = 'rgba(16,185,129,0.14)';
  ctx.fillRect(56, yOf(td.ceil), W - 76, yOf(td.floor) - yOf(td.ceil));

  ctx.strokeStyle = 'rgba(148,163,184,0.18)';
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px monospace';
  for (let hz = 100; hz <= 450; hz += 50) {
    const y = yOf(hz);
    ctx.beginPath(); ctx.moveTo(56, y); ctx.lineTo(W - 20, y); ctx.stroke();
    ctx.fillText(hz + 'Hz', 6, y + 4);
  }

  drawBreathSpans(ctx, W, H, dur, 20, 24);
  for (const run of CUR_CLIP.runs) {
    if ((run.t1 - run.t0) >= 0.045 && run.tok !== '<sil>') {
      ctx.fillStyle = run.tok === '<breath>' ? '#38bdf8' : '#cbd5e1';
      ctx.font = '10px monospace';
      ctx.fillText(run.tok === '<breath>' ? 'BR' : run.tok, xOf((run.t0 + run.t1) / 2, W) - 5, 13);
    }
  }

  const plotArr = (arr, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    let pen = false;
    for (let i = 0; i < arr.length; i++) {
      const hz = arr[i];
      if (hz > 45) {
        const x = xOf((i / Math.max(1, arr.length - 1)) * dur, W);
        const y = yOf(Math.min(maxHz, Math.max(minHz, hz)));
        if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
      } else pen = false;
    }
    ctx.stroke();
  };
  plotArr(CUR_CLIP.f0_ds, '#64748b', 2.0);
  plotArr(CUR_F0, '#10b981', 3.0);

  // Manual pitch anchors
  if (ANCHORS.length >= 2) {
    ctx.strokeStyle = 'rgba(245,158,11,0.55)'; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ANCHORS.forEach((a, idx) => {
      const y = yOf(td.med * Math.pow(2, a.delta_st / 12));
      if (idx === 0) ctx.moveTo(xOf(a.t, W), y); else ctx.lineTo(xOf(a.t, W), y);
    });
    ctx.stroke(); ctx.setLineDash([]);
  }
  ANCHORS.forEach((a) => {
    const x = xOf(a.t, W);
    const y = yOf(td.med * Math.pow(2, a.delta_st / 12));
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = '#fef3c7'; ctx.font = '10px monospace';
    ctx.fillText((a.delta_st >= 0 ? '+' : '') + a.delta_st.toFixed(1) + 'st', x - 14, y - 10);
  });

  // ===== SUBPLOT 2: ACCUMULATED PITCH ADJUSTMENT (EXCLUDING TARGET MEDIAN, st) =====
  const dCvs = document.getElementById('deltaCanvas');
  const dCtx = dCvs.getContext('2d');
  const dW = dCvs.width, dH = dCvs.height;
  dCtx.clearRect(0, 0, dW, dH);
  const stMin = -7.5, stMax = 7.5;
  const ySt = st => dH - 22 - ((st - stMin) / (stMax - stMin)) * (dH - 36);

  drawBreathSpans(dCtx, dW, dH, dur, 10, 22);
  dCtx.font = '11px monospace';
  for (const st of [-6, -3, 0, 3, 6]) {
    const y = ySt(st);
    dCtx.strokeStyle = st === 0 ? 'rgba(226,232,240,0.45)' : 'rgba(148,163,184,0.16)';
    dCtx.lineWidth = st === 0 ? 1.4 : 1.0;
    dCtx.beginPath(); dCtx.moveTo(56, y); dCtx.lineTo(dW - 20, y); dCtx.stroke();
    dCtx.fillStyle = st === 0 ? '#e2e8f0' : '#94a3b8';
    dCtx.fillText((st > 0 ? '+' : '') + st + 'st', 8, y + 4);
  }

  if (CUR_DELTA.length > 1) {
    // Shaded positive (teal) / negative (rose) adjustment area vs 0 st baseline
    const y0 = ySt(0);
    for (let i = 1; i < CUR_DELTA.length; i++) {
      const a = CUR_DELTA[i - 1], b = CUR_DELTA[i];
      if (a === null || b === null || !isFinite(a) || !isFinite(b)) continue;
      const x1 = xOf(((i - 1) / (CUR_DELTA.length - 1)) * dur, dW);
      const x2 = xOf((i / (CUR_DELTA.length - 1)) * dur, dW);
      const y1 = ySt(Math.max(stMin, Math.min(stMax, a)));
      const y2 = ySt(Math.max(stMin, Math.min(stMax, b)));
      dCtx.fillStyle = ((a + b) * 0.5 >= 0) ? 'rgba(45,212,191,0.22)' : 'rgba(251,113,133,0.22)';
      dCtx.beginPath(); dCtx.moveTo(x1, y0); dCtx.lineTo(x1, y1); dCtx.lineTo(x2, y2); dCtx.lineTo(x2, y0); dCtx.closePath(); dCtx.fill();
    }
    dCtx.strokeStyle = '#2dd4bf';
    dCtx.lineWidth = 2.4;
    dCtx.beginPath();
    let pen = false;
    for (let i = 0; i < CUR_DELTA.length; i++) {
      const v = CUR_DELTA[i];
      if (v !== null && isFinite(v)) {
        const x = xOf((i / (CUR_DELTA.length - 1)) * dur, dW);
        const y = ySt(Math.max(stMin, Math.min(stMax, v)));
        if (!pen) { dCtx.moveTo(x, y); pen = true; } else dCtx.lineTo(x, y);
      } else pen = false;
    }
    dCtx.stroke();
  }

  // ===== SUBPLOT 3: ENERGY (RMS dBFS, SAG dB) & CUMULATIVE USED LUNG AIR (0..100%) =====
  const eCvs = document.getElementById('energyCanvas');
  const eCtx = eCvs.getContext('2d');
  const eW = eCvs.width, eH = eCvs.height;
  eCtx.clearRect(0, 0, eW, eH);
  const yPct = p => eH - 22 - Math.max(0, Math.min(1, p)) * (eH - 36);

  drawBreathSpans(eCtx, eW, eH, dur, 10, 22);
  eCtx.font = '11px monospace';
  for (const pct of [0, 0.25, 0.5, 0.75, 1.0]) {
    const y = yPct(pct);
    eCtx.strokeStyle = 'rgba(148,163,184,0.16)';
    eCtx.lineWidth = 1.0;
    eCtx.beginPath(); eCtx.moveTo(56, y); eCtx.lineTo(eW - 20, y); eCtx.stroke();
    eCtx.fillStyle = '#c084fc';
    eCtx.fillText(Math.round(pct * 100) + '%', 10, y + 4);
  }
  // Time ticks on bottom subplot
  eCtx.fillStyle = '#94a3b8';
  for (let t = 0; t <= dur; t += 1.0) {
    eCtx.fillText(t.toFixed(0) + 's', xOf(t, eW) - 5, eH - 6);
  }

  // Used Lung Air (0..100% purple fill)
  if (CUR_UAIR.length > 1) {
    eCtx.fillStyle = 'rgba(168,85,247,0.24)';
    eCtx.strokeStyle = '#c084fc';
    eCtx.lineWidth = 2.0;
    eCtx.beginPath();
    eCtx.moveTo(xOf(0, eW), yPct(0));
    for (let i = 0; i < CUR_UAIR.length; i++) {
      eCtx.lineTo(xOf((i / (CUR_UAIR.length - 1)) * dur, eW), yPct(CUR_UAIR[i]));
    }
    eCtx.lineTo(xOf(dur, eW), yPct(0));
    eCtx.closePath();
    eCtx.fill();
    eCtx.stroke();
  }
  // Frame RMS dBFS mapped [-60..-5 dB] -> [0..1] (cyan line)
  if (CUR_RMS.length > 1) {
    eCtx.strokeStyle = 'rgba(56,189,248,0.75)';
    eCtx.lineWidth = 1.4;
    eCtx.beginPath();
    for (let i = 0; i < CUR_RMS.length; i++) {
      const x = xOf((i / (CUR_RMS.length - 1)) * dur, eW);
      const y = yPct((CUR_RMS[i] + 60.0) / 55.0);
      if (i === 0) eCtx.moveTo(x, y); else eCtx.lineTo(x, y);
    }
    eCtx.stroke();
  }
  // Energy Sag dB mapped [0..20 dB] -> [0..1] (yellow line)
  if (CUR_SAG.length > 1) {
    eCtx.strokeStyle = '#fbbf24';
    eCtx.lineWidth = 1.6;
    eCtx.beginPath();
    for (let i = 0; i < CUR_SAG.length; i++) {
      const x = xOf((i / (CUR_SAG.length - 1)) * dur, eW);
      const y = yPct(CUR_SAG[i] / 20.0);
      if (i === 0) eCtx.moveTo(x, y); else eCtx.lineTo(x, y);
    }
    eCtx.stroke();
  }
}

// Mouse interaction for pitch canvas
const cvs = document.getElementById('f0Canvas');
function canvasPos(e) {
  const r = cvs.getBoundingClientRect();
  return [(e.clientX - r.left) * (cvs.width / r.width), (e.clientY - r.top) * (cvs.height / r.height)];
}
cvs.addEventListener('contextmenu', e => {
  e.preventDefault();
  if (!CUR_CLIP) return;
  const [mx, my] = canvasPos(e);
  const dur = CUR_CLIP.dur_s;
  const td = TARGET_DEFAULTS[document.getElementById('tgtSel').value] || TARGET_DEFAULTS.Nahida;
  const xOf = t => 56 + (t / dur) * (cvs.width - 76);
  const yOf = hz => cvs.height - 24 - ((hz - 60) / 400) * (cvs.height - 48);
  let best = -1, bd = 18;
  ANCHORS.forEach((a, i) => {
    const d = Math.hypot(xOf(a.t) - mx, yOf(td.med * Math.pow(2, a.delta_st / 12)) - my);
    if (d < bd) { bd = d; best = i; }
  });
  if (best >= 0) { ANCHORS.splice(best, 1); updateCurve(); }
});
cvs.addEventListener('mousedown', e => {
  if (e.button !== 0 || !CUR_CLIP) return;
  const [mx, my] = canvasPos(e);
  const dur = CUR_CLIP.dur_s;
  const td = TARGET_DEFAULTS[document.getElementById('tgtSel').value] || TARGET_DEFAULTS.Nahida;
  const xOf = t => 56 + (t / dur) * (cvs.width - 76);
  const yOf = hz => cvs.height - 24 - ((hz - 60) / 400) * (cvs.height - 48);
  const hzOfY = y => 60 + ((cvs.height - 24 - y) / (cvs.height - 48)) * 400;
  let best = -1, bd = 16;
  ANCHORS.forEach((a, i) => {
    const d = Math.hypot(xOf(a.t) - mx, yOf(td.med * Math.pow(2, a.delta_st / 12)) - my);
    if (d < bd) { bd = d; best = i; }
  });
  if (best >= 0) { DRAG_IDX = best; return; }
  const t = Math.max(0, Math.min(dur, ((mx - 56) / (cvs.width - 76)) * dur));
  const hz = Math.max(100, Math.min(440, hzOfY(my)));
  const st = Math.max(-8, Math.min(8, 12 * Math.log2(hz / td.med)));
  ANCHORS.push({t: +t.toFixed(3), delta_st: +st.toFixed(2)});
  ANCHORS.sort((a, b) => a.t - b.t);
  DRAG_IDX = ANCHORS.findIndex(a => Math.abs(a.t - t) < 1e-3);
  updateCurve();
});
window.addEventListener('mousemove', e => {
  if (DRAG_IDX < 0 || !CUR_CLIP) return;
  const [mx, my] = canvasPos(e);
  const dur = CUR_CLIP.dur_s;
  const td = TARGET_DEFAULTS[document.getElementById('tgtSel').value] || TARGET_DEFAULTS.Nahida;
  const hzOfY = y => 60 + ((cvs.height - 24 - y) / (cvs.height - 48)) * 400;
  const hz = Math.max(100, Math.min(440, hzOfY(my)));
  ANCHORS[DRAG_IDX].t = +Math.max(0, Math.min(dur, ((mx - 56) / (cvs.width - 76)) * dur)).toFixed(3);
  ANCHORS[DRAG_IDX].delta_st = +Math.max(-8, Math.min(8, 12 * Math.log2(hz / td.med))).toFixed(2);
  drawCanvas();
});
window.addEventListener('mouseup', () => {
  if (DRAG_IDX >= 0) { DRAG_IDX = -1; ANCHORS.sort((a, b) => a.t - b.t); updateCurve(); }
});

async function playSine() {
  if (!CUR_CLIP) return;
  document.getElementById('studioStatus').textContent = 'Synthesizing pure sine F0...';
  const r = await fetch('/api/synth_sine', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({clip: CUR_CLIP.id, params: getParams()}),
  });
  const blob = await r.blob();
  const el = document.getElementById('sineOut');
  el.src = URL.createObjectURL(blob);
  el.play();
  document.getElementById('studioStatus').textContent = 'Pure sine ready!';
}

let LAST_VOICE_BLOB = null;
async function synthVoice() {
  if (!CUR_CLIP) return;
  const stEl = document.getElementById('studioStatus');
  stEl.textContent = 'Running 176M U-ViT + BigVGAN-v2 on RTX 4070 SUPER (low-VRAM swap)...';
  const t0 = performance.now();
  try {
    const r = await fetch('/api/synth_voice', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({clip: CUR_CLIP.id, params: getParams()}),
    });
    if (!r.ok) {
      const txt = await r.text();
      stEl.textContent = `Error ${r.status}: ${txt.slice(0, 180)}`;
      return;
    }
    const blob = await r.blob();
    LAST_VOICE_BLOB = blob;
    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    const el = document.getElementById('voiceOut');
    el.src = URL.createObjectURL(blob);
    el.play();
    stEl.textContent = `Synthesized on GPU in ${dt}s!`;
  } catch (err) {
    stEl.textContent = 'Request failed: ' + err;
  }
}

async function saveTake() {
  if (!CUR_CLIP) return;
  const name = prompt('Name for this manual snapshot:', `${CUR_CLIP.id}_${document.getElementById('presetSel').value}`);
  if (!name) return;
  const r = await fetch('/api/save_take', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, clip: CUR_CLIP.id, params: getParams()}),
  });
  const d = await r.json();
  const box = document.getElementById('savedTakes');
  box.innerHTML = `<div class="take-item"><b>${d.name}</b> (${d.params.target} · ${d.params.encoder} · ${d.params.method})<br>
    Voice: <audio controls src="/lab/manual_takes/${d.wav}"></audio>
    Sine: <audio controls src="/lab/manual_takes/${d.sine}"></audio></div>` + box.innerHTML;
}

async function loadLabResults() {
  const r = await fetch('/api/lab_results');
  const d = await r.json();
  if (!d.records || !d.records.length) {
    document.getElementById('encSummary').innerHTML = '<div class="card">Lab benchmark still running — refresh in ~30s!</div>';
    return;
  }
  const renderTab = (tabKey, sumId, cardsId, withSine) => {
    const sub = d.records.filter(x => x.tab === tabKey);
    // Summary table
    const bySys = {};
    sub.forEach(x => { (bySys[x.system] ||= []).push(x); });
    const avg = (arr, k) => {
      const vs = arr.map(x => x.metrics?.[k]).filter(v => typeof v === 'number' && isFinite(v));
      return vs.length ? vs.reduce((a,b)=>a+b,0)/vs.length : NaN;
    };
    let tbl = '<div class="card" style="margin-bottom:14px;"><table><tr><th>System</th><th>Anti-Male ↑</th><th>Sim Tgt ↑</th><th>Sim Src ↓</th><th>JA CER ↓</th><th>flat 1-4k ↓</th><th>F0 Hz (r)</th></tr>';
    Object.keys(bySys).sort().forEach(s => {
      const g = bySys[s];
      tbl += `<tr><td><b>${s}</b></td><td><b>${avg(g,'anti_male_margin').toFixed(3)}</b></td><td>${avg(g,'sim_tgt').toFixed(3)}</td><td>${avg(g,'sim_src').toFixed(3)}</td><td><b>${(avg(g,'cer')*100).toFixed(1)}%</b></td><td>${avg(g,'flat_1_4k').toFixed(3)}</td><td>${avg(g,'conv_med_f0_hz').toFixed(0)} (${avg(g,'f0_corr').toFixed(2)})</td></tr>`;
    });
    tbl += '</table></div>';
    document.getElementById(sumId).innerHTML = tbl;

    // Group by pair_key
    const byPk = {};
    sub.forEach(x => { (byPk[x.pair_key] ||= []).push(x); });
    let html = '';
    Object.keys(byPk).forEach(pk => {
      const grp = byPk[pk].sort((a,b) => a.system.localeCompare(b.system));
      const f = grp[0];
      const srcRel = '/lab/wavs/' + f.src_wav.split('/').pop();
      html += `<div class="card" style="margin-bottom:14px;">
        <div style="margin-bottom:8px;"><b>${pk}</b> &nbsp; <span style="color:#fde68a; font-size:12px;">${f.gt_text}</span></div>
        <div class="row" style="margin-bottom:10px;">
          <div style="flex:1;"><label>SOURCE (${f.src_speaker})</label><audio controls preload="none" src="${srcRel}"></audio></div>
          <div style="flex:1;"><label>REAL TARGET VOICE (${f.tgt_speaker})</label><audio controls preload="none" src="/api/target_ref?target=${encodeURIComponent(f.tgt_speaker)}"></audio></div>
        </div>
        <div class="ctrl-grid">`;
      grp.forEach(item => {
        const wRel = '/lab/wavs/' + item.wav_path.split('/').pop();
        const m = item.metrics || {};
        const sineHtml = (withSine && item.sine_wav) ? `<label style="margin-top:4px;">Pure Sine F0</label><audio controls preload="none" src="/lab/wavs/${item.sine_wav.split('/').pop()}"></audio>` : '';
        html += `<div class="take-item">
          <div style="font-weight:700; font-size:12px; color:#93c5fd;">${item.system}</div>
          <div style="font-size:11px; color:#cbd5e1; margin:3px 0;">
            <span class="badge">AntiM ${(m.anti_male_margin||0).toFixed(2)}</span>
            <span class="badge">SimT ${(m.sim_tgt||0).toFixed(2)}</span>
            <span class="badge">CER ${((m.cer||0)*100).toFixed(1)}%</span>
            <span class="badge">${(m.conv_med_f0_hz||0).toFixed(0)}Hz</span>
          </div>
          <audio controls preload="none" src="${wRel}"></audio>
          ${sineHtml}
        </div>`;
      });
      html += '</div></div>';
    });
    document.getElementById(cardsId).innerHTML = html;
  };
  renderTab('encoder_ab', 'encSummary', 'encCards', false);
  renderTab('simple_f0', 'f0Summary', 'f0Cards', true);
  await loadCrazyResults();
}

async function loadCrazyResults() {
  const r = await fetch('/api/crazy_results');
  const d = await r.json();
  const recs = d.records || [];
  if (!recs.length) {
    document.getElementById('crazySummary').innerHTML = '<div class="card">No crazy lab results yet.</div>';
    return;
  }
  const bySys = {};
  recs.forEach(x => { (bySys[x.system] ||= []).push(x); });
  let tbl = '<div class="card" style="margin-bottom:14px;"><table><tr><th>System</th><th>Anti-Male ↑</th><th>Sim Tgt ↑</th><th>Sim Src ↓</th><th>JA CER ↓</th><th>flat 1-4k ↓</th><th>2026 (Tgt / Margin / CER)</th><th>2023 (Tgt / Margin / CER)</th><th>Idea</th></tr>';
  Object.keys(bySys).sort().forEach(s => {
    const g = bySys[s];
    const g26 = g.filter(x => x.src_speaker === '34j_2026');
    const g23 = g.filter(x => x.src_speaker === '34j_2023');
    const avg = (arr, k) => arr.length ? arr.reduce((a,b) => a + (b.metrics?.[k] || 0), 0) / arr.length : 0;
    const isBase = s.startsWith('00_') || s.startsWith('01_');
    const bg = isBase ? ' style="background:#0f172a; opacity:0.88;"' : '';
    tbl += `<tr${bg}><td><b>${s}</b></td><td><b>${avg(g,'anti_male_margin')>=0?'+':''}${avg(g,'anti_male_margin').toFixed(3)}</b></td><td>${avg(g,'sim_tgt').toFixed(3)}</td><td>${avg(g,'sim_src').toFixed(3)}</td><td><b>${(avg(g,'cer')*100).toFixed(1)}%</b></td><td>${avg(g,'flat_1_4k').toFixed(3)}</td><td>${avg(g26,'sim_tgt').toFixed(3)} / ${avg(g26,'anti_male_margin')>=0?'+':''}${avg(g26,'anti_male_margin').toFixed(3)} / ${(avg(g26,'cer')*100).toFixed(1)}%</td><td>${avg(g23,'sim_tgt').toFixed(3)} / ${avg(g23,'anti_male_margin')>=0?'+':''}${avg(g23,'anti_male_margin').toFixed(3)} / ${(avg(g23,'cer')*100).toFixed(1)}%</td><td style="font-size:11px; color:#cbd5e1;">${g[0].note || ''}</td></tr>`;
  });
  tbl += '</table></div>';
  document.getElementById('crazySummary').innerHTML = tbl;

  const byPk = {};
  recs.forEach(x => { (byPk[x.pair_key] ||= []).push(x); });
  let html = '';
  Object.keys(byPk).sort().forEach(pk => {
    const grp = byPk[pk].sort((a,b) => a.system.localeCompare(b.system));
    const f = grp[0];
    const srcRel = '/crazy/wavs/' + f.src_wav.split('/').pop();
    html += `<div class="card" style="margin-bottom:14px;">
      <div style="margin-bottom:8px;"><b>${pk}</b> &nbsp; <span style="color:#fde68a; font-size:12px;">${f.gt_text}</span></div>
      <div class="row" style="margin-bottom:10px;">
        <div style="flex:1;"><label>SOURCE (${f.src_speaker})</label><audio controls preload="none" src="${srcRel}"></audio></div>
        <div style="flex:1;"><label>REAL TARGET VOICE (Nahida)</label><audio controls preload="none" src="/api/target_ref?target=Nahida&idx=0"></audio></div>
      </div>
      <div class="ctrl-grid">`;
    grp.forEach(item => {
      const wRel = '/crazy/wavs/' + item.wav_path.split('/').pop();
      const m = item.metrics || {};
      html += `<div class="take-item">
        <div style="font-weight:700; font-size:12px; color:${item.system.startsWith('00_')||item.system.startsWith('01_')?'#94a3b8':'#38bdf8'};">${item.system}</div>
        <div style="font-size:11px; color:#cbd5e1; margin:3px 0;">
          <span class="badge">AntiM ${(m.anti_male_margin||0)>=0?'+':''}${(m.anti_male_margin||0).toFixed(2)}</span>
          <span class="badge">SimT ${(m.sim_tgt||0).toFixed(2)}</span>
          <span class="badge">CER ${((m.cer||0)*100).toFixed(1)}%</span>
          <span class="badge">flat ${(m.flat_1_4k||0).toFixed(3)}</span>
        </div>
        <div style="font-size:10.5px; color:#94a3b8; margin-bottom:4px;">${item.note || ''}</div>
        <audio controls preload="none" src="${wRel}"></audio>
      </div>`;
    });
    html += '</div></div>';
  });
  document.getElementById('crazyCards').innerHTML = html;
  await loadParallelGTResults();
}

async function loadParallelGTResults() {
  const r = await fetch('/api/pgt_results');
  const d = await r.json();
  const recs = d.records || [];
  const f = d.forensics || null;
  if (!recs.length) {
    document.getElementById('pgtSummary').innerHTML = '<div class="card">No Parallel Nahida GT results yet.</div>';
    return;
  }
  if (f) {
    const vu = f.split_metrics?.val7_unseen || {};
    const tr = f.split_metrics?.train20 || {};
    document.getElementById('pgtAutopsy').innerHTML = `<div class="card" style="margin-bottom:14px;">
      <b>Acoustic Ground-Truth Autopsy (27 Exact-Sentence Parallel Pairs, DTW-Aligned)</b>
      <div class="ctrl-grid" style="margin-top:8px;">
        <div class="take-item"><b>Headphone Bleed SNR</b><br><span style="color:#34d399;font-size:18px;font-weight:700;">+${f.mean_bleed_snr_db} dB</span><br><span style="font-size:11px;color:#94a3b8;">Clean mic capture!</span></div>
        <div class="take-item"><b>DTW Phoneme Match</b><br><span style="color:#38bdf8;font-size:18px;font-weight:700;">${f.phon_acc_nonsil_pct}%</span><br><span style="font-size:11px;color:#94a3b8;">Non-silence exact 46-cls</span></div>
        <div class="take-item"><b>Exact F0 Gap &amp; Swing</b><br><span style="color:#f472b6;font-size:15px;font-weight:700;">+${f.f0_med_shift_st} st</span><br><span style="font-size:11px;color:#94a3b8;">Swing: Nahida ${f.f0_swing_ref_st}st vs You ${f.f0_swing_usr_st}st</span></div>
        <div class="take-item"><b>RMS→F0 Sag Slope</b><br><span style="color:#fbbf24;font-size:15px;font-weight:700;">5× steeper!</span><br><span style="font-size:11px;color:#94a3b8;">Nahida +${f.f0_rms_slope_ref_st_per_db} vs You +${f.f0_rms_slope_usr_st_per_db} st/dB</span></div>
        <div class="take-item"><b>Kotoba Cos (Unseen 7)</b><br><span style="color:#34d399;font-size:15px;font-weight:700;">${vu.cos_raw} → ${vu.cos_mlp}</span><br><span style="font-size:11px;color:#94a3b8;">Raw → Conv-MLP (Train: ${tr.cos_mlp})</span></div>
      </div>
    </div>`;
  }

  const bySys = {};
  recs.forEach(x => { (bySys[x.system] ||= []).push(x); });
  const avg = (arr, k) => arr.length ? arr.reduce((a,b) => a + (b.metrics?.[k] || 0), 0) / arr.length : 0;
  let tbl = '<div class="card" style="margin-bottom:14px;"><table><tr><th>Rung / System</th><th>UNSEEN SimT ↑</th><th>UNSEEN AntiM ↑</th><th>UNSEEN CER ↓</th><th>OVERFIT SimT ↑</th><th>OVERFIT AntiM ↑</th><th>OVERFIT CER ↓</th><th>flat 1-4k ↓</th><th>Description</th></tr>';
  Object.keys(bySys).sort().forEach(s => {
    const g = bySys[s];
    const gu = g.filter(x => x.split === 'unseen');
    const go = g.filter(x => x.split === 'overfit_train');
    const hl = s.startsWith('08_') ? ' style="background:rgba(16,185,129,0.16);"' : (s.startsWith('00_')||s.startsWith('01_')||s.startsWith('02_') ? ' style="background:#0f172a;opacity:0.9;"' : '');
    tbl += `<tr${hl}><td><b>${s}</b></td><td><b>${avg(gu,'sim_tgt').toFixed(3)}</b></td><td><b>${avg(gu,'anti_male_margin')>=0?'+':''}${avg(gu,'anti_male_margin').toFixed(3)}</b></td><td><b>${(avg(gu,'cer')*100).toFixed(1)}%</b></td><td>${avg(go,'sim_tgt').toFixed(3)}</td><td>${avg(go,'anti_male_margin')>=0?'+':''}${avg(go,'anti_male_margin').toFixed(3)}</td><td>${(avg(go,'cer')*100).toFixed(1)}%</td><td>${avg(g,'flat_1_4k').toFixed(3)}</td><td style="font-size:11px;color:#cbd5e1;">${g[0].note || ''}</td></tr>`;
  });
  tbl += '</table></div>';
  document.getElementById('pgtSummary').innerHTML = tbl;

  const byPk = {};
  recs.forEach(x => { (byPk[x.pair_key] ||= []).push(x); });
  let html = '';
  Object.keys(byPk).sort().forEach(pk => {
    const grp = byPk[pk].sort((a,b) => a.system.localeCompare(b.system));
    const f0 = grp[0];
    const srcRel = '/pgt/wavs/' + f0.src_wav.split('/').pop();
    const refRel = '/pgt/wavs/' + f0.ref_wav.split('/').pop();
    const tagCol = f0.split === 'unseen' ? '#34d399' : '#c084fc';
    html += `<div class="card" style="margin-bottom:14px;">
      <div style="margin-bottom:8px;"><b style="color:${tagCol};">${pk}</b> &nbsp; <span style="color:#fde68a; font-size:12px;">${f0.gt_text}</span></div>
      <div class="row" style="margin-bottom:10px;">
        <div style="flex:1;"><label>YOUR SHADOWED RECORDING</label><audio controls preload="none" src="${srcRel}"></audio></div>
        <div style="flex:1;"><label>GROUND-TRUTH REAL NAHIDA (EXACT SAME LINE!)</label><audio controls preload="none" src="${refRel}"></audio></div>
      </div>
      <div class="ctrl-grid">`;
    grp.forEach(item => {
      const wRel = '/pgt/wavs/' + item.wav_path.split('/').pop();
      const m = item.metrics || {};
      const col = item.system.startsWith('08_') ? '#34d399' : (item.system.startsWith('00_')||item.system.startsWith('01_')||item.system.startsWith('02_') ? '#f472b6' : '#38bdf8');
      html += `<div class="take-item">
        <div style="font-weight:700; font-size:12px; color:${col};">${item.system}</div>
        <div style="font-size:11px; color:#cbd5e1; margin:3px 0;">
          <span class="badge">AntiM ${(m.anti_male_margin||0)>=0?'+':''}${(m.anti_male_margin||0).toFixed(2)}</span>
          <span class="badge">SimT ${(m.sim_tgt||0).toFixed(2)}</span>
          <span class="badge">CER ${((m.cer||0)*100).toFixed(1)}%</span>
          <span class="badge">flat ${(m.flat_1_4k||0).toFixed(3)}</span>
        </div>
        <div style="font-size:10.5px; color:#94a3b8; margin-bottom:4px;">${item.note || ''}</div>
        <audio controls preload="none" src="${wRel}"></audio>
      </div>`;
    });
    html += '</div></div>';
  });
  document.getElementById('pgtCards').innerHTML = html;

  // Render Ranked DTW-Aligned Pitch-Only Gallery (Highest -> Lowest Match, ZERO mel spectrograms!)
  const pgr = await fetch('/api/pgt_pitch_gallery');
  const pgd = await pgr.json();
  if (pgd && pgd.selected && pgd.selected.length) {
    let ghtml = `<div class="card" style="margin-bottom:14px;">
      <b>🎵 DTW-Aligned Pitch-Only Comparison: Me vs Ground Truth (Sorted Highest Match → Lowest Match, 9 Selected of ${pgd.total_clips})</b>
      <div class="sub" style="margin-bottom:8px;"><b>Zero mel spectrograms!</b> Pure F0 curves only (Real Nahida Pink vs My DTW-Aligned F0 Cyan, pure clip-median shift only). Voice A/B fixes <code>c_nahida</code> identically so <b>100% of what you hear is PITCH ONLY</b>, plus Pure Sine-Wave F0 melodies!</div>
      <img src="/pgt/pitch_gallery/pitch_leaderboard_27clips.png" style="max-width:100%; border-radius:8px; margin:6px 0 14px; background:#fff;" onerror="this.style.display='none'">`;
    pgd.selected.forEach(item => {
      const tCol = item.tier === 'TOP MATCH' ? '#10b981' : (item.tier === 'MID MATCH' ? '#38bdf8' : '#f43f5e');
      ghtml += `<div style="margin-top:14px; border-top:1px solid var(--border); padding-top:12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
          <div>
            <span class="badge" style="background:${tCol}; color:#0f172a; border:none;">#${item.rank} / ${item.of_total} · ${item.tier}</span>
            <b style="color:#f8fafc; font-size:14px;">Clip ${item.stem}</b> &nbsp;
            <span style="color:#fde68a; font-size:13px;">${item.text}</span>
          </div>
          <div style="font-size:11.5px; color:#cbd5e1;">
            <span class="badge">r = ${item.f0_corr>=0?'+':''}${item.f0_corr.toFixed(3)}</span>
            <span class="badge">MAE = ${item.f0_mae_st.toFixed(2)} st</span>
            <span class="badge">±1.5st = ${item.within_15st_pct.toFixed(0)}%</span>
            <span class="badge">Swing: Nah ${item.swing_ref_st}st vs Me ${item.swing_usr_st}st</span>
          </div>
        </div>
        <img src="/pgt/pitch_gallery/plots/${item.plot_png}" style="max-width:100%; border-radius:8px; margin:4px 0 8px; background:#fff;">
        <div class="ctrl-grid">
          <div class="take-item">
            <div style="font-weight:700; font-size:11.5px; color:#f472b6;">1. Real Nahida GT (Original)</div>
            <audio controls preload="none" src="/pgt/pitch_gallery/wavs/${item.wav_gt_nahida}"></audio>
          </div>
          <div class="take-item">
            <div style="font-weight:700; font-size:11.5px; color:#ec4899;">2. Pitch-Only: Ground-Truth Nahida F0</div>
            <audio controls preload="none" src="/pgt/pitch_gallery/wavs/${item.wav_voice_pitch_gt}"></audio>
          </div>
          <div class="take-item">
            <div style="font-weight:700; font-size:11.5px; color:#38bdf8;">3. Pitch-Only: MY DTW-Aligned F0</div>
            <audio controls preload="none" src="/pgt/pitch_gallery/wavs/${item.wav_voice_pitch_me}"></audio>
          </div>
          <div class="take-item">
            <div style="font-weight:700; font-size:11.5px; color:#f9a8d4;">4. Pure Sine Wave: Nahida F0</div>
            <audio controls preload="none" src="/pgt/pitch_gallery/wavs/${item.wav_sine_pitch_gt}"></audio>
          </div>
          <div class="take-item">
            <div style="font-weight:700; font-size:11.5px; color:#7dd3fc;">5. Pure Sine Wave: MY DTW F0</div>
            <audio controls preload="none" src="/pgt/pitch_gallery/wavs/${item.wav_sine_pitch_me}"></audio>
          </div>
          <div class="take-item">
            <div style="font-weight:700; font-size:11.5px; color:#94a3b8;">6. My Original Shadowing</div>
            <audio controls preload="none" src="/pgt/pitch_gallery/wavs/${item.wav_src_me}"></audio>
          </div>
        </div>
      </div>`;
    });
    ghtml += '</div>';
    document.getElementById('pgtPitchGallery').innerHTML = ghtml;
  }

  // Render 4-Way Pitch & Loudness Geometry + Full 2^3 = 8 Factorial Probe Cube (00014, 00132, 00189, 00030!)
  const cr = await fetch('/api/pgt_cube');
  const cd = await cr.json();
  if (cd && cd.records && cd.records.length) {
    const kl = cd.kotoba_loudness_reaction || [];
    const me = cd.factorial_main_effects || {};
    const csum = cd.code_summary || [];
    let chtml = `<div class="card" style="margin-bottom:14px;">
      <b>🧊 Full 2³ = 8 Factorial Probe Cube (Content × Pitch × Loudness RMS) + Kotoba Loudness Test</b>
      <div class="sub" style="margin-bottom:8px;">Every single combination of <code>(Content c, Pitch F0/UV, Loudness RMS) ∈ {Nahida (N), User (U)}³</code> with <code>drop_rms_infer=False</code> — PLUS <b>8_UNN_prekotoba_env</b> (dynamically loudness-matching your waveform to Nahida <i>BEFORE</i> Kotoba)!</div>
      <div style="font-size:12.5px; color:#93c5fd; font-weight:700; margin-top:4px;">1. Simultaneous 4-Variable Geometry: (Pitch_you, Loudness_you) ↔ (Pitch_Nahida, Loudness_Nahida)</div>
      <img src="/pgt/pitch_loudness_4way/pitch_loudness_4way_geometry.png" style="max-width:100%; border-radius:8px; margin:6px 0 10px; background:#fff;" onerror="this.style.display='none'">
      <img src="/pgt/pitch_loudness_4way/pitch_loudness_4way_timeseries.png" style="max-width:100%; border-radius:8px; margin:6px 0 12px; background:#fff;" onerror="this.style.display='none'">
      <div style="font-size:12.5px; color:#93c5fd; font-weight:700; margin-top:6px;">2. Exact 2³ = 8 Factorial Results &amp; 3-Way Main Effects (ANOVA)</div>
      <img src="/pgt/cube_2x2x2/cube_2x2x2_summary.png" style="max-width:100%; border-radius:8px; margin:6px 0 10px; background:#fff;" onerror="this.style.display='none'">
      <table><tr><th>Code</th><th>Content c</th><th>Pitch F0/UV</th><th>Loudness RMS</th><th>4-Clip SimT ↑</th><th>4-Clip AntiM ↑</th><th>4-Clip CER ↓</th><th>00014 SimT / AntiM / CER</th><th>Description</th></tr>`;
    csum.forEach(r => {
      const hl = r.code.startsWith('8_') ? ' style="background:rgba(16,185,129,0.16);"' : (r.code === '0_NNN' ? ' style="background:#0f172a;"' : '');
      chtml += `<tr${hl}><td><b>${r.code}</b></td><td>${r.axis_c}</td><td>${r.axis_f0}</td><td>${r.axis_rms}</td><td><b>${r.sim_tgt.toFixed(3)}</b></td><td><b>${r.anti_male>=0?'+':''}${r.anti_male.toFixed(3)}</b></td><td><b>${r.cer_pct.toFixed(1)}%</b></td><td>${r.clip_00014_sim_tgt.toFixed(3)} / ${r.clip_00014_anti_male>=0?'+':''}${r.clip_00014_anti_male.toFixed(3)} / ${r.clip_00014_cer_pct.toFixed(1)}%</td><td style="font-size:11px;color:#cbd5e1;">${r.desc}</td></tr>`;
    });
    chtml += '</table>';

    // Kotoba Loudness-Reaction Table
    if (kl.length) {
      chtml += `<div style="font-size:12px; color:#fde68a; font-weight:700; margin-top:12px;">3. Does Kotoba-v2 React to Sound Loudness? (Global −12 dB vs Dynamic Envelope Warp BEFORE Kotoba)</div>
      <table><tr><th>Clip</th><th>Global −12 dB self_cos</th><th>Dynamic Env (You→Nah) self_cos</th><th>On |ΔL|&gt;4dB Frames</th><th>Cos(User, Nahida) Raw → After Env</th></tr>`;
      kl.forEach(x => {
        chtml += `<tr><td><b>${x.stem}</b></td><td>${x.self_cos_global_m12dB}</td><td>${x.self_cos_dyn_env_user_to_nah}</td><td>${x.self_cos_dyn_env_on_big_gap ?? '-'}</td><td>${x.cos_to_nahida_raw_user} → <b>${x.cos_to_nahida_after_dyn_env}</b> (${x.delta_cos_toward_nahida>=0?'+':''}${x.delta_cos_toward_nahida})</td></tr>`;
      });
      chtml += '</table>';
    }

    const byStemC = {};
    cd.records.forEach(x => { (byStemC[x.stem] ||= []).push(x); });
    ['00014', '00132', '00189', '00030'].forEach(st => {
      const grp = byStemC[st];
      if (!grp) return;
      chtml += `<div style="margin-top:12px; border-top:1px solid var(--border); padding-top:10px;">
        <div style="margin-bottom:6px;"><b style="color:#34d399;">2³ = 8 Factorial Cube — Clip ${st}</b> &nbsp;<span style="color:#fde68a;font-size:12px;">${grp[0].text}</span></div>
        <div class="row" style="margin-bottom:8px;">
          <div style="flex:1;"><label>YOUR SHADOWED RECORDING</label><audio controls preload="none" src="/pgt/cube_2x2x2/wavs/src_user_${st}.wav"></audio></div>
          <div style="flex:1;"><label>GROUND-TRUTH REAL NAHIDA</label><audio controls preload="none" src="/pgt/cube_2x2x2/wavs/gt_real_nahida_${st}.wav"></audio></div>
        </div>
        <div class="ctrl-grid">`;
      grp.forEach(it => {
        const m = it.metrics || {};
        const col = it.code.startsWith('8_') ? '#34d399' : (it.code === '0_NNN' ? '#f472b6' : '#38bdf8');
        chtml += `<div class="take-item">
          <div style="font-weight:700; font-size:12px; color:${col};">${it.code} <span style="font-weight:400;color:#94a3b8;">[c:${it.axis_c} · F0:${it.axis_f0} · RMS:${it.axis_rms}]</span></div>
          <div style="font-size:11px; color:#cbd5e1; margin:3px 0;">
            <span class="badge">AntiM ${(m.anti_male_margin||0)>=0?'+':''}${(m.anti_male_margin||0).toFixed(2)}</span>
            <span class="badge">SimT ${(m.sim_tgt||0).toFixed(2)}</span>
            <span class="badge">CER ${((m.cer||0)*100).toFixed(1)}%</span>
            <span class="badge">flat ${(m.flat_1_4k||0).toFixed(3)}</span>
          </div>
          <div style="font-size:10.5px; color:#94a3b8; margin-bottom:4px;">${it.desc}</div>
          <audio controls preload="none" src="/pgt/cube_2x2x2/wavs/${it.wav}"></audio>
        </div>`;
      });
      chtml += '</div></div>';
    });
    chtml += '</div>';
    document.getElementById('pgtCube').innerHTML = chtml;
  }

  // Render Pure-Physics Softness & Breathiness Autopsy section (00132 zoom + 6 controlled F0/UV probes!)
  const pr = await fetch('/api/pgt_physics');
  const pd = await pr.json();
  const probes = pd.probes || [];
  if (probes.length) {
    const byStem = {};
    probes.forEach(x => { (byStem[x.stem] ||= []).push(x); });
    let phtml = `<div class="card" style="margin-bottom:14px;">
      <b>🔬 Physical &amp; Acoustic Domain-Knowledge Probes: Macro (&lt;2.2 Hz) vs Micro (&gt;2.2 Hz) F0 &amp; UV Split</b>
      <div class="sub" style="margin-bottom:8px;">27-clip physical fingerprint + 6 pure-physics F0/UV probes (fixed Real Nahida <code>c_ref</code>) including the <b>Macro (&lt;2.2 Hz) vs Micro (&gt;2.2 Hz) F0 Smoking-Gun Split</b>!</div>
      <img src="/pgt/physics/population_softness_physics.png" style="max-width:100%; border-radius:8px; margin:6px 0 14px; background:#fff;" onerror="this.style.display='none'">`;
    Object.keys(byStem).sort().forEach(st => {
      const grp = byStem[st];
      phtml += `<div style="margin-top:10px; border-top:1px solid var(--border); padding-top:10px;">
        <div style="margin-bottom:6px;"><b style="color:#f472b6;">Pure-Physics F0/UV Probes — Clip ${st}</b> &nbsp;<span style="color:#fde68a;font-size:12px;">${grp[0].text}</span></div>
        <div class="ctrl-grid">`;
      grp.forEach(it => {
        const col = it.variant.includes('oracle') ? '#f472b6' : (it.variant.includes('macro_nahida') || it.variant.includes('pure_physics') ? '#34d399' : '#38bdf8');
        phtml += `<div class="take-item">
          <div style="font-weight:700; font-size:11.5px; color:${col};">${it.variant}</div>
          <div style="font-size:10.5px; color:#94a3b8; margin:3px 0;">${it.desc}</div>
          <audio controls preload="none" src="/pgt/physics/wavs/${it.wav}"></audio>
        </div>`;
      });
      phtml += '</div></div>';
    });
    phtml += '</div>';
    document.getElementById('pgtPhysics').innerHTML = phtml;
  }
}

function syncSliderLabels() {
  for (const [sid, vid] of [
    ['s_med','v_med'],['s_swing','v_swing'],['s_alift','v_alift'],['s_aknee','v_aknee'],
    ['s_apow','v_apow'],['s_esag','v_esag'],['s_spow','v_spow'],['s_eexp','v_eexp'],
    ['s_lref','v_lref'],['s_decl','v_decl'],['s_tail','v_tail'],['s_sm','v_sm'],
    ['s_mstep','v_mstep'],['s_tempo','v_tempo'],
  ]) {
    document.getElementById(vid).textContent = document.getElementById(sid).value;
  }
}

async function init() {
  const r = await fetch('/api/clips');
  CLIPS = await r.json();
  const sel = document.getElementById('clipSel');
  sel.innerHTML = CLIPS.map(c => `<option value="${c.id}">${c.label}</option>`).join('');
  renderCheatSheetTab();
  renderActiveFigures();
  await onTargetChange();
  await loadClip();
  await loadLabResults();
}
init();
</script>
</body>
</html>
"""


def make_handler(engine: LocalStudioEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                self._send_bytes(STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if u.path == "/api/clips":
                self._send_json([{"id": c["id"], "label": c["label"]} for c in engine.clips.values()])
                return
            if u.path == "/api/clip_info":
                cid = qs.get("clip", [next(iter(engine.clips))])[0]
                c = engine.clips[cid]
                # Downsample f0 slightly (every 2 frames = ~21ms) for snappy canvas redraws
                f0_ds = [round(float(x), 1) for x in c["f0"][::2]]
                self._send_json({
                    "id": c["id"], "label": c["label"], "text": c["text"],
                    "dur_s": c["dur_s"], "src_med_hz": c["src_med_hz"],
                    "f0_ds": f0_ds, "runs": c["runs"], "morae": c["morae"],
                })
                return
            if u.path == "/api/src_wav":
                cid = qs.get("clip", [next(iter(engine.clips))])[0]
                self._send_bytes(wav_to_bytes(engine.clips[cid]["wav"]), "audio/wav")
                return
            if u.path == "/api/target_refs":
                tgt = qs.get("target", ["Nahida"])[0]
                bank = engine.target_ref_bank.get(tgt, [])
                self._send_json([{"idx": x["idx"], "name": x["name"], "dur_s": x["dur_s"]} for x in bank])
                return
            if u.path == "/api/target_ref":
                tgt = qs.get("target", ["Nahida"])[0]
                idx_s = qs.get("idx", [None])[0]
                bank = engine.target_ref_bank.get(tgt, [])
                if idx_s is not None and bank:
                    ri = max(0, min(len(bank) - 1, int(idx_s)))
                    p = Path(bank[ri]["path"])
                else:
                    p = Path(engine.ref_single_wav.get(tgt, engine.ref_single_wav["Nahida"]))
                self._send_bytes(p.read_bytes(), "audio/wav")
                return
            if u.path.startswith("/exp_v6_gal/"):
                rel = u.path[len("/exp_v6_gal/"):]
                fp = (EXP_V6_GAL_DIR / rel).resolve()
                if str(fp).startswith(str(EXP_V6_GAL_DIR.resolve())) and fp.is_file():
                    ctype = "image/png" if fp.suffix == ".png" else ("audio/wav" if fp.suffix == ".wav" else "application/octet-stream")
                    self._send_bytes(fp.read_bytes(), ctype)
                    return
            if u.path == "/api/pgt_pitch_gallery":
                gp = PARALLEL_GT_DIR / "pitch_gallery" / "pitch_gallery.json"
                self._send_json(json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {})
                return
            if u.path == "/api/pgt_cube":
                cp = PARALLEL_GT_DIR / "cube_2x2x2" / "cube_2x2x2_results.json"
                self._send_json(json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {})
                return
            if u.path == "/api/pgt_physics":
                pp = PARALLEL_GT_DIR / "physics" / "physics_probes.json"
                sp = PARALLEL_GT_DIR / "physics" / "softness_physics.json"
                self._send_json({
                    "probes": json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else [],
                    "stats": json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None,
                })
                return
            if u.path == "/api/pgt_results":
                rp = PARALLEL_GT_DIR / "results.json"
                fp = PARALLEL_GT_DIR / "forensics.json"
                recs = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
                foren = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else None
                self._send_json({"records": recs, "forensics": foren})
                return
            if u.path.startswith("/pgt/"):
                rel = u.path[len("/pgt/"):]
                fp = (PARALLEL_GT_DIR / rel).resolve()
                if str(fp).startswith(str(PARALLEL_GT_DIR.resolve())) and fp.is_file():
                    ctype = "audio/wav" if fp.suffix == ".wav" else ("image/png" if fp.suffix == ".png" else "application/octet-stream")
                    self._send_bytes(fp.read_bytes(), ctype)
                    return
            if u.path == "/api/crazy_results":
                rp = CRAZY_DIR / "results.json"
                if rp.exists():
                    self._send_json({"records": json.loads(rp.read_text(encoding="utf-8"))})
                else:
                    self._send_json({"records": []})
                return
            if u.path.startswith("/crazy/"):
                rel = u.path[len("/crazy/"):]
                fp = (CRAZY_DIR / rel).resolve()
                if str(fp).startswith(str(CRAZY_DIR.resolve())) and fp.is_file():
                    ctype = "audio/wav" if fp.suffix == ".wav" else ("image/png" if fp.suffix == ".png" else "application/octet-stream")
                    self._send_bytes(fp.read_bytes(), ctype)
                    return
            if u.path == "/api/lab_results":
                rp = LAB_DIR / "results.json"
                if rp.exists():
                    self._send_json({"records": json.loads(rp.read_text(encoding="utf-8"))})
                else:
                    self._send_json({"records": []})
                return
            if u.path.startswith("/lab/"):
                rel = u.path[len("/lab/"):]
                fp = (LAB_DIR / rel).resolve()
                if str(fp).startswith(str(LAB_DIR.resolve())) and fp.is_file():
                    ctype = "audio/wav" if fp.suffix == ".wav" else ("image/png" if fp.suffix == ".png" else "application/octet-stream")
                    self._send_bytes(fp.read_bytes(), ctype)
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                u = urllib.parse.urlparse(self.path)
                if u.path == "/api/preview_f0":
                    f0_out, _, u_air, sag_db, delta_non_med, rms_db = engine.compute_f0_and_telemetry(body["clip"], body.get("params", {}))
                    self._send_json({
                        "f0": [round(float(x), 1) for x in f0_out[::2]],
                        "u_air": [round(float(x), 3) for x in u_air[::2]],
                        "sag_db": [round(float(x), 2) for x in sag_db[::2]],
                        "delta_non_med_st": [(None if not math.isfinite(float(x)) else round(float(x), 2)) for x in delta_non_med[::2]],
                        "rms_db": [round(float(x), 1) for x in rms_db[::2]],
                    })
                    return
                if u.path == "/api/synth_sine":
                    data = engine.synthesize_sine(body["clip"], body.get("params", {}))
                    self._send_bytes(data, "audio/wav")
                    return
                if u.path == "/api/synth_voice":
                    data, _ = engine.synthesize_voice(body["clip"], body.get("params", {}))
                    self._send_bytes(data, "audio/wav")
                    return
                if u.path == "/api/save_take":
                    safe_name = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in str(body.get("name", "take")))[:64]
                    stamp = int(time.time())
                    base = f"{safe_name}_{stamp}"
                    params = body.get("params", {})
                    v_bytes, _ = engine.synthesize_voice(body["clip"], params)
                    s_bytes = engine.synthesize_sine(body["clip"], params)
                    (SAVED_TAKES_DIR / f"{base}.wav").write_bytes(v_bytes)
                    (SAVED_TAKES_DIR / f"{base}_sine.wav").write_bytes(s_bytes)
                    (SAVED_TAKES_DIR / f"{base}.json").write_text(json.dumps({"clip": body["clip"], "params": params}, indent=2), encoding="utf-8")
                    self._send_json({"name": safe_name, "wav": f"{base}.wav", "sine": f"{base}_sine.wav", "params": params})
                    return
                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                free_gpu()
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, code=500)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    args = ap.parse_args()
    engine = LocalStudioEngine()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[Studio] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
