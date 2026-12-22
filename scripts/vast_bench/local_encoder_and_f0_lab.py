"""Controlled Local CUDA Lab:
1. Anti-Male Encoder Strategy Showdown (IDENTICAL clean mathematical F0 — ZERO broken pitch generator!)
   Compares ALL 7 saved encoder strategies on `34j_2026` & `34j_2023` (utt01 & utt02) -> `Nahida` & `Furina`:
     - `01_expv4_cont_base`           (Continuous VIB-DeMasc 192-d, Zero-RMS)
     - `02_expv4_cont_specialist`     (Continuous VIB-DeMasc Specialist, Zero-RMS)
     - `03_expv5_fsq1000_base`        (Unsupervised Hard FSQ-1000 25Hz Base)
     - `04_expv5_fsq1000_1to1`        (Unsupervised Hard FSQ-1000 1-to-1 RevBT)
     - `05_expv6_pure_phon_zeroshot`  (46-class Phoneme+<breath> Firewall, Zero-Shot E_phon, FSQ4 OFF)
     - `06_expv6_pure_phon_1to1_lora` (46-class Phoneme+<breath> + 1.4MB Source LoRA, FSQ4 OFF)
     - `07_expv6_phon_fsq4_1to1_lora` (46-class Phoneme+<breath> + 4-bit FSQ ON + 1.4MB Source LoRA)

2. Simple Mathematical F0 Method Showdown ("try on yourself" — FIXED best anti-male encoder `06_expv6_pure_phon_1to1_lora`!)
   Tests 7 clean zero-neural F0 methods (plus pure sine-wave F0 audio + plots!) on `34j_2026` & `34j_2023` -> `Nahida`:
     - `f0_01_const_shift_plus13st`   (pure +13 st shift)
     - `f0_02_mean_std_match`         (log-F0 median match, swing 1.0x)
     - `f0_03_compressed_swing_065`   (swing compress 0.65x)
     - `f0_04_decl_undo_tail_lift`    (declination undo + clause-final lift)
     - `f0_05_decl_undo_soft_clamp`   (same + soft [200, 365] Hz clamp + 22ms smooth)
     - `f0_06_mora_2level_spline`     (pure 2-level binary mora L/H PCHIP spline)
     - `f0_07_hybrid_mora_55_tempo`   (55% 2-level mora + 45% decl-undo + 1.12x tempo)

Runs in ~2 minutes locally on RTX 4070 SUPER via `nix develop --command uv run ...`!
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

from voicepaw2.vocoder import BIGVGAN_HOP, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .analyze_speaking_style_and_pitch import synthesize_f0_sine
from .common import DEFAULT_HF_REPO, SR, FourJudgeEvaluator, free_gpu, hf_token, resample_audio, setup_logging
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc
from .exp_v5 import _load_discrete_vc, preprocess_user_wav
from .exp_v6 import (
    BREATH_ID,
    load_ephon_with_optional_lora,
    load_phon_vc,
)
from .f0_simple_methods import SIMPLE_F0_PRESETS, TARGET_F0_DEFAULTS, transform_f0_simple
from .plot_exp_v6_forensics import extract_fcpe_f0
from .qgate import band_forensics


def pull_local_models() -> dict[str, Path]:
    tok = hf_token()
    dl = Path(
        snapshot_download(
            repo_id=DEFAULT_HF_REPO,
            repo_type="model",
            allow_patterns=[
                "exp_v4/checkpoints/massive_base_95spk.pt",
                "exp_v4/checkpoints/nahida_specialist_168m.pt",
                "exp_v4/checkpoints/furina_specialist_168m.pt",
                "exp_v5/checkpoints/fsq1000_25hz_base.pt",
                "exp_v5/checkpoints/fsq1000_34j_2026_to_nahida.pt",
                "exp_v5/checkpoints/fsq1000_34j_2026_to_furina.pt",
                "exp_v5/checkpoints/fsq1000_34j_2023_to_nahida.pt",
                "exp_v5/checkpoints/fsq1000_34j_2023_to_furina.pt",
                "exp_v6/checkpoints/ephon_46cls.*",
                "exp_v6/checkpoints/lora_34j_2026.*",
                "exp_v6/checkpoints/lora_34j_2023.*",
                "exp_v6/checkpoints/lora_34j_joint.*",
                "exp_v6/checkpoints/phon_fsq4_base.*",
            ],
            token=tok,
        )
    )
    return {
        "v4": dl / "exp_v4/checkpoints",
        "v5": dl / "exp_v5/checkpoints",
        "v6": dl / "exp_v6/checkpoints",
    }


def load_target_ref_mels(mel_ext: BigVGANMelSpectrogram, mel_mean: Tensor, mel_std: Tensor, dev: torch.device) -> tuple[dict[str, Tensor], dict[str, list[str]], dict[str, str]]:
    ref_mel: dict[str, Tensor] = {}
    ref_wavs_for_judge: dict[str, list[str]] = {}
    ref_single_wav: dict[str, str] = {}
    bench_root = Path("/home/z/voicepaw2/data/bench_local/wavs")
    for tgt in ("Nahida", "Furina", "Klee"):
        tdir = bench_root / tgt
        if not tdir.exists():
            continue
        wavs = sorted(tdir.glob("*.wav"))
        if not wavs:
            continue
        ref_wavs_for_judge[tgt] = [str(p) for p in wavs[:10]]
        # Pick clean ~3.2s studio clip as reference
        best_p, best_w, best_d = wavs[0], None, 1e9
        for p in wavs[:25]:
            w, sr = sf.read(p, dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != SR:
                w = resample_audio(w, sr, SR)
            diff = abs(len(w) / SR - 3.2)
            if diff < best_d:
                best_d, best_p, best_w = diff, p, w
        assert best_w is not None
        with torch.no_grad():
            m = mel_ext(torch.from_numpy(best_w).float().unsqueeze(0).to(dev))[0]  # (100, T)
        ref_mel[tgt] = ((m[:, : min(m.shape[-1], 300)] - mel_mean) / mel_std).unsqueeze(0)
        ref_single_wav[tgt] = str(best_p)
    return ref_mel, ref_wavs_for_judge, ref_single_wav


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run inside `nix develop` so RTX 4070 SUPER CUDA is active!"
    print(f"=== Running Local Controlled Lab on {torch.cuda.get_device_name(0)} ===", flush=True)

    out_dir = Path("/home/z/voicepaw2/bench_results/exp_v6_local_lab")
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    tok = hf_token()
    ck = pull_local_models()

    # Load prompts
    prompts: dict[int, str] = {}
    for idx, ln in enumerate(Path("/home/z/voicepaw2/data/jvs_parallel100_prompts.txt").read_text(encoding="utf-8").splitlines(), start=1):
        prompts[idx] = ln.split(":", 1)[1].strip() if ":" in ln else ln.strip()

    # Pull 34j_2023 utt01 & utt02 from HF + read 34j_2026 utt01 & utt02 locally
    dl23 = Path(snapshot_download("437aewuh/jvs-34j-2023", repo_type="dataset", allow_patterns=["1.wav", "2.wav", "3.wav"], token=tok))
    u26_dir = Path("/home/z/voicepaw2/data/jvs_34j_2026")

    # Pre-extract Kotoba + FCPE + E_phon posteriors for the 4 source clips (fast!)
    mel_ext = BigVGANMelSpectrogram().to(dev).eval()
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    e_zs, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, None)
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
                p_zs = e_zs.predict_simplex(c_t, tau=0.5, top_k=4).cpu()
                p_lora = e_lora.predict_simplex(c_t, tau=0.5, top_k=4).cpu()
            src_clips.append({
                "spk": spk, "utt": utt, "wav_path": str(sp), "text": prompts.get(utt, ""),
                "nf": nf, "c_t": c_t.cpu(), "f0": f0, "uv": uv,
                "p_zs": p_zs, "p_lora": p_lora,
                "ids_lora": p_lora[0].argmax(dim=0).numpy(),
            })

    del kotoba, e_zs, e_26, e_23, fcpe
    free_gpu()

    # Load BigVGAN-v2 vocoder + reference mels
    vocoder = BigVGANv2Vocoder(use_pretrained=True).to(dev).eval()
    phon_net, phon_meta, phon_extra = load_phon_vc(ck["v6"] / "phon_fsq4_base", dev)
    mel_mean = phon_extra["mel_mean"].float().to(dev)
    mel_std = phon_extra["mel_std"].float().to(dev)
    spk_name_to_id = phon_meta["spk_name_to_id"]
    ref_mel, tgt_judge_wavs, ref_single_wav = load_target_ref_mels(mel_ext, mel_mean, mel_std, dev)

    def _run_vocoder(mel_n: torch.Tensor, out_p: Path) -> np.ndarray:
        mel_hat = mel_n.float() * mel_std + mel_mean
        with torch.no_grad():
            wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        wav = np.clip(wav, -0.99, 0.99)
        sf.write(out_p, wav, SR, subtype="PCM_16")
        return wav

    def _synth_phon(p_tilde: torch.Tensor, c_raw: torch.Tensor | None, f0_hz: np.ndarray, uv_np: np.ndarray, tgt: str, out_p: Path, *, tempo_scale: float = 1.0) -> float:
        p_u = p_tilde.to(dev)
        c_u = c_raw.to(dev) if c_raw is not None else None
        f0_u = f0_hz
        uv_u = uv_np
        if abs(tempo_scale - 1.0) > 0.01:
            new_nf = max(8, int(round(p_u.shape[-1] / tempo_scale)))
            p_u = F.interpolate(p_u.float(), size=new_nf, mode="linear", align_corners=False)
            if c_u is not None:
                c_u = F.interpolate(c_u.float(), size=new_nf, mode="linear", align_corners=False)
            grid = np.linspace(0, len(f0_u) - 1, new_nf)
            f0_u = np.interp(grid, np.arange(len(f0_u)), f0_u).astype(np.float32)
            uv_u = (np.interp(grid, np.arange(len(uv_u)), uv_u) >= 0.5).astype(np.float32)
            f0_u = np.where(uv_u > 0.5, f0_u, 0.0).astype(np.float32)

        nf = p_u.shape[-1]
        f0_t = torch.from_numpy(f0_u).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(uv_u).view(1, 1, nf).to(dev)
        rms_t = torch.zeros_like(uv_t)
        sid = torch.tensor([int(spk_name_to_id[tgt])], device=dev, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, _ = phon_net.encode_phonemes(p_u, c_u)
            mel_n = phon_net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid, ref_mel_norm=ref_mel[tgt],
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        w = _run_vocoder(mel_n, out_p)
        return (time.perf_counter() - t0) / max(len(w) / SR, 1e-3)

    def _synth_legacy(net: torch.nn.Module, c_raw: torch.Tensor, f0_hz: np.ndarray, uv_np: np.ndarray, tgt: str, out_p: Path) -> float:
        nf = c_raw.shape[-1]
        c_u = c_raw.to(dev)
        f0_t = torch.from_numpy(f0_hz).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(uv_np).view(1, 1, nf).to(dev)
        rms_t = torch.zeros_like(uv_t)
        sid = torch.tensor([int(spk_name_to_id[tgt])], device=dev, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, _ = net.purify_content(c_u)
            mel_n = net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid, ref_mel_norm=ref_mel[tgt],
                steps=16, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
        w = _run_vocoder(mel_n, out_p)
        return (time.perf_counter() - t0) / max(len(w) / SR, 1e-3)

    records: list[dict[str, Any]] = []

    def _add(tab: str, pk: str, tier: str, sys_n: str, clip: dict[str, Any], tgt: str, wp: Path, rtf: float, sine_wp: str = "") -> None:
        records.append({
            "tab": tab, "pair_key": pk, "tier": tier, "system": sys_n,
            "src_speaker": clip["spk"], "tgt_speaker": tgt,
            "src_wav": clip["wav_path"], "wav_path": str(wp), "sine_wav": sine_wp,
            "gt_text": clip["text"], "rtf": rtf,
        })

    # =========================================================================
    # EXPERIMENT A: Controlled Anti-Male Encoder Showdown (IDENTICAL Clean F0!)
    # =========================================================================
    print("=== Experiment A: Controlled Anti-Male Encoder Showdown (Fixed Clean F0) ===", flush=True)
    # Fixed clean F0 per clip & target: `decl_undo_tail_lift` + soft clamp (ZERO accent flipping!)
    fixed_f0_map: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]] = {}
    for cl in src_clips:
        for tgt in ("Nahida", "Furina"):
            td = TARGET_F0_DEFAULTS[tgt]
            f0_clean = transform_f0_simple(
                cl["f0"], cl["uv"], cl["ids_lora"],
                method="decl_undo_tail_lift",
                target_med_hz=td["med_hz"],
                swing_scale=0.70,
                decl_undo_st_s=3.2,
                tail_lift_st=3.0,
                tail_ms=230.0,
                smooth_ms=18.0,
                floor_hz=td["floor_hz"],
                ceil_hz=td["ceil_hz"],
                use_soft_clamp=True,
            )
            uv_eff = np.where(cl["ids_lora"] == BREATH_ID, 0.0, cl["uv"]).astype(np.float32)
            fixed_f0_map[(cl["spk"], cl["utt"], tgt)] = (f0_clean, uv_eff)

    # 1) exp_v6 models (already on GPU!)
    for cl in src_clips:
        for tgt in ("Nahida", "Furina"):
            f0_c, uv_e = fixed_f0_map[(cl["spk"], cl["utt"], tgt)]
            pk = f"enc_{cl['spk']}_utt{cl['utt']:02d}_to_{tgt}"
            tier = f"{cl['spk']}_to_{tgt.lower()}"
            for sys_n, p_u, c_u in [
                ("05_expv6_pure_phon_zeroshot", cl["p_zs"], None),
                ("06_expv6_pure_phon_1to1_lora", cl["p_lora"], None),
                ("07_expv6_phon_fsq4_1to1_lora", cl["p_lora"], cl["c_t"]),
            ]:
                wp = wav_dir / f"{pk}_{sys_n}.wav"
                rtf = _synth_phon(p_u, c_u, f0_c, uv_e, tgt, wp)
                _add("encoder_ab", pk, tier, sys_n, cl, tgt, wp, rtf)

    # =========================================================================
    # EXPERIMENT B: My 7 Simple Mathematical F0 Trials (Fixed Encoder 06!)
    # =========================================================================
    print("=== Experiment B: 7 Simple Mathematical F0 Methods (with Pure Sine F0 Audio) ===", flush=True)
    f0_curves_for_plot: dict[str, dict[str, np.ndarray]] = {}
    for cl in src_clips:
        tgt = "Nahida"
        pk = f"f0lab_{cl['spk']}_utt{cl['utt']:02d}_to_{tgt}"
        tier = f"{cl['spk']}_to_nahida"
        uv_e = np.where(cl["ids_lora"] == BREATH_ID, 0.0, cl["uv"]).astype(np.float32)

        # Save source pure sine too
        src_sine_p = wav_dir / f"{pk}_00_src_sine.wav"
        sf.write(src_sine_p, synthesize_f0_sine(cl["f0"]), SR, subtype="PCM_16")
        if cl["spk"] == "34j_2026":
            f0_curves_for_plot[f"utt{cl['utt']:02d}"] = {"00_source": cl["f0"]}

        for pid, _, cfg in SIMPLE_F0_PRESETS:
            kw = {k: v for k, v in cfg.items() if k != "tempo_scale"}
            tempo = float(cfg.get("tempo_scale", 1.0))
            f0_m = transform_f0_simple(cl["f0"], cl["uv"], cl["ids_lora"], **kw)
            if cl["spk"] == "34j_2026":
                f0_curves_for_plot[f"utt{cl['utt']:02d}"][pid] = f0_m
            sine_p = wav_dir / f"{pk}_{pid}_sine.wav"
            # Apply tempo stretch to sine too if tempo != 1.0 so sine matches voice length!
            f0_for_sine = f0_m
            if abs(tempo - 1.0) > 0.01:
                new_n = max(8, int(round(len(f0_m) / tempo)))
                grid = np.linspace(0, len(f0_m) - 1, new_n)
                f0_for_sine = np.where(np.interp(grid, np.arange(len(uv_e)), uv_e) >= 0.5, np.interp(grid, np.arange(len(f0_m)), f0_m), 0.0).astype(np.float32)
            sf.write(sine_p, synthesize_f0_sine(f0_for_sine), SR, subtype="PCM_16")

            wp = wav_dir / f"{pk}_{pid}.wav"
            rtf = _synth_phon(cl["p_lora"], None, f0_m, uv_e, tgt, wp, tempo_scale=tempo)
            _add("simple_f0", pk, tier, pid, cl, tgt, wp, rtf, sine_wp=str(sine_p))

    del phon_net
    free_gpu()

    # 2) exp_v4 Continuous VIB-DeMasc (Base & Specialists) with EXACT SAME fixed clean F0!
    print("  Synthesizing exp_v4 Continuous VIB-DeMasc baselines on fixed clean F0...", flush=True)
    v4_base, _ = _load_vib_vc(ck["v4"] / "massive_base_95spk.pt", dev)
    v4_base.eval()
    for cl in src_clips:
        for tgt in ("Nahida", "Furina"):
            f0_c, uv_e = fixed_f0_map[(cl["spk"], cl["utt"], tgt)]
            pk = f"enc_{cl['spk']}_utt{cl['utt']:02d}_to_{tgt}"
            wp = wav_dir / f"{pk}_01_expv4_cont_base.wav"
            rtf = _synth_legacy(v4_base, cl["c_t"], f0_c, uv_e, tgt, wp)
            _add("encoder_ab", pk, f"{cl['spk']}_to_{tgt.lower()}", "01_expv4_cont_base", cl, tgt, wp, rtf)
    del v4_base
    free_gpu()

    for tgt in ("Nahida", "Furina"):
        v4_sp, _ = _load_vib_vc(ck["v4"] / f"{tgt.lower()}_specialist_168m.pt", dev)
        v4_sp.eval()
        for cl in src_clips:
            f0_c, uv_e = fixed_f0_map[(cl["spk"], cl["utt"], tgt)]
            pk = f"enc_{cl['spk']}_utt{cl['utt']:02d}_to_{tgt}"
            wp = wav_dir / f"{pk}_02_expv4_cont_specialist.wav"
            rtf = _synth_legacy(v4_sp, cl["c_t"], f0_c, uv_e, tgt, wp)
            _add("encoder_ab", pk, f"{cl['spk']}_to_{tgt.lower()}", "02_expv4_cont_specialist", cl, tgt, wp, rtf)
        del v4_sp
        free_gpu()

    # 3) exp_v5 Unsupervised Hard FSQ-1000 25Hz (Base & 1-to-1 RevBT) with EXACT SAME fixed clean F0!
    print("  Synthesizing exp_v5 Hard FSQ-1000 baselines on fixed clean F0...", flush=True)
    v5_base, _ = _load_discrete_vc(ck["v5"] / "fsq1000_25hz_base.pt", dev)
    v5_base.eval()
    for cl in src_clips:
        for tgt in ("Nahida", "Furina"):
            f0_c, uv_e = fixed_f0_map[(cl["spk"], cl["utt"], tgt)]
            pk = f"enc_{cl['spk']}_utt{cl['utt']:02d}_to_{tgt}"
            wp = wav_dir / f"{pk}_03_expv5_fsq1000_base.wav"
            rtf = _synth_legacy(v5_base, cl["c_t"], f0_c, uv_e, tgt, wp)
            _add("encoder_ab", pk, f"{cl['spk']}_to_{tgt.lower()}", "03_expv5_fsq1000_base", cl, tgt, wp, rtf)
    del v5_base
    free_gpu()

    for spk in ("34j_2026", "34j_2023"):
        for tgt in ("Nahida", "Furina"):
            v5_11, _ = _load_discrete_vc(ck["v5"] / f"fsq1000_{spk}_to_{tgt.lower()}.pt", dev)
            v5_11.eval()
            for cl in [c for c in src_clips if c["spk"] == spk]:
                f0_c, uv_e = fixed_f0_map[(cl["spk"], cl["utt"], tgt)]
                pk = f"enc_{cl['spk']}_utt{cl['utt']:02d}_to_{tgt}"
                wp = wav_dir / f"{pk}_04_expv5_fsq1000_1to1.wav"
                rtf = _synth_legacy(v5_11, cl["c_t"], f0_c, uv_e, tgt, wp)
                _add("encoder_ab", pk, f"{cl['spk']}_to_{tgt.lower()}", "04_expv5_fsq1000_1to1", cl, tgt, wp, rtf)
            del v5_11
            free_gpu()

    del vocoder
    free_gpu()

    # Plot Simple F0 Methods Comparison on 34j_2026 utt01 & utt02!
    fig, axes = plt.subplots(2, 1, figsize=(17, 10), dpi=135, facecolor="#ffffff")
    fig.suptitle("Simple Zero-Neural Mathematical F0 Methods on 34j_2026 -> Nahida (Zero Accent Flipping!)", fontsize=13.5, fontweight="bold", y=0.98)
    cols = {
        "00_source": ("#64748b", "-", 1.6),
        "f0_01_const_shift_plus13st": ("#94a3b8", ":", 1.3),
        "f0_02_mean_std_match": ("#3b82f6", ":", 1.3),
        "f0_03_compressed_swing_065": ("#06b6d4", "--", 1.5),
        "f0_04_decl_undo_tail_lift": ("#f97316", "--", 1.7),
        "f0_05_decl_undo_soft_clamp": ("#10b981", "-", 2.3),
        "f0_06_mora_2level_spline": ("#e11d48", "-", 2.0),
        "f0_07_hybrid_mora_55_tempo": ("#7c3aed", "-.", 1.9),
    }
    for ax, uk in zip(axes, ("utt01", "utt02"), strict=True):
        ax.axhspan(213, 358, color="#a7f3d0", alpha=0.30, label="Real Nahida p10-p90 (213-358 Hz)")
        for k, arr in f0_curves_for_plot[uk].items():
            t = np.arange(len(arr)) * BIGVGAN_HOP / SR
            c, ls, lw = cols[k]
            y = np.where(arr > 45.0, arr, np.nan)
            ax.plot(t, y, color=c, ls=ls, lw=lw, label=k)
        ax.set_ylim(60, 440)
        ax.set_xlim(0, len(f0_curves_for_plot[uk]["00_source"]) * BIGVGAN_HOP / SR)
        ax.set_ylabel("F0 (Hz)")
        ax.set_title(f"34j_2026 {uk} -> Nahida (All 7 Zero-Neural Methods vs Source)", fontweight="bold", loc="left")
        ax.legend(loc="upper right", ncol=3, fontsize=8, framealpha=0.92)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_dir / "simple_f0_methods_plot.png", dpi=135, bbox_inches="tight")
    plt.close(fig)

    # Score ALL records with FourJudgeEvaluator + band_forensics!
    print(f"=== Scoring {len(records)} clips with FourJudgeEvaluator on GPU ===", flush=True)
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    judge = FourJudgeEvaluator(device=dev)
    for tgt in ("Nahida", "Furina"):
        judge.register_target_speaker(tgt, tgt_judge_wavs[tgt])
    for i, r in enumerate(records):
        ws, sr_s = sf.read(r["src_wav"], dtype="float32")
        if sr_s != SR:
            ws = resample_audio(ws, sr_s, SR)
        wc, sr_c = sf.read(r["wav_path"], dtype="float32")
        if sr_c != SR:
            wc = resample_audio(wc, sr_c, SR)
        m = judge.evaluate_pair(src_wav_24k=ws, conv_wav_24k=wc, target_speaker=r["tgt_speaker"], gt_text=r["gt_text"])
        m.update(band_forensics(wc, mel_ext_cpu))
        r["metrics"] = m
        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            print(f"  Scored {i + 1} / {len(records)}", flush=True)
    judge.unload_gpu_judges()

    (out_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "ref_wavs.json").write_text(json.dumps(ref_single_wav, indent=2), encoding="utf-8")

    # Build clean Markdown summary!
    lines = [
        "# Controlled Local CUDA Lab — Anti-Male Encoder Showdown (Fixed Clean F0) & Simple Zero-Neural F0 Methods",
        "",
    ]
    for tab_k, heading in [
        ("encoder_ab", "## Experiment A: Anti-Male Encoder Showdown (IDENTICAL Clean F0, ZERO Broken Pitch Generator)"),
        ("simple_f0", "## Experiment B: 7 Simple Zero-Neural F0 Methods (Fixed Best Encoder `06_expv6_pure_phon_1to1_lora` -> Nahida)"),
    ]:
        lines.append(heading)
        lines.append("| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        sub = [r for r in records if r["tab"] == tab_k]
        by_s: dict[str, list[dict[str, Any]]] = {}
        for r in sub:
            by_s.setdefault(r["system"], []).append(r)
        for sys_n, grp in sorted(by_s.items()):
            def _avg(k: str) -> float:
                vs = [float(x["metrics"].get(k, float("nan"))) for x in grp]
                vs = [v for v in vs if math.isfinite(v)]
                return float(np.mean(vs)) if vs else float("nan")
            lines.append(
                f"| `{sys_n}` | **{_avg('flat_1_4k'):.3f}** | {_avg('mel_dF'):.3f} | "
                f"**{_avg('anti_male_margin'):+.3f}** | {_avg('sim_tgt'):.3f} | {_avg('sim_src'):.3f} | "
                f"**{_avg('cer')*100:.1f}%** | {_avg('conv_med_f0_hz'):.0f} ({_avg('f0_corr'):.2f}) |"
            )
        lines.append("")

    # Also split Experiment A by 34j_2026 vs 34j_2023!
    for spk in ("34j_2026", "34j_2023"):
        lines.append(f"### Experiment A Breakdown — `{spk}` Only (Fixed Clean F0)")
        lines.append("| System | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | flat 1-4k ↓ |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        sub = [r for r in records if r["tab"] == "encoder_ab" and r["src_speaker"] == spk]
        by_s = {}
        for r in sub:
            by_s.setdefault(r["system"], []).append(r)
        for sys_n, grp in sorted(by_s.items()):
            def _avg2(k: str) -> float:
                vs = [float(x["metrics"].get(k, float("nan"))) for x in grp]
                vs = [v for v in vs if math.isfinite(v)]
                return float(np.mean(vs)) if vs else float("nan")
            lines.append(
                f"| `{sys_n}` | **{_avg2('anti_male_margin'):+.3f}** | {_avg2('sim_tgt'):.3f} | {_avg2('sim_src'):.3f} | **{_avg2('cer')*100:.1f}%** | {_avg2('flat_1_4k'):.3f} |"
            )
        lines.append("")

    summary_p = out_dir / "SUMMARY.md"
    summary_p.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + summary_p.read_text(), flush=True)
    print("LOCAL_LAB_DONE", flush=True)


if __name__ == "__main__":
    main()
