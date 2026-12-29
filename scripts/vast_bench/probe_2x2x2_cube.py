"""Kotoba Loudness-Sensitivity Test + Exact 2^3 = 8 Full Factorial Probe Cube
`(Content c × Pitch F0/UV × Loudness RMS) ∈ {Nahida (N), User (U)}^3`!

Runs on local RTX 4070 SUPER (~60s):
  Part 1 — Does Kotoba-Whisper v2 react to Sound Loudness?
    Tests on `00014` (`準備をして、もうすぐ世界樹へ送るわ。`), `00132`, `00189`, `00030`:
      a) Global gain (-12 dB, -6 dB, +6 dB) -> measures cos(c_orig, c_gained) & L2 delta
      b) Dynamic local loudness envelope transfer (`w_user` amplitude-enveloped to match `L_nahida`,
         and `w_nahida` amplitude-enveloped to match `L_user`) -> measures how much Kotoba features
         shift toward/away from Real Nahida purely from waveform loudness dynamics!

  Part 2 — Exact 2^3 = 8 Full Factorial Probe Cube per Clip (4 clips × 8 = 32 clips):
    Using `nahida_specialist_168m` with `drop_rms_infer=False` (exact training RMS normalization!):
      - `0_NNN`: Nahida c + Nahida F0/UV + Nahida RMS  (Full Oracle)
      - `1_NNU`: Nahida c + Nahida F0/UV + User   RMS  (Pure Loudness RMS gap!)
      - `2_NUN`: Nahida c + User   F0/UV + Nahida RMS  (Pure Pitch gap)
      - `3_NUU`: Nahida c + User   F0/UV + User   RMS  (Pitch + Loudness gap)
      - `4_UNN`: User   c + Nahida F0/UV + Nahida RMS  (Pure Content Kotoba gap)
      - `5_UNU`: User   c + Nahida F0/UV + User   RMS  (Content + Loudness gap)
      - `6_UUN`: User   c + User   F0/UV + Nahida RMS  (Content + Pitch gap)
      - `7_UUU`: User   c + User   F0/UV + User   RMS  (All 3 axes = User)
    (User Pitch uses clean 1.0x median-shift only — zero manual heuristics!)
    Plus `4b_UNN_kotoba_env_matched` (User waveform dynamically loudness-matched to Nahida BEFORE Kotoba!)
    so you can hear directly whether pre-Kotoba loudness matching changes the synthesized voice!

  Part 3 — Exact 4-Judge Evaluation + 3-Way Factorial Main-Effect Decomposition
    (Δ_Content, Δ_Pitch, Δ_Loudness_RMS on Sim Target, Anti-Male Margin, CER, and Spectral Flatness).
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
import torch.nn.functional as F
import torchfcpe
from scipy.ndimage import gaussian_filter1d

from voicepaw2.vocoder import BIGVGAN_HOP, BIGVGAN_WIN, BigVGANMelSpectrogram, BigVGANv2Vocoder

from .analyze_parallel_nahida_sync import dtw_align_user_to_ref
from .common import SR, FourJudgeEvaluator, free_gpu, resample_audio, setup_logging
from .exp_v3 import norm_kotoba
from .exp_v4 import BatchedKotobaExtractor, _load_vib_vc
from .exp_v6 import load_ephon_with_optional_lora, load_phon_vc
from .f0_simple_methods import TARGET_F0_DEFAULTS, transform_f0_simple
from .local_encoder_and_f0_lab import load_target_ref_mels, pull_local_models
from .plot_exp_v6_forensics import extract_fcpe_f0, extract_rms_db
from .qgate import band_forensics

SYNC_DIR = Path("/home/z/voicepaw2/data/sync_recordings")
OUT_DIR = Path("/home/z/voicepaw2/bench_results/parallel_nahida_gt/cube_2x2x2")
FPS = SR / BIGVGAN_HOP


def extract_training_rms(wav_24k: np.ndarray, nf: int) -> np.ndarray:
    """EXACT training RMS formula from `exp_v3.py:1255` / `exp_v4.py`."""
    wt = torch.from_numpy(wav_24k.astype(np.float32)).unsqueeze(0)  # (1, L)
    pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
    yp = F.pad(wt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    fr = yp.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :nf, :]
    rms = ((torch.log(fr.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)) + 4.0) / 2.0)[0].numpy().astype(np.float32)
    if len(rms) < nf:
        rms = np.pad(rms, (0, nf - len(rms)), mode="edge")
    return rms[:nf]


def apply_dynamic_envelope_transfer(
    wav_src: np.ndarray,
    target_rms_db_on_src_grid: np.ndarray,
    src_rms_db: np.ndarray,
    *,
    max_gain_db: float = 14.0,
) -> np.ndarray:
    """Dynamically modulate `wav_src`'s frame-by-frame amplitude so its loudness envelope matches target!"""
    nf = len(src_rms_db)
    # Match median active level first, then apply smooth frame-by-frame delta gain
    s_s = gaussian_filter1d(src_rms_db.astype(np.float64), sigma=2.5)
    t_s = gaussian_filter1d(target_rms_db_on_src_grid.astype(np.float64), sigma=2.5)
    gain_db = np.clip(t_s - s_s, -max_gain_db, max_gain_db)
    # Only modulate where source has speech (> -48 dB) so we don't amplify silence floor!
    speech_w = np.clip((s_s + 50.0) / 12.0, 0.0, 1.0)
    gain_db = gain_db * speech_w
    gain_lin = (10.0 ** (gain_db / 20.0)).astype(np.float32)
    # Interpolate frame gains smoothly to sample rate
    frame_centers = (np.arange(nf) + 0.5) * BIGVGAN_HOP
    samp_idx = np.arange(len(wav_src), dtype=np.float32)
    g_samp = np.interp(samp_idx, frame_centers, gain_lin).astype(np.float32)
    out = wav_src * g_samp
    pk = float(np.max(np.abs(out)))
    if pk > 0.96:
        out = out * (0.96 / pk)
    return out.astype(np.float32)


def cos_mean(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None and mask.any():
        a, b = a[mask], b[mask]
    c = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
    return float(np.mean(c))


def main() -> None:
    setup_logging()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run inside `nix develop --command .venv/bin/python`!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_dir = OUT_DIR / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== 2^3 = 8 FACTORIAL PROBE CUBE + KOTOBA LOUDNESS TEST on {torch.cuda.get_device_name(0)} ===", flush=True)
    man = json.loads((SYNC_DIR / "sync_manifest.json").read_text(encoding="utf-8"))
    by_stem_raw = {p["stem"]: p for p in man["pairs"] if p["character"] == "Nahida"}
    target_stems = ["00014", "00132", "00189", "00030"]

    ck = pull_local_models()
    phon_net, phon_meta, phon_extra = load_phon_vc(ck["v6"] / "phon_fsq4_base", torch.device("cpu"))
    mel_mean = phon_extra["mel_mean"].float().to(dev)
    mel_std = phon_extra["mel_std"].float().to(dev)
    spk_name_to_id = phon_meta["spk_name_to_id"]
    del phon_net
    free_gpu()

    mel_ext = BigVGANMelSpectrogram().to(dev).eval()
    ref_mel_map, tgt_judge_wavs, _ = load_target_ref_mels(mel_ext, mel_mean, mel_std, dev)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(dev))
    kotoba = BatchedKotobaExtractor(device=dev)
    e_base, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, None)
    e_26, _ = load_ephon_with_optional_lora(ck["v6"] / "ephon_46cls", dev, ck["v6"] / "lora_34j_2026")

    # =========================================================================
    # Part 1: Extract Features + Kotoba Loudness-Sensitivity Direct Experiments!
    # =========================================================================
    clip_data: dict[str, dict[str, Any]] = {}
    kotoba_loudness_report: list[dict[str, Any]] = []

    for stem in target_stems:
        rec = by_stem_raw[stem]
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
            rms_db_ref = extract_rms_db(w_ref, nf_r)
            rms_db_usr = extract_rms_db(w_usr, nf_u)
            rms_tr_ref = extract_training_rms(w_ref, nf_r)
            rms_tr_usr = extract_training_rms(w_usr, nf_u)
            p_ref = e_base.predict_simplex(c_ref_t, tau=0.5, top_k=4)[0].cpu().numpy()
            p_usr = e_26.predict_simplex(c_usr_t, tau=0.5, top_k=4)[0].cpu().numpy()

        c_ref_np = c_ref_t[0].transpose(0, 1).cpu().numpy().astype(np.float32)
        c_usr_np = c_usr_t[0].transpose(0, 1).cpu().numpy().astype(np.float32)
        er = np.clip((rms_db_ref + 50.0) / 40.0, 0.0, 1.0)
        eu = np.clip((rms_db_usr + 50.0) / 40.0, 0.0, 1.0)
        est_lag_f = int(round(float(rec.get("est_offset_ms", 180.0)) * SR / (1000.0 * BIGVGAN_HOP)))
        u_map, _ = dtw_align_user_to_ref(p_usr, p_ref, c_usr_np, c_ref_np, eu, er, est_lag_frames=est_lag_f)

        # Clean 1.0x median-shift for User F0 (pure raw contour, zero manual sculpting!)
        f0_usr_aln = f0_usr[u_map]
        uv_usr_aln = uv_usr[u_map]
        f0_usr_lin = transform_f0_simple(
            f0_usr_aln, uv_usr_aln, None,
            method="mean_std_match", target_med_hz=TARGET_F0_DEFAULTS["Nahida"]["med_hz"],
            swing_scale=1.0, use_soft_clamp=False, preserve_cf0=True,
        )

        # Match global active RMS level of user training RMS to Nahida's median active RMS so U vs N isolates
        # DYNAMIC loudness shape rather than mic gain offset!
        rms_tr_usr_aln = rms_tr_usr[u_map].copy()
        vr = uv_ref > 0.5
        vu = uv_usr_aln > 0.5
        if vr.any() and vu.any():
            rms_tr_usr_aln = rms_tr_usr_aln + (float(np.median(rms_tr_ref[vr])) - float(np.median(rms_tr_usr_aln[vu])))

        # --- KOTOBA LOUDNESS REACTION TEST ---
        # Map ref's rms_db back onto user's timeline (inverse of u_map) so we can warp w_usr's waveform BEFORE Kotoba!
        ref_rms_on_u = np.interp(np.arange(nf_u), u_map, rms_db_ref).astype(np.float32)
        usr_rms_on_r = rms_db_usr[u_map]
        w_usr_gain_m12 = np.clip(w_usr * (10.0 ** (-12.0 / 20.0)), -0.99, 0.99).astype(np.float32)
        w_usr_gain_p6 = np.clip(w_usr * (10.0 ** (+6.0 / 20.0)), -0.99, 0.99).astype(np.float32)
        w_usr_env_nah = apply_dynamic_envelope_transfer(w_usr, ref_rms_on_u, rms_db_usr)
        w_ref_env_usr = apply_dynamic_envelope_transfer(w_ref, usr_rms_on_r, rms_db_ref)

        c_var = kotoba.extract_batch([w_usr_gain_m12, w_usr_gain_p6, w_usr_env_nah, w_ref_env_usr], batch_size=4)
        c_u_m12 = norm_kotoba(c_var[0], nf_u).transpose(0, 1).numpy()[u_map]
        c_u_p6 = norm_kotoba(c_var[1], nf_u).transpose(0, 1).numpy()[u_map]
        c_u_env = norm_kotoba(c_var[2], nf_u).transpose(0, 1).numpy()[u_map]
        c_r_env = norm_kotoba(c_var[3], nf_r).transpose(0, 1).numpy()

        c_u_aln = c_usr_np[u_map]
        jv = vr & vu
        # Also measure specifically on HIGH-LOUDNESS-GAP frames (where |L_usr - L_ref| > 4 dB!)
        l_r_rel = rms_db_ref - float(np.median(rms_db_ref[vr]))
        l_u_rel = rms_db_usr[u_map] - float(np.median(rms_db_usr[u_map][vu]))
        big_gap = jv & (np.abs(l_u_rel - l_r_rel) > 4.0)

        kl_row = {
            "stem": stem,
            "text": rec["text"],
            "self_cos_global_m12dB": round(cos_mean(c_u_aln, c_u_m12, jv), 4),
            "self_cos_global_p6dB": round(cos_mean(c_u_aln, c_u_p6, jv), 4),
            "self_cos_dyn_env_user_to_nah": round(cos_mean(c_u_aln, c_u_env, jv), 4),
            "self_cos_dyn_env_nah_to_user": round(cos_mean(c_ref_np, c_r_env, jv), 4),
            "self_cos_dyn_env_on_big_gap": round(cos_mean(c_u_aln, c_u_env, big_gap), 4) if big_gap.sum() >= 5 else None,
            "cos_to_nahida_raw_user": round(cos_mean(c_u_aln, c_ref_np, jv), 4),
            "cos_to_nahida_after_dyn_env": round(cos_mean(c_u_env, c_ref_np, jv), 4),
            "cos_nah_env_user_to_user": round(cos_mean(c_r_env, c_u_aln, jv), 4),
            "delta_cos_toward_nahida": round(cos_mean(c_u_env, c_ref_np, jv) - cos_mean(c_u_aln, c_ref_np, jv), 4),
        }
        kotoba_loudness_report.append(kl_row)
        print(
            f"  [Kotoba Loudness {stem}] global(-12dB) self_cos={kl_row['self_cos_global_m12dB']:.4f} | "
            f"dyn_env(user->nah) self_cos={kl_row['self_cos_dyn_env_user_to_nah']:.4f} (big_gap={kl_row['self_cos_dyn_env_on_big_gap']}) | "
            f"cos_to_nahida: {kl_row['cos_to_nahida_raw_user']:.4f} -> {kl_row['cos_to_nahida_after_dyn_env']:.4f} ({kl_row['delta_cos_toward_nahida']:+.4f})",
            flush=True,
        )

        # Save source & GT ref audio copies
        sf.write(wav_dir / f"src_user_{stem}.wav", w_usr, SR, subtype="PCM_16")
        sf.write(wav_dir / f"gt_real_nahida_{stem}.wav", w_ref, SR, subtype="PCM_16")

        clip_data[stem] = {
            "stem": stem, "text": rec["text"], "nf_r": nf_r,
            "c_N": c_ref_np, "c_U": c_u_aln, "c_U_envN": c_u_env,
            "f0_N": f0_ref, "uv_N": uv_ref,
            "f0_U": f0_usr_lin, "uv_U": uv_usr_aln,
            "rms_N": rms_tr_ref, "rms_U": rms_tr_usr_aln,
            "src_wav": str(wav_dir / f"src_user_{stem}.wav"),
            "ref_wav": str(wav_dir / f"gt_real_nahida_{stem}.wav"),
        }

    del mel_ext, fcpe, kotoba, e_base, e_26
    free_gpu()

    # =========================================================================
    # Part 2: Synthesize ALL 2^3 = 8 Factorial Combinations (+ Kotoba-Env Probe) per Clip!
    # =========================================================================
    print("\n=== Part 2: Synthesizing Full 2^3 = 8 Factorial Cube (4 clips × 9 = 36 WAVs) ===", flush=True)
    vocoder = BigVGANv2Vocoder(use_pretrained=True).to(dev).eval()
    spec_net, _ = _load_vib_vc(ck["v4"] / "nahida_specialist_168m.pt", dev)
    sid_nahida = torch.tensor([int(spk_name_to_id["Nahida"])], device=dev, dtype=torch.long)
    ref_nahida = ref_mel_map["Nahida"]

    def _run_cube(c_np: np.ndarray, f0_np: np.ndarray, uv_np: np.ndarray, rms_np: np.ndarray, out_p: Path, *, drop_rms: bool = False) -> None:
        nf = len(f0_np)
        c_t = torch.from_numpy(c_np.T).unsqueeze(0).to(dev)
        f0_t = torch.from_numpy(f0_np).view(1, 1, nf).to(dev)
        uv_t = torch.from_numpy(uv_np).view(1, 1, nf).to(dev)
        rms_t = torch.from_numpy(rms_np).view(1, 1, nf).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, _ = spec_net.purify_content(c_t)
            mel_n = spec_net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=sid_nahida, ref_mel_norm=ref_nahida,
                steps=16, cfg_scale=1.6, drop_rms_infer=drop_rms, seed=42,
            )
            mel_hat = mel_n.float() * mel_std + mel_mean
            wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        sf.write(out_p, np.clip(wav, -0.99, 0.99), SR, subtype="PCM_16")

    cube_specs = [
        ("0_NNN", "N", "N", "N", "Nahida c · Nahida F0/UV · Nahida RMS (Full Oracle)"),
        ("1_NNU", "N", "N", "U", "Nahida c · Nahida F0/UV · USER RMS   (Pure Loudness-RMS Gap!)"),
        ("2_NUN", "N", "U", "N", "Nahida c · USER F0/UV   · Nahida RMS (Pure Pitch Gap!)"),
        ("3_NUU", "N", "U", "U", "Nahida c · USER F0/UV   · USER RMS   (Pitch + Loudness Gap)"),
        ("4_UNN", "U", "N", "N", "USER c   · Nahida F0/UV · Nahida RMS (Pure Content-Kotoba Gap!)"),
        ("5_UNU", "U", "N", "U", "USER c   · Nahida F0/UV · USER RMS   (Content + Loudness Gap)"),
        ("6_UUN", "U", "U", "N", "USER c   · USER F0/UV   · Nahida RMS (Content + Pitch Gap)"),
        ("7_UUU", "U", "U", "U", "USER c   · USER F0/UV   · USER RMS   (All 3 Axes = User)"),
        ("8_UNN_prekotoba_env", "U_env", "N", "N", "USER c (waveform loudness-matched to Nahida BEFORE Kotoba!) · Nahida F0 · Nahida RMS"),
    ]

    records: list[dict[str, Any]] = []
    for stem in target_stems:
        cd = clip_data[stem]
        for code, ac, ap, al, desc in cube_specs:
            c_in = cd["c_N"] if ac == "N" else (cd["c_U_envN"] if ac == "U_env" else cd["c_U"])
            f0_in = cd["f0_N"] if ap == "N" else cd["f0_U"]
            uv_in = cd["uv_N"] if ap == "N" else cd["uv_U"]
            rms_in = cd["rms_N"] if al == "N" else cd["rms_U"]
            wp = wav_dir / f"{code}_{stem}.wav"
            _run_cube(c_in, f0_in, uv_in, rms_in, wp, drop_rms=False)
            records.append({
                "stem": stem, "text": cd["text"], "code": code,
                "axis_c": ac, "axis_f0": ap, "axis_rms": al,
                "desc": desc, "wav": wp.name, "wav_path": str(wp),
                "src_wav": cd["src_wav"], "ref_wav": cd["ref_wav"],
            })

    del spec_net, vocoder
    free_gpu()

    # =========================================================================
    # Part 3: 4-Judge Evaluation + Exact 3-Way Factorial ANOVA Main Effects!
    # =========================================================================
    print(f"\n=== Part 3: 4-Judge Scoring on all {len(records)} Factorial Cube Clips ===", flush=True)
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
        m = judges.evaluate_pair(src_wav_24k=ws, conv_wav_24k=wc, target_speaker="Nahida", gt_text=rec["gt_text"] if "gt_text" in rec else rec["text"])
        m.update(band_forensics(wc, mel_ext_cpu))
        rec["metrics"] = m
        if (i + 1) % 9 == 0:
            print(f"  Scored {i + 1} / {len(records)}", flush=True)
    judges.unload_gpu_judges()
    free_gpu()

    # Compute exact 3-way factorial main effects (N minus U averaged over all 4 matched pairs of the other 2 axes!)
    cube8 = [r for r in records if r["axis_c"] in ("N", "U")]
    def _mean_m(sub: list[dict[str, Any]], k: str) -> float:
        vs = [float(x["metrics"].get(k, float("nan"))) for x in sub]
        vs = [v for v in vs if math.isfinite(v)]
        return float(np.mean(vs)) if vs else 0.0

    main_effects: dict[str, dict[str, float]] = {}
    for axis_name, axis_key in [("Content (Kotoba c)", "axis_c"), ("Pitch (F0+UV)", "axis_f0"), ("Loudness (RMS_proj)", "axis_rms")]:
        n_sub = [r for r in cube8 if r[axis_key] == "N"]
        u_sub = [r for r in cube8 if r[axis_key] == "U"]
        main_effects[axis_name] = {
            "delta_sim_tgt": round(_mean_m(n_sub, "sim_tgt") - _mean_m(u_sub, "sim_tgt"), 4),
            "delta_anti_male": round(_mean_m(n_sub, "anti_male_margin") - _mean_m(u_sub, "anti_male_margin"), 4),
            "delta_cer_pct": round((_mean_m(n_sub, "cer") - _mean_m(u_sub, "cer")) * 100.0, 2),
            "delta_flat_1_4k": round(_mean_m(n_sub, "flat_1_4k") - _mean_m(u_sub, "flat_1_4k"), 4),
        }

    # Per-code summary across all 4 clips + 00014 specifically!
    code_summary = []
    for code, ac, ap, al, desc in cube_specs:
        sub = [r for r in records if r["code"] == code]
        r14 = [r for r in sub if r["stem"] == "00014"][0]["metrics"]
        code_summary.append({
            "code": code, "axis_c": ac, "axis_f0": ap, "axis_rms": al, "desc": desc,
            "sim_tgt": round(_mean_m(sub, "sim_tgt"), 3),
            "sim_src": round(_mean_m(sub, "sim_src"), 3),
            "anti_male": round(_mean_m(sub, "anti_male_margin"), 3),
            "cer_pct": round(_mean_m(sub, "cer") * 100.0, 1),
            "flat_1_4k": round(_mean_m(sub, "flat_1_4k"), 3),
            "clip_00014_sim_tgt": round(float(r14["sim_tgt"]), 3),
            "clip_00014_anti_male": round(float(r14["anti_male_margin"]), 3),
            "clip_00014_cer_pct": round(float(r14["cer"]) * 100.0, 1),
        })

    # Plot 2-Panel Summary Figure (Factorial Main Effects + All 8 Corners Bar Chart)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), dpi=135)
    ax = axes[0]
    codes_p = [x["code"] for x in code_summary]
    am_p = [x["anti_male"] for x in code_summary]
    st_p = [x["sim_tgt"] for x in code_summary]
    cer_p = [x["cer_pct"] for x in code_summary]
    y = np.arange(len(codes_p))
    ax.barh(y - 0.18, st_p, 0.35, color="#ec4899", label="Sim Target (Nahida)")
    ax.barh(y + 0.18, am_p, 0.35, color="#38bdf8", label="Anti-Male Margin")
    for yi, (s, a, c) in enumerate(zip(st_p, am_p, cer_p)):
        ax.text(max(s, a) + 0.015, yi, f"SimT={s:.2f} | AntiM={a:+.2f} | CER={c:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(codes_p, fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("Score (4-Clip Mean: 00014, 00132, 00189, 00030)")
    ax.set_title("A. All 2^3 = 8 Factorial Corners (Content × Pitch × Loudness RMS)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    eff_names = list(main_effects.keys())
    d_st = [main_effects[k]["delta_sim_tgt"] for k in eff_names]
    d_am = [main_effects[k]["delta_anti_male"] for k in eff_names]
    d_cer = [-main_effects[k]["delta_cer_pct"] / 100.0 for k in eff_names]  # positive = CER reduction!
    x = np.arange(len(eff_names))
    ax.bar(x - 0.22, d_st, 0.22, color="#ec4899", label="Δ Sim Target (Nahida − User)")
    ax.bar(x, d_am, 0.22, color="#38bdf8", label="Δ Anti-Male Margin (Nahida − User)")
    ax.bar(x + 0.22, d_cer, 0.22, color="#10b981", label="CER Reduction (User − Nahida)")
    for xi, (s, a, c) in enumerate(zip(d_st, d_am, d_cer)):
        ax.text(xi - 0.22, s + (0.005 if s >= 0 else -0.015), f"{s:+.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(xi, a + (0.005 if a >= 0 else -0.015), f"{a:+.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(xi + 0.22, c + (0.005 if c >= 0 else -0.015), f"{c*100:+.1f}%", ha="center", fontsize=8)
    ax.axhline(0, color="#64748b", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(eff_names, fontsize=9, fontweight="bold")
    ax.set_ylabel("Exact Factorial Main Effect (Switching Axis: User → Nahida)")
    ax.set_title("B. Exact 3-Way Factorial ANOVA: Which Axis Matters Most?")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "cube_2x2x2_summary.png")
    plt.close(fig)

    out_payload = {
        "kotoba_loudness_reaction": kotoba_loudness_report,
        "factorial_main_effects": main_effects,
        "code_summary": code_summary,
        "records": records,
    }
    (OUT_DIR / "cube_2x2x2_results.json").write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== FACTORIAL 2^3 = 8 SUMMARY (4-Clip Mean & Clip 00014) ===")
    for row in code_summary:
        print(
            f"  {row['code']:22s} | 4-clip: SimT={row['sim_tgt']:.3f} AntiM={row['anti_male']:+.3f} CER={row['cer_pct']:4.1f}% flat={row['flat_1_4k']:.3f} "
            f"| 00014: SimT={row['clip_00014_sim_tgt']:.3f} AntiM={row['clip_00014_anti_male']:+.3f} CER={row['clip_00014_cer_pct']:4.1f}%"
        )
    print("\n=== EXACT 3-WAY MAIN EFFECTS (Switching Axis: User -> Nahida) ===")
    for k, v in main_effects.items():
        print(f"  {k:22s}: ΔSimT={v['delta_sim_tgt']:+.4f} | ΔAntiM={v['delta_anti_male']:+.4f} | ΔCER={v['delta_cer_pct']:+.2f}% | Δflat={v['delta_flat_1_4k']:+.4f}")


if __name__ == "__main__":
    main()
