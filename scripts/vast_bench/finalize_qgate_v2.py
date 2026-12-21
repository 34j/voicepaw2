"""Standalone safe finalizer for qgate_v2: scores all already-synthesized WAVs, builds 3-tab blind gallery, pushes to HF, & self-destroys."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from voicepaw2.vocoder import BigVGANMelSpectrogram

from .common import (
    DEFAULT_HF_REPO,
    SR,
    FourJudgeEvaluator,
    hf_push_file,
    hf_push_folder,
    resample_audio,
    setup_logging,
)
from .orchestrator import self_destroy_vast_instance
from .qgate import TIER1_GENSHIN_MALES, TIER2_EXTREME_MALES, band_forensics
from .qgate_v2 import ENCODERS_TO_TEST, build_grouped_blind_gallery

logger = logging.getLogger("vast_bench.finalize_qgate_v2")


def _rebuild_eval_pairs(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fem_cycle = ["Furina", "Klee", "Nahida", "Sigewinne"]
    eval_pairs: list[dict[str, Any]] = []

    for spk_name in fem_cycle[:2]:
        val_cands = [i for i, it in enumerate(items) if it["split"] == "val" and it["speaker"] == spk_name]
        for ci, idx in enumerate(val_cands[:1]):
            eval_pairs.append({
                "tier": "tier0_same_fem",
                "pair_key": f"t0_{spk_name}_{ci}",
                "src_idx": idx,
                "src_speaker": spk_name,
                "tgt_speaker": spk_name,
                "src_path": items[idx]["path"],
                "gt_text": items[idx]["text"],
            })

    jvnv_idxs = [i for i, it in enumerate(items) if it["split"] == "jvnv_tier1"]
    for k, idx in enumerate(jvnv_idxs[:3]):
        tgt = fem_cycle[k % len(fem_cycle)]
        eval_pairs.append({
            "tier": "tier1_normal_male",
            "pair_key": f"t1_{items[idx]['speaker']}_{k}_to_{tgt}",
            "src_idx": idx,
            "src_speaker": items[idx]["speaker"],
            "tgt_speaker": tgt,
            "src_path": items[idx]["path"],
            "gt_text": items[idx]["text"],
        })

    for k, mname in enumerate(TIER1_GENSHIN_MALES):
        cands = [i for i, it in enumerate(items) if it["split"] == "unseen_val" and it["speaker"] == mname]
        if cands:
            idx = cands[0]
            tgt = fem_cycle[(k + 1) % len(fem_cycle)]
            eval_pairs.append({
                "tier": "tier1_normal_male",
                "pair_key": f"t1_{mname}_to_{tgt}",
                "src_idx": idx,
                "src_speaker": mname,
                "tgt_speaker": tgt,
                "src_path": items[idx]["path"],
                "gt_text": items[idx]["text"],
            })

    for k, mname in enumerate(TIER2_EXTREME_MALES):
        cands = [i for i, it in enumerate(items) if it["split"] == "unseen_val" and it["speaker"] == mname]
        cands_sorted = sorted(cands, key=lambda idx: (items[idx]["text"].startswith("くくっ"), idx))
        for ci, idx in enumerate(cands_sorted[:2]):
            tgt = fem_cycle[(k * 2 + ci) % len(fem_cycle)]
            eval_pairs.append({
                "tier": "tier2_extreme_male",
                "pair_key": f"t2_{mname}_{ci}_to_{tgt}",
                "src_idx": idx,
                "src_speaker": mname,
                "tgt_speaker": tgt,
                "src_path": items[idx]["path"],
                "gt_text": items[idx]["text"],
            })

    return eval_pairs


def finalize_qgate_v2(
    out_dir: Path,
    *,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_prefix: str = "qgate_v2",
) -> None:
    """Score all completed WAVs in out_dir/wavs, build 3-tab blind gallery, and push to HF."""
    summary_p = out_dir / "SUMMARY.md"
    if summary_p.exists():
        logger.info("SUMMARY.md already exists at %s; pushing to HF and exiting.", summary_p)
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        if (out_dir / "results.json").exists():
            hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        if (out_dir / "gallery").exists():
            hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pack = torch.load(out_dir / "base_cache.pt", weights_only=False)
    items = pack["items"]
    speakers = pack["speakers"]
    spk_by_name = {s["name"]: s for s in speakers}
    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    by_spk_train: dict[int, list[int]] = {}
    for i in train_idx:
        by_spk_train.setdefault(items[i]["speaker_id"], []).append(i)

    eval_pairs = _rebuild_eval_pairs(items)
    wav_dir = out_dir / "wavs"
    progress_p = out_dir / "progress.json"
    corr_stats = (
        json.loads(progress_p.read_text(encoding="utf-8")).get("corr_stats", {"0.0": [], "0.5": [], "1.0": []})
        if progress_p.exists()
        else {"0.0": [], "0.5": [], "1.0": []}
    )

    all_records: list[dict[str, Any]] = []

    def _add_if_exists(pair: dict[str, Any], tab: str, system: str, fname: str) -> None:
        wp = wav_dir / fname
        if wp.exists():
            all_records.append({**pair, "tab": tab, "system": system, "wav_path": str(wp), "rtf": 0.0})

    for p in eval_pairs:
        pk = p["pair_key"]
        if p["tier"] == "tier0_same_fem":
            _add_if_exists(p, "prosody", "orig_gt", f"orig_gt__{pk}.wav")
            _add_if_exists(p, "prosody", "bigvgan_gt", f"bigvgan_gt__{pk}.wav")

    # Tab 1: Prosody Strength (on kotoba_whisper_v2_last)
    for p in eval_pairs:
        pk = p["pair_key"]
        _add_if_exists(p, "prosody", "prosody_00_linear_singing", f"kotoba_whisper_v2_last_f0.0_s32__{pk}.wav")
        _add_if_exists(p, "prosody", "prosody_05_anime_balanced", f"kotoba_whisper_v2_last_f0.5_s32__{pk}.wav")
        _add_if_exists(p, "prosody", "prosody_10_anime_full", f"kotoba_whisper_v2_last_f1.0_s32__{pk}.wav")
        if p["tier"] != "tier0_same_fem":
            _add_if_exists(p, "prosody", "prosody_10_anime_full_prelift", f"kotoba_whisper_v2_last_f1.0_s32_pre__{pk}.wav")

    # Tab 2 & Tab 3: All completed encoders present on disk
    for enc_name in ENCODERS_TO_TEST:
        use_pre_main = enc_name in {"kotoba_whisper_v2_last", "omniasr_ctc_1b_last", "hubert_xlarge_ll60k_last"}
        for p in eval_pairs:
            pk = p["pair_key"]
            if p["tier"] == "tier0_same_fem":
                _add_if_exists(p, "encoders", f"enc_{enc_name}_32step", f"{enc_name}_f0.0_s32__{pk}.wav")
                continue
            pre_s = "_pre" if use_pre_main else ""
            main_f = f"{enc_name}_f1.0_s32{pre_s}__{pk}.wav"
            _add_if_exists(p, "encoders", f"enc_{enc_name}{'_prelift' if use_pre_main else ''}_32step", main_f)
            if use_pre_main:
                _add_if_exists(p, "extra_obj", f"enc_{enc_name}_raw_32step", f"{enc_name}_f1.0_s32__{pk}.wav")
            if enc_name in {"kotoba_whisper_v2_last", "beatrice_v4_last_ctc"}:
                _add_if_exists(p, "speed", f"speed_{enc_name}_32step", main_f)
                _add_if_exists(p, "speed", f"speed_{enc_name}_8step", f"{enc_name}_f1.0_s8{pre_s}__{pk}.wav")
                _add_if_exists(p, "extra_obj", f"speed_{enc_name}_16step", f"{enc_name}_f1.0_s16{pre_s}__{pk}.wav")

    logger.info("Found %d total synthesized records across completed encoders — scoring now...", len(all_records))
    mel_ext_cpu = BigVGANMelSpectrogram()
    judges = FourJudgeEvaluator(device=device)
    for fem in ("Furina", "Klee", "Nahida", "Sigewinne"):
        if fem not in spk_by_name:
            continue
        sid = int(spk_by_name[fem]["speaker_id"])
        f_paths = [Path(items[i]["path"]) for i in by_spk_train.get(sid, [])[:12]]
        judges.register_target_speaker(fem, f_paths)

    # Deduplicate metric evaluation by wav_path (same WAV may appear in Tab 1 + Tab 2 + Tab 3!)
    metrics_cache: dict[str, dict[str, Any]] = {}
    for r in all_records:
        wp = r["wav_path"]
        if wp not in metrics_cache:
            w, _ = sf.read(wp, dtype="float32")
            sw, sr0 = sf.read(r["src_path"], dtype="float32")
            if sr0 != SR:
                sw = resample_audio(sw, sr0, SR)
            m = judges.evaluate_pair(
                src_wav_24k=sw,
                conv_wav_24k=w,
                target_speaker=r["tgt_speaker"],
                gt_text=r.get("gt_text", ""),
            )
            m.update(band_forensics(w, mel_ext_cpu))
            metrics_cache[wp] = m
        r["metrics"] = dict(metrics_cache[wp])
    judges.unload_gpu_judges()

    (out_dir / "results.json").write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path = build_grouped_blind_gallery(all_records, out_dir)

    lines = [
        "# voicepaw2 qgate_v2: Strong Anime Prosody + Clean-Generator Encoder Shootout",
        (
            f"- Prosody Verification (`f0_corr` vs source male): "
            f"`freedom=0.0`: **{np.mean(corr_stats['0.0']) if corr_stats['0.0'] else 0:.3f}** | "
            f"`freedom=0.5`: **{np.mean(corr_stats['0.5']) if corr_stats['0.5'] else 0:.3f}** | "
            f"`freedom=1.0`: **{np.mean(corr_stats['1.0']) if corr_stats['1.0'] else 0:.3f}**"
        ),
        "",
    ]

    for tab_title, tab_key in (
        ("## Tab 1: Anime Prosody Strength (0.0 Linear vs 0.5 Balanced vs 1.0 Full Native Anime)", "prosody"),
        ("## Tab 2: Clean-Generator Encoder Shootout (32-step, Strong Anime F0)", "encoders"),
        ("## Tab 3: Fast Inference Speed Shootout (8-step vs 32-step)", "speed"),
        ("## Additional Objective Controls (Raw No-Prelift & 16-step)", "extra_obj"),
    ):
        lines.extend([
            tab_title,
            "| Tier | System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        by_ts: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in all_records:
            if r.get("tab") == tab_key:
                by_ts.setdefault((r["tier"], r["system"]), []).append(r["metrics"])
        for (tier, sys_name), ms in sorted(by_ts.items()):
            def _avg(k: str, _ms: list[dict[str, Any]] = ms) -> float:
                return float(np.mean([x.get(k, 0.0) for x in _ms]))

            lines.append(
                f"| `{tier}` | `{sys_name}` | **{_avg('flat_1_4k'):.3f}** | {_avg('mel_dF'):.3f} | "
                f"{_avg('anti_male_margin'):.3f} | {_avg('sim_tgt'):.3f} | {_avg('sim_src'):.3f} | "
                f"{_avg('cer') * 100:.1f}% | {_avg('conv_med_f0_hz'):.0f} ({_avg('f0_corr'):.2f}) |"
            )
        lines.append("")

    summary_p.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Finalized qgate_v2! Summary -> %s | Gallery -> %s", summary_p, html_path)

    hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
    hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
    hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)
    hf_push_file(out_dir / "qgate_v2.log", f"{hf_prefix}/qgate_v2.log", repo_id=hf_repo)


def main() -> None:
    """CLI entrypoint for safe qgate_v2 finalization."""
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/qgate_v2_out"))
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default="qgate_v2")
    ap.add_argument("--auto-destroy", action="store_true")
    args = ap.parse_args()
    try:
        finalize_qgate_v2(args.out_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix)
    finally:
        if args.auto_destroy:
            self_destroy_vast_instance()


if __name__ == "__main__":
    main()
