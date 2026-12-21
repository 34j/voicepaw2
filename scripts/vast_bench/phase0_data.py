"""Phase 0: Prepare 11-speaker Genshin JA benchmark corpus + verify 4 eval judges."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from voicepaw2.data.genshin import prepare_genshin_dataset

from .common import FourJudgeEvaluator, SR, free_gpu, hf_push_file, setup_logging

logger = logging.getLogger("vast_bench.phase0")

FEMALE_SPEAKERS = ["Furina", "Klee", "Nahida", "Sigewinne"]
SEEN_MALE_SPEAKERS = ["Neuvillette", "Kaeya", "Arataki_Itto"]
UNSEEN_MALE_SPEAKERS = ["Dainsleif", "Alhaitham", "Wriothesley", "Zhongli"]


def run_phase0(
    data_dir: Path,
    out_dir: Path,
    *,
    max_clips_per_speaker: int = 220,
    hf_repo: str | None = None,
    hf_prefix: str = "vast_bench_v1",
    dry_run: bool = False,
) -> Path:
    out_phase = out_dir / "phase0_data"
    out_phase.mkdir(parents=True, exist_ok=True)
    done_file = out_phase / "phase0.done.json"
    manifest_path = data_dir / "manifest.json"

    if not manifest_path.exists():
        if dry_run:
            raise FileNotFoundError(f"dry_run requires existing {manifest_path}")
        logger.info("Preparing 11-speaker Genshin JA benchmark dataset into %s...", data_dir)
        prepare_genshin_dataset(
            output_dir=data_dir,
            preset="compact",
            female_speakers=FEMALE_SPEAKERS,
            male_speakers=SEEN_MALE_SPEAKERS + UNSEEN_MALE_SPEAKERS,
            max_clips_per_speaker=max_clips_per_speaker,
            val_clips_per_speaker=12,
            clean_filter=True,
            holdout_unseen_males=True,
            cleanup_zips=True,
            max_workers=6,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = {
        "data_dir": str(data_dir),
        "n_train": len(manifest.get("train", [])),
        "n_val": len(manifest.get("val", [])),
        "n_unseen_val": len(manifest.get("unseen_val", [])),
        "speakers": [
            {
                "name": s["name"],
                "gender": s["gender"],
                "is_unseen": s["is_unseen"],
                "num_train": s["num_train"],
                "num_val": s["num_val"],
                "f0_median_hz": s["f0_median_hz"],
            }
            for s in manifest.get("speakers", [])
        ],
    }

    # Verify GT reference quality ceiling on unseen males & cute females with the 4 judges!
    if not dry_run and not done_file.exists():
        logger.info("Running 4-judge GT ceiling calibration on real Genshin audio...")
        judges = FourJudgeEvaluator(device="cuda")
        by_spk: dict[str, list[dict]] = {}
        for split in ("val", "train", "unseen_val"):
            for it in manifest.get(split, []):
                by_spk.setdefault(it["speaker"], []).append(it)
        for fem in FEMALE_SPEAKERS:
            paths = [data_dir / it["path"] for it in by_spk.get(fem, [])[:12]]
            judges.register_target_speaker(fem, paths)

        gt_fem_scores = []
        gt_male_cer = []
        for fem in FEMALE_SPEAKERS:
            for it in by_spk.get(fem, [])[:3]:
                w, sr = sf.read(data_dir / it["path"], dtype="float32")
                if sr != SR:
                    continue
                res = judges.evaluate_pair(
                    src_wav_24k=w, conv_wav_24k=w, target_speaker=fem, gt_text=it.get("text", "")
                )
                gt_fem_scores.append(res)
        for male in UNSEEN_MALE_SPEAKERS:
            for it in by_spk.get(male, [])[:3]:
                w, sr = sf.read(data_dir / it["path"], dtype="float32")
                if sr != SR:
                    continue
                txt = judges.transcribe_ja(w)
                from .common import compute_cer

                if it.get("text", "").strip():
                    gt_male_cer.append(compute_cer(txt, it["text"]))

        def _mean(lst, k):
            vals = [x[k] for x in lst if np.isfinite(x[k])]
            return float(np.mean(vals)) if vals else float("nan")

        summary["gt_female_ceiling"] = {
            "sim_tgt": _mean(gt_fem_scores, "sim_tgt"),
            "dnsmos_ovr": _mean(gt_fem_scores, "dnsmos_ovr"),
            "dnsmos_bak": _mean(gt_fem_scores, "dnsmos_bak"),
            "utmos22": _mean(gt_fem_scores, "utmos22"),
            "cer": _mean(gt_fem_scores, "cer"),
            "flatness_2_10k": _mean(gt_fem_scores, "flatness_2_10k"),
            "hf_lf_db": _mean(gt_fem_scores, "hf_lf_db"),
        }
        summary["gt_unseen_male_cer"] = float(np.mean(gt_male_cer)) if gt_male_cer else float("nan")
        judges.unload_gpu_judges()
        free_gpu()

    done_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if hf_repo:
        hf_push_file(done_file, f"{hf_prefix}/phase0_data/phase0.done.json", repo_id=hf_repo)
    logger.info("Phase 0 DONE: %d train, %d val, %d unseen_val", summary["n_train"], summary["n_val"], summary["n_unseen_val"])
    return done_file


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-clips", type=int, default=220)
    ap.add_argument("--hf-repo", type=str, default=None)
    ap.add_argument("--hf-prefix", type=str, default="vast_bench_v1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_phase0(
        args.data_dir,
        args.out_dir,
        max_clips_per_speaker=args.max_clips,
        hf_repo=args.hf_repo,
        hf_prefix=args.hf_prefix,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
