"""Crash-proof, resumable, budget-capped Vast.ai master benchmark orchestrator.

Features:
- Restores any completed phases/trials from HF Hub on startup (100% resumable after crash!).
- Runs EVERY F0 benchmark, EVERY Stage-1 encoder, and EVERY Stage-2/3 VC trial in an
  isolated child subprocess with hard per-task timeout so one OOM/error never stops the run.
- Automatically selects the Top 5 genuinely diverse permissive content encoders from Phase 2
  for the Phase 3 controlled mini-VC shootout, then uses the Phase 3 empirical winner for
  all 6 Phase 4 ablations (+ optional 10k-step grand unified preview if budget remains!).
- Tracks exact elapsed time & estimated USD cost against `--max-hours` (default 7.0h ≈ $3.10),
  pushes `status.json`, `SUMMARY.md`, and `gallery/` to HF Hub, and calls Vast.ai destroy API
  using a scoped destroy-only key on completion or budget stop!
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .build_gallery import build_summary_and_gallery
from .common import DEFAULT_HF_PREFIX, DEFAULT_HF_REPO, hf_pull_state, hf_push_file, setup_logging
from .encoders import ENCODER_SPECS
from .phase3_4_vc import TrialSpec

logger = logging.getLogger("vast_bench.orchestrator")


def _run_sub(cmd: list[str], *, timeout_s: int, log_file: Path) -> tuple[bool, int]:
    logger.info("EXEC (timeout=%ds): %s", timeout_s, " ".join(cmd))
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        try:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
            return proc.returncode == 0, proc.returncode
        except subprocess.TimeoutExpired:
            lf.write(f"\n!!! TIMEOUT after {timeout_s}s !!!\n")
            logger.error("Subprocess timed out after %ds: %s", timeout_s, " ".join(cmd))
            return False, -9


def _push_status(
    out_dir: Path,
    status: dict[str, Any],
    *,
    hf_repo: str | None,
    hf_prefix: str,
) -> None:
    st_path = out_dir / "status.json"
    st_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    if hf_repo:
        hf_push_file(st_path, f"{hf_prefix}/status.json", repo_id=hf_repo)


def _select_top5_diverse_encoders(p2_rows: list[dict[str, Any]]) -> list[str]:
    """Pick 5 genuinely diverse permissive content encoders for Phase 3 blind listening shootout.

    Guarantees representation of:
    1. Best Beatrice CTC-only (48-d) tap (extreme anti-manliness bottleneck)
    2. Best Beatrice continuous tap (`last` / `last_ctc` / `v5`)
    3. Best Whisper family (`kotoba_whisper_v2_*` or `whisper_small_*`)
    4. Best non-Whisper/non-HuBERT ASR or streaming (`reazonspeech_k2_zipformer`, `moonshine_stream_*`, `omniasr_ctc_300m_last`, `kyutai_mimi`)
    5. Best Discrete Semantic Tokenizer (`cosyvoice3_s3tok_v3` or `cosyvoice2_s3tok_v2`), or #2 from remaining top permissive!
    """
    perm = [r for r in p2_rows if r.get("permissive", False)]
    perm.sort(key=lambda r: float(r.get("stage1_score", -1.0)), reverse=True)
    picked: list[str] = []

    def _pick_first(pred) -> None:
        for r in perm:
            if r["name"] not in picked and pred(r):
                picked.append(r["name"])
                return

    _pick_first(lambda r: r["name"] in ("beatrice_v4_ctc_logits", "beatrice_v4_ctc_probs", "beatrice_v5_ctc_logits"))
    _pick_first(lambda r: r["name"] in ("beatrice_v4_last_ctc", "beatrice_v4_last", "beatrice_v5_last"))
    _pick_first(lambda r: r["family"] == "whisper")
    _pick_first(lambda r: r["family"] in ("reazon_zipformer", "moonshine", "omniasr", "mimi"))
    _pick_first(lambda r: r["family"] == "cosyvoice_s3")
    # Fill up to 5 with highest remaining permissive encoders
    while len(picked) < 5:
        before = len(picked)
        _pick_first(lambda r: True)
        if len(picked) == before:
            break
    return picked or ["beatrice_v4_ctc_logits", "beatrice_v4_last_ctc", "kotoba_whisper_v2_last", "reazonspeech_k2_zipformer", "cosyvoice3_s3tok_v3"]


def _pick_phase3_winner(out_dir: Path) -> str:
    p3_dir = out_dir / "phase3"
    best_enc = "beatrice_v4_ctc_logits"
    best_score = -1.0
    if p3_dir.exists():
        for tf in sorted(p3_dir.glob("*/result.done.json")):
            d = json.loads(tf.read_text(encoding="utf-8"))
            sc = float(d.get("modes", {}).get("studio_4step", {}).get("vc_score", -1.0))
            if sc > best_score:
                best_score = sc
                best_enc = str(d["spec"]["encoder"])
    return best_enc


def self_destroy_vast_instance() -> None:
    """Destroy current Vast.ai instance cleanly using scoped destroy-only API key."""
    inst_id = os.environ.get("VAST_CONTAINERLABEL", "").replace("C.", "").strip() or os.environ.get("VAST_INSTANCE_ID", "").strip()
    api_key = os.environ.get("VAST_DESTROY_KEY", "").strip() or os.environ.get("CONTAINER_API_KEY", "").strip()
    if not inst_id or not api_key:
        logger.warning("Auto-destroy skipped (missing VAST_INSTANCE_ID=%r or VAST_DESTROY_KEY).", inst_id)
        return
    url = f"https://console.vast.ai/api/v0/instances/{inst_id}/"
    logger.info("Calling Vast.ai API to self-destroy instance %s...", inst_id)
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(
                url,
                method="DELETE",
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                logger.info("Destroy response (%d): %s", resp.status, body)
                return
        except Exception as exc:
            logger.error("Destroy attempt %d failed: %s", attempt, exc)
            time.sleep(5.0)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default=DEFAULT_HF_PREFIX)
    ap.add_argument("--dph", type=float, default=0.44, help="Instance $/hr for cost tracking")
    ap.add_argument("--max-hours", type=float, default=7.0, help="Soft budget cap in hours before wrapping up")
    ap.add_argument("--steps", type=int, default=6000, help="Training steps per Phase 3/4 trial")
    ap.add_argument("--auto-destroy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sub_log = args.out_dir / "subprocesses.log"
    hf_repo = None if args.dry_run else args.hf_repo

    def elapsed_h() -> float:
        return (time.time() - t_start) / 3600.0

    def budget_ok(reserve_h: float = 0.25) -> bool:
        return elapsed_h() < (args.max_hours - reserve_h)

    status: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "phase": "init",
        "elapsed_hours": 0.0,
        "est_usd": 0.0,
        "completed_steps": [],
        "errors": [],
    }

    py = sys.executable

    try:
        # 0) Restore any prior progress from HF Hub (crash recovery!)
        if hf_repo:
            hf_pull_state(args.out_dir, repo_id=hf_repo, prefix=args.hf_prefix)

        # --- PHASE 0: Data + 4-Judge GT Ceiling ---
        status["phase"] = "phase0_data"
        _push_status(args.out_dir, status, hf_repo=hf_repo, hf_prefix=args.hf_prefix)
        cmd0 = [
            py, "-m", "scripts.vast_bench.phase0_data",
            "--data-dir", str(args.data_dir),
            "--out-dir", str(args.out_dir),
            "--hf-prefix", args.hf_prefix,
        ]
        if hf_repo:
            cmd0 += ["--hf-repo", hf_repo]
        if args.dry_run:
            cmd0 += ["--dry-run"]
        ok, rc = _run_sub(cmd0, timeout_s=1800, log_file=sub_log)
        if not ok:
            raise RuntimeError(f"Phase 0 failed (rc={rc})")
        status["completed_steps"].append("phase0_data")

        # --- PHASE 1: F0 Extractors ---
        if budget_ok(0.5):
            status["phase"] = "phase1_f0"
            status["elapsed_hours"] = round(elapsed_h(), 3)
            status["est_usd"] = round(elapsed_h() * args.dph, 3)
            _push_status(args.out_dir, status, hf_repo=hf_repo, hf_prefix=args.hf_prefix)
            cmd1 = [
                py, "-m", "scripts.vast_bench.phase1_f0",
                "--data-dir", str(args.data_dir),
                "--out-dir", str(args.out_dir),
                "--hf-prefix", args.hf_prefix,
            ]
            if hf_repo:
                cmd1 += ["--hf-repo", hf_repo]
            if args.dry_run:
                cmd1 += ["--dry-run"]
            ok, rc = _run_sub(cmd1, timeout_s=2400, log_file=sub_log)
            if ok:
                status["completed_steps"].append("phase1_f0")
            else:
                status["errors"].append(f"phase1_f0 rc={rc}")

        # --- PHASE 2: Content Encoders (each isolated in its own subprocess!) ---
        enc_list = ["beatrice_v4_ctc_probs", "beatrice_v4_last_ctc"] if args.dry_run else list(ENCODER_SPECS)
        for enc_name in enc_list:
            if not budget_ok(0.5):
                logger.warning("Budget cap approached during Phase 2; wrapping up.")
                break
            if (args.out_dir / "phase2_encoders" / f"{enc_name}.json").exists() and not args.dry_run:
                continue
            status["phase"] = f"phase2:{enc_name}"
            status["elapsed_hours"] = round(elapsed_h(), 3)
            status["est_usd"] = round(elapsed_h() * args.dph, 3)
            _push_status(args.out_dir, status, hf_repo=hf_repo, hf_prefix=args.hf_prefix)
            cmd2 = [
                py, "-m", "scripts.vast_bench.phase2_encoders",
                "--data-dir", str(args.data_dir),
                "--out-dir", str(args.out_dir),
                "--only", enc_name,
                "--hf-prefix", args.hf_prefix,
            ]
            if hf_repo:
                cmd2 += ["--hf-repo", hf_repo]
            if args.dry_run:
                cmd2 += ["--dry-run"]
            ok, rc = _run_sub(cmd2, timeout_s=900, log_file=sub_log)
            if ok:
                status["completed_steps"].append(f"phase2:{enc_name}")
            else:
                status["errors"].append(f"phase2:{enc_name} rc={rc}")

        # Aggregate Phase 2
        cmd2_agg = [
            py, "-m", "scripts.vast_bench.phase2_encoders",
            "--data-dir", str(args.data_dir),
            "--out-dir", str(args.out_dir),
            "--aggregate",
            "--hf-prefix", args.hf_prefix,
        ]
        if hf_repo:
            cmd2_agg += ["--hf-repo", hf_repo]
        _run_sub(cmd2_agg, timeout_s=120, log_file=sub_log)

        p2_agg_file = args.out_dir / "phase2_encoders" / "phase2_encoders.done.json"
        p2_rows = json.loads(p2_agg_file.read_text(encoding="utf-8")) if p2_agg_file.exists() else []
        top5 = _select_top5_diverse_encoders(p2_rows)
        if args.dry_run:
            top5 = top5[:1]
        status["phase3_selected_encoders"] = top5
        logger.info("Selected Top 5 diverse encoders for Phase 3 shootout: %s", top5)

        def _launch_vc_trial(spec: TrialSpec, timeout_s: int = 2400) -> bool:
            if not budget_ok(0.35):
                logger.warning("Budget cap reached before %s; stopping new trials.", spec.name)
                return False
            if (args.out_dir / spec.phase / spec.name / "result.done.json").exists() and not args.dry_run:
                logger.info("Skipping completed trial %s", spec.name)
                return True
            spec_dir = args.out_dir / "_specs"
            spec_dir.mkdir(parents=True, exist_ok=True)
            sp_file = spec_dir / f"{spec.name}.json"
            sp_file.write_text(json.dumps(asdict(spec), indent=2), encoding="utf-8")

            status["phase"] = f"{spec.phase}:{spec.name}"
            status["elapsed_hours"] = round(elapsed_h(), 3)
            status["est_usd"] = round(elapsed_h() * args.dph, 3)
            _push_status(args.out_dir, status, hf_repo=hf_repo, hf_prefix=args.hf_prefix)

            cmd = [
                py, "-m", "scripts.vast_bench.phase3_4_vc",
                "--data-dir", str(args.data_dir),
                "--out-dir", str(args.out_dir),
                "--spec-json", str(sp_file),
                "--hf-prefix", args.hf_prefix,
            ]
            if hf_repo:
                cmd += ["--hf-repo", hf_repo]
            if args.dry_run:
                cmd += ["--dry-run"]
            ok_t, rc_t = _run_sub(cmd, timeout_s=timeout_s, log_file=sub_log)
            if ok_t:
                status["completed_steps"].append(f"{spec.phase}:{spec.name}")
            else:
                status["errors"].append(f"{spec.phase}:{spec.name} rc={rc_t}")
            return ok_t

        # --- PHASE 3: Top 5 Content Encoders Downstream Mini-VC Shootout ---
        for enc_name in top5:
            _launch_vc_trial(
                TrialSpec(
                    name=f"p3_enc_{enc_name}",
                    phase="phase3",
                    encoder=enc_name,
                    description=f"Plain Rectified Flow baseline with content encoder '{enc_name}'",
                    steps=args.steps,
                    objective="rf",
                ),
                timeout_s=2400,
            )

        # Pick empirical Phase 3 winner!
        win_enc = _pick_phase3_winner(args.out_dir)
        status["phase3_winner_encoder"] = win_enc
        logger.info("Phase 3 empirical winner encoder: %s", win_enc)

        # --- PHASE 4: Surgical Ablations (Objective, Dynamic Chunk, Anti-Male, 65M In-Context, Causal Student) ---
        p4_trials = [
            TrialSpec(
                name="p4_obj_shortcut",
                phase="phase4",
                encoder=win_enc,
                description="Shortcut Flow Matching (no-JVP self-consistency: 1-step realtime + 4-step studio)",
                steps=args.steps,
                objective="shortcut",
            ),
            TrialSpec(
                name="p4_obj_meanflow",
                phase="phase4",
                encoder=win_enc,
                description="JVP MeanFlow consistency (direct comparison vs Plain RF & Shortcut)",
                steps=args.steps,
                objective="meanflow",
            ),
            TrialSpec(
                name="p4_unified_dynchunk",
                phase="phase4",
                encoder=win_enc,
                description="DualVC-2 Unified Dynamic Chunk Attention + Masked Conv (42ms streaming & offline studio in ONE model)",
                steps=args.steps,
                objective="shortcut",
                dynamic_chunk=True,
            ),
            TrialSpec(
                name="p4_anti_male_full",
                phase="phase4",
                encoder=win_enc,
                description="Anti-Manliness Full Defense: WORLD VTLP aug + HNR suppression + Pre-Encoder Male Formant Lift + kNN blend",
                steps=args.steps,
                objective="rf",
                anti_male_mode=True,
            ),
            TrialSpec(
                name="p4_incontext_65m",
                phase="phase4",
                encoder=win_enc,
                description="Scaled ~65M (512x12) + In-Context Reference Mel Cross-Attention (Any-to-One + Few-Shot) + LayerDrop Elastic Depth",
                steps=args.steps,
                batch_size=24,
                model_dim=512,
                num_layers=12,
                num_heads=8,
                objective="rf",
                in_context_ref=True,
                layer_drop=0.10,
            ),
            TrialSpec(
                name="p4_multi_encoder_swappable",
                phase="phase4",
                encoder=win_enc,
                description="Simultaneous Studio Teacher + Online-Distilled 3.5M Causal Student + Dynamic Chunk + Anti-Manliness",
                steps=args.steps,
                objective="rf",
                dynamic_chunk=True,
                anti_male_mode=True,
                multi_encoder_student=True,
            ),
        ]
        if args.dry_run:
            p4_trials = p4_trials[:1]
        for sp in p4_trials:
            _launch_vc_trial(sp, timeout_s=2700)

        # Bonus: If >1.0h budget remains, train a 10,000-step ~65M Grand Unified Swappable Preview!
        if not args.dry_run and budget_ok(1.1):
            _launch_vc_trial(
                TrialSpec(
                    name="p4_grand_unified_65m_10k",
                    phase="phase4",
                    encoder=win_enc,
                    description="Grand Unified ~65M Swappable Preview (10k steps: MeanFlow + Dynamic Chunk + Anti-Manliness + In-Context Few-Shot + Causal Student + LayerDrop)",
                    steps=10_000,
                    batch_size=24,
                    model_dim=512,
                    num_layers=12,
                    num_heads=8,
                    objective="meanflow",
                    dynamic_chunk=True,
                    in_context_ref=True,
                    anti_male_mode=True,
                    multi_encoder_student=True,
                    layer_drop=0.08,
                ),
                timeout_s=3600,
            )

        # --- PHASE 5: Build Blind Listening Gallery & Final Summary ---
        status["phase"] = "phase5_gallery"
        status["elapsed_hours"] = round(elapsed_h(), 3)
        status["est_usd"] = round(elapsed_h() * args.dph, 3)
        _push_status(args.out_dir, status, hf_repo=hf_repo, hf_prefix=args.hf_prefix)
        build_summary_and_gallery(args.data_dir, args.out_dir, hf_repo=hf_repo, hf_prefix=args.hf_prefix)

        status["phase"] = "DONE"
        status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status["elapsed_hours"] = round(elapsed_h(), 3)
        status["est_usd"] = round(elapsed_h() * args.dph, 3)
        _push_status(args.out_dir, status, hf_repo=hf_repo, hf_prefix=args.hf_prefix)
        if hf_repo and sub_log.exists():
            hf_push_file(sub_log, f"{args.hf_prefix}/subprocesses.log", repo_id=hf_repo)

        logger.info("ALL BENCHMARKS COMPLETE! Elapsed=%.2fh, Est Cost=$%.2f", elapsed_h(), elapsed_h() * args.dph)

    except Exception as exc:
        logger.exception("Orchestrator fatal error: %s", exc)
        status["phase"] = "FAILED"
        status["errors"].append(f"FATAL: {exc}")
        status["elapsed_hours"] = round(elapsed_h(), 3)
        status["est_usd"] = round(elapsed_h() * args.dph, 3)
        _push_status(args.out_dir, status, hf_repo=hf_repo, hf_prefix=args.hf_prefix)
        if hf_repo and sub_log.exists():
            hf_push_file(sub_log, f"{args.hf_prefix}/subprocesses.log", repo_id=hf_repo)
    finally:
        if args.auto_destroy and not args.dry_run:
            # Give HF upload a brief settle window, then destroy the Vast.ai instance!
            time.sleep(5.0)
            self_destroy_vast_instance()


if __name__ == "__main__":
    main()
