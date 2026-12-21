"""Round-2 Extension Orchestrator on existing RTX 4090 (66792870).

Runs seamlessly on top of existing `/workspace/bench_out` within our $3-$4 budget:
1. Initial Quality Assessment of extracted vocoders: so-vits-svc-fork G_0.pth (44.1k) &
   RVC v2 f0G48k.pth (48k) vs BigVGAN-v2 24k vs Orig GT (`phase_vocoder_extract.py`).
2. Stage-1 diagnostics for largest HuBERT (`facebook/hubert-xlarge-ll60k` 964M, `large` 316M)
   and `hf-audio/omniasr-ctc-1b-v2` (1B).
3. Phase-3 downstream 6,000-step Mini-VC shootout for:
   - `beatrice_v4_ctc_logits` (48-d CTC-only, clean re-run with DNSMOS clip fix!)
   - `hubert_xlarge_ll60k_mid` (964M largest HuBERT!)
   - `omniasr_ctc_1b_last` (1B Meta OmniASR-CTC v2!)
4. Picks overall #1 Phase-3 encoder across ALL tested encoders, then runs:
   - `p4_unified_dynchunk_rf` (clean DualVC-2 Dynamic Chunk 42ms streaming <-> studio with Plain RF!)
   - `p4_multi_encoder_swappable_rf` (Simultaneous Studio Teacher + 3.5M Mel-VTLP Causal Student + DynChunk + Anti-Male!)
   - `p4_heavy_155m_rf_best` (~155M 768x12, 10k steps, TorchFCPE, Anti-Male Full, In-Context Few-Shot, 4-step & 8-step Heun!)
   - `p4_heavy_155m_meanflow_swappable` (~155M 768x12, 10k steps, TorchFCPE, MeanFlow 4-step & 1-step, DynChunk, Anti-Male, In-Context, Causal Student, LayerDrop!)
5. Builds unified SUMMARY.md + randomized gallery/blind_test.html, pushes to HF Hub, and self-destroys!
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .build_gallery import build_summary_and_gallery
from .common import DEFAULT_HF_PREFIX, DEFAULT_HF_REPO, hf_push_file, setup_logging
from .orchestrator import _pick_phase3_winner, _push_status, _run_sub, self_destroy_vast_instance
from .phase3_4_vc import TrialSpec

logger = logging.getLogger("vast_bench.ext")


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default=DEFAULT_HF_PREFIX)
    ap.add_argument("--dph", type=float, default=0.4439)
    ap.add_argument("--max-hours", type=float, default=5.8, help="Remaining hours cap (~$2.60 more => ~$3.25 total)")
    ap.add_argument("--auto-destroy", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    sub_log = args.out_dir / "subprocesses_ext.log"
    py = sys.executable

    st_file = args.out_dir / "status.json"
    status: dict[str, Any] = (
        json.loads(st_file.read_text(encoding="utf-8"))
        if st_file.exists()
        else {"completed_steps": [], "errors": []}
    )
    prior_h = float(status.get("elapsed_hours", 1.45))

    def elapsed_ext_h() -> float:
        return (time.time() - t_start) / 3600.0

    def total_h() -> float:
        return prior_h + elapsed_ext_h()

    def budget_ok(reserve_h: float = 0.25) -> bool:
        return elapsed_ext_h() < (args.max_hours - reserve_h)

    def sync_status(phase_label: str) -> None:
        status["phase"] = phase_label
        status["elapsed_hours"] = round(total_h(), 3)
        status["est_usd"] = round(total_h() * args.dph, 3)
        _push_status(args.out_dir, status, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix)

    def launch_vc(spec: TrialSpec, timeout_s: int = 3600) -> bool:
        if not budget_ok(0.35):
            logger.warning("Budget cap reached before %s; wrapping up.", spec.name)
            return False
        if (args.out_dir / spec.phase / spec.name / "result.done.json").exists():
            logger.info("Skipping completed trial %s", spec.name)
            return True
        spec_dir = args.out_dir / "_specs"
        spec_dir.mkdir(parents=True, exist_ok=True)
        sp_file = spec_dir / f"{spec.name}.json"
        sp_file.write_text(json.dumps(asdict(spec), indent=2), encoding="utf-8")
        sync_status(f"{spec.phase}:{spec.name}")
        cmd = [
            py, "-m", "scripts.vast_bench.phase3_4_vc",
            "--data-dir", str(args.data_dir),
            "--out-dir", str(args.out_dir),
            "--spec-json", str(sp_file),
            "--hf-repo", args.hf_repo,
            "--hf-prefix", args.hf_prefix,
        ]
        ok, rc = _run_sub(cmd, timeout_s=timeout_s, log_file=sub_log)
        if ok:
            status["completed_steps"].append(f"{spec.phase}:{spec.name}")
        else:
            status["errors"].append(f"{spec.phase}:{spec.name} rc={rc}")
        return ok

    try:
        # 1) Extracted Vocoder Initial Quality Assessment (so-vits-svc-fork G_0 & RVC v2 f0G48k vs BigVGAN-v2)
        sync_status("phase_vocoder_extract")
        ok, rc = _run_sub(
            [
                py, "-m", "scripts.vast_bench.phase_vocoder_extract",
                "--data-dir", str(args.data_dir),
                "--out-dir", str(args.out_dir),
                "--hf-repo", args.hf_repo,
                "--hf-prefix", args.hf_prefix,
            ],
            timeout_s=1200,
            log_file=sub_log,
        )
        if ok:
            status["completed_steps"].append("phase_vocoder_extract")
        else:
            status["errors"].append(f"phase_vocoder_extract rc={rc}")

        # 2) Stage-1 Diagnostics for Largest HuBERT (964M, 316M) & OmniASR-1B
        for enc_name in ("hubert_xlarge_ll60k_mid", "hubert_xlarge_ll60k_last", "hubert_large_ll60k_mid", "omniasr_ctc_1b_last"):
            if not budget_ok(0.5):
                break
            if (args.out_dir / "phase2_encoders" / f"{enc_name}.json").exists():
                continue
            sync_status(f"phase2:{enc_name}")
            ok, rc = _run_sub(
                [
                    py, "-m", "scripts.vast_bench.phase2_encoders",
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(args.out_dir),
                    "--only", enc_name,
                    "--hf-repo", args.hf_repo,
                    "--hf-prefix", args.hf_prefix,
                ],
                timeout_s=1200,
                log_file=sub_log,
            )
            if ok:
                status["completed_steps"].append(f"phase2:{enc_name}")
            else:
                status["errors"].append(f"phase2:{enc_name} rc={rc}")

        _run_sub(
            [
                py, "-m", "scripts.vast_bench.phase2_encoders",
                "--data-dir", str(args.data_dir),
                "--out-dir", str(args.out_dir),
                "--aggregate",
                "--hf-repo", args.hf_repo,
                "--hf-prefix", args.hf_prefix,
            ],
            timeout_s=120,
            log_file=sub_log,
        )

        # 3) Phase-3 Downstream Shootout: Beatrice CTC-48 (clean re-run), HuBERT-XLarge 964M, OmniASR-1B
        for enc_name, desc in (
            ("beatrice_v4_ctc_logits", "Clean re-run: 48-d Beatrice v4 CTC log-probs (strict anti-manliness bottleneck)"),
            ("hubert_xlarge_ll60k_mid", "Largest HuBERT: facebook/hubert-xlarge-ll60k (964M params, Apache-2.0, L24)"),
            ("omniasr_ctc_1b_last", "1B Multilingual ASR: hf-audio/omniasr-ctc-1b-v2 (1B params, Apache-2.0)"),
        ):
            launch_vc(
                TrialSpec(
                    name=f"p3_enc_{enc_name}",
                    phase="phase3",
                    encoder=enc_name,
                    description=desc,
                    steps=6000,
                    objective="rf",
                ),
                timeout_s=2400,
            )

        # Pick overall #1 encoder across ALL Phase-3 trials!
        win_enc = _pick_phase3_winner(args.out_dir)
        status["phase3_winner_encoder_final"] = win_enc
        logger.info("OVERALL Phase-3 winning content encoder: %s", win_enc)

        # 4) Clean Swappability + HEAVIEST & BEST QUALITY (~155M, TorchFCPE, 10k steps!)
        ext_p4 = [
            TrialSpec(
                name="p4_unified_dynchunk_rf",
                phase="phase4",
                encoder=win_enc,
                description="Clean DualVC-2 Unified Dynamic Chunk (42ms streaming <-> offline studio) with Plain RF",
                steps=6000,
                objective="rf",
                dynamic_chunk=True,
                f0_backend="torchfcpe",
            ),
            TrialSpec(
                name="p4_multi_encoder_swappable_rf",
                phase="phase4",
                encoder=win_enc,
                description="Simultaneous Studio Teacher + Online-Distilled 3.5M Mel-VTLP Causal Student + DynChunk + Anti-Male (RF)",
                steps=6000,
                objective="rf",
                dynamic_chunk=True,
                anti_male_mode=True,
                multi_encoder_student=True,
                f0_backend="torchfcpe",
            ),
            TrialSpec(
                name="p4_heavy_155m_rf_best",
                phase="phase4",
                encoder=win_enc,
                description="HEAVIEST BEST QUALITY (~155M 768x12, 10k steps, TorchFCPE, Anti-Male Full, In-Context Few-Shot, RF 4/8-step Heun)",
                steps=10_000,
                batch_size=16,
                model_dim=768,
                num_layers=12,
                num_heads=12,
                lr=2.5e-4,
                objective="rf",
                in_context_ref=True,
                anti_male_mode=True,
                f0_backend="torchfcpe",
            ),
            TrialSpec(
                name="p4_heavy_155m_meanflow_swappable",
                phase="phase4",
                encoder=win_enc,
                description="HEAVIEST UNIFIED SWAPPABLE (~155M 768x12, 10k steps, TorchFCPE, MeanFlow 4/1-step, DynChunk, Anti-Male, In-Context, Causal Student, LayerDrop)",
                steps=10_000,
                batch_size=16,
                model_dim=768,
                num_layers=12,
                num_heads=12,
                lr=2.5e-4,
                objective="meanflow",
                dynamic_chunk=True,
                in_context_ref=True,
                anti_male_mode=True,
                multi_encoder_student=True,
                layer_drop=0.08,
                f0_backend="torchfcpe",
            ),
        ]
        for sp in ext_p4:
            launch_vc(sp, timeout_s=3600)

        # 5) Final Unified SUMMARY.md + Randomized Blind Gallery
        sync_status("phase5_gallery")
        build_summary_and_gallery(args.data_dir, args.out_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix)
        status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        sync_status("DONE")
        if sub_log.exists():
            hf_push_file(sub_log, f"{args.hf_prefix}/subprocesses_ext.log", repo_id=args.hf_repo)
        logger.info("ALL ROUND-2 EXTENSIONS COMPLETE! Total=%.2fh, Est=$%.2f", total_h(), total_h() * args.dph)

    except Exception as exc:
        logger.exception("Round-2 fatal error: %s", exc)
        status["errors"].append(f"EXT_FATAL: {exc}")
        sync_status("FAILED")
        if sub_log.exists():
            hf_push_file(sub_log, f"{args.hf_prefix}/subprocesses_ext.log", repo_id=args.hf_repo)
    finally:
        if args.auto_destroy:
            time.sleep(5.0)
            self_destroy_vast_instance()


if __name__ == "__main__":
    main()
