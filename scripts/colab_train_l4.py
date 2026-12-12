#!/usr/bin/env python3
"""Self-healing Google Colab L4 supervisor: T4-kill-retry, idle-heartbeat, checkpoint sync, forever-retry.

Designed for unstable Colab runtimes:
- Provisions ``--gpu L4`` via ``colab`` CLI and immediately verifies ``nvidia-smi``.
- If Colab silently assigns a T4 (or anything other than L4), immediately kills the
  session (``colab stop``) and retries with backoff until a genuine NVIDIA L4 is attached.
- Uploads any existing local checkpoints & TensorBoard logs back to ``/content/runs/voicepaw2``
  before launching ``voicepaw2 arena --resume`` so restarts pick up from the exact last step!
- Sends a Jupyter kernel heartbeat every ``--poll-interval`` seconds (default 90s),
  preventing Colab's 90-minute idle runtime timeout.
- Periodically pulls checkpoints (`.safetensors`, `latest_state.pt`), TensorBoard logs,
  and validation male->cute-anime `.wav` samples back to local disk.
- If the Colab VM dies, disconnects, or gets preempted at any point, automatically
  re-provisions a verified L4, restores checkpoints, and resumes in an infinite loop
  (``--max-restarts 0``) until training reaches ``DONE``!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path


def _ts() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(msg: str) -> None:
    print(f"[{_ts()}] [colab-l4] {msg}", flush=True)


def _run(
    cmd: list[str],
    *,
    input_text: str | None = None,
    check: bool = False,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            input=input_text,
            text=True,
            capture_output=True,
            check=check,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            cmd,
            returncode=124,
            stdout=exc.stdout.decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or ""),
            stderr=f"Command timed out after {timeout}s",
        )


def _colab_exec_python(
    session: str,
    code: str,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    return _run(
        ["colab", "exec", "-s", session, "--timeout", str(timeout)],
        input_text=code,
        timeout=timeout + 30.0,
    )


def _detect_gpu(session: str, probes: int = 3) -> str:
    code = (
        "import subprocess\n"
        "out = subprocess.run(\n"
        "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],\n"
        "    capture_output=True, text=True,\n"
        ")\n"
        "print('GPU_INFO::' + out.stdout.strip())\n"
    )
    last_err = "UNKNOWN"
    for probe in range(1, probes + 1):
        res = _colab_exec_python(session, code, timeout=60.0)
        for line in res.stdout.splitlines():
            if line.startswith("GPU_INFO::"):
                val = line.split("GPU_INFO::", 1)[1].strip()
                if val:
                    return val
        last_err = f"UNKNOWN (probe {probe}/{probes}, rc={res.returncode}, stderr={res.stderr.strip()[:160]})"
        if probe < probes:
            _log(f"GPU probe {probe}/{probes} transient failure ({last_err}); retrying in 10s...")
            time.sleep(10.0)
    return last_err


def acquire_l4_session(
    session: str,
    max_retries: int = 0,
    retry_delay: float = 20.0,
    target_gpu_substr: str = "L4",
) -> str:
    """Repeatedly provision Colab until a genuine NVIDIA L4 is attached (killing silent T4s).

    ``max_retries == 0`` retries indefinitely until an L4 is acquired.
    """
    attempt = 0
    while max_retries <= 0 or attempt < max_retries:
        attempt += 1
        label = f"{attempt}/∞" if max_retries <= 0 else f"{attempt}/{max_retries}"
        _log(f"Attempt {label}: requesting --gpu L4 for session '{session}'...")
        _run(["colab", "stop", "-s", session], timeout=60.0)

        create_res = _run(["colab", "new", "-s", session, "--gpu", "L4"], timeout=180.0)
        if create_res.returncode != 0:
            err = (create_res.stderr or create_res.stdout).strip()[:300]
            _log(f"colab new failed (rc={create_res.returncode}): {err}")
            wait = min(120.0, retry_delay * (1.0 + 0.15 * min(attempt, 10)))
            _log(f"Waiting {wait:.1f}s before retry...")
            time.sleep(wait)
            continue

        gpu_info = _detect_gpu(session)
        _log(f"Allocated GPU: {gpu_info}")

        if target_gpu_substr.upper() in gpu_info.upper():
            _log(f"Verified genuine {target_gpu_substr} GPU on session '{session}'!")
            return gpu_info

        _log(
            f"Colab silently assigned '{gpu_info}' instead of {target_gpu_substr}! "
            "Killing session immediately and retrying..."
        )
        _run(["colab", "stop", "-s", session], timeout=60.0)
        wait = min(120.0, retry_delay * (1.0 + 0.15 * min(attempt, 10)))
        _log(f"Waiting {wait:.1f}s before next attempt...")
        time.sleep(wait)

    msg = f"Failed to acquire a genuine {target_gpu_substr} GPU after {max_retries} attempts."
    raise RuntimeError(msg)


def restore_local_checkpoints(session: str, local_out_dir: Path) -> bool:
    """Upload existing local checkpoints & TensorBoard logs to the fresh Colab VM for resume."""
    if not local_out_dir.exists():
        return False

    files_to_pack: list[Path] = []
    for p in local_out_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(local_out_dir)
        parts = rel.parts
        if "checkpoints" in parts or "tb" in parts:
            files_to_pack.append(p)

    if not files_to_pack:
        _log("No previous local checkpoints found; starting fresh.")
        return False

    restore_tar = local_out_dir / "_restore_bundle.tar.gz"
    with tarfile.open(restore_tar, "w:gz") as tf:
        for p in files_to_pack:
            tf.add(p, arcname=str(p.relative_to(local_out_dir)))

    size_mb = restore_tar.stat().st_size / 1e6
    _log(
        f"Uploading {len(files_to_pack)} checkpoint/TB files ({size_mb:.2f} MB) to resume training..."
    )
    up = _run(
        ["colab", "upload", "-s", session, str(restore_tar), "/content/_restore_bundle.tar.gz"],
        timeout=600.0,
    )
    restore_tar.unlink(missing_ok=True)
    if up.returncode != 0:
        _log(f"Warning: checkpoint upload failed (rc={up.returncode}): {up.stderr.strip()[:200]}")
        return False

    unpack_code = """
import tarfile
from pathlib import Path

bundle = Path("/content/_restore_bundle.tar.gz")
dest = Path("/content/runs/voicepaw2")
dest.mkdir(parents=True, exist_ok=True)
if bundle.exists():
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(dest)
    bundle.unlink(missing_ok=True)
    print("RESTORED_OK")
"""
    res = _colab_exec_python(session, unpack_code, timeout=180.0)
    ok = "RESTORED_OK" in res.stdout
    _log(f"Remote checkpoint restore: {'OK' if ok else 'FAILED'}")
    return ok


def bootstrap_and_launch_training(
    session: str,
    *,
    repo_url: str,
    mode: str,
    arch: str,
    preset: str,
    steps_per_arch: int,
    gan_start_step: int,
    batch_size: int,
    auto_batch_size: bool,
    save_every: int,
    val_every: int,
    max_clips_per_speaker: int,
    use_ssl: bool,
    logger_backend: str,
    hf_token: str | None,
) -> None:
    """Install voicepaw2, prepare curated Genshin Japanese data, and launch training."""
    ssl_extra = "transformers" if use_ssl else ""
    mlflow_extra = "mlflow" if logger_backend in {"mlflow", "both"} else ""
    extra_pkgs = " ".join(p for p in [ssl_extra, mlflow_extra] if p)

    if mode == "arena":
        train_cmd = (
            f"voicepaw2 arena --data-dir /content/data/genshin_ja "
            f"--output-dir /content/runs/voicepaw2 "
            f"--steps-per-arch {steps_per_arch} "
            f"--gan-start-step {gan_start_step} "
            f"--batch-size {batch_size} "
            f"{'--auto-batch-size' if auto_batch_size else '--no-auto-batch-size'} "
            f"--save-every {save_every} "
            f"--val-every {val_every} "
            f"--mixed-precision bf16 "
            f"--logger {logger_backend} "
            f"--resume "
            f"{'--use-ssl' if use_ssl else '--no-use-ssl'}"
        )
    else:
        train_cmd = (
            f"voicepaw2 train --data-dir /content/data/genshin_ja "
            f"--output-dir /content/runs/voicepaw2 "
            f"--arch {arch} "
            f"--max-steps {steps_per_arch} "
            f"--gan-start-step {gan_start_step} "
            f"--batch-size {batch_size} "
            f"{'--auto-batch-size' if auto_batch_size else '--no-auto-batch-size'} "
            f"--save-every {save_every} "
            f"--val-every {val_every} "
            f"--mixed-precision bf16 "
            f"--logger {logger_backend} "
            f"--resume "
            f"{'--use-ssl' if use_ssl else '--no-use-ssl'}"
        )

    setup_code = f"""
import os, subprocess
from pathlib import Path

hf_tok = {hf_token!r}
if hf_tok:
    os.environ["HF_TOKEN"] = hf_tok

def sh(cmd):
    print(">>>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("pip install -q --upgrade pip uv")
sh("uv pip install --system --quiet --reinstall 'git+{repo_url}' {extra_pkgs}")
sh("voicepaw2 --help | head -n 10")

run_dir = Path("/content/runs/voicepaw2")
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "DONE").unlink(missing_ok=True)

run_script = Path("/content/run_voicepaw2.sh")
run_script.write_text('''#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
if [ -n "{hf_token or ""}" ]; then
  export HF_TOKEN="{hf_token or ""}"
fi
mkdir -p /content/runs/voicepaw2
if [ ! -f /content/data/genshin_ja/manifest.json ]; then
  echo "[remote] Preparing curated Genshin Japanese dataset (preset={preset})..."
  voicepaw2 prepare --output-dir /content/data/genshin_ja --preset {preset} --max-clips-per-speaker {max_clips_per_speaker} --cleanup-zips
fi
echo "[remote] Starting training: {train_cmd}"
{train_cmd}
echo "VOICEPAW2_TRAINING_DONE" > /content/runs/voicepaw2/DONE
''')
run_script.chmod(0o755)

log_f = open(run_dir / "train.log", "a")
proc = subprocess.Popen(
    ["bash", "/content/run_voicepaw2.sh"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
(run_dir / "train.pid").write_text(str(proc.pid))
print(f"LAUNCHED_PID::{{proc.pid}}", flush=True)
"""
    _log("Bootstrapping environment and launching remote training...")
    res = _colab_exec_python(session, setup_code, timeout=600.0)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.returncode != 0 or "LAUNCHED_PID::" not in res.stdout:
        if res.stderr.strip():
            print(res.stderr.strip(), file=sys.stderr, flush=True)
        msg = f"Bootstrap failed on session '{session}' (rc={res.returncode})"
        raise RuntimeError(msg)


def retrieve_artifacts(session: str, local_out_dir: Path) -> bool:
    """Pack checkpoints, samples, and TensorBoard logs on VM and pull to local disk."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    pack_code = """
import tarfile
from pathlib import Path

root = Path("/content/runs/voicepaw2")
archive = Path("/content/voicepaw2_artifacts.tar.gz")
if root.exists():
    with tarfile.open(archive, "w:gz") as tf:
        for p in root.rglob("*"):
            if p.is_file() and not p.name.endswith(".tmp"):
                tf.add(p, arcname=str(p.relative_to(root)))
    print(f"PACKED_BYTES::{archive.stat().st_size}")
else:
    print("PACKED_BYTES::0")
"""
    res = _colab_exec_python(session, pack_code, timeout=300.0)
    packed_bytes = 0
    for line in res.stdout.splitlines():
        if line.startswith("PACKED_BYTES::"):
            packed_bytes = int(line.split("PACKED_BYTES::", 1)[1].strip())
    if packed_bytes <= 0:
        return False

    local_tar = local_out_dir / "voicepaw2_artifacts.tar.gz"
    dl = _run(
        ["colab", "download", "-s", session, "/content/voicepaw2_artifacts.tar.gz", str(local_tar)],
        timeout=600.0,
    )
    if dl.returncode != 0:
        _log(f"Warning: artifact download failed: {dl.stderr.strip()[:200]}")
        return False

    subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(local_out_dir)], check=True)
    _log(f"Retrieved {packed_bytes / 1e6:.2f} MB of artifacts into {local_out_dir}")
    return True


def poll_session_until_exit(
    session: str,
    local_out_dir: Path,
    *,
    poll_interval: float = 90.0,
    retrieve_every: int = 4,
    target_gpu_substr: str = "L4",
) -> str:
    """Monitor & heartbeat an active L4 session until completion, crash, or disconnect.

    Returns one of ``"DONE"``, ``"PROCESS_DIED"``, ``"DISCONNECTED"``, or ``"WRONG_GPU"``.
    """
    status_code = """
import json, os, subprocess
from pathlib import Path

pid_p = Path("/content/runs/voicepaw2/train.pid")
done_p = Path("/content/runs/voicepaw2/DONE")
log_p = Path("/content/runs/voicepaw2/train.log")

alive = False
pid = None
if pid_p.exists():
    pid = int(pid_p.read_text().strip())
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True,
).stdout.strip()
tail = ""
if log_p.exists():
    lines = log_p.read_text(errors="replace").splitlines()
    tail = "\\n".join(lines[-15:])

print("STATUS_JSON::" + json.dumps({
    "pid": pid,
    "alive": alive,
    "done": done_p.exists(),
    "gpu": gpu,
    "tail": tail,
}))
"""
    tick = 0
    consecutive_errors = 0
    while True:
        tick += 1
        res = _colab_exec_python(session, status_code, timeout=60.0)
        info: dict[str, object] | None = None
        for line in res.stdout.splitlines():
            if line.startswith("STATUS_JSON::"):
                try:
                    info = json.loads(line.split("STATUS_JSON::", 1)[1])
                except json.JSONDecodeError:
                    info = None
                break

        if info is None:
            consecutive_errors += 1
            _log(
                f"Poll #{tick}: failed to reach session (consecutive={consecutive_errors}/4, "
                f"rc={res.returncode}, err={res.stderr.strip()[:160]})"
            )
            if consecutive_errors >= 4:
                return "DISCONNECTED"
            time.sleep(30.0)
            continue

        consecutive_errors = 0
        gpu_str = str(info.get("gpu", ""))
        _log(
            f"Heartbeat #{tick} | pid={info['pid']} alive={info['alive']} "
            f"done={info['done']} | GPU: {gpu_str}"
        )
        tail = str(info.get("tail", ""))
        if tail:
            print("--- remote train.log (last 15 lines) ---", flush=True)
            print(tail, flush=True)

        if target_gpu_substr.upper() not in gpu_str.upper():
            _log(f"GPU mismatch detected mid-run ('{gpu_str}'); aborting session!")
            return "WRONG_GPU"

        if tick % retrieve_every == 0 or bool(info["done"]) or not bool(info["alive"]):
            retrieve_artifacts(session, local_out_dir)

        if bool(info["done"]):
            return "DONE"
        if not bool(info["alive"]):
            return "PROCESS_DIED"

        time.sleep(poll_interval)


def watch_forever(args: argparse.Namespace, hf_token: str | None) -> None:
    """Supervise Colab L4 training indefinitely across preemptions, disconnects, and silent T4s."""
    local_out_dir = Path(args.local_out_dir)
    restart_num = 0
    max_restarts = int(args.max_restarts)  # 0 = infinite!

    while max_restarts <= 0 or restart_num < max_restarts:
        restart_num += 1
        label = f"#{restart_num}" if max_restarts <= 0 else f"#{restart_num}/{max_restarts}"
        _log(f"=== Supervision cycle {label} (session={args.session}) ===")

        try:
            if not (args.attach and restart_num == 1):
                acquire_l4_session(
                    session=args.session,
                    max_retries=args.max_retries,
                    retry_delay=args.retry_delay,
                )
            restore_local_checkpoints(args.session, local_out_dir)
            bootstrap_and_launch_training(
                session=args.session,
                repo_url=args.repo_url,
                mode=args.mode,
                arch=args.arch,
                preset=args.preset,
                steps_per_arch=args.steps_per_arch,
                gan_start_step=args.gan_start_step,
                batch_size=args.batch_size,
                auto_batch_size=args.auto_batch_size,
                save_every=args.save_every,
                val_every=args.val_every,
                max_clips_per_speaker=args.max_clips_per_speaker,
                use_ssl=args.use_ssl,
                logger_backend=args.logger,
                hf_token=hf_token,
            )
            outcome = poll_session_until_exit(
                session=args.session,
                local_out_dir=local_out_dir,
                poll_interval=args.poll_interval,
                retrieve_every=args.retrieve_every,
            )
        except Exception as exc:  # noqa: BLE001
            _log(f"Cycle {label} raised error: {exc}")
            outcome = "ERROR"

        if outcome == "DONE":
            _log("ALL TRAINING COMPLETED SUCCESSFULLY! Pulling final artifacts...")
            retrieve_artifacts(args.session, local_out_dir)
            if not args.no_stop:
                _log(f"Releasing Colab session '{args.session}' to save compute units...")
                _run(["colab", "stop", "-s", args.session], timeout=60.0)
            return

        _log(
            f"Cycle {label} ended with outcome={outcome}; cleaning up and restarting on fresh L4..."
        )
        _run(["colab", "stop", "-s", args.session], timeout=60.0)
        cooldown = min(120.0, args.retry_delay * (1.0 + 0.1 * min(restart_num, 10)))
        _log(f"Sleeping {cooldown:.1f}s before re-provisioning L4 and resuming from checkpoint...")
        time.sleep(cooldown)

    msg = f"Reached max_restarts={max_restarts} without completing training."
    raise RuntimeError(msg)


def main() -> None:
    """CLI entrypoint for self-healing Colab L4 training and retrieval."""
    parser = argparse.ArgumentParser(
        description="Self-healing Colab L4 trainer with T4-kill-retry, idle-heartbeat, and forever-resume."
    )
    parser.add_argument("--session", default="voicepaw2-l4", help="Colab CLI session name")
    parser.add_argument("--repo-url", default="https://github.com/34j/voicepaw2.git")
    parser.add_argument("--mode", choices=["arena", "train"], default="arena")
    parser.add_argument("--arch", default="harmonic_instrument")
    parser.add_argument(
        "--preset", choices=["compact", "balanced", "full_anime"], default="balanced"
    )
    parser.add_argument("--steps-per-arch", type=int, default=35_000)
    parser.add_argument("--gan-start-step", type=int, default=8_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--auto-batch-size",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically probe largest safe batch size up to ~80%% VRAM (default: True).",
    )
    parser.add_argument("--save-every", type=int, default=1500)
    parser.add_argument("--val-every", type=int, default=1500)
    parser.add_argument("--max-clips-per-speaker", type=int, default=900)
    parser.add_argument("--use-ssl", action="store_true")
    parser.add_argument(
        "--logger", choices=["tensorboard", "mlflow", "both"], default="tensorboard"
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Max L4 acquisition attempts per cycle (0 = retry forever until L4).",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=0,
        help="Max full session restarts after Colab kills/disconnects (0 = watch forever until DONE).",
    )
    parser.add_argument("--retry-delay", type=float, default=20.0)
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=90.0,
        help="Seconds between kernel heartbeats / status checks (keeps Colab from idle-killing).",
    )
    parser.add_argument("--retrieve-every", type=int, default=4)
    parser.add_argument("--local-out-dir", default="colab_runs/voicepaw2")
    parser.add_argument(
        "--acquire-only", action="store_true", help="Only acquire L4 and verify GPU"
    )
    parser.add_argument(
        "--attach", action="store_true", help="Attach to an existing verified L4 session on cycle 1"
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Pull latest checkpoints, TensorBoard logs, and samples from an existing session",
    )
    parser.add_argument(
        "--detach",
        action="store_true",
        help="Launch once and exit (WARNING: without heartbeats Colab idle-kills after ~90 min)",
    )
    parser.add_argument(
        "--no-stop", action="store_true", help="Keep Colab session alive after DONE"
    )
    args = parser.parse_args()

    if args.retrieve_only:
        retrieve_artifacts(args.session, Path(args.local_out_dir))
        return

    hf_token: str | None = None
    hf_token_file = Path.home() / ".cache" / "huggingface" / "token"
    if hf_token_file.exists():
        hf_token = hf_token_file.read_text(encoding="utf-8").strip() or None

    if args.acquire_only:
        acquire_l4_session(
            session=args.session,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
        )
        return

    if args.detach:
        if not args.attach:
            acquire_l4_session(
                session=args.session,
                max_retries=args.max_retries,
                retry_delay=args.retry_delay,
            )
        restore_local_checkpoints(args.session, Path(args.local_out_dir))
        bootstrap_and_launch_training(
            session=args.session,
            repo_url=args.repo_url,
            mode=args.mode,
            arch=args.arch,
            preset=args.preset,
            steps_per_arch=args.steps_per_arch,
            gan_start_step=args.gan_start_step,
            batch_size=args.batch_size,
            auto_batch_size=args.auto_batch_size,
            save_every=args.save_every,
            val_every=args.val_every,
            max_clips_per_speaker=args.max_clips_per_speaker,
            use_ssl=args.use_ssl,
            logger_backend=args.logger,
            hf_token=hf_token,
        )
        return

    watch_forever(args, hf_token)


if __name__ == "__main__":
    main()
