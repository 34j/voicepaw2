#!/usr/bin/env python3
"""Automated Google Colab L4 provisioner, T4-kill-retry loop, trainer, and artifact retriever.

Features:
- Provisions a Colab VM requesting ``--gpu L4`` via ``colab`` CLI.
- Immediately queries ``nvidia-smi`` inside the allocated session.
- If Colab silently downgrades to T4 (or anything other than L4), immediately runs
  ``colab stop`` to avoid burning compute units on the wrong GPU, sleeps with backoff,
  and retries until a genuine NVIDIA L4 is acquired!
- Installs ``voicepaw2`` directly from GitHub, downloads curated Genshin Japanese speaker
  archives, launches training (single architecture or 3-architecture Arena) detached on the VM,
  and periodically retrieves checkpoints (`.safetensors`), TensorBoard logs, and validation
  male->cute-anime `.wav` samples back to local disk.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def _run(
    cmd: list[str], *, input_text: str | None = None, check: bool = False
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=True,
        check=check,
    )


def _colab_exec_python(
    session: str, code: str, timeout: float = 120.0
) -> subprocess.CompletedProcess[str]:
    return _run(
        ["colab", "exec", "-s", session, "--timeout", str(timeout)],
        input_text=code,
    )


def _detect_gpu(session: str) -> str:
    code = (
        "import subprocess\n"
        "out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], "
        "capture_output=True, text=True)\n"
        "print('GPU_INFO::' + out.stdout.strip())\n"
    )
    res = _colab_exec_python(session, code, timeout=60.0)
    for line in res.stdout.splitlines():
        if line.startswith("GPU_INFO::"):
            return line.split("GPU_INFO::", 1)[1].strip()
    return f"UNKNOWN (rc={res.returncode}, stderr={res.stderr.strip()[:200]})"


def acquire_l4_session(
    session: str,
    max_retries: int = 40,
    retry_delay: float = 20.0,
    target_gpu_substr: str = "L4",
) -> str:
    """Repeatedly provision Colab until an actual NVIDIA L4 is attached (killing silent T4s)."""
    for attempt in range(1, max_retries + 1):
        print(
            f"[colab-l4] Attempt {attempt}/{max_retries}: requesting --gpu L4 for session '{session}'..."
        )
        # Ensure no stale session with same name lingers
        _run(["colab", "stop", "-s", session])

        create_res = _run(["colab", "new", "-s", session, "--gpu", "L4"])
        if create_res.returncode != 0:
            print(
                f"[colab-l4] colab new failed (rc={create_res.returncode}): "
                f"{create_res.stderr.strip() or create_res.stdout.strip()}"
            )
            time.sleep(retry_delay)
            continue

        gpu_info = _detect_gpu(session)
        print(f"[colab-l4] Allocated GPU: {gpu_info}")

        if target_gpu_substr.upper() in gpu_info.upper():
            print(f"[colab-l4] Verified genuine {target_gpu_substr} GPU on session '{session}'!")
            return gpu_info

        print(
            f"[colab-l4] Colab silently assigned '{gpu_info}' instead of {target_gpu_substr}! "
            "Killing session immediately and retrying..."
        )
        _run(["colab", "stop", "-s", session])
        wait = min(120.0, retry_delay * (1.0 + 0.15 * min(attempt, 10)))
        print(f"[colab-l4] Waiting {wait:.1f}s before next attempt...")
        time.sleep(wait)

    msg = f"Failed to acquire a genuine {target_gpu_substr} GPU after {max_retries} attempts."
    raise RuntimeError(msg)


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
    max_clips_per_speaker: int,
    use_ssl: bool,
    logger_backend: str,
    hf_token: str | None,
) -> None:
    """Install voicepaw2, prepare curated Genshin Japanese data, and launch detached training."""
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
            f"--mixed-precision bf16 "
            f"--logger {logger_backend} "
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
            f"--mixed-precision bf16 "
            f"--logger {logger_backend} "
            f"{'--use-ssl' if use_ssl else '--no-use-ssl'}"
        )

    setup_code = f"""
import os, subprocess, sys
from pathlib import Path

hf_tok = {hf_token!r}
if hf_tok:
    os.environ["HF_TOKEN"] = hf_tok

def sh(cmd):
    print(">>>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("nvidia-smi")
sh("pip install -q --upgrade pip uv")
sh("uv pip install --system --quiet 'git+{repo_url}' {extra_pkgs}")
sh("voicepaw2 --help | head -n 20")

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

run_dir = Path("/content/runs/voicepaw2")
run_dir.mkdir(parents=True, exist_ok=True)
log_f = open(run_dir / "train.log", "w")
proc = subprocess.Popen(
    ["bash", "/content/run_voicepaw2.sh"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
(run_dir / "train.pid").write_text(str(proc.pid))
print(f"LAUNCHED_PID::{{proc.pid}}", flush=True)
"""
    print("[colab-l4] Bootstrapping environment and launching remote training...")
    res = _colab_exec_python(session, setup_code, timeout=600.0)
    print(res.stdout)
    if res.returncode != 0 or "LAUNCHED_PID::" not in res.stdout:
        print(res.stderr, file=sys.stderr)
        msg = f"Bootstrap failed on session '{session}' (rc={res.returncode})"
        raise RuntimeError(msg)


def retrieve_artifacts(session: str, local_out_dir: Path) -> bool:
    """Pack checkpoints, samples, and TensorBoard logs on VM and pull to local disk."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    pack_code = """
import os, tarfile
from pathlib import Path

root = Path("/content/runs/voicepaw2")
archive = Path("/content/voicepaw2_artifacts.tar.gz")
if root.exists():
    with tarfile.open(archive, "w:gz") as tf:
        for p in root.rglob("*"):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(root)))
    print(f"PACKED_BYTES::{archive.stat().st_size}")
else:
    print("PACKED_BYTES::0")
"""
    res = _colab_exec_python(session, pack_code, timeout=180.0)
    packed_bytes = 0
    for line in res.stdout.splitlines():
        if line.startswith("PACKED_BYTES::"):
            packed_bytes = int(line.split("PACKED_BYTES::", 1)[1].strip())
    if packed_bytes <= 0:
        return False

    local_tar = local_out_dir / "voicepaw2_artifacts.tar.gz"
    dl = _run([
        "colab",
        "download",
        "-s",
        session,
        "/content/voicepaw2_artifacts.tar.gz",
        str(local_tar),
    ])
    if dl.returncode != 0:
        print(f"[colab-l4] Warning: artifact download failed: {dl.stderr.strip()}")
        return False

    subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(local_out_dir)], check=True)
    print(f"[colab-l4] Retrieved {packed_bytes / 1e6:.2f} MB of artifacts into {local_out_dir}")
    return True


def poll_and_retrieve(
    session: str,
    local_out_dir: Path,
    poll_interval: float = 120.0,
    retrieve_every: int = 5,
    stop_when_done: bool = True,
) -> None:
    """Monitor detached training, stream log tails, and retrieve checkpoints periodically."""
    status_code = """
import os, subprocess
from pathlib import Path

pid_p = Path("/content/runs/voicepaw2/train.pid")
done_p = Path("/content/runs/voicepaw2/DONE")
log_p = Path("/content/runs/voicepaw2/train.log")

alive = False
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
    tail = "\\n".join(lines[-20:])

print("STATUS_JSON::" + __import__("json").dumps({
    "alive": alive,
    "done": done_p.exists(),
    "gpu": gpu,
    "tail": tail,
}))
"""
    tick = 0
    while True:
        tick += 1
        res = _colab_exec_python(session, status_code, timeout=60.0)
        info: dict[str, object] | None = None
        for line in res.stdout.splitlines():
            if line.startswith("STATUS_JSON::"):
                info = json.loads(line.split("STATUS_JSON::", 1)[1])
                break

        if info is None:
            print(
                f"[colab-l4] Poll #{tick}: failed to read status (rc={res.returncode}); session may have disconnected."
            )
            break

        print(
            f"\n[colab-l4] Poll #{tick} | alive={info['alive']} | done={info['done']} | GPU: {info['gpu']}"
        )
        tail = str(info.get("tail", ""))
        if tail:
            print("--- remote train.log (last 20 lines) ---")
            print(tail)

        if tick % retrieve_every == 0 or bool(info["done"]) or not bool(info["alive"]):
            retrieve_artifacts(session, local_out_dir)

        if bool(info["done"]) or not bool(info["alive"]):
            print(
                f"[colab-l4] Remote process finished (done={info['done']}, alive={info['alive']})."
            )
            break

        time.sleep(poll_interval)

    if stop_when_done:
        print(f"[colab-l4] Releasing Colab session '{session}' to save compute units...")
        _run(["colab", "stop", "-s", session])


def main() -> None:
    """CLI entrypoint for automated Colab L4 training and retrieval."""
    parser = argparse.ArgumentParser(description="Automated Colab L4 trainer with T4-kill-retry.")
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
    parser.add_argument("--max-clips-per-speaker", type=int, default=1000)
    parser.add_argument("--use-ssl", action="store_true")
    parser.add_argument(
        "--logger", choices=["tensorboard", "mlflow", "both"], default="tensorboard"
    )
    parser.add_argument("--max-retries", type=int, default=40)
    parser.add_argument("--retry-delay", type=float, default=20.0)
    parser.add_argument("--poll-interval", type=float, default=120.0)
    parser.add_argument("--retrieve-every", type=int, default=5)
    parser.add_argument("--local-out-dir", default="colab_runs/voicepaw2")
    parser.add_argument(
        "--acquire-only", action="store_true", help="Only acquire L4 and verify GPU"
    )
    parser.add_argument(
        "--attach", action="store_true", help="Attach to an existing verified L4 session"
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Pull latest checkpoints, TensorBoard logs, and samples from an existing session",
    )
    parser.add_argument(
        "--detach", action="store_true", help="Launch training on L4 and exit without polling"
    )
    parser.add_argument(
        "--no-stop", action="store_true", help="Keep Colab session alive after completion"
    )
    args = parser.parse_args()

    if args.retrieve_only:
        retrieve_artifacts(args.session, Path(args.local_out_dir))
        return

    # Read local HF token if present so Colab downloads fast without rate limits
    hf_token: str | None = None
    hf_token_file = Path.home() / ".cache" / "huggingface" / "token"
    if hf_token_file.exists():
        hf_token = hf_token_file.read_text(encoding="utf-8").strip() or None

    if not args.attach:
        acquire_l4_session(
            session=args.session,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
        )
    if args.acquire_only:
        return

    bootstrap_and_launch_training(
        session=args.session,
        repo_url=args.repo_url,
        mode=args.mode,
        arch=args.arch,
        preset=args.preset,
        steps_per_arch=args.steps_per_arch,
        gan_start_step=args.gan_start_step,
        batch_size=args.batch_size,
        max_clips_per_speaker=args.max_clips_per_speaker,
        use_ssl=args.use_ssl,
        logger_backend=args.logger,
        hf_token=hf_token,
    )

    if args.detach:
        print(
            f'[colab-l4] Detached! Check logs with: colab exec -s {args.session} <<< "!tail -n 30 /content/runs/voicepaw2/train.log"'
        )
        return

    poll_and_retrieve(
        session=args.session,
        local_out_dir=Path(args.local_out_dir),
        poll_interval=args.poll_interval,
        retrieve_every=args.retrieve_every,
        stop_when_done=not args.no_stop,
    )


if __name__ == "__main__":
    main()
