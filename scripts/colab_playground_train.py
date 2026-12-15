#!/usr/bin/env python3
"""Colab Playground (`colab-playground ctl`) multi-GPU supervisor for voicepaw2.

Migrated from raw `colab` CLI to `colab-playground ctl` so all runtimes, burn rates,
cost guards, auto-stop timers, and live `ctl exec` outputs appear directly inside
the Colab Playground desktop app.

Supports running multiple accelerators simultaneously (default: **A100** + **L4**):
- Worker 1 (`voicepaw2-a100`, `--hardware A100`): trains `deltanet_meanflow`
- Worker 2 (`voicepaw2-l4`, `--hardware L4`): trains `rwkv7_resflow,convnext_snake_cfm`

Each worker independently:
1. Provisions its target hardware via `colab-playground ctl start --hardware <HW> --yes`.
2. Verifies allocated GPU via `ctl sessions` (and `nvidia-smi`), immediately running
   `ctl stop --yes` and retrying if Colab silently downgraded to T4.
3. Restores any local checkpoints & TensorBoard logs for its assigned architectures via
   `colab upload -s <session>` so interrupted runs resume seamlessly.
4. Launches `voicepaw2 prepare` + `voicepaw2 train --arch <arch> --auto-batch-size --resume`
   via `colab-playground ctl exec <session> --bash --yes` (visible live in the app!).
5. Periodically syncs checkpoints, TensorBoard logs, and validation `.wav` samples back
   to local disk, extends auto-stop via `ctl extend --yes` when due, and stops the VM
   via `ctl stop --yes` as soon as all its assigned architectures reach `steps_per_arch`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tarfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _ts() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(worker: str, msg: str) -> None:
    print(f"[{_ts()}] [{worker}] {msg}", flush=True)


def _discover_cp_bin(explicit: str | None = None) -> str:
    """Locate the running `colab-playground` executable."""
    if explicit and Path(explicit).exists():
        return explicit
    found = shutil.which("colab-playground")
    if found:
        return found
    # Inspect running colab-playground process executable on Linux
    proc_root = Path("/proc")
    if proc_root.exists():
        for p in proc_root.iterdir():
            if not p.name.isdigit():
                continue
            try:
                exe = (p / "exe").resolve()
                if exe.name == "colab-playground" and exe.exists():
                    return str(exe)
            except OSError:
                continue
    msg = "Could not locate `colab-playground` binary; pass --cp-bin explicitly."
    raise FileNotFoundError(msg)


def _run(
    cmd: list[str],
    *,
    input_text: str | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            input=input_text,
            text=True,
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        return subprocess.CompletedProcess(
            cmd,
            returncode=124,
            stdout=out,
            stderr=f"Command timed out after {timeout}s",
        )


def _ctl(cp_bin: str, *args: str, timeout: float = 90.0) -> dict[str, Any]:
    """Run `colab-playground ctl ...` and parse its single-line JSON response."""
    res = _run([cp_bin, "ctl", *args], timeout=timeout)
    raw = (res.stdout or "").strip()
    if raw:
        try:
            parsed = json.loads(raw.splitlines()[-1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {
        "ok": False,
        "error": {
            "code": f"rc_{res.returncode}",
            "message": (res.stderr or raw or "No JSON output")[:300],
        },
    }


_HELPER_EXEC_LOCK = threading.Lock()


def _extract_op(resp: dict[str, Any]) -> dict[str, Any]:
    data = resp.get("data")
    if isinstance(data, dict):
        op = data.get("operation")
        if isinstance(op, dict):
            return op
    return {}


def _extract_op_id(resp: dict[str, Any]) -> str | None:
    op = _extract_op(resp)
    if op.get("id"):
        return str(op["id"])
    data = resp.get("data")
    if isinstance(data, dict) and data.get("id"):
        return str(data["id"])
    return None


def _op_state(resp: dict[str, Any]) -> str:
    return str(_extract_op(resp).get("state") or "unknown")


def _op_output(resp: dict[str, Any]) -> str:
    return str(_extract_op(resp).get("output") or "")


def _wait_operation(cp_bin: str, op_id: str, wait_secs: int = 300) -> dict[str, Any]:
    return _ctl(cp_bin, "operation", op_id, "--wait", str(wait_secs), timeout=wait_secs + 45.0)


def _run_helper_exec(
    cp_bin: str,
    session_name: str,
    bash_code: str,
    wait_secs: int = 180,
) -> tuple[str, str]:
    """Run a short helper `ctl exec --bash` serialized under `_HELPER_EXEC_LOCK`.

    Colab Playground caps concurrent `ctl exec` operations at 4 (`RUNNING_CODE_LIMIT = 4`).
    Serializing short helper calls (GPU probe, checkpoint unpack, artifact pack) guarantees
    3 simultaneous training workers + 1 helper never hit the 4-op cap.
    """
    with _HELPER_EXEC_LOCK:
        resp = _ctl(
            cp_bin,
            "exec",
            session_name,
            "--bash",
            "--code",
            bash_code,
            "--yes",
            timeout=90.0,
        )
        op_id = _extract_op_id(resp)
        if not op_id:
            return "failed", json.dumps(resp.get("error") or resp)
        done = _wait_operation(cp_bin, op_id, wait_secs=wait_secs)
        return _op_state(done), _op_output(done)


def _probe_remote_gpu(cp_bin: str, session_name: str) -> tuple[str, int | None]:
    """Query actual GPU name & VRAM via `nvidia-smi` when `ctl sessions` reports `gpu=null`."""
    state, out = _run_helper_exec(
        cp_bin,
        session_name,
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1",
        wait_secs=60,
    )
    if state != "succeeded":
        return "UNKNOWN", None
    for line in out.splitlines():
        if "," in line:
            name_part, mem_part = line.split(",", 1)
            name = name_part.strip()
            try:
                mem = int(float(mem_part.strip()))
            except ValueError:
                mem = None
            if name:
                return name, mem
    return "UNKNOWN", None


def _is_wrong_gpu(hardware: str, gpu_name: str) -> bool:
    hw_upper = hardware.upper()
    gpu_upper = gpu_name.upper()
    return (
        "T4" in gpu_upper
        or "CPU" in gpu_upper
        or gpu_upper in {"", "NONE", "UNKNOWN"}
        or (hw_upper == "A100" and "A100" not in gpu_upper)
        or (hw_upper == "L4" and "L4" not in gpu_upper)
    )


def _find_runtime(cp_bin: str, session_name: str) -> dict[str, Any] | None:
    resp = _ctl(cp_bin, "sessions", timeout=45.0)
    if not resp.get("ok"):
        return None
    data = resp.get("data") or {}
    for rt in data.get("runtimes") or []:
        rt_id = rt.get("id") or {}
        if rt.get("label") == session_name or rt_id.get("name") == session_name:
            return rt
    return None


def _arch_is_done_locally(local_out_dir: Path, arch: str, target_steps: int) -> bool:
    """Check whether local saved checkpoint already reached `target_steps`."""
    state_p = local_out_dir / arch / "checkpoints" / "latest_state.pt"
    if not state_p.exists():
        return False
    try:
        import torch

        payload = torch.load(state_p, map_location="cpu", weights_only=False)
        return int(payload.get("step", 0)) >= target_steps
    except (ImportError, OSError, RuntimeError, ValueError):
        return False


def _stop_runtime(cp_bin: str, session_name: str, worker: str) -> None:
    resp = _ctl(cp_bin, "stop", session_name, "--yes", timeout=60.0)
    op_id = _extract_op_id(resp)
    if op_id:
        _wait_operation(cp_bin, op_id, wait_secs=90)
    else:
        _log(worker, f"stop({session_name}): {resp.get('error', {}).get('code', 'ok')}")


def _restore_arch_checkpoints(
    session_name: str,
    local_out_dir: Path,
    archs: list[str],
    worker: str,
    cp_bin: str,
) -> bool:
    """Upload existing local checkpoints & TensorBoard logs for this worker's architectures."""
    files_to_pack: list[Path] = []
    for arch in archs:
        arch_dir = local_out_dir / arch
        if not arch_dir.exists():
            continue
        for p in arch_dir.rglob("*"):
            if not p.is_file():
                continue
            parts = p.relative_to(local_out_dir).parts
            if "checkpoints" in parts or "tb" in parts:
                files_to_pack.append(p)

    if not files_to_pack:
        _log(worker, f"No existing local checkpoints for {archs}; starting fresh.")
        return False

    bundle = local_out_dir / f"_restore_{session_name}.tar"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    # Uncompressed tar is ~5x faster for already-dense float32 safetensors/.pt files
    with tarfile.open(bundle, "w") as tf:
        for p in files_to_pack:
            tf.add(p, arcname=str(p.relative_to(local_out_dir)))

    size_mb = bundle.stat().st_size / 1e6
    _log(worker, f"Uploading {len(files_to_pack)} checkpoint/TB files ({size_mb:.1f} MB)...")
    up = _run(
        ["colab", "upload", "-s", session_name, str(bundle), f"/content/{bundle.name}"],
        timeout=600.0,
    )
    bundle.unlink(missing_ok=True)
    if up.returncode != 0:
        _log(worker, f"Checkpoint upload failed (rc={up.returncode}): {up.stderr.strip()[:200]}")
        return False

    unpack_cmd = (
        f"mkdir -p /content/runs/voicepaw2 && "
        f"tar -xf /content/{bundle.name} -C /content/runs/voicepaw2 && "
        f"rm -f /content/{bundle.name} && echo RESTORED_OK"
    )
    state, out = _run_helper_exec(cp_bin, session_name, unpack_cmd, wait_secs=180)
    ok = state == "succeeded" and "RESTORED_OK" in out
    _log(worker, f"Remote checkpoint restore: {'OK' if ok else f'FAILED (state={state})'}")
    return ok


def _retrieve_arch_artifacts(
    session_name: str,
    local_out_dir: Path,
    archs: list[str],
    worker: str,
    cp_bin: str,
) -> bool:
    """Pack and download this worker's architecture checkpoints, TB logs, and samples."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    remote_tar = f"/content/artifacts_{session_name}.tar.gz"
    arch_args = " ".join(archs)
    pack_script = (
        f"cd /content/runs/voicepaw2 2>/dev/null || exit 0; "
        f'EXISTING=\'\'; for d in {arch_args}; do [ -d "$d" ] && EXISTING="$EXISTING $d"; done; '
        f'if [ -n "$EXISTING" ]; then '
        f"tar --exclude='*.tmp' -czf {remote_tar} $EXISTING && "
        f"echo PACKED_BYTES::$(stat -c%s {remote_tar}); "
        f"else echo PACKED_BYTES::0; fi"
    )
    state, out = _run_helper_exec(cp_bin, session_name, pack_script, wait_secs=240)
    if state != "succeeded":
        return False
    packed = 0
    for line in out.splitlines():
        if line.startswith("PACKED_BYTES::"):
            try:
                packed = int(line.split("PACKED_BYTES::", 1)[1].strip())
            except ValueError:
                packed = 0
    if packed <= 0:
        return False

    local_tar = local_out_dir / f"artifacts_{session_name}.tar.gz"
    dl = _run(["colab", "download", "-s", session_name, remote_tar, str(local_tar)], timeout=600.0)
    if dl.returncode != 0:
        _log(worker, f"Artifact download failed (rc={dl.returncode}): {dl.stderr.strip()[:200]}")
        return False

    subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(local_out_dir)], check=True)
    _log(worker, f"Retrieved {packed / 1e6:.2f} MB ({', '.join(archs)}) -> {local_out_dir}")
    return True


def _wait_start_operation(
    cp_bin: str,
    op_id: str,
    worker: str,
) -> tuple[str, dict[str, Any]]:
    """Wait for a `ctl start` operation until it leaves `running` state."""
    state = "running"
    op_obj: dict[str, Any] = {}
    while state == "running":
        op_res = _wait_operation(cp_bin, op_id, wait_secs=180)
        op_obj = _extract_op(op_res)
        state = str(op_obj.get("state") or "unknown")
        if state == "running":
            progress = op_obj.get("progress") or []
            last_ev = progress[-1] if progress else {}
            _log(worker, f"Start op {op_id} still running: {json.dumps(last_ev)[:180]}")
    return state, op_obj


def _acquire_runtime(
    *,
    cp_bin: str,
    hardware: str,
    session_name: str,
    worker: str,
    max_retries: int,
    retry_delay: float,
) -> bool:
    """Adopt an existing matching runtime or provision a new one via `ctl start`."""
    attempt = 0
    while max_retries <= 0 or attempt < max_retries:
        attempt += 1
        label = f"{attempt}/∞" if max_retries <= 0 else f"{attempt}/{max_retries}"

        rt = _find_runtime(cp_bin, session_name)
        if rt is not None:
            _log(worker, f"Found existing runtime '{session_name}'; verifying GPU to adopt...")
        else:
            _log(
                worker,
                f"Start attempt {label}: ctl start --hardware {hardware} --name {session_name}",
            )
            start_resp = _ctl(
                cp_bin,
                "start",
                "--hardware",
                hardware,
                "--name",
                session_name,
                "--yes",
                timeout=90.0,
            )
            if not start_resp.get("ok"):
                err = start_resp.get("error") or {}
                _log(worker, f"ctl start refused ({err.get('code')}): {err.get('message')}")
                wait = min(120.0, retry_delay * (1.0 + 0.15 * min(attempt, 10)))
                time.sleep(wait)
                continue

            op_id = _extract_op_id(start_resp)
            if op_id:
                state, op_obj = _wait_start_operation(cp_bin, op_id, worker)
                if state != "succeeded":
                    _log(
                        worker,
                        f"Start operation {op_id} ended with state={state}: "
                        f"{json.dumps(op_obj.get('error') or op_obj.get('outcome') or {})[:240]}",
                    )
                    _stop_runtime(cp_bin, session_name, worker)
                    wait = min(120.0, retry_delay * (1.0 + 0.15 * min(attempt, 10)))
                    time.sleep(wait)
                    continue
            rt = _find_runtime(cp_bin, session_name)

        gpu_name = str((rt or {}).get("gpu") or "")
        vram = (rt or {}).get("vram_mib")
        if rt is not None and (not gpu_name or gpu_name == "None"):
            probed_gpu, probed_vram = _probe_remote_gpu(cp_bin, session_name)
            if probed_gpu != "UNKNOWN":
                gpu_name = probed_gpu
                vram = probed_vram
            else:
                gpu_name = str(rt.get("hardware") or rt.get("accelerator") or "UNKNOWN")

        _log(
            worker,
            f"Allocated runtime: gpu={gpu_name} vram_mib={vram} region={(rt or {}).get('region')}",
        )

        if rt is None or _is_wrong_gpu(hardware, gpu_name):
            _log(
                worker,
                f"Silent downgrade or missing runtime (got '{gpu_name}' instead of {hardware})! "
                "Stopping immediately and retrying...",
            )
            _stop_runtime(cp_bin, session_name, worker)
            wait = min(120.0, retry_delay * (1.0 + 0.15 * min(attempt, 10)))
            time.sleep(wait)
            continue

        return True

    return False


def _remote_has_live_voicepaw2(cp_bin: str, session_name: str) -> bool:
    """Return True if a ``voicepaw2`` prepare/cache/train process is already running on the VM."""
    state, out = _run_helper_exec(
        cp_bin,
        session_name,
        "pgrep -af 'voicepaw2 (prepare|cache|train)' >/dev/null 2>&1 && echo VP2_LIVE || echo VP2_IDLE",
        wait_secs=45,
    )
    return state == "succeeded" and "VP2_LIVE" in out


def _monitor_existing_remote(
    *,
    cp_bin: str,
    session_name: str,
    worker: str,
    poll_interval: float,
) -> None:
    """Supervise an already-running remote ``voicepaw2`` process without spawning a duplicate."""
    tick = 0
    missing_rt_streak = 0
    idle_streak = 0
    while True:
        tick += 1
        time.sleep(poll_interval)
        rt = _find_runtime(cp_bin, session_name)
        if rt is None:
            missing_rt_streak += 1
            _log(worker, f"Adopted tick #{tick} | runtime missing ({missing_rt_streak}/4)")
            if missing_rt_streak >= 4:
                return
            continue
        missing_rt_streak = 0

        if tick % 5 == 0:
            ext_resp = _ctl(cp_bin, "extend", session_name, "--yes", timeout=45.0)
            if ext_resp.get("ok"):
                _log(worker, f"Extended auto-stop for {session_name}!")

        state, out = _run_helper_exec(
            cp_bin,
            session_name,
            (
                "if pgrep -af 'voicepaw2 (prepare|cache|train)' >/dev/null 2>&1; then "
                "echo VP2_LIVE; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true; "
                "else echo VP2_IDLE; fi"
            ),
            wait_secs=45,
        )
        if state != "succeeded":
            _log(worker, f"Adopted tick #{tick} | probe transient state={state}; continuing")
            continue
        if "VP2_LIVE" in out:
            idle_streak = 0
            gpu_line = " | ".join(
                line.strip()
                for line in out.splitlines()
                if line.strip() and line.strip() != "VP2_LIVE"
            )
            _log(worker, f"Adopted tick #{tick} | live voicepaw2 process | {gpu_line}")
        else:
            idle_streak += 1
            _log(worker, f"Adopted tick #{tick} | no live voicepaw2 process ({idle_streak}/2)")
            if idle_streak >= 2:
                return


def _run_worker(
    *,
    cp_bin: str,
    hardware: str,
    session_name: str,
    archs: list[str],
    args: argparse.Namespace,
    hf_token: str | None,
) -> None:
    """Self-healing infinite supervision loop for one GPU worker (`A100`, `G4`, etc.)."""
    worker = f"{hardware}:{session_name}"
    local_out_dir = Path(args.local_out_dir)
    cycle = 0

    while args.max_restarts <= 0 or cycle < args.max_restarts:
        remaining = [
            a for a in archs if not _arch_is_done_locally(local_out_dir, a, args.steps_per_arch)
        ]
        if not remaining:
            _log(
                worker,
                f"All assigned architectures {archs} reached {args.steps_per_arch} steps! Done.",
            )
            return

        cycle += 1
        _log(worker, f"=== Cycle #{cycle} | target={hardware} | remaining={remaining} ===")

        # 1) Adopt an already-running matching runtime, or provision via `ctl start`
        if not _acquire_runtime(
            cp_bin=cp_bin,
            hardware=hardware,
            session_name=session_name,
            worker=worker,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
        ):
            _log(worker, f"Exhausted max_retries={args.max_retries} acquiring {hardware}.")
            return

        # 2) If we adopted a VM where `voicepaw2` is ALREADY running, monitor it (never duplicate!)
        if _remote_has_live_voicepaw2(cp_bin, session_name):
            _log(
                worker,
                f"Existing voicepaw2 process already running on '{session_name}'; "
                "monitoring instead of spawning a duplicate!",
            )
            _monitor_existing_remote(
                cp_bin=cp_bin,
                session_name=session_name,
                worker=worker,
                poll_interval=args.poll_interval,
            )
            continue

        # 3) Restore local checkpoints only if HF Hub sync is disabled
        if not args.hf_repo:
            _restore_arch_checkpoints(session_name, local_out_dir, remaining, worker, cp_bin)

        # 4) Build bash training script with strict flock single-instance guard
        hf_subdir_flag = f"--hf-subdir {args.hf_subdir} " if args.hf_subdir else ""
        content_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.content_model).strip("_")
        hf_cache_key = f"{args.preset}__{content_slug}__{args.f0_backend}"
        hf_cache_repo = (args.hf_cache_repo or "").strip()
        hf_cache_flags = (
            f"--hf-cache-repo {hf_cache_repo} --hf-cache-key {hf_cache_key} "
            if hf_cache_repo
            else ""
        )
        hf_flags = (
            f"--hf-repo {args.hf_repo} {hf_subdir_flag}"
            f"{'--hf-private' if args.hf_private else '--no-hf-private'} "
            if args.hf_repo
            else ""
        )
        train_lines = [
            f"echo '[remote:{worker}] === Training {arch} ==='\n"
            f"voicepaw2 train --data-dir /content/data/genshin_ja "
            f"--output-dir /content/runs/voicepaw2 "
            f"--arch {arch} "
            f"--content-model {args.content_model} "
            f"--f0-backend {args.f0_backend} "
            f"--max-steps {args.steps_per_arch} "
            f"--segment-frames {args.segment_frames} "
            f"--batch-size {args.batch_size} "
            f"{'--auto-batch-size' if args.auto_batch_size else '--no-auto-batch-size'} "
            f"--max-batch-size {args.max_batch_size} "
            f"{'--compile-model' if args.compile_model else '--no-compile-model'} "
            f"--optimizer {args.optimizer} "
            f"--save-every {args.save_every} "
            f"--val-every {args.val_every} "
            f"--mixed-precision bf16 "
            f"--ram-cache {args.ram_cache} "
            f"--logger {args.logger} "
            f"--resume "
            f"{hf_cache_flags}"
            f"{hf_flags}"
            for arch in remaining
        ]
        train_block = "\n".join(train_lines)
        mlflow_extra = "mlflow" if args.logger in {"mlflow", "both"} else ""
        extra_pkgs = " ".join(p for p in ["transformers", "'swift-f0[audio]'", mlflow_extra] if p)

        hf_pull_step = (
            f"if [ ! -f /content/data/genshin_ja/manifest.json ]; then\n"
            f'  echo "[remote:{worker}] Checking HF Hub for cached features '
            f'({hf_cache_repo}/{hf_cache_key})..."\n'
            f"  voicepaw2 cache --data-dir /content/data/genshin_ja "
            f"--content-model {args.content_model} --f0-backend {args.f0_backend} "
            f"{hf_cache_flags} || true\n"
            f"fi\n"
            if hf_cache_repo
            else ""
        )

        remote_bash = f"""#!/usr/bin/env bash
set -euo pipefail
exec 9>/tmp/voicepaw2_worker.lock
if ! flock -n 9; then
  echo "ALREADY_RUNNING::{session_name}"
  exit 0
fi
export PYTHONUNBUFFERED=1
if [ -n "{hf_token or ""}" ]; then
  export HF_TOKEN="{hf_token or ""}"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q --upgrade pip uv
uv pip install --system --quiet --reinstall 'git+{args.repo_url}' {extra_pkgs}
mkdir -p /content/runs/voicepaw2
{hf_pull_step}if [ ! -f /content/data/genshin_ja/manifest.json ]; then
  echo "[remote:{worker}] Preparing curated Genshin Japanese dataset (preset={args.preset})..."
  voicepaw2 prepare --output-dir /content/data/genshin_ja --preset {args.preset} --max-clips-per-speaker {args.max_clips_per_speaker} --cleanup-zips
fi
echo "[remote:{worker}] Ensuring BigVGAN-v2 mel + {args.content_model} + {args.f0_backend} feature cache..."
voicepaw2 cache --data-dir /content/data/genshin_ja --content-model {args.content_model} --f0-backend {args.f0_backend} {hf_cache_flags}
{train_block}
echo "WORKER_DONE::{session_name}"
"""

        _log(worker, f"Launching training via ctl exec ({remaining})...")
        exec_resp = _ctl(
            cp_bin, "exec", session_name, "--bash", "--code", remote_bash, "--yes", timeout=90.0
        )
        exec_op_id = _extract_op_id(exec_resp)
        if not exec_op_id:
            _log(worker, f"ctl exec failed to start: {exec_resp}")
            _stop_runtime(cp_bin, session_name, worker)
            time.sleep(args.retry_delay)
            continue

        # 5) Monitor operation with transient-blip tolerance & auto-extend
        tick = 0
        missing_rt_streak = 0
        worker_succeeded = False
        while True:
            tick += 1
            op_res = _wait_operation(cp_bin, exec_op_id, wait_secs=int(args.poll_interval))
            if not op_res.get("ok") and (op_res.get("error") or {}).get("code") == "not_running":
                _log(worker, "Colab Playground not running; waiting 30s without stopping VM...")
                time.sleep(30.0)
                continue
            op_obj = _extract_op(op_res)
            status = str(op_obj.get("state") or "unknown")
            exit_code = op_obj.get("exit_code")
            full_output = str(op_obj.get("output") or "")
            output_tail = "\n".join(full_output.splitlines()[-12:])

            rt = _find_runtime(cp_bin, session_name)
            if rt is None:
                missing_rt_streak += 1
            else:
                missing_rt_streak = 0

            rt_gpu = (rt.get("gpu") or rt.get("hardware") or rt.get("accelerator")) if rt else None
            gpu_desc = (
                f"{rt_gpu} ({rt.get('vram_mib')} MiB)" if rt else f"MISSING({missing_rt_streak}/4)"
            )
            _log(worker, f"Tick #{tick} | exec={status} | runtime={gpu_desc}")
            if output_tail:
                print(f"--- [{worker}] remote output ---\n{output_tail}", flush=True)

            # Auto-extend runtime if Colab Playground says extension is due
            if rt is not None and tick % 5 == 0:
                ext_resp = _ctl(cp_bin, "extend", session_name, "--yes", timeout=45.0)
                if ext_resp.get("ok"):
                    _log(worker, f"Extended auto-stop for {session_name}!")

            # Periodically sync checkpoints locally only when HF Hub sync is disabled
            if (
                not args.hf_repo
                and rt is not None
                and (tick % args.retrieve_every == 0 or status != "running")
            ):
                _retrieve_arch_artifacts(session_name, local_out_dir, remaining, worker, cp_bin)

            if status == "succeeded" and f"WORKER_DONE::{session_name}" in full_output:
                worker_succeeded = True
                break
            if status == "succeeded" and f"ALREADY_RUNNING::{session_name}" in full_output:
                _log(worker, "Lock held by existing voicepaw2 process; switching to monitor mode.")
                _monitor_existing_remote(
                    cp_bin=cp_bin,
                    session_name=session_name,
                    worker=worker,
                    poll_interval=args.poll_interval,
                )
                break
            if (
                status == "failed"
                and exit_code is None
                and rt is not None
                and _remote_has_live_voicepaw2(cp_bin, session_name)
            ):
                # Colab Playground lost poll connection, but the detached process is still alive!
                _log(
                    worker,
                    "Exec poller dropped (exit_code=None), but remote voicepaw2 is still "
                    "alive! Monitoring existing process instead of duplicating.",
                )
                _monitor_existing_remote(
                    cp_bin=cp_bin,
                    session_name=session_name,
                    worker=worker,
                    poll_interval=args.poll_interval,
                )
                break
            if status in {"failed", "cancelled", "succeeded"} or missing_rt_streak >= 4:
                _log(
                    worker,
                    f"Exec ended (state={status}, exit_code={exit_code}, "
                    f"missing_rt_streak={missing_rt_streak}).",
                )
                break

        # Stop runtime cleanly (either finished or broken)
        _stop_runtime(cp_bin, session_name, worker)
        if worker_succeeded:
            _log(worker, f"Completed {remaining} cleanly and stopped {session_name}!")
            return

        cooldown = min(90.0, args.retry_delay * (1.0 + 0.1 * min(cycle, 10)))
        _log(
            worker,
            f"Restarting worker {worker} in {cooldown:.1f}s (resuming from saved checkpoints)...",
        )
        time.sleep(cooldown)


def _parse_workers(spec: str) -> list[tuple[str, str, list[str]]]:
    """Parse `--workers` spec like `A100:voicepaw2-a100:harmonic_instrument,dual_formant;G4:voicepaw2-g4:flow_instrument`."""
    workers: list[tuple[str, str, list[str]]] = []
    for raw_entry in spec.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) != 3:
            msg = f"Invalid worker spec '{entry}'. Expected HW:SESSION:ARCH1,ARCH2"
            raise ValueError(msg)
        hw, sess, arch_str = parts
        archs = [a.strip() for a in arch_str.split(",") if a.strip()]
        workers.append((hw.strip().upper(), sess.strip(), archs))
    return workers


def main() -> None:
    """CLI entrypoint for simultaneous multi-GPU Colab Playground training."""
    parser = argparse.ArgumentParser(
        description="Run voicepaw2 training across simultaneous Colab Playground GPUs (A100 + L4)."
    )
    parser.add_argument("--cp-bin", default=None, help="Path to colab-playground binary")
    parser.add_argument(
        "--workers",
        default=(
            "A100:voicepaw2-a100:zipformer_mhc;L4:voicepaw2-l4:deltaproduct_mhc,rwkv7_convnext_snake"
        ),
        help="Semicolon-separated HW:SESSION:ARCH1,ARCH2 worker specs.",
    )
    parser.add_argument("--repo-url", default="https://github.com/34j/voicepaw2.git")
    parser.add_argument(
        "--preset", choices=["compact", "balanced", "full_anime"], default="balanced"
    )
    parser.add_argument("--steps-per-arch", type=int, default=50_000)
    parser.add_argument("--segment-frames", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batch-size", type=int, default=256)
    parser.add_argument(
        "--compile-model",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--optimizer", choices=["normuon", "muon", "adamw"], default="normuon")
    parser.add_argument(
        "--content-model",
        default="prj-beatrice/japanese-hubert-base-phoneme-ctc-v4",
        help="Permissive Hugging Face speech content encoder (default: Apache-2.0 Japanese HuBERT CTC).",
    )
    parser.add_argument("--f0-backend", choices=["swiftf0", "yin"], default="swiftf0")
    parser.add_argument(
        "--auto-batch-size",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--val-every", type=int, default=2000)
    parser.add_argument("--max-clips-per-speaker", type=int, default=900)
    parser.add_argument(
        "--logger", choices=["tensorboard", "mlflow", "both"], default="tensorboard"
    )
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--max-restarts", type=int, default=0)
    parser.add_argument("--retry-delay", type=float, default=20.0)
    parser.add_argument("--poll-interval", type=float, default=120.0)
    parser.add_argument("--retrieve-every", type=int, default=3)
    parser.add_argument(
        "--hf-repo",
        default="437aewuh/voicepaw2-checkpoints",
        help="HF Hub model repo for autonomous remote checkpoint save/resume (PC-off safe).",
    )
    parser.add_argument(
        "--hf-subdir",
        default=None,
        help="Optional HF Hub subfolder prefix (e.g. shootout_v3) to isolate experiment runs.",
    )
    parser.add_argument(
        "--hf-cache-repo",
        default="437aewuh/voicepaw2-cache",
        help="Private HF Hub dataset repo for reusable HuBERT+SwiftF0 feature cache shards.",
    )
    parser.add_argument(
        "--ram-cache",
        choices=["auto", "on", "off"],
        default="auto",
        help="Preload cached fp16 features into RAM (default: auto when free RAM >= 2.2x cache).",
    )
    parser.add_argument(
        "--hf-private",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--local-out-dir", default="/home/z/voicepaw2/colab_runs/voicepaw2")
    args = parser.parse_args()

    cp_bin = _discover_cp_bin(args.cp_bin)
    _log("main", f"Using colab-playground binary: {cp_bin}")

    while True:
        status = _ctl(cp_bin, "status")
        if status.get("ok"):
            break
        err = status.get("error") or {}
        if err.get("code") == "not_running":
            _log("main", "Colab Playground not running; starting colab-playground.service...")
            _run(["systemctl", "--user", "start", "colab-playground.service"], timeout=15.0)
        _log("main", f"Waiting for Colab Playground app ({err.get('code')}): {err.get('message')}")
        time.sleep(10.0)
    _log("main", f"Connected to Colab Playground v{(status.get('data') or {}).get('version')}")

    hf_token: str | None = None
    hf_token_file = Path.home() / ".cache" / "huggingface" / "token"
    if hf_token_file.exists():
        hf_token = hf_token_file.read_text(encoding="utf-8").strip() or None

    workers = _parse_workers(args.workers)
    threads: list[threading.Thread] = []
    for hw, sess, archs in workers:
        t = threading.Thread(
            target=_run_worker,
            kwargs={
                "cp_bin": cp_bin,
                "hardware": hw,
                "session_name": sess,
                "archs": archs,
                "args": args,
                "hf_token": hf_token,
            },
            name=f"worker-{hw}",
            daemon=False,
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    # Write DONE marker once all workers finish all assigned architectures
    out_dir = Path(args.local_out_dir)
    if all(
        _arch_is_done_locally(out_dir, a, args.steps_per_arch)
        for _, _, archs in workers
        for a in archs
    ):
        (out_dir / "DONE").write_text("ALL_WORKERS_DONE\n", encoding="utf-8")
        _log("main", "ALL ARCHITECTURES COMPLETED! Wrote DONE marker.")


if __name__ == "__main__":
    main()
