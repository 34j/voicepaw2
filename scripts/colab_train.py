#!/usr/bin/env python3
"""Detached, crash-proof, zero-idle Colab Playground (`colab-playground ctl`) supervisor.

Runs all allocations, GPU waits, cost guards, and exec operations directly through
``colab-playground ctl`` so every waiting/starting/active runtime appears live in the
Colab Playground desktop app, while preserving full resilience:

1. **Detached `nohup` execution inside Colab**: Remote worker runs in its own session
   (``start_new_session=True``) writing ``/content/worker.log`` + ``/content/worker.pid``.
   A transient poll/WebSocket blip NEVER kills a healthy running Colab VM!
2. **Strict GPU verification & T4 kill+retry**: Every allocated VM is probed via
   ``nvidia-smi``; silent T4 downgrades are stopped via ``ctl stop --yes`` and retried.
3. **Incremental resumable public HF feature caching**: Every 2,500-clip shard (~2.5 min)
   uploads to ``437aewuh/voicepaw2-cache`` as soon as it completes. Preemption loses at
   most 1 shard, never restarting from 0%.
4. **Zero-duplicate cache seeding**: Secondary GPU (A100) waits locally at ``0 CU`` until
   primary GPU (L4) publishes ``READY.json`` to ``437aewuh/voicepaw2-cache``.
5. **Zero-idle remote self-unassign (PC-off safe!)**: On clean completion, the remote VM
   flushes final checkpoints/samples to HF Hub and calls ``google.colab.runtime.unassign()``
   itself so CUs stop billing immediately even when your PC is powered off.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

_HELPER_EXEC_LOCK = threading.Lock()


def _ts() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(worker: str, msg: str) -> None:
    print(f"[{_ts()}] [{worker}] {msg}", flush=True)


def _discover_cp_bin(explicit: str | None = None) -> str:
    if explicit and Path(explicit).exists():
        return explicit
    for cand in (
        shutil.which("colab-playground"),
        str(Path.home() / ".nix-profile/bin/colab-playground"),
        "/etc/profiles/per-user/z/bin/colab-playground",
        "/run/current-system/sw/bin/colab-playground",
    ):
        if cand and Path(cand).exists():
            return cand
    msg = "Could not locate `colab-playground` binary; install via Home Manager or pass --cp-bin."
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


def _wait_operation(cp_bin: str, op_id: str, wait_secs: int = 180) -> dict[str, Any]:
    return _ctl(cp_bin, "operation", op_id, "--wait", str(wait_secs), timeout=wait_secs + 45.0)


def _ctl_exec_python(
    cp_bin: str,
    runtime_ref: str,
    py_code: str,
    *,
    wait_secs: int = 60,
) -> tuple[str, str]:
    """Run a short Python snippet on ``runtime_ref`` via ``colab-playground ctl exec --file``."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", prefix="vp2_cp_", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(py_code)
        tmp_path = Path(tf.name)
    try:
        with _HELPER_EXEC_LOCK:
            resp = _ctl(
                cp_bin,
                "exec",
                runtime_ref,
                "--file",
                str(tmp_path),
                "--yes",
                timeout=60.0,
            )
            op_id = _extract_op_id(resp)
            if not op_id:
                return "failed", json.dumps(resp.get("error") or resp)
            done = _wait_operation(cp_bin, op_id, wait_secs=wait_secs)
            return _op_state(done), _op_output(done)
    finally:
        tmp_path.unlink(missing_ok=True)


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


def _is_wrong_gpu(hardware: str, gpu_name: str) -> bool:
    hw_u = hardware.upper()
    gpu_u = gpu_name.upper()
    return (
        "T4" in gpu_u
        or "CPU" in gpu_u
        or gpu_u in {"", "NONE", "UNKNOWN"}
        or (hw_u == "A100" and "A100" not in gpu_u)
        or (hw_u == "L4" and "L4" not in gpu_u)
    )


def _parse_gpu_probe(out: str) -> tuple[str, int | None] | None:
    for line in out.splitlines():
        if "GPU_PROBE:" not in line:
            continue
        payload = line.split("GPU_PROBE:", 1)[1].strip()
        if "," not in payload:
            continue
        name, mem_s = payload.split(",", 1)
        try:
            return name.strip(), int(float(mem_s.strip()))
        except ValueError:
            return name.strip(), None
    return None


def _probe_remote_gpu(cp_bin: str, session_name: str) -> tuple[str, int | None]:
    code = (
        "import subprocess\n"
        "out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', "
        "'--format=csv,noheader,nounits'], text=True).strip().splitlines()[0]\n"
        "print('GPU_PROBE:' + out)\n"
    )
    for attempt in range(3):
        state, out = _ctl_exec_python(cp_bin, session_name, code, wait_secs=45)
        if state == "succeeded":
            parsed = _parse_gpu_probe(out)
            if parsed is not None:
                return parsed
        if attempt < 2:
            time.sleep(6.0)
    return "UNKNOWN", None


def _stop_session(cp_bin: str, session_name: str, worker: str) -> None:
    resp = _ctl(cp_bin, "stop", session_name, "--yes", timeout=60.0)
    op_id = _extract_op_id(resp)
    if op_id:
        _wait_operation(cp_bin, op_id, wait_secs=90)
        _log(worker, f"Stopped Colab Playground runtime '{session_name}'.")
    else:
        _log(worker, f"stop('{session_name}'): {resp.get('error', {}).get('code', 'ok')}")


def _hf_cache_ready(repo_id: str, cache_key: str, token: str | None) -> bool:
    if not repo_id:
        return False
    try:
        files = HfApi(token=token).list_repo_files(repo_id=repo_id, repo_type="dataset")
    except (HfHubHTTPError, OSError):
        return False
    else:
        return f"{cache_key}/READY.json" in files


def _arch_step_on_hf(repo_id: str, arch_path: str, token: str | None) -> int:
    if not repo_id:
        return 0
    try:
        api = HfApi(token=token)
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        if f"{arch_path}/checkpoints/latest_state.pt" not in files:
            return 0
        with tempfile.TemporaryDirectory(prefix="vp2_chk_") as tmp:
            dl = Path(
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="model",
                    allow_patterns=[f"{arch_path}/checkpoints/latest_state.pt"],
                    local_dir=tmp,
                    token=token,
                )
            )
            import torch

            p = dl / arch_path / "checkpoints" / "latest_state.pt"
            if p.exists():
                payload = torch.load(p, map_location="cpu", weights_only=False)
                return int(payload.get("step", 0))
    except (HfHubHTTPError, OSError, RuntimeError, ValueError):
        return 0
    return 0


def _local_arch_step(local_out_dir: Path, arch: str) -> int:
    state_p = local_out_dir / arch / "checkpoints" / "latest_state.pt"
    if not state_p.exists():
        return 0
    try:
        import torch

        payload = torch.load(state_p, map_location="cpu", weights_only=False)
        return int(payload.get("step", 0))
    except (ImportError, OSError, RuntimeError, ValueError):
        return 0


def _sync_from_hf_to_local(
    *,
    hf_repo: str,
    hf_subdir: str | None,
    archs: list[str],
    local_out_dir: Path,
    token: str | None,
    worker: str,
) -> None:
    if not hf_repo:
        return
    api = HfApi(token=token)
    try:
        files = set(api.list_repo_files(repo_id=hf_repo, repo_type="model"))
    except (HfHubHTTPError, OSError):
        return

    patterns: list[str] = []
    for arch in archs:
        arch_path = f"{hf_subdir.strip('/')}/{arch}" if hf_subdir else arch
        if any(f.startswith(f"{arch_path}/") for f in files):
            patterns.append(f"{arch_path}/**")
    if not patterns:
        return

    with tempfile.TemporaryDirectory(prefix="vp2_pull_local_") as tmp:
        try:
            dl = Path(
                snapshot_download(
                    repo_id=hf_repo,
                    repo_type="model",
                    allow_patterns=patterns,
                    local_dir=tmp,
                    token=token,
                    max_workers=6,
                )
            )
        except (HfHubHTTPError, OSError) as exc:
            _log(worker, f"Local HF mirror skipped: {exc}")
            return
        for arch in archs:
            arch_path = f"{hf_subdir.strip('/')}/{arch}" if hf_subdir else arch
            src = dl / arch_path
            if src.exists():
                dst = local_out_dir / arch
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
    _log(worker, f"Mirrored latest HF artifacts for {archs} -> {local_out_dir}")


def _build_remote_worker_py(
    *,
    archs: list[str],
    args: argparse.Namespace,
    hf_token: str,
    cache_key: str,
) -> str:
    """Build self-contained Python worker launched detached via `nohup` inside Colab."""
    cfg_payload = {
        "repo_url": args.repo_url,
        "archs": archs,
        "preset": args.preset,
        "max_clips_per_speaker": args.max_clips_per_speaker,
        "clean_filter": args.clean_filter,
        "content_model": args.content_model,
        "f0_backend": args.f0_backend,
        "flow_param": args.flow_param,
        "val_ode_solver": args.val_ode_solver,
        "residual_mode": args.residual_mode,
        "hf_boost": args.hf_boost,
        "steps_per_arch": args.steps_per_arch,
        "segment_frames": args.segment_frames,
        "batch_size": args.batch_size,
        "max_batch_size": args.max_batch_size,
        "num_workers": args.num_workers,
        "optimizer": args.optimizer,
        "val_every": args.val_every,
        "save_every": args.save_every,
        "cache_batch_size": args.cache_batch_size,
        "hf_repo": args.hf_repo or "",
        "hf_subdir": args.hf_subdir or "",
        "hf_cache_repo": args.hf_cache_repo or "",
        "hf_cache_key": cache_key,
        "ram_cache": args.ram_cache,
        "self_unassign": args.self_unassign,
    }
    cfg_json = json.dumps(cfg_payload)
    return f"""#!/usr/bin/env python3
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

os.environ["HF_TOKEN"] = {hf_token!r}
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
cfg = json.loads({cfg_json!r})
rc_path = Path("/content/worker.rc")
rc_path.unlink(missing_ok=True)

def run(cmd, check=True):
    print(">>> " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={{rc}}): {{cmd}}")
    return rc

try:
    run(["pip", "install", "-q", "--upgrade", "pip"])
    run(["pip", "install", "-q", "hf_xet", f"voicepaw2[full] @ git+{{cfg['repo_url']}}"])

    data_dir = Path("/content/data/genshin_ja")
    out_dir = Path("/content/runs/voicepaw2")
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    from voicepaw2.content import content_cache_subdir, _local_cache_complete
    from voicepaw2.data.genshin import restore_missing_wavs_for_manifest
    from voicepaw2.hf_sync import pull_feature_cache_from_hf, pull_partial_feature_cache_from_hf

    cache_dir = content_cache_subdir(
        data_dir,
        cfg["content_model"],
        use_pretrained=True,
        f0_backend=cfg["f0_backend"],
    )
    have_cache = _local_cache_complete(
        manifest_path=data_dir / "manifest.json",
        cache_dir=cache_dir,
        use_pretrained=True,
        content_model=cfg["content_model"],
        f0_backend=cfg["f0_backend"],
    ) is not None

    if not have_cache and cfg["hf_cache_repo"]:
        have_cache = pull_feature_cache_from_hf(
            repo_id=cfg["hf_cache_repo"],
            cache_key=cfg["hf_cache_key"],
            data_dir=data_dir,
            cache_dir=cache_dir,
        )

    if not have_cache:
        if cfg["hf_cache_repo"]:
            pulled = pull_partial_feature_cache_from_hf(
                repo_id=cfg["hf_cache_repo"],
                cache_key=cfg["hf_cache_key"],
                data_dir=data_dir,
                cache_dir=cache_dir,
            )
            print(f"Partial HF cache resume: extracted {{pulled}} existing shard(s).", flush=True)

        if (data_dir / "manifest.json").exists():
            n_restored = restore_missing_wavs_for_manifest(
                data_dir,
                cache_dir,
                preset=cfg["preset"],
                max_clips_per_speaker=int(cfg["max_clips_per_speaker"]),
                clean_filter=bool(cfg["clean_filter"]),
                cleanup_zips=True,
            )
            print(f"Restored raw wavs for {{n_restored}} uncached speakers.", flush=True)
        else:
            prep_cmd = [
                "voicepaw2", "prepare",
                "--output-dir", str(data_dir),
                "--preset", cfg["preset"],
                "--max-clips-per-speaker", str(cfg["max_clips_per_speaker"]),
                "--clean-filter" if cfg["clean_filter"] else "--no-clean-filter",
                "--cleanup-zips",
            ]
            run(prep_cmd)

        cache_cmd = [
            "voicepaw2", "cache",
            "--data-dir", str(data_dir),
            "--content-model", cfg["content_model"],
            "--f0-backend", cfg["f0_backend"],
            "--cache-batch-size", str(cfg["cache_batch_size"]),
        ]
        if cfg["hf_cache_repo"]:
            cache_cmd += [
                "--hf-cache-repo", cfg["hf_cache_repo"],
                "--hf-cache-key", cfg["hf_cache_key"],
                "--no-hf-private",
            ]
        run(cache_cmd)
        wav_dir = data_dir / "wavs"
        if wav_dir.exists() and (cache_dir / "cache_meta.json").exists():
            shutil.rmtree(wav_dir, ignore_errors=True)
            print("Cleaned up temporary raw wavs/ after caching.", flush=True)

    for arch in cfg["archs"]:
        cmd = [
            "voicepaw2", "train",
            "--data-dir", str(data_dir),
            "--output-dir", str(out_dir),
            "--arch", arch,
            "--max-steps", str(cfg["steps_per_arch"]),
            "--segment-frames", str(cfg["segment_frames"]),
            "--batch-size", str(cfg["batch_size"]),
            "--auto-batch-size",
            "--max-batch-size", str(cfg["max_batch_size"]),
            "--no-compile-model",
            "--num-workers", str(cfg["num_workers"]),
            "--optimizer", cfg["optimizer"],
            "--flow-param", cfg["flow_param"],
            "--val-ode-solver", cfg["val_ode_solver"],
            "--hf-boost", str(cfg["hf_boost"]),
            "--val-every", str(cfg["val_every"]),
            "--save-every", str(cfg["save_every"]),
            "--content-model", cfg["content_model"],
            "--f0-backend", cfg["f0_backend"],
            "--ram-cache", cfg["ram_cache"],
            "--resume",
        ]
        cmd.append("--residual-mode" if cfg["residual_mode"] else "--no-residual-mode")
        if cfg["hf_repo"]:
            cmd += ["--hf-repo", cfg["hf_repo"]]
        if cfg["hf_subdir"]:
            cmd += ["--hf-subdir", cfg["hf_subdir"]]
        if cfg["hf_cache_repo"]:
            cmd += ["--hf-cache-repo", cfg["hf_cache_repo"], "--hf-cache-key", cfg["hf_cache_key"]]
        run(cmd)

    rc_path.write_text("0\\n", encoding="utf-8")
    print("WORKER_DONE", flush=True)
    time.sleep(5)
    if cfg["self_unassign"]:
        print("Self-unassigning Colab runtime to prevent idle CU burn...", flush=True)
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as exc:
            print(f"google.colab.runtime.unassign unavailable ({{exc}})", flush=True)
except Exception:
    traceback.print_exc()
    rc_path.write_text("1\\n", encoding="utf-8")
    sys.exit(1)
"""


def _launch_detached_remote(
    cp_bin: str,
    session_name: str,
    worker_py: str,
) -> tuple[bool, str]:
    b64 = base64.b64encode(worker_py.encode("utf-8")).decode("ascii")
    launcher = f"""
import base64, os, subprocess
from pathlib import Path

pid_file = Path("/content/worker.pid")
if pid_file.exists():
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        print(f"LAUNCH_STATUS:ALREADY_RUNNING:{{pid}}")
        raise SystemExit(0)
    except (ValueError, OSError):
        pass

script = Path("/content/run_worker.py")
script.write_bytes(base64.b64decode({b64!r}))
log_f = open("/content/worker.log", "ab")
proc = subprocess.Popen(
    ["python3", "-u", str(script)],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
pid_file.write_text(str(proc.pid) + "\\n", encoding="utf-8")
print(f"LAUNCH_STATUS:STARTED:{{proc.pid}}")
"""
    state, out = _ctl_exec_python(cp_bin, session_name, launcher, wait_secs=45)
    if state == "succeeded":
        for line in out.splitlines():
            if "LAUNCH_STATUS:" in line:
                return True, line.split("LAUNCH_STATUS:", 1)[1].strip()
    return False, f"state={state} out={out.strip()[-240:]}"


def _poll_detached_remote(
    cp_bin: str,
    session_name: str,
    log_offset: int,
) -> tuple[bool, bool, int | None, int, str]:
    poll_code = f"""
import os
from pathlib import Path

pid_file = Path("/content/worker.pid")
rc_file = Path("/content/worker.rc")
log_file = Path("/content/worker.log")

alive = False
if pid_file.exists():
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        alive = True
    except (ValueError, OSError):
        alive = False

rc_str = rc_file.read_text().strip() if rc_file.exists() else "NONE"
off = {int(log_offset)}
chunk = ""
new_off = off
if log_file.exists():
    sz = log_file.stat().st_size
    if off > sz:
        off = 0
    read_from = max(off, sz - 12000)
    with log_file.open("rb") as fh:
        fh.seek(read_from)
        raw = fh.read()
    new_off = read_from + len(raw)
    chunk = raw.decode("utf-8", errors="replace")

print(f"POLL_HDR:{{int(alive)}}:{{rc_str}}:{{new_off}}")
if chunk:
    print("POLL_LOG_BEGIN")
    print(chunk, end="" if chunk.endswith("\\n") else "\\n")
    print("POLL_LOG_END")
"""
    state, out = _ctl_exec_python(cp_bin, session_name, poll_code, wait_secs=35)
    if state != "succeeded":
        return False, True, None, log_offset, ""
    alive = True
    exit_rc: int | None = None
    new_off = log_offset
    found_hdr = False
    for line in out.splitlines():
        if line.startswith("POLL_HDR:"):
            parts = line.split(":")
            if len(parts) >= 4:
                found_hdr = True
                alive = parts[1] == "1"
                exit_rc = None if parts[2] == "NONE" else int(parts[2])
                new_off = int(parts[3])
            break
    if not found_hdr:
        return False, True, None, log_offset, ""
    chunk = ""
    if "POLL_LOG_BEGIN\n" in out and "\nPOLL_LOG_END" in out:
        chunk = out.split("POLL_LOG_BEGIN\n", 1)[1].rsplit("\nPOLL_LOG_END", 1)[0]
    return True, alive, exit_rc, new_off, chunk


def _read_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file = Path.home() / ".cache/huggingface/token"
    if tok_file.exists():
        return tok_file.read_text(encoding="utf-8").strip()
    return ""


def _worker_loop(
    *,
    cp_bin: str,
    hardware: str,
    session_name: str,
    archs: list[str],
    wait_for_cache: bool,
    args: argparse.Namespace,
    hf_token: str,
    cache_key: str,
) -> None:
    worker = f"{hardware}:{session_name}"
    local_out_dir = Path(args.local_out_dir)
    local_out_dir.mkdir(parents=True, exist_ok=True)
    attempt = 0

    def _all_done() -> bool:
        for arch in archs:
            arch_path = f"{args.hf_subdir.strip('/')}/{arch}" if args.hf_subdir else arch
            loc = _local_arch_step(local_out_dir, arch)
            rem = (
                _arch_step_on_hf(args.hf_repo or "", arch_path, hf_token)
                if loc < args.steps_per_arch
                else loc
            )
            if max(loc, rem) < args.steps_per_arch:
                return False
        return True

    if _all_done():
        _log(
            worker,
            f"All assigned architectures {archs} already reached {args.steps_per_arch} steps!",
        )
        _sync_from_hf_to_local(
            hf_repo=args.hf_repo or "",
            hf_subdir=args.hf_subdir,
            archs=archs,
            local_out_dir=local_out_dir,
            token=hf_token,
            worker=worker,
        )
        return

    if wait_for_cache and args.hf_cache_repo:
        while not _hf_cache_ready(args.hf_cache_repo, cache_key, hf_token):
            _log(
                worker,
                f"Waiting locally (0 CU!) for public feature cache '{cache_key}' on {args.hf_cache_repo}...",
            )
            time.sleep(60.0)
        _log(
            worker,
            f"Public feature cache '{cache_key}' is READY! Requesting {hardware} via Colab Playground.",
        )

    while not _all_done():
        attempt += 1
        if args.max_retries > 0 and attempt > args.max_retries:
            _log(worker, f"Exceeded max_retries={args.max_retries}; stopping worker.")
            return

        rt = _find_runtime(cp_bin, session_name)
        if rt is None:
            _log(
                worker,
                f"Attempt {attempt}: ctl start --hardware {hardware} --name {session_name} (visible in Colab Playground!)",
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
            op_id = _extract_op_id(start_resp)
            if not op_id:
                _log(worker, f"ctl start failed: {start_resp.get('error')}")
                time.sleep(min(120.0, 20.0 * attempt))
                continue
            # Wait up to 300s per ctl start operation (Colab Playground UI displays live retry/waiting state!)
            done = _wait_operation(cp_bin, op_id, wait_secs=300)
            st = _op_state(done)
            if st != "succeeded":
                _log(worker, f"ctl start op {op_id} state={st}; retrying...")
                time.sleep(20.0)
                continue
            rt = _find_runtime(cp_bin, session_name)
            if rt is None:
                _log(worker, f"Runtime '{session_name}' not visible after start; retrying...")
                time.sleep(15.0)
                continue

        # Verify actual GPU via nvidia-smi (kill & retry immediately on silent T4 downgrade!)
        rt_ref = str((rt.get("id") or {}).get("endpoint") or session_name)
        gpu_name = str(rt.get("gpu") or rt.get("hardware") or "")
        vram_mib = rt.get("vram_mib")
        probed_gpu, probed_vram = _probe_remote_gpu(cp_bin, rt_ref)
        if probed_gpu != "UNKNOWN":
            gpu_name, vram_mib = probed_gpu, probed_vram
        _log(worker, f"Allocated GPU: {gpu_name} ({vram_mib} MiB) [ref={rt_ref}]")
        if _is_wrong_gpu(hardware, gpu_name):
            _log(
                worker,
                f"SILENT DOWNGRADE DETECTED (wanted {hardware}, got {gpu_name}) — killing & retrying!",
            )
            _stop_session(cp_bin, rt_ref, worker)
            time.sleep(min(120.0, 15.0 * attempt))
            continue

        worker_py = _build_remote_worker_py(
            archs=archs,
            args=args,
            hf_token=hf_token,
            cache_key=cache_key,
        )
        ok_launch, launch_msg = _launch_detached_remote(cp_bin, rt_ref, worker_py)
        if not ok_launch:
            _log(worker, f"Detached launch failed ({launch_msg}); retrying in 30s...")
            time.sleep(30.0)
            continue
        _log(worker, f"Detached remote worker active ({launch_msg}) for {archs} on {gpu_name}!")

        log_offset = 0
        last_sync = time.monotonic()
        last_extend = time.monotonic()
        consec_poll_fails = 0
        done_seen = False
        exit_rc: int | None = None

        while True:
            time.sleep(args.poll_interval)
            poll_ok, alive, exit_rc, log_offset, chunk = _poll_detached_remote(
                cp_bin, rt_ref, log_offset
            )
            if poll_ok:
                consec_poll_fails = 0
                if chunk:
                    lines = [ln.rstrip() for ln in chunk.splitlines() if ln.strip()]
                    prog = [ln for ln in lines if "%|" in ln]
                    non_prog = [ln for ln in lines if "%|" not in ln]
                    for ln in non_prog[-20:]:
                        print(f"[{worker}] {ln}", flush=True)
                    for ln in prog[-2:]:
                        print(f"[{worker}] {ln}", flush=True)
                    if "WORKER_DONE" in chunk:
                        done_seen = True
            else:
                consec_poll_fails += 1
                if _find_runtime(cp_bin, session_name) is not None:
                    _log(
                        worker,
                        f"Transient poll blip #{consec_poll_fails} (Colab Playground VM still alive — NOT stopping!).",
                    )
                    continue
                _log(worker, "Colab VM disappeared/preempted; will reallocate & resume!")
                break

            # Extend Colab Playground auto-stop guard every 2 hours while actively running
            if time.monotonic() - last_extend >= 7200:
                _ctl(cp_bin, "extend", rt_ref, "--yes", timeout=30.0)
                last_extend = time.monotonic()

            if time.monotonic() - last_sync >= args.sync_interval:
                _sync_from_hf_to_local(
                    hf_repo=args.hf_repo or "",
                    hf_subdir=args.hf_subdir,
                    archs=archs,
                    local_out_dir=local_out_dir,
                    token=hf_token,
                    worker=worker,
                )
                last_sync = time.monotonic()

            if not alive:
                _log(worker, f"Remote worker exited (exit_rc={exit_rc}, done_seen={done_seen}).")
                break

        _sync_from_hf_to_local(
            hf_repo=args.hf_repo or "",
            hf_subdir=args.hf_subdir,
            archs=archs,
            local_out_dir=local_out_dir,
            token=hf_token,
            worker=worker,
        )

        if done_seen or exit_rc == 0 or _all_done():
            if _find_runtime(cp_bin, session_name) is not None:
                _stop_session(cp_bin, session_name, worker)
            _log(worker, f"Completed {archs} cleanly!")
            return

        if _find_runtime(cp_bin, session_name) is not None:
            _stop_session(cp_bin, session_name, worker)
        time.sleep(30.0)


def main() -> None:
    """Run detached multi-GPU Colab Playground training supervisor."""
    parser = argparse.ArgumentParser(
        description="Detached, crash-proof, zero-idle Colab Playground trainer for voicepaw2."
    )
    parser.add_argument("--cp-bin", default=None, help="Explicit path to `colab-playground` CLI.")
    parser.add_argument("--repo-url", default="https://github.com/34j/voicepaw2.git")
    parser.add_argument(
        "--preset", default="all_ja", choices=["compact", "balanced", "full_anime", "all_ja"]
    )
    parser.add_argument("--max-clips-per-speaker", type=int, default=500)
    parser.add_argument("--clean-filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--content-model", default="prj-beatrice/japanese-hubert-base-phoneme-ctc-v4"
    )
    parser.add_argument("--f0-backend", default="swiftf0", choices=["swiftf0", "yin"])
    parser.add_argument("--flow-param", default="x1", choices=["x1", "v"])
    parser.add_argument("--val-ode-solver", default="heun", choices=["heun", "euler"])
    parser.add_argument("--residual-mode", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hf-boost", type=float, default=0.0)
    parser.add_argument("--steps-per-arch", type=int, default=35_000)
    parser.add_argument("--segment-frames", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--optimizer", default="normuon", choices=["normuon", "muon", "adamw"])
    parser.add_argument("--val-every", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--ram-cache", default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--a100-archs", default="zipformer_mhc")
    parser.add_argument("--l4-archs", default="rwkv7_convnext_snake")
    parser.add_argument("--cache-seeder", default="l4", choices=["l4", "a100"])
    parser.add_argument("--a100-session", default="voicepaw2-a100")
    parser.add_argument("--l4-session", default="voicepaw2-l4")
    parser.add_argument("--local-out-dir", default="/home/z/voicepaw2/colab_runs/voicepaw2")
    parser.add_argument("--hf-repo", default="437aewuh/voicepaw2-checkpoints")
    parser.add_argument("--hf-subdir", default="")
    parser.add_argument("--hf-cache-repo", default="437aewuh/voicepaw2-cache")
    parser.add_argument("--hf-cache-key", default="")
    parser.add_argument("--poll-interval", type=int, default=60)
    parser.add_argument("--sync-interval", type=int, default=900)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--self-unassign", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    cp_bin = _discover_cp_bin(args.cp_bin)
    hf_token = _read_hf_token()
    if not hf_token:
        _log("main", "WARNING: HF_TOKEN not found; HF Hub auto-save/cache upload may fail!")

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.content_model).strip("_")
    clean_tag = "clean" if args.clean_filter else "raw"
    cache_key = args.hf_cache_key or f"{args.preset}_{clean_tag}_50hz__{slug}__{args.f0_backend}"

    a100_archs = [a.strip() for a in args.a100_archs.split(",") if a.strip()]
    l4_archs = [a.strip() for a in args.l4_archs.split(",") if a.strip()]

    _log("main", f"cp_bin={cp_bin} | cache_key={cache_key}")
    _log("main", f"A100 ({args.a100_session}): {a100_archs} | L4 ({args.l4_session}): {l4_archs}")

    a100_wait_cache = bool(l4_archs) and args.cache_seeder == "l4"
    l4_wait_cache = bool(a100_archs) and args.cache_seeder == "a100"

    threads: list[threading.Thread] = []
    if a100_archs:
        threads.append(
            threading.Thread(
                target=_worker_loop,
                kwargs={
                    "cp_bin": cp_bin,
                    "hardware": "A100",
                    "session_name": args.a100_session,
                    "archs": a100_archs,
                    "wait_for_cache": a100_wait_cache,
                    "args": args,
                    "hf_token": hf_token,
                    "cache_key": cache_key,
                },
                name="worker-a100",
            )
        )
    if l4_archs:
        threads.append(
            threading.Thread(
                target=_worker_loop,
                kwargs={
                    "cp_bin": cp_bin,
                    "hardware": "L4",
                    "session_name": args.l4_session,
                    "archs": l4_archs,
                    "wait_for_cache": l4_wait_cache,
                    "args": args,
                    "hf_token": hf_token,
                    "cache_key": cache_key,
                },
                name="worker-l4",
            )
        )

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    done_marker = Path(args.local_out_dir) / "DONE"
    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(f"Completed at {_ts()}\n", encoding="utf-8")
    _log("main", f"All Colab Playground workers finished cleanly! Marker written: {done_marker}")


if __name__ == "__main__":
    main()
