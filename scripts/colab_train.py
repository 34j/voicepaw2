#!/usr/bin/env python3
"""Self-healing, zero-idle multi-GPU Google Colab training supervisor for voicepaw2.

Uses the official persistent ``colab`` CLI (``~/.local/bin/colab``) so it is immune to
Nix store garbage collection and works cleanly with any active Colab account.

Key guarantees:
1. **Strict GPU verification & T4 kill+retry**: Every allocated runtime is verified via
   ``nvidia-smi``; if Colab silently downgrades to T4 or wrong hardware, the VM is stopped
   immediately and retried with backoff.
2. **Zero-duplicate smart cache seeding**: Before allocating secondary GPUs (e.g. L4),
   waits locally (0 CU burned!) until the primary GPU (A100) publishes ``READY.json`` to
   the public HF feature-cache dataset repo (``437aewuh/voicepaw2-cache``). Secondary GPUs
   then pull the pre-extracted 50 Hz cache in ~90s with zero repeated HuBERT work.
3. **Zero-idle remote self-unassign (PC-off safe!)**: As soon as a Colab worker finishes
   its assigned architectures and flushes final checkpoints/samples to HF Hub, the remote
   VM calls ``google.colab.runtime.unassign()`` itself — guaranteeing zero idle CU burn
   even when the local computer is powered off overnight.
4. **Full persistence & local gallery sync**: Syncs checkpoints, TensorBoard events,
   ``eval_history.jsonl``, and ``samples/`` (including ``samples/index.html``) to HF Hub
   and locally into ``--local-out-dir``.
"""

from __future__ import annotations

import argparse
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

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError


def _ts() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(worker: str, msg: str) -> None:
    print(f"[{_ts()}] [{worker}] {msg}", flush=True)


def _discover_colab_bin(explicit: str | None = None) -> str:
    if explicit and Path(explicit).exists():
        return explicit
    for cand in (
        shutil.which("colab"),
        str(Path.home() / ".local/bin/colab"),
    ):
        if cand and Path(cand).exists():
            return cand
    msg = "Could not locate `colab` CLI binary; pass --colab-bin explicitly."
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


def _exec_snippet(colab_bin: str, session: str, code: str, *, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    """Execute a small Python snippet via `colab exec -s <session> -f <tmp.py>`."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", prefix="vp2_probe_", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        return _run(
            [colab_bin, "exec", "-s", session, "--timeout", str(int(timeout)), "-f", str(p)],
            timeout=timeout + 25.0,
        )
    finally:
        p.unlink(missing_ok=True)


def _probe_remote_gpu(colab_bin: str, session: str) -> tuple[str, int | None]:
    code = (
        "import subprocess\n"
        "out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', "
        "'--format=csv,noheader,nounits'], text=True).strip().splitlines()[0]\n"
        "print('GPU_PROBE:' + out)\n"
    )
    for attempt in range(2):
        res = _exec_snippet(colab_bin, session, code, timeout=45.0)
        combined = f"{res.stdout}\n{res.stderr}"
        for line in combined.splitlines():
            if "GPU_PROBE:" in line:
                payload = line.split("GPU_PROBE:", 1)[1].strip()
                if "," in payload:
                    name, mem_s = payload.split(",", 1)
                    try:
                        return name.strip(), int(float(mem_s.strip()))
                    except ValueError:
                        return name.strip(), None
        if attempt == 0:
            time.sleep(5.0)
    return "UNKNOWN", None


def _session_exists(colab_bin: str, session: str) -> bool:
    res = _run([colab_bin, "sessions"], timeout=45.0)
    return re.search(rf"\b{re.escape(session)}\b", res.stdout or "") is not None


def _stop_session(colab_bin: str, session: str, worker: str) -> None:
    res = _run([colab_bin, "stop", "-s", session], timeout=60.0)
    if res.returncode == 0:
        _log(worker, f"Stopped Colab session '{session}'.")
    else:
        _log(worker, f"stop('{session}') rc={res.returncode}: {(res.stderr or res.stdout).strip()[:160]}")


def _hf_cache_ready(repo_id: str, cache_key: str, token: str | None) -> bool:
    if not repo_id:
        return False
    try:
        files = HfApi(token=token).list_repo_files(repo_id=repo_id, repo_type="dataset")
        return f"{cache_key}/READY.json" in files
    except (HfHubHTTPError, OSError):
        return False


def _arch_step_on_hf(repo_id: str, arch_path: str, token: str | None) -> int:
    """Return step count recorded in HF Hub `latest_state.pt` if present (0 otherwise)."""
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
    """Mirror latest checkpoints, TB events, eval_history & audio gallery from HF Hub locally."""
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


def _build_remote_python_script(
    *,
    archs: list[str],
    args: argparse.Namespace,
    hf_token: str,
    cache_key: str,
) -> str:
    """Build self-contained Python script executed inside Colab kernel (PC-off safe!)."""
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
    # Build safe standalone Python script that runs in Colab, flushes HF Hub, and self-unassigns!
    return f"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

os.environ["HF_TOKEN"] = {hf_token!r}
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
cfg = json.loads({cfg_json!r})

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

# 1) Install latest voicepaw2[full] from GitHub
run(["pip", "install", "-q", "--upgrade", "pip"])
run(["pip", "install", "-q", f"voicepaw2[full] @ git+{{cfg['repo_url']}}"])

data_dir = Path("/content/data/genshin_ja")
out_dir = Path("/content/runs/voicepaw2")
data_dir.mkdir(parents=True, exist_ok=True)
out_dir.mkdir(parents=True, exist_ok=True)

# 2) Pull public HF feature cache (or build + upload once if missing!)
from voicepaw2.content import content_cache_subdir, _local_cache_complete
from voicepaw2.hf_sync import pull_feature_cache_from_hf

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
    # Free raw wav disk space once 50 Hz cache is safely built & published!
    wav_dir = data_dir / "wavs"
    if wav_dir.exists() and (cache_dir / "cache_meta.json").exists():
        shutil.rmtree(wav_dir, ignore_errors=True)
        print("Cleaned up temporary raw wavs/ after caching.", flush=True)

# 3) Train each assigned architecture sequentially with auto-batch & HF auto-sync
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
    if cfg["residual_mode"]:
        cmd.append("--residual-mode")
    else:
        cmd.append("--no-residual-mode")
    if cfg["hf_repo"]:
        cmd += ["--hf-repo", cfg["hf_repo"]]
    if cfg["hf_subdir"]:
        cmd += ["--hf-subdir", cfg["hf_subdir"]]
    if cfg["hf_cache_repo"]:
        cmd += ["--hf-cache-repo", cfg["hf_cache_repo"], "--hf-cache-key", cfg["hf_cache_key"]]
    run(cmd)

print("WORKER_DONE", flush=True)
time.sleep(3)

# 4) Zero-idle self-unassign: terminates Colab VM immediately even if local PC is shut down!
if cfg["self_unassign"]:
    print("Self-unassigning Colab runtime to prevent idle CU burn...", flush=True)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as exc:
        print(f"google.colab.runtime.unassign unavailable ({{exc}})", flush=True)
"""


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
    colab_bin: str,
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
            rem = _arch_step_on_hf(args.hf_repo or "", arch_path, hf_token) if loc < args.steps_per_arch else loc
            if max(loc, rem) < args.steps_per_arch:
                return False
        return True

    if _all_done():
        _log(worker, f"All assigned architectures {archs} already reached {args.steps_per_arch} steps!")
        _sync_from_hf_to_local(
            hf_repo=args.hf_repo or "",
            hf_subdir=args.hf_subdir,
            archs=archs,
            local_out_dir=local_out_dir,
            token=hf_token,
            worker=worker,
        )
        return

    # Secondary GPU waits locally (0 CU burned!) until primary GPU publishes public feature cache!
    if wait_for_cache and args.hf_cache_repo:
        while not _hf_cache_ready(args.hf_cache_repo, cache_key, hf_token):
            _log(
                worker,
                f"Waiting locally (0 CU!) for public feature cache '{cache_key}' on {args.hf_cache_repo}...",
            )
            time.sleep(45.0)
        _log(worker, f"Public feature cache '{cache_key}' is READY! Allocating {hardware} now.")

    while not _all_done():
        attempt += 1
        if args.max_retries > 0 and attempt > args.max_retries:
            _log(worker, f"Exceeded max_retries={args.max_retries}; stopping worker.")
            return

        # Allocate or attach to session
        existing_session = _session_exists(colab_bin, session_name)
        if not existing_session:
            _log(worker, f"Attempt {attempt}: allocating {hardware} session '{session_name}'...")
            new_cmd = [colab_bin, "new", "-s", session_name, "--gpu", hardware]
            res = _run(new_cmd, timeout=180.0)
            if res.returncode != 0:
                _log(worker, f"Allocation failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[:220]}")
                time.sleep(min(180.0, 20.0 * attempt))
                continue
        else:
            # Session already exists (e.g. local PC rebooted while Colab kept training!)
            # Probe briefly; if kernel is busy running our training cell, wait & mirror HF!
            probe = _exec_snippet(colab_bin, session_name, "print('IDLE_OK')\n", timeout=12.0)
            if "IDLE_OK" not in (probe.stdout or ""):
                _log(
                    worker,
                    f"Existing session '{session_name}' is actively running; polling HF Hub instead of duplicating.",
                )
                _sync_from_hf_to_local(
                    hf_repo=args.hf_repo or "",
                    hf_subdir=args.hf_subdir,
                    archs=archs,
                    local_out_dir=local_out_dir,
                    token=hf_token,
                    worker=worker,
                )
                time.sleep(90.0)
                continue

        # Verify actual GPU — kill & retry immediately on silent T4 downgrade!
        gpu_name, vram_mib = _probe_remote_gpu(colab_bin, session_name)
        _log(worker, f"Allocated GPU: {gpu_name} ({vram_mib} MiB)")
        if _is_wrong_gpu(hardware, gpu_name):
            _log(worker, f"SILENT DOWNGRADE DETECTED (wanted {hardware}, got {gpu_name}) — killing & retrying!")
            _stop_session(colab_bin, session_name, worker)
            time.sleep(min(120.0, 15.0 * attempt))
            continue

        # Launch training via `colab exec --timeout 0 --file <tmp.py>` (streams output live!)
        remote_py = _build_remote_python_script(
            archs=archs,
            args=args,
            hf_token=hf_token,
            cache_key=cache_key,
        )
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix=f"vp2_{session_name}_", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(remote_py)
            script_path = Path(tf.name)

        _log(worker, f"Launching training for {archs} on {gpu_name} (preset={args.preset}, steps={args.steps_per_arch})...")
        done_seen = False
        try:
            proc = subprocess.Popen(
                [colab_bin, "exec", "-s", session_name, "--timeout", "0", "--file", str(script_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            last_sync = time.monotonic()
            for line in proc.stdout:
                stripped = line.rstrip("\n")
                if stripped:
                    print(f"[{worker}] {stripped}", flush=True)
                if "WORKER_DONE" in stripped:
                    done_seen = True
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
            rc = proc.wait()
            _log(worker, f"Remote exec exited (rc={rc}, done_seen={done_seen}).")
        finally:
            script_path.unlink(missing_ok=True)

        # Final local mirror from HF Hub
        _sync_from_hf_to_local(
            hf_repo=args.hf_repo or "",
            hf_subdir=args.hf_subdir,
            archs=archs,
            local_out_dir=local_out_dir,
            token=hf_token,
            worker=worker,
        )

        if done_seen or _all_done():
            if _session_exists(colab_bin, session_name):
                _stop_session(colab_bin, session_name, worker)
            _log(worker, f"Completed {archs} cleanly!")
            return

        # Preempted or disconnected — stop stale session & retry cleanly (auto-resumes from HF Hub!)
        if _session_exists(colab_bin, session_name):
            _stop_session(colab_bin, session_name, worker)
        time.sleep(30.0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Self-healing, zero-idle multi-GPU Colab trainer for voicepaw2."
    )
    parser.add_argument("--colab-bin", default=None, help="Explicit path to `colab` CLI.")
    parser.add_argument("--repo-url", default="https://github.com/34j/voicepaw2.git")
    parser.add_argument("--preset", default="all_ja", choices=["compact", "balanced", "full_anime", "all_ja"])
    parser.add_argument("--max-clips-per-speaker", type=int, default=650)
    parser.add_argument("--clean-filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--content-model", default="prj-beatrice/japanese-hubert-base-phoneme-ctc-v4")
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
    parser.add_argument("--sync-interval", type=int, default=900)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--self-unassign", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    colab_bin = _discover_colab_bin(args.colab_bin)
    hf_token = _read_hf_token()
    if not hf_token:
        _log("main", "WARNING: HF_TOKEN not found; HF Hub auto-save/cache upload may fail!")

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.content_model).strip("_")
    clean_tag = "clean" if args.clean_filter else "raw"
    cache_key = args.hf_cache_key or f"{args.preset}_{clean_tag}_50hz__{slug}__{args.f0_backend}"

    a100_archs = [a.strip() for a in args.a100_archs.split(",") if a.strip()]
    l4_archs = [a.strip() for a in args.l4_archs.split(",") if a.strip()]

    _log("main", f"colab_bin={colab_bin} | cache_key={cache_key}")
    _log("main", f"A100 ({args.a100_session}): {a100_archs} | L4 ({args.l4_session}): {l4_archs}")

    a100_wait_cache = bool(l4_archs) and args.cache_seeder == "l4"
    l4_wait_cache = bool(a100_archs) and args.cache_seeder == "a100"

    threads: list[threading.Thread] = []
    if a100_archs:
        threads.append(
            threading.Thread(
                target=_worker_loop,
                kwargs={
                    "colab_bin": colab_bin,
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
                    "colab_bin": colab_bin,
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
    _log("main", f"All Colab workers finished cleanly! Marker written: {done_marker}")


if __name__ == "__main__":
    main()
