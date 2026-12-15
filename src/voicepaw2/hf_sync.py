"""Autonomous Hugging Face Hub checkpoint/log sync & resume for voicepaw2.

Allows headless remote training (e.g. Colab VMs running overnight while the local PC is
shut down) to automatically:
1. Pull the latest checkpoint & TensorBoard logs from a private HF Hub model repo on startup.
2. Push checkpoints (`latest.*`, `best.*`, `latest_state.pt`), TensorBoard events, and
   validation `.wav` samples to HF Hub after every `save_every` checkpoint in a background
   thread with retry-on-conflict (safe for simultaneous multi-GPU workers writing to
   separate `{arch}/` subfolders).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

logger = logging.getLogger(__name__)


def _read_local_step(out_dir: Path) -> int:
    state_path = out_dir / "checkpoints" / "latest_state.pt"
    if not state_path.exists():
        return 0
    try:
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        return int(payload.get("step", 0))
    except (OSError, RuntimeError, KeyError, ValueError):
        return 0


def pull_arch_from_hf(
    *,
    repo_id: str,
    arch: str,
    out_dir: Path,
    token: str | None = None,
) -> bool:
    """Download `{arch}/` checkpoints & TB logs from HF Hub if newer than local disk."""
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    except (HfHubHTTPError, OSError) as exc:
        logger.info("HF repo %s not available to resume (%s); continuing locally.", repo_id, exc)
        return False

    state_rel = f"{arch}/checkpoints/latest_state.pt"
    if state_rel not in files:
        logger.info("No remote checkpoint for '%s' in %s yet.", arch, repo_id)
        return False

    local_step = _read_local_step(out_dir)
    safe_prefix = arch.replace("/", "_")
    with tempfile.TemporaryDirectory(prefix=f"vp2_hf_pull_{safe_prefix}_") as tmp:
        try:
            dl_root = Path(
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="model",
                    allow_patterns=[f"{arch}/checkpoints/*", f"{arch}/tb/**"],
                    local_dir=tmp,
                    token=resolved_token,
                )
            )
        except (HfHubHTTPError, OSError) as exc:
            logger.warning("Failed downloading '%s' from %s: %s", arch, repo_id, exc)
            return False

        remote_arch_dir = dl_root / arch
        remote_step = _read_local_step(remote_arch_dir)
        if remote_step <= local_step:
            logger.info(
                "Local '%s' (step=%d) is already >= HF Hub (step=%d); keeping local.",
                arch,
                local_step,
                remote_step,
            )
            return False

        out_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("checkpoints", "tb"):
            src = remote_arch_dir / sub
            if src.exists():
                shutil.copytree(src, out_dir / sub, dirs_exist_ok=True)
        logger.info(
            "Pulled '%s' checkpoint from HF Hub %s (step %d -> %d).",
            arch,
            repo_id,
            local_step,
            remote_step,
        )
        return True


class HFCheckpointSyncer:
    """Non-blocking background uploader from local `out_dir` to `{repo_id}/{arch}`."""

    def __init__(
        self,
        *,
        repo_id: str,
        arch: str,
        out_dir: Path,
        private: bool = True,
        token: str | None = None,
    ) -> None:
        """Initialize HF Hub background uploader for ``out_dir`` -> ``{repo_id}/{arch}``."""
        self.repo_id = repo_id
        self.arch = arch
        self.out_dir = out_dir
        self.private = private
        self.token = token or os.environ.get("HF_TOKEN")
        self._api = HfApi(token=self.token)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._repo_ready = False

    def _ensure_repo(self) -> bool:
        if self._repo_ready:
            return True
        try:
            self._api.create_repo(
                repo_id=self.repo_id,
                repo_type="model",
                private=self.private,
                exist_ok=True,
            )
            self._repo_ready = True
        except (HfHubHTTPError, OSError) as exc:
            logger.warning("Failed ensuring HF repo %s: %s", self.repo_id, exc)
            return False
        else:
            return True

    def _upload_snapshot(self, step: int) -> None:
        if not self._ensure_repo():
            return
        safe_prefix = self.arch.replace("/", "_")
        with tempfile.TemporaryDirectory(prefix=f"vp2_hf_push_{safe_prefix}_") as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir(parents=True, exist_ok=True)
            for sub in ("checkpoints", "tb", "samples"):
                src = self.out_dir / sub
                if src.exists():
                    shutil.copytree(
                        src,
                        stage / sub,
                        ignore=shutil.ignore_patterns("*.tmp", "*.tar", "*.tar.gz"),
                        dirs_exist_ok=True,
                    )

            for attempt in range(1, 5):
                try:
                    self._api.upload_folder(
                        folder_path=str(stage),
                        path_in_repo=self.arch,
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=f"checkpoint({self.arch}): step {step}",
                    )
                    logger.info(
                        "Synced '%s' (step=%d) to HF Hub: https://huggingface.co/%s",
                        self.arch,
                        step,
                        self.repo_id,
                    )
                except (HfHubHTTPError, OSError) as exc:
                    delay = 5.0 * attempt
                    logger.warning(
                        "HF Hub upload attempt %d/4 failed for '%s' step %d (%s); "
                        "retrying in %.0fs",
                        attempt,
                        self.arch,
                        step,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    return
            logger.error(
                "Gave up syncing '%s' step %d to HF Hub after 4 attempts.", self.arch, step
            )

    def push_async(self, step: int) -> None:
        """Launch a background upload if one is not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                logger.info(
                    "Previous HF Hub upload for '%s' still in progress; skipping step %d push.",
                    self.arch,
                    step,
                )
                return
            t = threading.Thread(
                target=self._upload_snapshot,
                args=(step,),
                name=f"hf-sync-{self.arch}",
                daemon=False,
            )
            self._thread = t
            t.start()

    def flush(self, step: int) -> None:
        """Wait for any in-flight upload, then synchronously push the final checkpoint."""
        with self._lock:
            prev = self._thread
        if prev is not None and prev.is_alive():
            prev.join(timeout=600.0)
        self._upload_snapshot(step)
