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

import json
import logging
import os
import shutil
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
            for sub in ("checkpoints", "tb"):
                src = self.out_dir / sub
                if src.exists():
                    shutil.copytree(
                        src,
                        stage / sub,
                        ignore=shutil.ignore_patterns("*.tmp", "*.tar", "*.tar.gz"),
                        dirs_exist_ok=True,
                    )
            hist_f = self.out_dir / "eval_history.jsonl"
            if hist_f.exists():
                shutil.copy2(hist_f, stage / "eval_history.jsonl")
            # Keep HF private repo lean: upload index.html, references/, and latest 3 step_* dirs
            samples_src = self.out_dir / "samples"
            if samples_src.exists():
                samples_dst = stage / "samples"
                samples_dst.mkdir(parents=True, exist_ok=True)
                idx_html = samples_src / "index.html"
                if idx_html.exists():
                    shutil.copy2(idx_html, samples_dst / "index.html")
                refs_dir = samples_src / "references"
                if refs_dir.exists():
                    shutil.copytree(refs_dir, samples_dst / "references", dirs_exist_ok=True)
                step_dirs = sorted(p for p in samples_src.glob("step_*") if p.is_dir())
                for sdir in step_dirs[-3:]:
                    shutil.copytree(sdir, samples_dst / sdir.name, dirs_exist_ok=True)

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


def pull_feature_cache_from_hf(
    *,
    repo_id: str,
    cache_key: str,
    data_dir: Path,
    cache_dir: Path,
    token: str | None = None,
) -> bool:
    """Download pre-extracted feature cache shards from a private HF dataset repo.

    Skips Genshin zip downloads, resampling, HuBERT inference, and SwiftF0 extraction
    entirely whenever ``{cache_key}/READY.json`` is present on HF Hub!
    """
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    except (HfHubHTTPError, OSError) as exc:
        logger.info("HF feature cache repo %s unavailable (%s).", repo_id, exc)
        return False

    ready_rel = f"{cache_key}/READY.json"
    if ready_rel not in files:
        logger.info("No complete HF feature cache '%s' in %s yet.", cache_key, repo_id)
        return False

    logger.info(
        "Pulling pre-extracted feature cache '%s' from HF dataset %s...", cache_key, repo_id
    )
    with tempfile.TemporaryDirectory(prefix="vp2_cache_pull_") as tmp:
        try:
            dl_root = Path(
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    allow_patterns=[f"{cache_key}/**"],
                    local_dir=tmp,
                    token=resolved_token,
                    max_workers=8,
                )
            )
        except (HfHubHTTPError, OSError) as exc:
            logger.warning("Failed downloading HF feature cache '%s': %s", cache_key, exc)
            return False

        src_root = dl_root / cache_key
        data_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        manifest_src = src_root / "manifest.json"
        if manifest_src.exists():
            shutil.copy2(manifest_src, data_dir / "manifest.json")

        for meta_name in (
            "cache_meta.json",
            "speaker_banks.pt",
            "speaker_profiles.pt",
            "mel_channel_std.pt",
        ):
            src_f = src_root / meta_name
            if src_f.exists():
                shutil.copy2(src_f, cache_dir / meta_name)

        shard_files = sorted((src_root / "shards").glob("part_*.tar"))

        def _extract_tar(tar_path: Path) -> None:
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(cache_dir, filter="data")

        if shard_files:
            with ThreadPoolExecutor(max_workers=min(8, len(shard_files))) as ex:
                list(ex.map(_extract_tar, shard_files))

    ok = (data_dir / "manifest.json").exists() and (cache_dir / "cache_meta.json").exists()
    if ok:
        logger.info("Restored full feature cache into %s (zero HuBERT recomputation!).", cache_dir)
    return ok


def pull_partial_feature_cache_from_hf(
    *,
    repo_id: str,
    cache_key: str,
    data_dir: Path,
    cache_dir: Path,
    token: str | None = None,
) -> int:
    """Pull ``manifest.json`` and any already-uploaded ``part_*.tar`` shards to resume caching.

    Returns the number of shards extracted (0 if nothing exists remotely yet).
    """
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    try:
        files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except (HfHubHTTPError, OSError):
        return 0

    prefix = f"{cache_key}/"
    remote_shards = sorted(
        f for f in files if f.startswith(f"{prefix}shards/part_") and f.endswith(".tar")
    )
    has_manifest = f"{prefix}manifest.json" in files
    if not has_manifest and not remote_shards:
        return 0

    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    patterns: list[str] = []
    if has_manifest and not (data_dir / "manifest.json").exists():
        patterns.append(f"{prefix}manifest.json")
    for s_rel in remote_shards:
        marker = cache_dir / f".{Path(s_rel).stem}.done"
        if not marker.exists():
            patterns.append(s_rel)
    if not patterns:
        return len(remote_shards)

    logger.info(
        "Resuming partial HF feature cache '%s': downloading %d files...",
        cache_key,
        len(patterns),
    )
    with tempfile.TemporaryDirectory(prefix="vp2_cache_partial_") as tmp:
        try:
            dl_root = Path(
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    allow_patterns=patterns,
                    local_dir=tmp,
                    token=resolved_token,
                    max_workers=6,
                )
            )
        except (HfHubHTTPError, OSError) as exc:
            logger.warning("Partial HF cache pull failed (%s); continuing locally.", exc)
            return 0

        src_root = dl_root / cache_key
        m_src = src_root / "manifest.json"
        if m_src.exists() and not (data_dir / "manifest.json").exists():
            shutil.copy2(m_src, data_dir / "manifest.json")

        shard_files = sorted((src_root / "shards").glob("part_*.tar"))

        def _extract_one(tar_path: Path) -> None:
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(cache_dir, filter="data")
            (cache_dir / f".{tar_path.stem}.done").write_text("ok\n", encoding="utf-8")

        if shard_files:
            with ThreadPoolExecutor(max_workers=min(6, len(shard_files))) as ex:
                list(ex.map(_extract_one, shard_files))
        return len(shard_files)


def upload_cache_manifest_to_hf(
    *,
    repo_id: str,
    cache_key: str,
    manifest_path: Path,
    private: bool = False,
    token: str | None = None,
) -> bool:
    """Upload ``manifest.json`` early so interrupted caching runs keep identical clip IDs."""
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        existing = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
        rel = f"{cache_key}/manifest.json"
        if rel in existing:
            return True
        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo=rel,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"cache({cache_key}): manifest.json",
        )
    except (HfHubHTTPError, OSError) as exc:
        logger.warning("Early manifest upload failed (%s); continuing.", exc)
        return False
    else:
        return True


def upload_cache_shard_to_hf(
    *,
    repo_id: str,
    cache_key: str,
    shard_idx: int,
    clip_paths: list[Path],
    private: bool = False,
    token: str | None = None,
) -> bool:
    """Pack and upload a single completed shard ``part_{shard_idx:03d}.tar`` immediately."""
    if not clip_paths:
        return True
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    shard_rel = f"{cache_key}/shards/part_{shard_idx:03d}.tar"
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        existing = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
        if shard_rel in existing:
            return True
    except (HfHubHTTPError, OSError):
        pass

    with tempfile.TemporaryDirectory(prefix=f"vp2_shard_{shard_idx:03d}_") as tmp:
        tar_path = Path(tmp) / f"part_{shard_idx:03d}.tar"
        with tarfile.open(tar_path, "w") as tf:
            for p in clip_paths:
                if p.exists():
                    tf.add(p, arcname=p.name)
        size_mb = tar_path.stat().st_size / 1e6
        logger.info(
            "Uploading incremental cache shard %03d (%.1f MB, %d clips) -> %s/%s",
            shard_idx,
            size_mb,
            len(clip_paths),
            repo_id,
            shard_rel,
        )
        for attempt in range(1, 5):
            try:
                msg = f"cache({cache_key}): shard {shard_idx:03d} ({len(clip_paths)} clips)"
                api.upload_file(
                    path_or_fileobj=str(tar_path),
                    path_in_repo=shard_rel,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=msg,
                )
            except (HfHubHTTPError, OSError) as exc:
                delay = 5.0 * attempt
                logger.warning(
                    "Shard %03d upload attempt %d/4 failed (%s); retrying in %.0fs",
                    shard_idx,
                    attempt,
                    exc,
                    delay,
                )
                time.sleep(delay)
            else:
                return True
    return False


def upload_cache_metadata_to_hf(
    *,
    repo_id: str,
    cache_key: str,
    data_dir: Path,
    cache_dir: Path,
    num_clips: int,
    num_shards: int,
    private: bool = False,
    token: str | None = None,
) -> bool:
    """Upload final cache metadata & atomic ``READY.json`` marker."""
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    except (HfHubHTTPError, OSError) as exc:
        logger.warning("Failed ensuring HF dataset repo %s: %s", repo_id, exc)
        return False

    with tempfile.TemporaryDirectory(prefix="vp2_cache_meta_") as tmp:
        meta_stage = Path(tmp) / "meta"
        meta_stage.mkdir(parents=True, exist_ok=True)
        for src_f, dst_name in [
            (data_dir / "manifest.json", "manifest.json"),
            (cache_dir / "cache_meta.json", "cache_meta.json"),
            (cache_dir / "speaker_banks.pt", "speaker_banks.pt"),
            (cache_dir / "speaker_profiles.pt", "speaker_profiles.pt"),
            (cache_dir / "mel_channel_std.pt", "mel_channel_std.pt"),
        ]:
            if src_f.exists():
                shutil.copy2(src_f, meta_stage / dst_name)
        (meta_stage / "READY.json").write_text(
            json.dumps(
                {"cache_key": cache_key, "num_clips": num_clips, "num_shards": num_shards},
                indent=2,
            ),
            encoding="utf-8",
        )
        for attempt in range(1, 5):
            try:
                api.upload_folder(
                    folder_path=str(meta_stage),
                    path_in_repo=cache_key,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"cache({cache_key}): metadata & READY ({num_clips} clips)",
                )
            except (HfHubHTTPError, OSError) as exc:
                delay = 5.0 * attempt
                logger.warning(
                    "Metadata upload attempt %d/4 failed (%s); retrying in %.0fs",
                    attempt,
                    exc,
                    delay,
                )
                time.sleep(delay)
            else:
                logger.info(
                    "Published feature cache '%s' to https://huggingface.co/datasets/%s",
                    cache_key,
                    repo_id,
                )
                return True
    return False


def push_feature_cache_to_hf(
    *,
    repo_id: str,
    cache_key: str,
    data_dir: Path,
    cache_dir: Path,
    num_shards: int = 16,
    private: bool = False,
    token: str | None = None,
) -> bool:
    """Pack and upload a completed feature cache to a private HF dataset repo in tar shards."""
    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=private,
            exist_ok=True,
        )
    except (HfHubHTTPError, OSError) as exc:
        logger.warning("Failed creating HF dataset repo %s: %s", repo_id, exc)
        return False

    try:
        existing_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except (HfHubHTTPError, OSError):
        existing_files = set()

    if f"{cache_key}/READY.json" in existing_files:
        logger.info(
            "HF feature cache '%s' already complete in %s; skipping upload.", cache_key, repo_id
        )
        return True

    clip_pts = sorted(p for p in cache_dir.glob("[0-9]*.pt") if p.is_file())
    if not clip_pts:
        logger.warning("No clip .pt files in %s to upload.", cache_dir)
        return False

    n_shards = max(1, min(num_shards, len(clip_pts)))
    logger.info(
        "Packing & uploading %d cached clips in %d tar shards to HF dataset %s/%s...",
        len(clip_pts),
        n_shards,
        repo_id,
        cache_key,
    )

    with tempfile.TemporaryDirectory(prefix="vp2_cache_push_") as tmp:
        tmp_p = Path(tmp)
        for s_idx in range(n_shards):
            shard_rel = f"{cache_key}/shards/part_{s_idx:02d}.tar"
            if shard_rel in existing_files:
                logger.info("Shard %d/%d already on HF Hub; skipping.", s_idx + 1, n_shards)
                continue
            subset = clip_pts[s_idx::n_shards]
            tar_path = tmp_p / f"part_{s_idx:02d}.tar"
            with tarfile.open(tar_path, "w") as tf:
                for p in subset:
                    tf.add(p, arcname=p.name)
            size_mb = tar_path.stat().st_size / 1e6
            logger.info(
                "Uploading shard %d/%d (%.1f MB, %d clips)...",
                s_idx + 1,
                n_shards,
                size_mb,
                len(subset),
            )
            uploaded = False
            for attempt in range(1, 5):
                try:
                    api.upload_file(
                        path_or_fileobj=str(tar_path),
                        path_in_repo=shard_rel,
                        repo_id=repo_id,
                        repo_type="dataset",
                        commit_message=f"cache({cache_key}): shard {s_idx + 1}/{n_shards}",
                    )
                    uploaded = True
                    break
                except (HfHubHTTPError, OSError) as exc:
                    delay = 5.0 * attempt
                    logger.warning(
                        "Shard %d/%d upload attempt %d/4 failed (%s); retrying in %.0fs",
                        s_idx + 1,
                        n_shards,
                        attempt,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
            tar_path.unlink(missing_ok=True)
            if not uploaded:
                logger.error("Failed uploading shard %d/%d to %s.", s_idx + 1, n_shards, repo_id)
                return False

        # Upload manifest, metadata & atomic READY.json marker last
        meta_stage = tmp_p / "meta"
        meta_stage.mkdir(parents=True, exist_ok=True)
        for src_f, dst_name in [
            (data_dir / "manifest.json", "manifest.json"),
            (cache_dir / "cache_meta.json", "cache_meta.json"),
            (cache_dir / "speaker_banks.pt", "speaker_banks.pt"),
            (cache_dir / "speaker_profiles.pt", "speaker_profiles.pt"),
            (cache_dir / "mel_channel_std.pt", "mel_channel_std.pt"),
        ]:
            if src_f.exists():
                shutil.copy2(src_f, meta_stage / dst_name)
        (meta_stage / "READY.json").write_text(
            json.dumps(
                {"cache_key": cache_key, "num_clips": len(clip_pts), "num_shards": n_shards},
                indent=2,
            ),
            encoding="utf-8",
        )
        for attempt in range(1, 5):
            try:
                api.upload_folder(
                    folder_path=str(meta_stage),
                    path_in_repo=cache_key,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"cache({cache_key}): metadata & READY ({len(clip_pts)} clips)",
                )
                break
            except (HfHubHTTPError, OSError) as exc:
                delay = 5.0 * attempt
                logger.warning(
                    "Metadata upload attempt %d/4 failed (%s); retrying in %.0fs",
                    attempt,
                    exc,
                    delay,
                )
                time.sleep(delay)
        else:
            logger.error("Failed uploading cache metadata to %s.", repo_id)
            return False

    logger.info(
        "Published feature cache '%s' to https://huggingface.co/datasets/%s", cache_key, repo_id
    )
    return True
