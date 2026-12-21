"""exp_v4: Massive 95-Speaker Genshin-Only Scale-Up + VIB-DeMasc + Harmonic Sharpness + Reverse-Parallel 1-to-1.

Key Changes Driven by User Feedback & exp_v3 Forensics:
1. 100% Genshin Japanese ONLY (no JVS): uses ALL ~95 valid major characters from `Japanese/501-plus/`
   (~50k-65k clean studio clips / ~80-100 hours, NO shrinking to 20 speakers x 200 clips!).
2. Deepest males (`Dainsleif` 93 Hz, `Alhaitham` 102 Hz, `Zhongli` 128 Hz, `Wriothesley` 129 Hz) go
   directly into BASE TRAINING; `Neuvillette` (127 Hz deep), `Childe` (140 Hz normal), and `Kaeya`
   (130 Hz smooth) are strictly held out for unseen Zero-Shot & 1-to-1 evaluation (plus held-out
   val clips of `Dainsleif`).
3. 4 Diverse Target Females evaluated (`Nahida`, `Furina`, `Klee`, `Navia`), and the Blind Web UI
   displays BOTH `SOURCE` and `TARGET VOICE` reference audio players on every utterance card!
4. Fixes `exp_v3`'s silent `0.0` mel-padding bug (`-11.5` silence padding restored -> `5.0/5` Tier 0).
5. 4 Novel Ideas Tested on a Single Node (2x RTX 4090):
   - `VIB-DeMasc`: 192-d stochastic information bottleneck + 95-speaker/gender GRL + male-ification invariance.
   - `t^2`-Weighted Harmonic Sharpness (`delta-freq x1_hat` L1) + Macro-Smoothed RMS with 35% dropout.
   - `LongCtx-DeclinationUndo-F0` trained on ALL 64 female speakers (~35k+ clips) with stronger `max_delta=0.60`.
   - `Reverse-Parallel Back-Translation 1-to-1`: adapts MassiveBase into `Any -> Neuvillette / Childe`,
     converts 500 real studio `Nahida` & `Furina` clips into `synth_Male`, then fine-tunes the FULL 177M
     model onto **100% REAL 5.0/5 studio target mels** (breaking exp_v3's forward pre-lift teacher ceiling!).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import random
import shutil
import tarfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
try:
    import pyworld
except ImportError:
    pyworld = None  # type: ignore[assignment]
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
try:
    import torchfcpe
except ImportError:
    torchfcpe = None  # type: ignore[assignment]
from scipy.ndimage import gaussian_filter1d
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from voicepaw2.data.genshin import (
    DATASET_REPO_ID,
    KNOWN_FEMALE_SPEAKERS,
    KNOWN_MALE_SPEAKERS,
    _is_valid_speaker_name,
    _prepare_single_speaker,
)
from voicepaw2.models.blocks import RMSNorm
from voicepaw2.vocoder import (
    BIGVGAN_HOP,
    BIGVGAN_N_MELS,
    BIGVGAN_WIN,
    BigVGANMelSpectrogram,
    BigVGANv2Vocoder,
)

from .common import (
    DEFAULT_HF_REPO,
    SR,
    FourJudgeEvaluator,
    free_gpu,
    hf_pull_state,
    hf_push_file,
    hf_push_folder,
    hf_token,
    resample_audio,
    retry_hf,
    setup_logging,
)
from .exp_v3 import (
    QUANTILE_GRID,
    apply_coral_transport,
    compute_f0_speaker_stats,
    corrupt_female_f0_like_male,
    fit_coral_transport,
    fujisaki_breath_pitch_convert,
    grad_reverse,
    norm_kotoba,
    save_and_push_ckpt,
    verify_hf_write_access,
    world_deep_maleify,
)
from .phase3_4_vc import SinusoidalEmb
from .qgate import (
    UViTBlock,
    band_forensics,
    sample_sway_t,
    sway_time_schedule,
)

logger = logging.getLogger("vast_bench.exp_v4")

# Diverse target females (explicitly includes Nahida + Furina + Klee + Navia!)
EVAL_TARGET_FEMALES = ["Nahida", "Furina", "Klee", "Navia"]
SPECIALIST_TARGETS = ["Nahida", "Furina"]

# Strictly held-out unseen males for Zero-Shot & Reverse-Parallel 1-to-1 evaluation
# (Meanwhile Dainsleif 93Hz, Alhaitham 102Hz, Zhongli 128Hz, Wriothesley 129Hz go into BASE TRAINING!)
UNSEEN_EVAL_MALES_V4 = ["Neuvillette", "Childe", "Kaeya"]
ONE_TO_ONE_MALES_V4 = ["Neuvillette", "Childe"]
SEEN_DEEP_EVAL_MALE = "Dainsleif"

KOTOBA_REPO = "kotoba-tech/kotoba-whisper-v2.0"
MEL_SILENCE_VAL = -11.5
HF_CACHE_DATASET_REPO = "437aewuh/voicepaw2-cache"
HF_CACHE_SUBDIR = "genshin_ja_501plus_97spk__kotoba_whisper_v2_last__torchfcpe__bigvgan24k"
DEFAULT_SAVE_EVERY_MINUTES = 15.0  # Strict <=15 min rolling HF checkpoint (under 20 min recomputable limit!)


# ---------------------------------------------------------------------------
# 0. Fault-Tolerant Rolling Checkpoint Helpers (<=15 min Recomputable Limit)
# ---------------------------------------------------------------------------

def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Crash-safe atomic write: write to .tmp then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _opt_state_to_bf16(opt_sd: dict[str, Any]) -> dict[str, Any]:
    """Compress AdamW float32 moments to bf16 (keeps full fp32 exponent range, 2x smaller)."""
    out_state = {}
    for k, v in opt_sd.get("state", {}).items():
        nv = {}
        for sk, sv in v.items():
            if isinstance(sv, Tensor) and sv.is_floating_point() and sv.ndim > 0:
                nv[sk] = sv.detach().cpu().to(torch.bfloat16)
            elif isinstance(sv, Tensor):
                nv[sk] = sv.detach().cpu()
            else:
                nv[sk] = sv
        out_state[k] = nv
    return {"state": out_state, "param_groups": copy.deepcopy(opt_sd.get("param_groups", []))}


def _opt_state_to_fp32(opt_sd: dict[str, Any]) -> dict[str, Any]:
    """Restore bf16-compressed optimizer moments back to float32 before load_state_dict."""
    out_state = {}
    for k, v in opt_sd.get("state", {}).items():
        nv = {}
        for sk, sv in v.items():
            if isinstance(sv, Tensor) and sv.dtype == torch.bfloat16:
                nv[sk] = sv.float()
            else:
                nv[sk] = sv
        out_state[k] = nv
    return {"state": out_state, "param_groups": opt_sd.get("param_groups", [])}


class AsyncHFPusher:
    """Single-slot non-blocking HF checkpoint uploader (prevents stalling DDP GPUs)."""

    def __init__(self, hf_repo: str | None, dry_run: bool = False) -> None:
        self.hf_repo = hf_repo
        self.dry_run = dry_run
        self._thread: threading.Thread | None = None

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def save_and_push_async(self, path: Path, payload: dict[str, Any], hf_rel_path: str) -> None:
        """Atomically write checkpoint on main thread (~2s), then upload to HF in background."""
        self.wait()
        _atomic_torch_save(payload, path)
        mb = path.stat().st_size / 1e6
        logger.info("Saved rolling resume checkpoint %s (%.1f MB)", path.name, mb)
        if self.dry_run or not self.hf_repo:
            return
        repo = self.hf_repo

        def _worker() -> None:
            try:
                hf_push_file(path, hf_rel_path, repo_id=repo)
                logger.info("Uploaded rolling checkpoint -> hf://%s/%s (%.1f MB)", repo, hf_rel_path, mb)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Background HF upload failed for %s: %s", hf_rel_path, exc)

        self._thread = threading.Thread(target=_worker, name=f"hf-push-{path.stem}", daemon=True)
        self._thread.start()


def stage_pull_cache(
    out_dir: Path,
    *,
    cache_repo: str = HF_CACHE_DATASET_REPO,
    cache_subdir: str = HF_CACHE_SUBDIR,
    dry_run: bool = False,
) -> bool:
    """Pull pre-extracted 97-speaker Kotoba-v2 feature cache from HF in ~2-4 min (crash recovery!)."""
    meta_p = out_dir / "meta.pt"
    clips_dir = out_dir / "clips"
    if meta_p.exists() and clips_dir.exists() and any(clips_dir.iterdir()):
        logger.info("[pull_cache] Local feature cache already present at %s.", out_dir)
        return True
    if dry_run:
        return False

    from huggingface_hub import snapshot_download

    tok = hf_token()
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = out_dir / "_cache_dl"
    logger.info("[pull_cache] Pulling feature cache from hf://datasets/%s/%s ...", cache_repo, cache_subdir)
    t0 = time.perf_counter()
    retry_hf(
        snapshot_download,
        repo_id=cache_repo,
        repo_type="dataset",
        allow_patterns=[f"{cache_subdir}/**"],
        local_dir=str(dl_dir),
        token=tok,
        max_workers=16,
    )
    src_root = dl_dir / cache_subdir
    if not (src_root / "meta.pt").exists():
        logger.warning("[pull_cache] meta.pt not found in cache snapshot; falling back to fresh prep.")
        return False

    for fn in ("meta.pt", "prep_jobs.json", "manifest.json", "READY.json"):
        sp = src_root / fn
        if sp.exists():
            shutil.copy2(sp, out_dir / fn)

    shards = sorted(src_root.rglob("*.tar"))
    assert shards, f"No .tar shards found under {src_root}!"
    logger.info("[pull_cache] Extracting %d tar shards in parallel -> %s ...", len(shards), clips_dir)

    def _untar(tp: Path) -> int:
        n = 0
        with tarfile.open(tp, "r") as tf:
            members = tf.getmembers()
            for m in members:
                if m.isfile():
                    m.name = Path(m.name).name
                    tf.extract(m, path=clips_dir)
                    n += 1
        tp.unlink(missing_ok=True)
        return n

    total_files = 0
    with ThreadPoolExecutor(max_workers=min(16, max(1, len(shards)))) as ex:
        for cnt in ex.map(_untar, shards):
            total_files += cnt
    shutil.rmtree(dl_dir, ignore_errors=True)
    assert total_files > 1000, f"Expected >1000 clip tensors, extracted only {total_files}!"
    logger.info("[pull_cache] Restored %d clip tensors in %.1fs!", total_files, time.perf_counter() - t0)
    return True


# ---------------------------------------------------------------------------
# 1. Fast Batched Kotoba-Whisper-v2 Extractor (32x batch bf16 -> ~200 clips/s/GPU!)
# ---------------------------------------------------------------------------

class BatchedKotobaExtractor:
    """Bit-identical batched wrapper for kotoba-tech/kotoba-whisper-v2.0 encoder last layer."""

    def __init__(self, device: torch.device, dry_run: bool = False) -> None:
        self.device = device
        self.dry_run = dry_run
        self.c_dim = 64 if dry_run else 1280
        if not dry_run:
            from transformers import WhisperFeatureExtractor, WhisperModel

            self.fe = retry_hf(WhisperFeatureExtractor.from_pretrained, KOTOBA_REPO)
            full = retry_hf(WhisperModel.from_pretrained, KOTOBA_REPO, torch_dtype=torch.bfloat16)
            self.encoder = full.encoder.to(device).eval()
            del full
        else:
            self.fe = None
            self.encoder = None

    @torch.inference_mode()
    def extract_batch(self, wavs_24k: list[np.ndarray], batch_size: int = 32) -> list[Tensor]:
        """Return list of `(D, T_50hz)` float16 CPU tensors."""
        out_list: list[Tensor] = []
        if self.dry_run or self.encoder is None:
            for w in wavs_24k:
                nf50 = max(4, int(round(len(w) / SR * 50.0)))
                rng = np.random.default_rng(int(abs(float(w[:8].sum())) * 1e5) % (2**31))
                out_list.append(torch.from_numpy(rng.standard_normal((self.c_dim, nf50)).astype(np.float32)).half())
            return out_list

        for st in range(0, len(wavs_24k), batch_size):
            chunk = wavs_24k[st : st + batch_size]
            w16s = [resample_audio(w, SR, 16_000) for w in chunk]
            n_reals = [max(1, int(round(len(w16) / 320.0))) for w16 in w16s]
            inp = self.fe(w16s, sampling_rate=16_000, return_tensors="pt")
            feats = inp["input_features"].to(self.device, dtype=torch.bfloat16)
            h = self.encoder(feats).last_hidden_state  # (B, 1500, 1280)
            for bi, nr in enumerate(n_reals):
                t_valid = min(h.shape[1], nr)
                out_list.append(h[bi, :t_valid].T.contiguous().half().cpu())
        return out_list


# ---------------------------------------------------------------------------
# 2. Novel Architecture: VIB-DeMasc 168M U-ViT + Harmonic Sharpness + Macro-RMS
# ---------------------------------------------------------------------------

class VIBDeMascAdapter(nn.Module):
    """Information-Bottleneck Stochastic Content Purifier (1280 -> 192 -> 1280).

    Tight 192-d bottleneck + mild Gaussian channel noise (during training) + unit-RMS output norm
    prevents speaker/male timbre smuggling while preserving 100% of Japanese phonetic detail.
    """

    def __init__(self, content_dim: int = 1280, bottleneck: int = 192, noise_std: float = 0.12) -> None:
        super().__init__()
        self.in_norm = RMSNorm(content_dim)
        self.down = nn.Sequential(
            nn.Conv1d(content_dim, bottleneck, 1),
            nn.SiLU(),
            nn.Conv1d(bottleneck, bottleneck, 3, padding=1),
        )
        self.bn_norm = RMSNorm(bottleneck)
        self.up = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(bottleneck, content_dim, 1),
        )
        self.out_norm = RMSNorm(content_dim)
        self.noise_std = noise_std
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, c: Tensor) -> tuple[Tensor, Tensor]:
        # c: (B, D, T)
        cn = self.in_norm(c.transpose(1, 2)).transpose(1, 2)
        z = self.bn_norm(self.down(cn).transpose(1, 2)).transpose(1, 2)
        z_ch = z + torch.randn_like(z) * self.noise_std if (self.training and self.noise_std > 0.0) else z
        up = self.up(z_ch)
        out = self.res_scale.clamp(-0.4, 0.4) * cn + up
        c_clean = self.out_norm(out.transpose(1, 2)).transpose(1, 2)
        return c_clean, z


class VIBGRLDiscriminators(nn.Module):
    """95-speaker + gender GRL adversaries acting on BOTH 192-d bottleneck z & 1280-d c_clean."""

    def __init__(self, content_dim: int, bottleneck: int, num_speakers: int) -> None:
        super().__init__()
        in_d = content_dim + bottleneck
        self.gender_head = nn.Sequential(
            nn.Linear(in_d, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 1),
        )
        self.spk_head = nn.Sequential(
            nn.Linear(in_d, 384), nn.SiLU(), nn.Dropout(0.1), nn.Linear(384, num_speakers),
        )

    def forward(self, c_clean: Tensor, z: Tensor, lam_g: float, lam_s: float) -> tuple[Tensor, Tensor]:
        pc = F.normalize(c_clean.mean(dim=-1), dim=-1) * math.sqrt(c_clean.shape[1])
        pz = F.normalize(z.mean(dim=-1), dim=-1) * math.sqrt(z.shape[1])
        pooled = torch.cat([pc, pz], dim=-1)
        g_logits = self.gender_head(grad_reverse(pooled, lam_g)).squeeze(-1).clamp(-12.0, 12.0)
        s_logits = self.spk_head(grad_reverse(pooled, lam_s)).clamp(-12.0, 12.0)
        return g_logits, s_logits


class VIBSharpVFlowVC(nn.Module):
    """177M Heavy Direct-v U-ViT CFM with VIB-DeMasc, Macro-RMS Dropout & t^2 Harmonic Sharpness."""

    def __init__(
        self,
        num_speakers: int,
        content_dim: int = 1280,
        bottleneck: int = 192,
        dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.num_speakers = num_speakers
        self.content_dim = content_dim
        self.bottleneck = bottleneck
        self.sigma_min = 1e-4

        self.demasc = VIBDeMascAdapter(content_dim=content_dim, bottleneck=bottleneck, noise_std=0.12)
        self.c_proj = nn.Sequential(
            nn.Conv1d(content_dim, dim, 1), nn.SiLU(), nn.Conv1d(dim, dim, 3, padding=1),
        )
        self.f0_proj = nn.Sequential(nn.Conv1d(2, dim // 2, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 2, dim, 1))
        self.rms_proj = nn.Sequential(nn.Conv1d(1, dim // 4, 3, padding=1), nn.SiLU(), nn.Conv1d(dim // 4, dim, 1))
        self.spk_emb = nn.Embedding(num_speakers + 1, 256)
        self.null_spk_id = num_speakers
        self.spk_proj = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.ref_enc = nn.Sequential(
            nn.Conv1d(BIGVGAN_N_MELS, dim, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv1d(dim, dim, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv1d(dim, dim, 3, stride=2, padding=1),
        )
        self.null_ref = nn.Parameter(torch.zeros(1, 1, dim))

        self.x_in = nn.Linear(BIGVGAN_N_MELS, dim)
        self.t_emb = SinusoidalEmb(dim)
        half = num_layers // 2
        self.blocks = nn.ModuleList([
            UViTBlock(dim, num_heads, use_skip=(i >= half), use_cross=(i % 3 == 1))
            for i in range(num_layers)
        ])
        self.final_norm = RMSNorm(dim)
        self.v_out = nn.Linear(dim, BIGVGAN_N_MELS)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def purify_content(self, content: Tensor) -> tuple[Tensor, Tensor]:
        return self.demasc(content)

    def _encode_cond(
        self,
        *,
        c_clean: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        speaker_id: Tensor,
        ref_mel_norm: Tensor | None = None,
        force_uncond: bool = False,
        drop_rms_infer: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz = c_clean.shape[0]
        device = c_clean.device
        c_feat = self.c_proj(c_clean)
        log_f0 = torch.where(
            (f0 > 1.0) & (uv > 0.5),
            (torch.log(f0.clamp_min(1.0)) - 5.3) / 0.5,
            torch.zeros_like(f0),
        )
        # Heavy macro-smoothed RMS (~245ms) so male chest-voice transients cannot leak!
        rms_smooth = F.avg_pool1d(rms, kernel_size=23, stride=1, padding=11)

        if self.training and not force_uncond:
            drop_cfg = torch.rand(bsz, device=device) < 0.15
            drop_rms = drop_cfg | (torch.rand(bsz, device=device) < 0.35)
            eff_spk = torch.where(drop_cfg, torch.full_like(speaker_id, self.null_spk_id), speaker_id)
            spk_vec = self.spk_emb(eff_spk)
            keep_f0 = (~drop_cfg).float().view(bsz, 1, 1)
            keep_rms = (~drop_rms).float().view(bsz, 1, 1)
            if ref_mel_norm is not None:
                rk = self.ref_enc(ref_mel_norm).transpose(1, 2)
                keep_ref = (~drop_cfg).float().view(bsz, 1, 1)
                ref_kv = rk * keep_ref + self.null_ref.expand(bsz, rk.shape[1], -1) * (1.0 - keep_ref)
            else:
                ref_kv = self.null_ref.expand(bsz, -1, -1)
        elif force_uncond:
            spk_vec = self.spk_emb(torch.full((bsz,), self.null_spk_id, device=device, dtype=torch.long))
            keep_f0 = torch.zeros((bsz, 1, 1), device=device)
            keep_rms = torch.zeros((bsz, 1, 1), device=device)
            ref_kv = self.null_ref.expand(bsz, -1, -1)
        else:
            spk_vec = self.spk_emb(speaker_id)
            keep_f0 = torch.ones((bsz, 1, 1), device=device)
            keep_rms = torch.zeros((bsz, 1, 1), device=device) if drop_rms_infer else torch.ones((bsz, 1, 1), device=device)
            ref_kv = (
                self.ref_enc(ref_mel_norm).transpose(1, 2)
                if ref_mel_norm is not None
                else self.null_ref.expand(bsz, -1, -1)
            )

        p_feat = self.f0_proj(torch.cat([log_f0 * keep_f0, uv * keep_f0], dim=1))
        e_feat = self.rms_proj(rms_smooth * keep_rms)
        frame_cond = (c_feat + p_feat + e_feat).transpose(1, 2)
        spk_cond = self.spk_proj(spk_vec).unsqueeze(1)
        return frame_cond, spk_cond, ref_kv

    def forward_v(self, x_t: Tensor, t: Tensor, frame_cond: Tensor, spk_cond: Tensor, ref_kv: Tensor) -> Tensor:
        h = self.x_in(x_t.transpose(1, 2)) + frame_cond
        c = spk_cond + self.t_emb(t).unsqueeze(1)
        half = self.num_layers // 2
        skips: list[Tensor] = []
        for i, blk in enumerate(self.blocks):
            if i < half:
                h = blk(h, c, ref_kv=ref_kv)
                skips.append(h)
            else:
                h = blk(h, c, skip=skips[self.num_layers - 1 - i], ref_kv=ref_kv)
        return self.v_out(self.final_norm(h)).transpose(1, 2)

    def training_losses(self, batch: dict[str, Tensor], c_clean: Tensor, sharp_weight: float = 0.15) -> tuple[Tensor, Tensor]:
        """Compute direct-v MSE + t^2-weighted harmonic frequency-delta sharpness loss."""
        x1 = batch["mel_norm"]
        w_mask = batch["valid_weight"]  # (B, 1, T): 1.0 real frames, 0.25 padded silence frames
        bsz = x1.shape[0]
        device = x1.device
        fc, sc, rk = self._encode_cond(
            c_clean=c_clean, f0=batch["f0"], uv=batch["uv"], rms=batch["rms"],
            speaker_id=batch["speaker_id"], ref_mel_norm=batch["ref_mel_norm"],
        )
        t = sample_sway_t(bsz, device, s=-0.8)
        x0 = torch.randn_like(x1)
        tv = t.view(bsz, 1, 1)
        x_t = (1.0 - (1.0 - self.sigma_min) * tv) * x0 + tv * x1
        v_target = x1 - (1.0 - self.sigma_min) * x0
        v_pred = self.forward_v(x_t, t, fc, sc, rk)

        loss_fm = ((v_pred - v_target).pow(2) * w_mask).mean()
        if sharp_weight > 0.0:
            x1_hat = x_t + (1.0 - tv) * v_pred
            tw = (tv ** 2) * w_mask
            df_pred = x1_hat[:, 1:, :] - x1_hat[:, :-1, :]
            df_gt = x1[:, 1:, :] - x1[:, :-1, :]
            loss_sharp = (F.l1_loss(df_pred, df_gt, reduction="none") * tw).mean()
        else:
            loss_sharp = torch.tensor(0.0, device=device)
        return loss_fm, loss_sharp

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        sharp_weight: float = 0.15,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """DDP-safe forward returning (loss_fm, loss_sharp, loss_inv, c_clean, z_bn)."""
        c_clean, z_bn = self.purify_content(batch["c_in"])
        loss_fm, loss_sharp = self.training_losses(batch, c_clean, sharp_weight=sharp_weight)
        loss_inv = torch.zeros((), device=c_clean.device, dtype=c_clean.dtype)
        if batch["has_pair"].any():
            with torch.no_grad():
                c_tgt, z_tgt = self.purify_content(batch["c_orig"][batch["has_pair"]])
            c_p = c_clean[batch["has_pair"]]
            z_p = z_bn[batch["has_pair"]]
            loss_inv = (
                F.l1_loss(c_p, c_tgt)
                + (1.0 - F.cosine_similarity(c_p, c_tgt, dim=1)).mean()
                + 0.5 * F.l1_loss(z_p, z_tgt)
            )
        return loss_fm, loss_sharp, loss_inv, c_clean, z_bn

    @torch.inference_mode()
    def sample_mel_norm(
        self,
        *,
        c_clean: Tensor,
        f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        speaker_id: Tensor,
        ref_mel_norm: Tensor | None,
        steps: int = 16,
        cfg_scale: float = 1.6,
        drop_rms_infer: bool = False,
        seed: int = 42,
    ) -> Tensor:
        bsz, _, t_len = c_clean.shape
        device = c_clean.device
        fc_c, sc_c, rk_c = self._encode_cond(
            c_clean=c_clean, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=ref_mel_norm, force_uncond=False, drop_rms_infer=drop_rms_infer,
        )
        fc_u, sc_u, rk_u = self._encode_cond(
            c_clean=c_clean, f0=f0, uv=uv, rms=rms, speaker_id=speaker_id,
            ref_mel_norm=None, force_uncond=True,
        )
        g = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((bsz, BIGVGAN_N_MELS, t_len), device=device, generator=g, dtype=torch.float32)
        ts = sway_time_schedule(steps=steps, s=-1.0)

        def _vel(cur_x: Tensor, t_val: float) -> Tensor:
            tv = torch.full((bsz,), t_val, device=device)
            vc = self.forward_v(cur_x, tv, fc_c, sc_c, rk_c)
            if abs(cfg_scale - 1.0) < 1e-3:
                return vc
            vu = self.forward_v(cur_x, tv, fc_u, sc_u, rk_u)
            return vu + cfg_scale * (vc - vu)

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v1 = _vel(x, t0)
            v2 = _vel(x + 0.5 * dt * v1, t0 + 0.5 * dt)
            x = x + dt * v2
        return x


class StrongerLongCtxF0Refiner(nn.Module):
    """8-second long-context bounded-residual F0 refiner trained on ALL 64 Japanese female speakers."""

    def __init__(self, num_speakers: int, content_dim: int = 1280, dim: int = 256, num_layers: int = 6, max_delta: float = 0.60) -> None:
        super().__init__()
        self.c_norm = RMSNorm(content_dim)
        self.c_proj = nn.Sequential(nn.Conv1d(content_dim, dim, 1), nn.SiLU(), nn.Conv1d(dim, dim, 3, padding=1))
        self.f0_in = nn.Sequential(nn.Conv1d(3, dim // 2, 5, padding=2), nn.SiLU(), nn.Conv1d(dim // 2, dim, 3, padding=1))
        self.spk_emb = nn.Embedding(num_speakers, 128)
        self.spk_proj = nn.Linear(128, dim)
        self.blocks = nn.ModuleList([UViTBlock(dim, num_heads=4) for _ in range(num_layers)])
        self.norm = RMSNorm(dim)
        self.out = nn.Linear(dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.max_delta = max_delta

    def forward(self, f0_z_in: Tensor, uv: Tensor, rms: Tensor, content: Tensor, spk_id: Tensor) -> Tensor:
        c = self.c_norm(content.transpose(1, 2)).transpose(1, 2)
        h = (self.c_proj(c) + self.f0_in(torch.cat([f0_z_in, uv, rms], dim=1))).transpose(1, 2)
        cond = self.spk_proj(self.spk_emb(spk_id)).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, cond)
        delta = self.max_delta * torch.tanh(self.out(self.norm(h)).transpose(1, 2))
        return f0_z_in + delta * uv


# ---------------------------------------------------------------------------
# 3. Stage 0a: Download ALL ~95 Major Japanese Genshin Characters (NO Shrinking!)
# ---------------------------------------------------------------------------

def discover_major_japanese_501plus() -> list[tuple[str, str, str]]:
    """Discover ALL valid single-speaker characters in Japanese/501-plus/ (~95 characters)."""
    from huggingface_hub import HfApi

    api = HfApi()
    tree = list(
        api.list_repo_tree(
            DATASET_REPO_ID,
            path_in_repo="speaker-archives/Japanese/501-plus",
            repo_type="dataset",
            recursive=False,
        )
    )
    entries: list[tuple[str, str, int]] = []
    for item in tree:
        p = item.path
        if not p.endswith(".zip"):
            continue
        name = p.rsplit("/", maxsplit=1)[-1][:-4]
        if not _is_valid_speaker_name(name):
            continue
        entries.append((name, p, int(getattr(item, "size", 0) or 0)))

    entries.sort(key=lambda x: -x[2])
    out: list[tuple[str, str, str]] = []
    for name, rel_path, _ in entries:
        if name in KNOWN_FEMALE_SPEAKERS:
            hint = "female"
        elif name in KNOWN_MALE_SPEAKERS or name == "Durin":
            hint = "male"
        else:
            hint = "auto"
        out.append((name, rel_path, hint))

    # Stable priority ordering: Eval targets first, then Dainsleif/deep males, then rest
    prio = [*EVAL_TARGET_FEMALES, SEEN_DEEP_EVAL_MALE, "Alhaitham", "Zhongli", "Wriothesley", *UNSEEN_EVAL_MALES_V4]
    rank = {n: i for i, n in enumerate(prio)}
    out.sort(key=lambda x: (rank.get(x[0], 10_000), x[0]))
    return out


def stage_prep_data(data_dir: Path, out_dir: Path, *, max_clips_default: int = 750, dry_run: bool = False) -> Path:
    """Download & studio-clean ALL ~95 major Japanese Genshin characters (NO shrinking!)."""
    jobs_p = out_dir / "prep_jobs.json"
    if jobs_p.exists():
        logger.info("Reusing existing %s", jobs_p)
        return jobs_p

    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    wav_root = data_dir / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    manifest_p = data_dir / "manifest.json"
    if not manifest_p.exists():
        if dry_run:
            spks_dry = [
                ("Nahida", "female", 273.0),
                ("Furina", "female", 320.0),
                ("Klee", "female", 436.0),
                ("Navia", "female", 260.0),
                ("Dainsleif", "male", 93.0),
                ("Alhaitham", "male", 102.0),
                ("Neuvillette", "male", 127.0),
                ("Childe", "male", 140.0),
                ("Kaeya", "male", 130.0),
            ]
            t = np.linspace(0.0, 2.2, int(SR * 2.2), dtype=np.float32)
            spk_metas, tr, va = [], [], []
            for sid, (name, gender, f0_hz) in enumerate(spks_dry):
                (wav_root / name).mkdir(parents=True, exist_ok=True)
                n_c = 12 if name in (*SPECIALIST_TARGETS, *ONE_TO_ONE_MALES_V4) else 6
                for k in range(n_c):
                    freq = f0_hz * (1.0 + 0.12 * np.sin(2 * np.pi * 1.4 * t + k))
                    w = (0.3 * np.sin(2 * np.pi * np.cumsum(freq) / SR)).astype(np.float32)
                    rel = f"wavs/{name}/{k:05d}.wav"
                    sf.write(data_dir / rel, w, SR, subtype="PCM_16")
                    rec = {
                        "path": rel, "speaker": name, "speaker_id": sid,
                        "is_female": gender == "female", "gender": gender,
                        "duration": 2.2, "text": "今日はとてもいい天気ですね。",
                    }
                    if k < 2:
                        va.append(rec)
                    else:
                        tr.append(rec)
                spk_metas.append({
                    "speaker_id": sid, "name": name, "gender": gender,
                    "f0_median_hz": f0_hz, "f0_log_mean": math.log(f0_hz), "f0_log_std": 0.22,
                })
            manifest_p.write_text(json.dumps({"speakers": spk_metas, "train": tr, "val": va}, indent=2), encoding="utf-8")
        else:
            plan = discover_major_japanese_501plus()
            logger.info("Downloading ALL %d major Japanese Genshin characters (501-plus, NO shrinking!)...", len(plan))
            from concurrent.futures import ThreadPoolExecutor

            results_by_id: dict[int, Any] = {}
            with ThreadPoolExecutor(max_workers=10) as pool:
                futs = {}
                for sid, (name, rel_path, hint) in enumerate(plan):
                    # Give our 4 eval targets ALL available clips (up to 1800); others up to max_clips_default (750)!
                    cap = 1800 if name in EVAL_TARGET_FEMALES else (1200 if name == "Paimon" else max_clips_default)
                    futs[
                        pool.submit(
                            _prepare_single_speaker,
                            spk_id=sid,
                            speaker_name=name,
                            archive_rel=rel_path,
                            gender_hint=hint,
                            is_unseen=False,  # We handle strict holdout cleanly below!
                            out_root=data_dir,
                            wav_root=wav_root,
                            target_sr=SR,
                            max_clips_per_speaker=cap,
                            val_clips_per_speaker=6,
                            min_duration=1.2,
                            max_duration=14.0,
                            clean_filter=True,
                            cleanup_zips=True,
                        )
                    ] = (sid, name)
                done = 0
                for fut in as_completed(futs):
                    sid, name = futs[fut]
                    done += 1
                    res = fut.result()
                    if res is not None:
                        results_by_id[sid] = res
                    if done % 10 == 0 or done == len(futs):
                        logger.info("  Prepared %d / %d major JA speakers...", done, len(futs))

            spk_metas, tr, va = [], [], []
            for sid in sorted(results_by_id):
                meta, tr_p, va_p, _ = results_by_id[sid]
                spk_metas.append({
                    "speaker_id": meta.speaker_id, "name": meta.name, "gender": meta.gender,
                    "f0_median_hz": meta.f0_median_hz, "f0_log_mean": meta.f0_log_mean, "f0_log_std": meta.f0_log_std,
                })
                tr.extend(tr_p)
                va.extend(va_p)
            manifest_p.write_text(json.dumps({"speakers": spk_metas, "train": tr, "val": va}, ensure_ascii=False), encoding="utf-8")
            logger.info("Manifest ready: %d speakers, %d train + %d val clips!", len(spk_metas), len(tr), len(va))

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    all_raw = list(manifest.get("train", [])) + list(manifest.get("val", []))
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for it in all_raw:
        by_spk.setdefault(it["speaker"], []).append(it)

    unseen_set = set(UNSEEN_EVAL_MALES_V4)
    # Build contiguous speaker IDs for base training speakers (ALL ~92 speakers INCLUDING Dainsleif/Alhaitham/Zhongli/Wriothesley!)
    # Reserve extra speaker slots at the end for Neuvillette & Childe (used ONLY during Reverse-Parallel 1-to-1 adaptation!)
    base_spks = [s for s in manifest["speakers"] if s["name"] not in unseen_set]
    unseen_spks = [s for s in manifest["speakers"] if s["name"] in unseen_set]
    all_spks = base_spks + unseen_spks
    spk_name_to_id = {s["name"]: idx for idx, s in enumerate(all_spks)}
    for idx, s in enumerate(all_spks):
        s["speaker_id"] = idx
        s["is_unseen_base"] = s["name"] in unseen_set

    rng = random.Random(20261221)
    jobs: list[dict[str, Any]] = []
    cid = 0
    for s in all_spks:
        name = s["name"]
        sid = int(s["speaker_id"])
        is_fem = s["gender"] == "female"
        clips = by_spk.get(name, [])
        if not clips:
            continue

        if name in unseen_set:
            n_test = 2 if dry_run else 5
            n_adapt = 6 if dry_run else (220 if name in ONE_TO_ONE_MALES_V4 else 0)
            for it in clips[:n_test]:
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "unseen_test", "speaker": name, "speaker_id": sid,
                    "is_female": False, "text": it.get("text", ""), "do_aug": False,
                })
                cid += 1
            for it in clips[n_test : n_test + n_adapt]:
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "one2one_adapt", "speaker": name, "speaker_id": sid,
                    "is_female": False, "text": "", "do_aug": False,
                })
                cid += 1
        else:
            n_val = 2 if dry_run else (6 if name in (*EVAL_TARGET_FEMALES, SEEN_DEEP_EVAL_MALE) else 2)
            for it in clips[:n_val]:
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "val", "speaker": name, "speaker_id": sid,
                    "is_female": is_fem, "text": it.get("text", ""), "do_aug": False,
                })
                cid += 1
            for it in clips[n_val:]:
                # Extreme deep-male-ification on 100% of 4 eval target females + 22% of all other 60 females!
                do_aug = bool(is_fem and (name in EVAL_TARGET_FEMALES or rng.random() < 0.22))
                jobs.append({
                    "clip_idx": cid, "wav_path": str(data_dir / it["path"]),
                    "split": "train", "speaker": name, "speaker_id": sid,
                    "is_female": is_fem, "text": it.get("text", ""), "do_aug": do_aug,
                })
                cid += 1

    jobs_p.write_text(
        json.dumps({"speakers": all_spks, "spk_name_to_id": spk_name_to_id, "jobs": jobs}, ensure_ascii=False),
        encoding="utf-8",
    )
    n_tr = sum(1 for j in jobs if j["split"] == "train")
    n_aug = sum(1 for j in jobs if j["do_aug"])
    logger.info("Planned %d total clips (%d base train across %d speakers, %d deep-male-ify views)!", len(jobs), n_tr, len(base_spks), n_aug)
    return jobs_p


# ---------------------------------------------------------------------------
# 4. Stage 0b & 0c: 2-GPU Sharded Batched Extraction -> Disk-Backed Cache
# ---------------------------------------------------------------------------

def _world_maleify_worker(task: tuple[int, str, str, int]) -> tuple[int, str]:
    cid, wav_path, aug_dir_str, seed = task
    dst = Path(aug_dir_str) / f"aug_{cid:06d}.wav"
    if not dst.exists():
        rng = random.Random(seed)
        w, sr = sf.read(wav_path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = resample_audio(w, sr, SR)
        y = world_deep_maleify(
            w,
            SR,
            pitch_semitones=rng.uniform(-15.0, -6.0),
            formant_ratio=rng.uniform(0.72, 0.88),
            chest_tilt_db=rng.uniform(3.0, 7.5),
            declination_st=rng.uniform(-3.5, -0.5),
            tail_fry_ap=rng.uniform(0.0, 0.16),
            mic_snr_db=rng.uniform(25.0, 36.0) if rng.random() < 0.20 else None,
            seed=seed,
        )
        sf.write(dst, np.clip(y, -0.99, 0.99), SR, subtype="PCM_16")
    return cid, str(dst)


def stage_extract_shard(
    out_dir: Path,
    *,
    shard_rank: int = 0,
    num_shards: int = 1,
    dry_run: bool = False,
) -> None:
    """Extract Mel + TorchFCPE + Batched Kotoba-v2 into per-clip `.pt` files (<3 GB RAM!)."""
    meta_obj = json.loads((out_dir / "prep_jobs.json").read_text(encoding="utf-8"))
    all_jobs: list[dict[str, Any]] = meta_obj["jobs"]
    my_jobs = [j for i, j in enumerate(all_jobs) if (i % num_shards) == shard_rank]

    clips_dir = out_dir / "clips"
    aug_dir = out_dir / "aug_wavs"
    clips_dir.mkdir(parents=True, exist_ok=True)
    aug_dir.mkdir(parents=True, exist_ok=True)

    # Filter out already-extracted clips (resumable!)
    todo_jobs = [j for j in my_jobs if not (clips_dir / f"{j['clip_idx']:06d}.pt").exists()]
    logger.info("[Shard %d/%d] Extracting %d/%d clips...", shard_rank, num_shards, len(todo_jobs), len(my_jobs))

    # 1) Parallel CPU WORLD deep-male-ification for female aug clips
    aug_tasks = [
        (j["clip_idx"], j["wav_path"], str(aug_dir), 10000 + j["clip_idx"])
        for j in todo_jobs if j["do_aug"]
    ]
    aug_paths: dict[int, str] = {}
    if aug_tasks:
        logger.info("[Shard %d/%d] Generating %d WORLD deep-male-ified views...", shard_rank, num_shards, len(aug_tasks))
        if dry_run:
            for tsk in aug_tasks:
                k, p = _world_maleify_worker(tsk)
                aug_paths[k] = p
        else:
            n_cpu = max(4, min(20, (os.cpu_count() or 8) // max(1, num_shards)))
            with ProcessPoolExecutor(max_workers=n_cpu) as pool:
                futs = [pool.submit(_world_maleify_worker, tsk) for tsk in aug_tasks]
                for idx_f, fut in enumerate(as_completed(futs), 1):
                    k, p = fut.result()
                    aug_paths[k] = p
                    if idx_f % 1000 == 0 or idx_f == len(futs):
                        logger.info("  [Shard %d] WORLD views %d / %d", shard_rank, idx_f, len(futs))

    # 2) GPU extraction in chunks of 64 clips (batched Kotoba-Whisper-v2 bf16!)
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    mel_ext = BigVGANMelSpectrogram().to(device).eval()
    fcpe = torchfcpe.spawn_bundled_infer_model(device=str(device))
    kotoba = BatchedKotobaExtractor(device=device, dry_run=dry_run)

    mel_sum = torch.zeros(BIGVGAN_N_MELS, 1, dtype=torch.float64)
    mel_sq = torch.zeros(BIGVGAN_N_MELS, 1, dtype=torch.float64)
    mel_n = 0
    f0_samples_by_spk: dict[str, list[np.ndarray]] = {}

    chunk_sz = 16 if dry_run else 64
    t0 = time.perf_counter()
    for st in range(0, len(todo_jobs), chunk_sz):
        batch_jobs = todo_jobs[st : st + chunk_sz]
        wavs_clean: list[np.ndarray] = []
        aug_indices: list[int] = []
        wavs_aug: list[np.ndarray] = []

        for bi, j in enumerate(batch_jobs):
            w, sr = sf.read(j["wav_path"], dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != SR:
                w = resample_audio(w, sr, SR)
            wavs_clean.append(w)
            ap = aug_paths.get(j["clip_idx"])
            if ap and Path(ap).exists():
                wa, _ = sf.read(ap, dtype="float32")
                wavs_aug.append(wa)
                aug_indices.append(bi)

        c_clean_list = kotoba.extract_batch(wavs_clean, batch_size=32)
        c_aug_list = kotoba.extract_batch(wavs_aug, batch_size=32) if wavs_aug else []
        c_aug_map = {bi: ca for bi, ca in zip(aug_indices, c_aug_list, strict=True)}

        for bi, j in enumerate(batch_jobs):
            w = wavs_clean[bi]
            wt = torch.from_numpy(w).unsqueeze(0).to(device)
            with torch.no_grad():
                mel = mel_ext(wt)[0].float().cpu()
                nf = mel.shape[-1]
                w16 = resample_audio(w, SR, 16_000)
                w16_t = torch.from_numpy(w16).unsqueeze(0).unsqueeze(-1).to(device)
                f0_raw = fcpe.infer(w16_t, sr=16_000, decoder_mode="local_argmax", threshold=0.006, f0_min=45, f0_max=1000)
                f0_t = F.interpolate(f0_raw.squeeze(0).squeeze(-1).float().view(1, 1, -1), size=nf, mode="linear", align_corners=False)[0, 0].cpu()
                uv_t = (f0_t > 40.0).float()
                pad = (BIGVGAN_WIN - BIGVGAN_HOP) // 2
                yp = F.pad(wt.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
                fr = yp.unfold(dimension=-1, size=BIGVGAN_WIN, step=BIGVGAN_HOP)[..., :nf, :]
                rms = ((torch.log(fr.pow(2).mean(dim=-1).sqrt().clamp_min(1e-5)).unsqueeze(1)[0] + 4.0) / 2.0).float().cpu()

            if j["split"] == "train":
                mel_sum += mel.double().sum(dim=-1, keepdim=True)
                mel_sq += (mel.double() ** 2).sum(dim=-1, keepdim=True)
                mel_n += nf
            if j["split"] in ("train", "one2one_adapt", "unseen_test"):
                v_mask = (f0_t.numpy() > 45.0) & (uv_t.numpy() > 0.5)
                if np.any(v_mask):
                    # Subsample stride-4 to keep shard stats tiny
                    f0_samples_by_spk.setdefault(j["speaker"], []).append(f0_t.numpy()[v_mask][::4].astype(np.float32))

            clip_payload = {
                "mel": mel.half(),
                "f0": f0_t.unsqueeze(0).half(),
                "uv": uv_t.unsqueeze(0).half(),
                "rms": rms.half(),
                "c": c_clean_list[bi],
                "c_aug": c_aug_map.get(bi),
            }
            torch.save(clip_payload, clips_dir / f"{j['clip_idx']:06d}.pt")
            # Remove temp aug wav immediately to keep disk super clean!
            ap = aug_paths.get(j["clip_idx"])
            if ap:
                Path(ap).unlink(missing_ok=True)

        done_n = min(st + chunk_sz, len(todo_jobs))
        if done_n % 1024 == 0 or done_n == len(todo_jobs):
            logger.info("[Shard %d] Extracted %d / %d clips (%.1f clips/s)", shard_rank, done_n, len(todo_jobs), done_n / max(time.perf_counter() - t0, 1e-3))

    # Save shard statistics for merge_meta
    torch.save(
        {"mel_sum": mel_sum, "mel_sq": mel_sq, "mel_n": mel_n, "f0_samples_by_spk": f0_samples_by_spk, "c_dim": kotoba.c_dim},
        out_dir / f"shard_stats_{shard_rank}.pt",
    )
    del mel_ext, fcpe, kotoba
    free_gpu()


def stage_merge_meta(out_dir: Path, *, num_shards: int = 1) -> Path:
    """Merge shard mel/F0 statistics into compact `meta.pt`."""
    meta_p = out_dir / "meta.pt"
    prep = json.loads((out_dir / "prep_jobs.json").read_text(encoding="utf-8"))
    mel_sum = torch.zeros(BIGVGAN_N_MELS, 1, dtype=torch.float64)
    mel_sq = torch.zeros(BIGVGAN_N_MELS, 1, dtype=torch.float64)
    mel_n = 0
    f0_by_spk: dict[str, list[np.ndarray]] = {}
    c_dim = 1280

    for r in range(num_shards):
        sp = out_dir / f"shard_stats_{r}.pt"
        if not sp.exists():
            continue
        st = torch.load(sp, weights_only=False)
        mel_sum += st["mel_sum"]
        mel_sq += st["mel_sq"]
        mel_n += int(st["mel_n"])
        c_dim = int(st["c_dim"])
        for spk, arrs in st["f0_samples_by_spk"].items():
            f0_by_spk.setdefault(spk, []).extend(arrs)

    mel_mean = (mel_sum / max(1, mel_n)).float()
    mel_std = ((mel_sq / max(1, mel_n) - mel_mean.double() ** 2).clamp_min(1e-4).sqrt()).float()

    f0_stats_by_spk: dict[str, dict[str, Any]] = {}
    for spk, arrs in f0_by_spk.items():
        if arrs:
            flat = np.concatenate(arrs)
            f0_stats_by_spk[spk] = compute_f0_speaker_stats([flat], [np.ones_like(flat)])
        else:
            f0_stats_by_spk[spk] = compute_f0_speaker_stats([], [])

    torch.save(
        {
            "speakers": prep["speakers"],
            "spk_name_to_id": prep["spk_name_to_id"],
            "jobs": prep["jobs"],
            "c_dim": c_dim,
            "mel_mean": mel_mean,
            "mel_std": mel_std,
            "f0_stats_by_spk": f0_stats_by_spk,
        },
        meta_p,
    )
    logger.info("Merged metadata -> %s (%d clips, %d speakers, c_dim=%d)", meta_p, len(prep["jobs"]), len(prep["speakers"]), c_dim)
    return meta_p


# ---------------------------------------------------------------------------
# 5. Disk-Backed Fast PyTorch Dataset (Fixed -11.5 Silence Padding!)
# ---------------------------------------------------------------------------

class ShardedGenshinDataset(Dataset):
    """Streams per-clip `.pt` files from NVMe with FIXED -11.5 silence mel padding."""

    def __init__(
        self,
        clips_dir: Path,
        jobs: list[dict[str, Any]],
        *,
        c_dim: int,
        seg_frames: int = 192,
        target_only: str | None = None,
        aug_prob: float = 0.60,
        fem_sample_prob: float = 0.68,
        length: int = 1_000_000,
    ) -> None:
        self.clips_dir = clips_dir
        self.c_dim = c_dim
        self.seg = seg_frames
        self.aug_prob = aug_prob
        self.fem_sample_prob = fem_sample_prob
        self.length = length

        self.train_jobs = [
            j for j in jobs
            if j["split"] == "train" and (target_only is None or j["speaker"] == target_only)
        ]
        self.fem_jobs = [j for j in self.train_jobs if j["is_female"]]
        self.male_jobs = [j for j in self.train_jobs if not j["is_female"]]
        self.by_spk: dict[int, list[dict[str, Any]]] = {}
        for j in self.train_jobs:
            self.by_spk.setdefault(int(j["speaker_id"]), []).append(j)
        assert self.train_jobs, f"Empty ShardedGenshinDataset (target_only={target_only})!"

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _idx: int) -> dict[str, Tensor]:
        if self.fem_jobs and self.male_jobs:
            j = random.choice(self.fem_jobs if random.random() < self.fem_sample_prob else self.male_jobs)
        else:
            j = random.choice(self.train_jobs)

        data = torch.load(self.clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        mel = data["mel"].float()
        f0 = data["f0"].float()
        uv = data["uv"].float()
        rms = data["rms"].float()
        t_tot = mel.shape[-1]

        c_orig = norm_kotoba(data["c"], t_tot)
        c_aug_raw = data.get("c_aug")
        if c_aug_raw is not None and random.random() < self.aug_prob:
            c_in = norm_kotoba(c_aug_raw, t_tot)
            has_pair = True
        else:
            c_in = c_orig
            has_pair = False

        # CRITICAL FIX: Initialize mel_b & ref_b with -11.5 (exact BigVGAN log-mel silence, NEVER 0.0!)
        seg = self.seg
        mel_b = torch.full((BIGVGAN_N_MELS, seg), MEL_SILENCE_VAL, dtype=torch.float32)
        ref_b = torch.full((BIGVGAN_N_MELS, seg), MEL_SILENCE_VAL, dtype=torch.float32)
        f0_b = torch.zeros((1, seg), dtype=torch.float32)
        uv_b = torch.zeros((1, seg), dtype=torch.float32)
        rms_b = torch.full((1, seg), -2.0, dtype=torch.float32)
        c_in_b = torch.zeros((self.c_dim, seg), dtype=torch.float32)
        c_orig_b = torch.zeros((self.c_dim, seg), dtype=torch.float32)
        valid_w = torch.full((1, seg), 0.25, dtype=torch.float32)

        if t_tot >= seg:
            st = random.randint(0, t_tot - seg)
            sl = slice(st, st + seg)
            mel_b.copy_(mel[:, sl])
            f0_b.copy_(f0[:, sl])
            uv_b.copy_(uv[:, sl])
            rms_b.copy_(rms[:, sl])
            c_in_b.copy_(c_in[:, sl])
            c_orig_b.copy_(c_orig[:, sl])
            valid_w.fill_(1.0)
        else:
            mel_b[:, :t_tot].copy_(mel)
            f0_b[:, :t_tot].copy_(f0)
            uv_b[:, :t_tot].copy_(uv)
            rms_b[:, :t_tot].copy_(rms)
            c_in_b[:, :t_tot].copy_(c_in)
            c_orig_b[:, :t_tot].copy_(c_orig)
            valid_w[:, :t_tot].fill_(1.0)

        rj = random.choice(self.by_spk[int(j["speaker_id"])])
        rm = torch.load(self.clips_dir / f"{rj['clip_idx']:06d}.pt", weights_only=False)["mel"].float()
        rt = rm.shape[-1]
        if rt >= seg:
            rst = random.randint(0, rt - seg)
            ref_b.copy_(rm[:, rst : rst + seg])
        else:
            ref_b[:, :rt].copy_(rm)

        return {
            "mel": mel_b,
            "ref": ref_b,
            "f0": f0_b,
            "uv": uv_b,
            "rms": rms_b,
            "c_in": c_in_b,
            "c_orig": c_orig_b,
            "valid_weight": valid_w,
            "has_pair": torch.tensor(has_pair, dtype=torch.bool),
            "speaker_id": torch.tensor(int(j["speaker_id"]), dtype=torch.long),
            "is_female": torch.tensor(1.0 if j["is_female"] else 0.0, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# 6. Stage 1 & Stage 2a: Train MassiveBase-95spk (2-GPU DDP!) & Specialists
# ---------------------------------------------------------------------------

def _state_to_bf16(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    return {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k, v in sd.items()}


def _update_ema(ema_net: nn.Module, net: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_net.parameters(), net.parameters(), strict=True):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def stage_train_vc(
    out_dir: Path,
    *,
    run_name: str,
    steps: int = 22_000,
    target_only: str | None = None,
    init_ckpt_path: Path | None = None,
    use_grl: bool = True,
    batch_size_per_gpu: int = 32,
    lr: float = 3.0e-4,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MINUTES,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v4",
    dry_run: bool = False,
) -> Path:
    """Train VIBSharpVFlowVC (supports 2-GPU DDP + <=15-min rolling HF auto-resume!)."""
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if use_ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    if ckpt_path.exists():
        if rank == 0:
            logger.info("Reusing existing %s", ckpt_path)
        if use_ddp:
            dist.destroy_process_group()
        return ckpt_path

    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    speakers = meta["speakers"]
    c_dim = int(meta["c_dim"])
    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)

    dim = 64 if dry_run else 768
    layers = 4 if dry_run else 12
    heads = 4 if dry_run else 12
    bn = 32 if dry_run else 192

    net = VIBSharpVFlowVC(len(speakers), content_dim=c_dim, bottleneck=bn, dim=dim, num_layers=layers, num_heads=heads).to(device)
    grl_disc = VIBGRLDiscriminators(c_dim, bn, len(speakers)).to(device) if use_grl else None

    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else batch_size_per_gpu
    eff_seg = 64 if dry_run else 192

    resume_path = ckpt_dir / f"{run_name}_resume.pt"
    step_ckpts = sorted(ckpt_dir.glob(f"{run_name}_step*.pt"), key=lambda p: p.stat().st_mtime)
    start_step = 0
    resume_ck: dict[str, Any] | None = None
    warm_resume_warmup_steps = 0

    if resume_path.exists():
        resume_ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        sd = resume_ck.get("state_dict") or resume_ck["ema_state_dict"]
        net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        if grl_disc is not None and resume_ck.get("grl_state_dict") is not None:
            grl_disc.load_state_dict({k: v.float() for k, v in resume_ck["grl_state_dict"].items()}, strict=True)
        start_step = int(resume_ck.get("step", 0))
        if rank == 0:
            logger.info("[%s] TRUE-RESUMING from %s at step %d/%d!", run_name, resume_path.name, start_step, eff_steps)
    elif step_ckpts:
        latest_step_p = step_ckpts[-1]
        ck = torch.load(latest_step_p, map_location="cpu", weights_only=False)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        start_step = int(ck.get("step", 0))
        warm_resume_warmup_steps = 0 if dry_run else 250
        if rank == 0:
            logger.info(
                "[%s] WARM-RESUMING from %s at step %d/%d (with %d-step Adam moment warmup)!",
                run_name, latest_step_p.name, start_step, eff_steps, warm_resume_warmup_steps,
            )
    elif init_ckpt_path is not None and init_ckpt_path.exists():
        ck = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        if rank == 0:
            logger.info("[%s] Initialized from %s", run_name, init_ckpt_path.name)

    ema_net = copy.deepcopy(net).eval() if rank == 0 else None
    if rank == 0 and ema_net is not None and resume_ck is not None and resume_ck.get("ema_state_dict") is not None:
        ema_net.load_state_dict({k: v.float() for k, v in resume_ck["ema_state_dict"].items()}, strict=True)

    ddp_net: nn.Module = DDP(net, device_ids=[device.index], find_unused_parameters=False) if use_ddp else net
    ddp_grl: nn.Module | None = (DDP(grl_disc, device_ids=[device.index]) if (use_ddp and grl_disc is not None) else grl_disc)

    params = list(ddp_net.parameters()) + (list(ddp_grl.parameters()) if ddp_grl is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=1e-2, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=lr * 0.08)

    if resume_ck is not None:
        if resume_ck.get("opt_state_dict") is not None:
            opt.load_state_dict(_opt_state_to_fp32(resume_ck["opt_state_dict"]))
        if resume_ck.get("sched_state_dict") is not None:
            sched.load_state_dict(resume_ck["sched_state_dict"])
        elif start_step > 0:
            for _ in range(start_step):
                sched.step()
        del resume_ck
    elif start_step > 0:
        for _ in range(start_step):
            sched.step()

    rem_steps = max(0, eff_steps - start_step)
    ds = ShardedGenshinDataset(
        out_dir / "clips",
        meta["jobs"],
        c_dim=c_dim,
        seg_frames=eff_seg,
        target_only=target_only,
        aug_prob=0.65 if target_only else 0.55,
        fem_sample_prob=0.68,
        length=(rem_steps + 50) * eff_bsz,
    )
    loader = DataLoader(
        ds,
        batch_size=eff_bsz,
        num_workers=0 if dry_run else 6,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(not dry_run),
        prefetch_factor=None if dry_run else 3,
    )

    if rank == 0:
        n_p = sum(p.numel() for p in net.parameters())
        logger.info(
            "[%s] Training %.1fM params steps %d->%d (bsz=%d/gpu, ddp=%s, clips=%d, target_only=%s, save_every=%.1fm)...",
            run_name, n_p / 1e6, start_step + 1, eff_steps, eff_bsz, use_ddp, len(ds.train_jobs), target_only, save_every_minutes,
        )

    use_bf16 = device.type == "cuda"
    ema_decay = 0.996 if target_only else 0.9985
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    pusher = AsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run) if rank == 0 else None
    t0 = time.perf_counter()
    last_save_t = time.monotonic()
    it_loader = iter(loader)

    for step in range(start_step + 1, eff_steps + 1):
        b_cpu = next(it_loader)
        batch = {
            "mel_norm": (b_cpu["mel"].to(device, non_blocking=True) - mel_mean) / mel_std,
            "ref_mel_norm": (b_cpu["ref"].to(device, non_blocking=True) - mel_mean) / mel_std,
            "f0": b_cpu["f0"].to(device, non_blocking=True),
            "uv": b_cpu["uv"].to(device, non_blocking=True),
            "rms": b_cpu["rms"].to(device, non_blocking=True),
            "c_in": b_cpu["c_in"].to(device, non_blocking=True),
            "c_orig": b_cpu["c_orig"].to(device, non_blocking=True),
            "valid_weight": b_cpu["valid_weight"].to(device, non_blocking=True),
            "has_pair": b_cpu["has_pair"].to(device, non_blocking=True),
            "speaker_id": b_cpu["speaker_id"].to(device, non_blocking=True),
            "is_female": b_cpu["is_female"].to(device, non_blocking=True),
        }

        if warm_resume_warmup_steps > 0 and (step - start_step) <= warm_resume_warmup_steps:
            # Smoothly ramp LR from 0.15x -> 1.0x of the exact cosine LR while fresh Adam moments warm up
            base_cos_lrs = sched.get_last_lr()
            mult = 0.15 + 0.85 * ((step - start_step) / float(warm_resume_warmup_steps))
            for pg, blr in zip(opt.param_groups, base_cos_lrs, strict=True):
                pg["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss_fm, loss_sharp, loss_inv, c_clean, z_bn = ddp_net(batch, sharp_weight=0.15)

            loss_grl = torch.tensor(0.0, device=device)
            if ddp_grl is not None:
                ramp = min(1.0, step / 4000.0)
                g_log, s_log = ddp_grl(c_clean, z_bn, 0.40 * ramp, 0.20 * ramp)
                lg = F.binary_cross_entropy_with_logits(g_log, batch["is_female"])
                ls = F.cross_entropy(s_log, batch["speaker_id"])
                loss_grl = 0.12 * lg + 0.04 * ls

            loss = loss_fm + 0.15 * loss_sharp + 0.30 * loss_inv + loss_grl

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if rank == 0 and ema_net is not None:
            _update_ema(ema_net, net, decay=ema_decay if step > 500 else 0.98)

        steps_done_this_run = step - start_step
        if rank == 0 and (steps_done_this_run == 1 or step % (10 if dry_run else 1000) == 0 or step == eff_steps):
            el = time.perf_counter() - t0
            logger.info(
                "[%s] step %d/%d | fm=%.4f sharp=%.4f inv=%.4f grl=%.4f | %.1f it/s",
                run_name, step, eff_steps,
                float(loss_fm.detach()), float(loss_sharp.detach()),
                float(loss_inv.detach()), float(loss_grl.detach()),
                steps_done_this_run / max(el, 1e-3),
            )

        # Strict <=15-min wall-clock rolling resumable checkpoint -> HF (and mid-step in dry_run to test path!)
        should_roll = (
            rank == 0
            and ema_net is not None
            and pusher is not None
            and step < eff_steps
            and ((dry_run and step == eff_steps // 2) or (not dry_run and (time.monotonic() - last_save_t) >= save_every_sec))
        )
        if should_roll:
            last_save_t = time.monotonic()
            payload = {
                "run_name": run_name, "step": step, "c_dim": c_dim, "bottleneck": bn,
                "dim": dim, "num_layers": layers, "num_heads": heads,
                "num_speakers": len(speakers), "spk_name_to_id": meta["spk_name_to_id"],
                "mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"],
                "f0_stats_by_spk": meta["f0_stats_by_spk"],
                "state_dict": _state_to_bf16(net.state_dict()),
                "ema_state_dict": _state_to_bf16(ema_net.state_dict()),
                "grl_state_dict": _state_to_bf16(grl_disc.state_dict()) if grl_disc is not None else None,
                "opt_state_dict": _opt_state_to_bf16(opt.state_dict()),
                "sched_state_dict": sched.state_dict(),
            }
            pusher.save_and_push_async(resume_path, payload, f"{hf_prefix}/checkpoints/{resume_path.name}")

    if rank == 0 and ema_net is not None:
        if pusher is not None:
            pusher.wait()
        save_and_push_ckpt(
            ckpt_path,
            {
                "run_name": run_name, "step": eff_steps, "c_dim": c_dim, "bottleneck": bn,
                "dim": dim, "num_layers": layers, "num_heads": heads,
                "num_speakers": len(speakers), "spk_name_to_id": meta["spk_name_to_id"],
                "mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"],
                "f0_stats_by_spk": meta["f0_stats_by_spk"],
                "ema_state_dict": _state_to_bf16(ema_net.state_dict()),
            },
            hf_repo=hf_repo,
            hf_rel_path=f"{hf_prefix}/checkpoints/{ckpt_path.name}",
            dry_run=dry_run,
        )

    if use_ddp:
        dist.barrier()
        dist.destroy_process_group()
    del net, ema_net, grl_disc, opt
    free_gpu()
    return ckpt_path


# ---------------------------------------------------------------------------
# 7. Stage 2b: Stronger LongCtx-DeclinationUndo-F0 on ALL 64 Female Speakers!
# ---------------------------------------------------------------------------

def stage_train_f0_64fem(
    out_dir: Path,
    *,
    steps: int = 10_000,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MINUTES,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v4",
    dry_run: bool = False,
) -> Path:
    """Train stronger (max_delta=0.60) 7.7s LongCtx F0 refiner across ALL 64 Japanese female speakers."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "longctx_f0_64fem.pt"
    if ckpt_path.exists():
        logger.info("Reusing existing %s", ckpt_path)
        return ckpt_path

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    c_dim = int(meta["c_dim"])
    f0_stats = meta["f0_stats_by_spk"]

    fem_jobs = [j for j in meta["jobs"] if j["split"] == "train" and j["is_female"]]
    fem_by_spk: dict[str, list[dict[str, Any]]] = {}
    for j in fem_jobs:
        fem_by_spk.setdefault(j["speaker"], []).append(j)
    fem_spks = list(fem_by_spk.keys())
    target_spks = [s for s in EVAL_TARGET_FEMALES if s in fem_by_spk]

    dim = 64 if dry_run else 256
    layers = 2 if dry_run else 6
    refiner = StrongerLongCtxF0Refiner(len(meta["speakers"]), content_dim=c_dim, dim=dim, num_layers=layers, max_delta=0.60).to(device)
    opt = torch.optim.AdamW(refiner.parameters(), lr=3e-4, weight_decay=1e-2)
    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else 16
    eff_seg = 96 if dry_run else 720
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=2e-5)

    resume_path = ckpt_dir / "longctx_f0_64fem_resume.pt"
    start_step = 0
    if resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        refiner.load_state_dict({k: v.float() for k, v in rck["state_dict"].items()}, strict=True)
        if rck.get("opt_state_dict") is not None:
            opt.load_state_dict(_opt_state_to_fp32(rck["opt_state_dict"]))
        if rck.get("sched_state_dict") is not None:
            sched.load_state_dict(rck["sched_state_dict"])
        start_step = int(rck.get("step", 0))
        logger.info("[LongCtxF0-64fem] TRUE-RESUMING from %s at step %d/%d!", resume_path.name, start_step, eff_steps)

    logger.info("[LongCtxF0-64fem] Training steps %d->%d on %d clips across %d female speakers (max_delta=0.60)...", start_step + 1, eff_steps, len(fem_jobs), len(fem_spks))
    use_bf16 = device.type == "cuda"
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    pusher = AsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run)
    t0 = time.perf_counter()
    last_save_t = time.monotonic()

    for step in range(start_step + 1, eff_steps + 1):
        f0_z_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        rms_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        c_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
        spk_b = torch.zeros((eff_bsz,), dtype=torch.long)

        for bi in range(eff_bsz):
            spk = random.choice(target_spks) if (target_spks and random.random() < 0.45) else random.choice(fem_spks)
            pool = fem_by_spk[spk]
            j1, j2 = random.choice(pool), random.choice(pool)
            st_m = f0_stats[spk]
            lm, ls = float(st_m["log_mean"]), float(st_m["log_std"])

            pf, pu, pr, pc = [], [], [], []
            for jj in (j1, j2):
                d = torch.load(clips_dir / f"{jj['clip_idx']:06d}.pt", weights_only=False)
                t_i = d["mel"].shape[-1]
                f0_i, uv_i = d["f0"].float(), d["uv"].float()
                v = (f0_i > 40.0) & (uv_i > 0.5)
                zi = torch.where(v, ((torch.log(f0_i.clamp_min(1.0)) - lm) / max(ls, 0.08)).clamp(-3.0, 3.0), torch.zeros_like(f0_i))
                pf.append(zi)
                pu.append(uv_i)
                pr.append(d["rms"].float())
                pc.append(norm_kotoba(d["c"], t_i))
                pf.append(torch.zeros((1, 20)))
                pu.append(torch.zeros((1, 20)))
                pr.append(torch.full((1, 20), -2.0))
                pc.append(torch.zeros((c_dim, 20)))

            zf, uvf, rmsf, cf = torch.cat(pf, -1), torch.cat(pu, -1), torch.cat(pr, -1), torch.cat(pc, -1)
            t_tot = zf.shape[-1]
            if t_tot >= eff_seg:
                st = random.randint(0, t_tot - eff_seg)
                f0_z_b[bi].copy_(zf[:, st : st + eff_seg])
                uv_b[bi].copy_(uvf[:, st : st + eff_seg])
                rms_b[bi].copy_(rmsf[:, st : st + eff_seg])
                c_b[bi].copy_(cf[:, st : st + eff_seg])
            else:
                f0_z_b[bi, :, :t_tot].copy_(zf)
                uv_b[bi, :, :t_tot].copy_(uvf)
                rms_b[bi, :, :t_tot].copy_(rmsf)
                c_b[bi, :, :t_tot].copy_(cf)
            spk_b[bi] = int(j1["speaker_id"])

        f0_gt = f0_z_b.to(device)
        uv_t = uv_b.to(device)
        rms_t = rms_b.to(device)
        c_t = c_b.to(device)
        spk_t = spk_b.to(device)
        f0_corr = corrupt_female_f0_like_male(f0_gt, uv_t)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred = refiner(f0_corr, uv_t, rms_t, c_t, spk_t)
            vm = uv_t > 0.5
            lv = F.smooth_l1_loss(pred[vm], f0_gt[vm]) if vm.any() else pred.sum() * 0.0
            bv = (uv_t[:, :, 1:] > 0.5) & (uv_t[:, :, :-1] > 0.5)
            ls_loss = F.l1_loss((pred[:, :, 1:] - pred[:, :, :-1])[bv], (f0_gt[:, :, 1:] - f0_gt[:, :, :-1])[bv]) if bv.any() else pred.sum() * 0.0
            loss = lv + 0.5 * ls_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step - start_step) == 1 or step % (10 if dry_run else 2000) == 0 or step == eff_steps:
            logger.info("[LongCtxF0-64fem] step %d/%d | val=%.4f slope=%.4f | %.1fs", step, eff_steps, float(lv.detach()), float(ls_loss.detach()), time.perf_counter() - t0)

        if step < eff_steps and ((dry_run and step == eff_steps // 2) or (not dry_run and (time.monotonic() - last_save_t) >= save_every_sec)):
            last_save_t = time.monotonic()
            pusher.save_and_push_async(
                resume_path,
                {
                    "step": step, "dim": dim, "num_layers": layers, "c_dim": c_dim,
                    "num_speakers": len(meta["speakers"]), "max_delta": 0.60,
                    "state_dict": _state_to_bf16(refiner.state_dict()),
                    "opt_state_dict": _opt_state_to_bf16(opt.state_dict()),
                    "sched_state_dict": sched.state_dict(),
                },
                f"{hf_prefix}/checkpoints/{resume_path.name}",
            )

    pusher.wait()
    save_and_push_ckpt(
        ckpt_path,
        {
            "dim": dim, "num_layers": layers, "c_dim": c_dim, "num_speakers": len(meta["speakers"]),
            "max_delta": 0.60, "state_dict": _state_to_bf16(refiner.state_dict()),
        },
        hf_repo=hf_repo,
        hf_rel_path=f"{hf_prefix}/checkpoints/{ckpt_path.name}",
        dry_run=dry_run,
    )
    del refiner, opt
    free_gpu()
    return ckpt_path


# ---------------------------------------------------------------------------
# 8. Stage 2c: NOVEL Reverse-Parallel Back-Translation One-to-One!
# ---------------------------------------------------------------------------

def _load_vib_vc(ckpt_path: Path, device: torch.device) -> tuple[VIBSharpVFlowVC, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = VIBSharpVFlowVC(
        ck["num_speakers"], content_dim=ck["c_dim"], bottleneck=ck["bottleneck"],
        dim=ck["dim"], num_layers=ck["num_layers"], num_heads=ck["num_heads"],
    ).to(device)
    m.load_state_dict({k: v.float() for k, v in ck["ema_state_dict"].items()}, strict=True)
    return m, ck


def stage_reverse_parallel_one2one(
    out_dir: Path,
    *,
    src_male: str,
    targets: list[str],
    base_ckpt: Path,
    rev_steps: int = 1500,
    fwd_steps: int = 3500,
    n_synth_pairs: int = 500,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MINUTES,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v4",
    dry_run: bool = False,
) -> dict[str, tuple[Path, Path]]:
    """Reverse-Parallel Back-Translation One-to-One (Breaks the Forward Teacher Ceiling!).

    Fault-tolerant under <=15-min recomputable limit:
      - Caches & uploads compact `revbt_pairs_<src_male>.pt` right after Step B (~12-15 min)
      - Skips any target whose final `mp`/`cp` already exists
      - Rolling <=15-min `<mp.stem>_resume.pt` checkpoint + async HF push inside Step D
    """
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)
    f0_stats = meta["f0_stats_by_spk"]
    spk_name_to_id = meta["spk_name_to_id"]
    src_sid = int(spk_name_to_id[src_male])
    c_dim = int(meta["c_dim"])
    job_by_idx = {int(j["clip_idx"]): j for j in meta["jobs"]}

    adapt_jobs = [j for j in meta["jobs"] if j["split"] == "one2one_adapt" and j["speaker"] == src_male]
    assert adapt_jobs, f"No one2one_adapt clips for {src_male}!"

    # Check if all target outputs already exist
    results: dict[str, tuple[Path, Path]] = {}
    all_done = True
    for tgt in targets:
        mp = ckpt_dir / f"revbt_{src_male.lower()}_to_{tgt.lower()}.pt"
        cp = ckpt_dir / f"coral_{src_male.lower()}_to_{tgt.lower()}.pt"
        results[tgt] = (mp, cp)
        if not (mp.exists() and cp.exists()):
            all_done = False
    if all_done:
        logger.info("[RevBT %s] Reusing all existing Reverse-Parallel checkpoints.", src_male)
        return results

    eff_bsz = 4 if dry_run else 16
    eff_seg = 64 if dry_run else 192
    use_bf16 = device.type == "cuda"
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    # Preload adapt clips into RAM (~200 clips = ~160 MB, instant sampling!)
    adapt_data = [torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False) for j in adapt_jobs]

    pairs_cache_path = ckpt_dir / f"revbt_pairs_{src_male.lower()}.pt"
    base_ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    synth_pairs_by_tgt: dict[str, list[dict[str, Any]]] = {}

    if pairs_cache_path.exists():
        logger.info("[RevBT %s] Reusing cached reverse-parallel pairs from %s (skipping Steps A & B!)", src_male, pairs_cache_path.name)
        pc = torch.load(pairs_cache_path, map_location="cpu", weights_only=False)
        for tgt in targets:
            plist = []
            for clip_idx, c_sm in pc["pairs_by_tgt"][tgt]:
                j = job_by_idx[int(clip_idx)]
                d = torch.load(clips_dir / f"{int(clip_idx):06d}.pt", weights_only=False)
                plist.append({"c_synth_male": c_sm, "real_data": d, "job": j})
            synth_pairs_by_tgt[tgt] = plist
    else:
        # --- STEP A: Adapt MassiveBase -> Reverse VC (Any -> src_male) on unlabelled adapt clips ---
        rev_net, base_ck = _load_vib_vc(base_ckpt, device)
        rev_net.train()
        opt_rev = torch.optim.AdamW(rev_net.parameters(), lr=1.0e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
        eff_rev_steps = 15 if dry_run else rev_steps

        logger.info("[RevBT %s] Step A: Adapting Reverse VC (Any -> %s) on %d unlabelled clips for %d steps...", src_male, src_male, len(adapt_jobs), eff_rev_steps)
        t0 = time.perf_counter()

        for step in range(1, eff_rev_steps + 1):
            mel_b = torch.full((eff_bsz, BIGVGAN_N_MELS, eff_seg), MEL_SILENCE_VAL, dtype=torch.float32)
            ref_b = torch.full((eff_bsz, BIGVGAN_N_MELS, eff_seg), MEL_SILENCE_VAL, dtype=torch.float32)
            f0_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
            uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
            rms_b = torch.full((eff_bsz, 1, eff_seg), -2.0, dtype=torch.float32)
            c_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
            vw_b = torch.full((eff_bsz, 1, eff_seg), 0.25, dtype=torch.float32)

            for bi in range(eff_bsz):
                d = random.choice(adapt_data)
                mel = d["mel"].float()
                t_tot = mel.shape[-1]
                c_n = norm_kotoba(d["c"], t_tot)
                if t_tot >= eff_seg:
                    st = random.randint(0, t_tot - eff_seg)
                    sl = slice(st, st + eff_seg)
                    mel_b[bi].copy_(mel[:, sl])
                    f0_b[bi].copy_(d["f0"][:, sl].float())
                    uv_b[bi].copy_(d["uv"][:, sl].float())
                    rms_b[bi].copy_(d["rms"][:, sl].float())
                    c_b[bi].copy_(c_n[:, sl])
                    vw_b[bi].fill_(1.0)
                else:
                    mel_b[bi, :, :t_tot].copy_(mel)
                    f0_b[bi, :, :t_tot].copy_(d["f0"].float())
                    uv_b[bi, :, :t_tot].copy_(d["uv"].float())
                    rms_b[bi, :, :t_tot].copy_(d["rms"].float())
                    c_b[bi, :, :t_tot].copy_(c_n)
                    vw_b[bi, :, :t_tot].fill_(1.0)
                rm = random.choice(adapt_data)["mel"].float()
                rt = rm.shape[-1]
                if rt >= eff_seg:
                    rst = random.randint(0, rt - eff_seg)
                    ref_b[bi].copy_(rm[:, rst : rst + eff_seg])
                else:
                    ref_b[bi, :, :rt].copy_(rm)

            batch = {
                "mel_norm": (mel_b.to(device) - mel_mean) / mel_std,
                "ref_mel_norm": (ref_b.to(device) - mel_mean) / mel_std,
                "f0": f0_b.to(device), "uv": uv_b.to(device), "rms": rms_b.to(device),
                "valid_weight": vw_b.to(device),
                "speaker_id": torch.full((eff_bsz,), src_sid, device=device, dtype=torch.long),
            }
            opt_rev.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                cc, _ = rev_net.purify_content(c_b.to(device))
                lfm, lsh = rev_net.training_losses(batch, cc, sharp_weight=0.10)
                loss = lfm + 0.10 * lsh
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rev_net.parameters(), 1.0)
            opt_rev.step()
            if step == 1 or step % (10 if dry_run else 500) == 0 or step == eff_rev_steps:
                logger.info("[RevBT %s] Reverse VC step %d/%d | fm=%.4f | %.1fs", src_male, step, eff_rev_steps, float(lfm.detach()), time.perf_counter() - t0)

        rev_net.eval()
        del opt_rev
        free_gpu()

        # Pick reference male mel (~3s) for reverse synthesis
        ref_m = min(adapt_data[:30], key=lambda d: abs(d["mel"].shape[-1] - 280))["mel"].float().to(device)
        ref_m_n = ((ref_m[:, : min(ref_m.shape[-1], 280)] - mel_mean) / mel_std).unsqueeze(0)
        src_st = f0_stats[src_male]
        spk_m_t = torch.tensor([src_sid], device=device, dtype=torch.long)

        # --- STEP B: Convert 500 REAL studio clips of each target female -> synth_Male! ---
        vocoder = None if dry_run else BigVGANv2Vocoder(use_pretrained=True).to(device).eval()
        kotoba = BatchedKotobaExtractor(device=device, dry_run=dry_run)

        compact_pairs_by_tgt: dict[str, list[tuple[int, Tensor]]] = {}
        for tgt in targets:
            tgt_jobs = [j for j in meta["jobs"] if j["split"] == "train" and j["speaker"] == tgt]
            rng_l = random.Random(42 + hash(tgt) % 999)
            rng_l.shuffle(tgt_jobs)
            picked = tgt_jobs[: (6 if dry_run else min(n_synth_pairs, len(tgt_jobs)))]
            tgt_st = f0_stats[tgt]

            logger.info("[RevBT %s -> %s] Step B: Converting %d REAL %s studio clips INTO %s's voice...", src_male, tgt, len(picked), tgt, src_male)
            t_b = time.perf_counter()
            synth_wavs: list[np.ndarray] = []
            raw_records: list[dict[str, Any]] = []

            for idx_p, j in enumerate(picked):
                d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
                nf = d["mel"].shape[-1]
                c_in = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
                f0_down = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), tgt_st, src_st, strength=0.0)
                f0_t = torch.from_numpy(f0_down).view(1, 1, nf).to(device)
                uv_t = d["uv"].float().unsqueeze(0).to(device)
                rms_t = d["rms"].float().unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    cc, _ = rev_net.purify_content(c_in)
                    mel_m_n = rev_net.sample_mel_norm(
                        c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                        speaker_id=spk_m_t, ref_mel_norm=ref_m_n,
                        steps=4 if dry_run else 10, cfg_scale=1.5, seed=500 + idx_p,
                    )
                    mel_m = mel_m_n.float() * mel_std + mel_mean
                    if dry_run or vocoder is None:
                        dur_s = nf * BIGVGAN_HOP / SR
                        wav_m = (0.25 * np.sin(2 * np.pi * 120.0 * np.linspace(0, dur_s, int(dur_s * SR), dtype=np.float32))).astype(np.float32)
                    else:
                        wav_m = vocoder(mel_m).squeeze().detach().cpu().numpy().astype(np.float32)
                synth_wavs.append(wav_m)
                raw_records.append({"job": j, "real_data": d})

            c_synth_list = kotoba.extract_batch(synth_wavs, batch_size=32)
            pairs_list = []
            compact_list: list[tuple[int, Tensor]] = []
            for rec, c_sm in zip(raw_records, c_synth_list, strict=True):
                c_sm_bf16 = c_sm.detach().cpu().to(torch.bfloat16)
                pairs_list.append({
                    "c_synth_male": c_sm_bf16,
                    "real_data": rec["real_data"],
                    "job": rec["job"],
                })
                compact_list.append((int(rec["job"]["clip_idx"]), c_sm_bf16))
            synth_pairs_by_tgt[tgt] = pairs_list
            compact_pairs_by_tgt[tgt] = compact_list
            logger.info("[RevBT %s -> %s] Synthesized & re-encoded %d exact parallel pairs in %.1fs!", src_male, tgt, len(pairs_list), time.perf_counter() - t_b)

        # Immediately persist & upload compact Step B pairs (<15-min recomputable limit!)
        save_and_push_ckpt(
            pairs_cache_path,
            {"src_male": src_male, "targets": list(targets), "pairs_by_tgt": compact_pairs_by_tgt},
            hf_repo=hf_repo,
            hf_rel_path=f"{hf_prefix}/checkpoints/{pairs_cache_path.name}",
            dry_run=dry_run,
        )
        del rev_net, vocoder, kotoba
        free_gpu()

    # --- STEP C & D: Fine-tune FULL 177M Forward Specialist per Target onto 100% REAL Target Mels! ---
    for tgt in targets:
        mp, cp = results[tgt]
        if mp.exists() and cp.exists():
            logger.info("[RevBT %s -> %s] Reusing existing %s & %s", src_male, tgt, mp.name, cp.name)
            continue

        tgt_sid = int(spk_name_to_id[tgt])
        spec_init = ckpt_dir / f"{tgt.lower()}_specialist_168m.pt"
        init_p = spec_init if spec_init.exists() else base_ckpt

        fwd_net, _ = _load_vib_vc(init_p, device)
        ema_fwd = copy.deepcopy(fwd_net).eval()
        pairs = synth_pairs_by_tgt[tgt]

        # Step C: Fit CORAL aligning Real src_male -> synth_Male in raw Kotoba space (closes any tiny synth/real gap!)
        if not cp.exists():
            with torch.no_grad():
                real_m_feats = [norm_kotoba(d["c"], d["mel"].shape[-1]) for d in adapt_data[:80]]
                synth_m_feats = [norm_kotoba(p["c_synth_male"], p["real_data"]["mel"].shape[-1]) for p in pairs[:80]]
            coral_real2synth = fit_coral_transport(real_m_feats, synth_m_feats, reg=0.08)
            save_and_push_ckpt(
                cp,
                {"src_male": src_male, "target_speaker": tgt, "coral_real2synth": coral_real2synth},
                hf_repo=hf_repo,
                hf_rel_path=f"{hf_prefix}/checkpoints/{cp.name}",
                dry_run=dry_run,
            )

        # Step D: Full 177M fine-tune on 72% Reverse-Parallel (synth_Male -> REAL Target Mel) + 28% Real Target Replay!
        fwd_net.train()
        opt_f = torch.optim.AdamW(fwd_net.parameters(), lr=6.0e-5, betas=(0.9, 0.98), weight_decay=1e-2, fused=(device.type == "cuda"))
        eff_fwd_steps = 20 if dry_run else fwd_steps
        sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=max(1, eff_fwd_steps), eta_min=8e-6)

        fwd_resume_p = ckpt_dir / f"{mp.stem}_resume.pt"
        start_step = 0
        if fwd_resume_p.exists():
            rck = torch.load(fwd_resume_p, map_location="cpu", weights_only=False)
            fwd_net.load_state_dict({k: v.float() for k, v in rck["state_dict"].items()}, strict=True)
            ema_fwd.load_state_dict({k: v.float() for k, v in rck["ema_state_dict"].items()}, strict=True)
            if rck.get("opt_state_dict") is not None:
                opt_f.load_state_dict(_opt_state_to_fp32(rck["opt_state_dict"]))
            if rck.get("sched_state_dict") is not None:
                sched_f.load_state_dict(rck["sched_state_dict"])
            start_step = int(rck.get("step", 0))
            logger.info("[RevBT %s -> %s] TRUE-RESUMING from %s at step %d/%d!", src_male, tgt, fwd_resume_p.name, start_step, eff_fwd_steps)

        logger.info("[RevBT %s -> %s] Step D: Fine-tuning FULL 177M model onto 100%% REAL %s mels (steps %d->%d)...", src_male, tgt, tgt, start_step + 1, eff_fwd_steps)
        pusher = AsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run)
        t_d = time.perf_counter()
        last_save_t = time.monotonic()

        for step in range(start_step + 1, eff_fwd_steps + 1):
            mel_b = torch.full((eff_bsz, BIGVGAN_N_MELS, eff_seg), MEL_SILENCE_VAL, dtype=torch.float32)
            ref_b = torch.full((eff_bsz, BIGVGAN_N_MELS, eff_seg), MEL_SILENCE_VAL, dtype=torch.float32)
            f0_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
            uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
            rms_b = torch.full((eff_bsz, 1, eff_seg), -2.0, dtype=torch.float32)
            c_in_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
            c_orig_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
            vw_b = torch.full((eff_bsz, 1, eff_seg), 0.25, dtype=torch.float32)

            for bi in range(eff_bsz):
                pp = random.choice(pairs)
                rd = pp["real_data"]
                mel = rd["mel"].float()
                t_tot = mel.shape[-1]
                c_real = norm_kotoba(rd["c"], t_tot)
                if random.random() < 0.72:
                    c_in = norm_kotoba(pp["c_synth_male"], t_tot)
                elif rd.get("c_aug") is not None and random.random() < 0.50:
                    c_in = norm_kotoba(rd["c_aug"], t_tot)
                else:
                    c_in = c_real

                if t_tot >= eff_seg:
                    st = random.randint(0, t_tot - eff_seg)
                    sl = slice(st, st + eff_seg)
                    mel_b[bi].copy_(mel[:, sl])
                    f0_b[bi].copy_(rd["f0"][:, sl].float())
                    uv_b[bi].copy_(rd["uv"][:, sl].float())
                    rms_b[bi].copy_(rd["rms"][:, sl].float())
                    c_in_b[bi].copy_(c_in[:, sl])
                    c_orig_b[bi].copy_(c_real[:, sl])
                    vw_b[bi].fill_(1.0)
                else:
                    mel_b[bi, :, :t_tot].copy_(mel)
                    f0_b[bi, :, :t_tot].copy_(rd["f0"].float())
                    uv_b[bi, :, :t_tot].copy_(rd["uv"].float())
                    rms_b[bi, :, :t_tot].copy_(rd["rms"].float())
                    c_in_b[bi, :, :t_tot].copy_(c_in)
                    c_orig_b[bi, :, :t_tot].copy_(c_real)
                    vw_b[bi, :, :t_tot].fill_(1.0)

                rm = random.choice(pairs)["real_data"]["mel"].float()
                rt = rm.shape[-1]
                if rt >= eff_seg:
                    rst = random.randint(0, rt - eff_seg)
                    ref_b[bi].copy_(rm[:, rst : rst + eff_seg])
                else:
                    ref_b[bi, :, :rt].copy_(rm)

            batch = {
                "mel_norm": (mel_b.to(device) - mel_mean) / mel_std,
                "ref_mel_norm": (ref_b.to(device) - mel_mean) / mel_std,
                "f0": f0_b.to(device), "uv": uv_b.to(device), "rms": rms_b.to(device),
                "valid_weight": vw_b.to(device),
                "speaker_id": torch.full((eff_bsz,), tgt_sid, device=device, dtype=torch.long),
            }
            opt_f.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                c_clean, z_bn = fwd_net.purify_content(c_in_b.to(device))
                with torch.no_grad():
                    c_tgt, z_tgt = fwd_net.purify_content(c_orig_b.to(device))
                lfm, lsh = fwd_net.training_losses(batch, c_clean, sharp_weight=0.15)
                linv = F.l1_loss(c_clean, c_tgt) + (1.0 - F.cosine_similarity(c_clean, c_tgt, dim=1)).mean() + 0.5 * F.l1_loss(z_bn, z_tgt)
                loss = lfm + 0.15 * lsh + 0.40 * linv

            loss.backward()
            torch.nn.utils.clip_grad_norm_(fwd_net.parameters(), 1.0)
            opt_f.step()
            sched_f.step()
            _update_ema(ema_fwd, fwd_net, decay=0.995 if step > 200 else 0.98)

            if (step - start_step) == 1 or step % (10 if dry_run else 1000) == 0 or step == eff_fwd_steps:
                logger.info(
                    "[RevBT %s -> %s] step %d/%d | fm=%.4f sharp=%.4f inv=%.4f | %.1fs",
                    src_male, tgt, step, eff_fwd_steps,
                    float(lfm.detach()), float(lsh.detach()), float(linv.detach()), time.perf_counter() - t_d,
                )

            if step < eff_fwd_steps and ((dry_run and step == eff_fwd_steps // 2) or (not dry_run and (time.monotonic() - last_save_t) >= save_every_sec)):
                last_save_t = time.monotonic()
                pusher.save_and_push_async(
                    fwd_resume_p,
                    {
                        "run_name": mp.stem, "src_male": src_male, "target_speaker": tgt,
                        "step": step, "c_dim": c_dim, "bottleneck": base_ck["bottleneck"],
                        "dim": base_ck["dim"], "num_layers": base_ck["num_layers"], "num_heads": base_ck["num_heads"],
                        "num_speakers": base_ck["num_speakers"], "spk_name_to_id": spk_name_to_id,
                        "mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"],
                        "f0_stats_by_spk": f0_stats,
                        "state_dict": _state_to_bf16(fwd_net.state_dict()),
                        "ema_state_dict": _state_to_bf16(ema_fwd.state_dict()),
                        "opt_state_dict": _opt_state_to_bf16(opt_f.state_dict()),
                        "sched_state_dict": sched_f.state_dict(),
                    },
                    f"{hf_prefix}/checkpoints/{fwd_resume_p.name}",
                )

        pusher.wait()
        save_and_push_ckpt(
            mp,
            {
                "run_name": mp.stem, "src_male": src_male, "target_speaker": tgt,
                "step": eff_fwd_steps, "c_dim": c_dim, "bottleneck": base_ck["bottleneck"],
                "dim": base_ck["dim"], "num_layers": base_ck["num_layers"], "num_heads": base_ck["num_heads"],
                "num_speakers": base_ck["num_speakers"], "spk_name_to_id": spk_name_to_id,
                "mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"],
                "f0_stats_by_spk": f0_stats,
                "ema_state_dict": _state_to_bf16(ema_fwd.state_dict()),
            },
            hf_repo=hf_repo,
            hf_rel_path=f"{hf_prefix}/checkpoints/{mp.name}",
            dry_run=dry_run,
        )
        del fwd_net, ema_fwd, opt_f
        free_gpu()

    return results


# ---------------------------------------------------------------------------
# 9. Stage 3: Full Evaluation + Blind Web UI WITH TARGET REFERENCE VOICE!
# ---------------------------------------------------------------------------

def build_v4_blind_gallery(
    out_dir: Path,
    records: list[dict[str, Any]],
    tgt_ref_wavs: dict[str, str],
    *,
    tab_meta: list[tuple[str, str]] | None = None,
    title: str = "voicepaw2 exp_v4 — Massive 95-Speaker Genshin + Reverse-Parallel 1-to-1 Blind Test",
    subtitle: str = "100% Japanese Genshin studio corpus (~95 major characters, deepest males in base, fixed -11.5 padding, VIB-DeMasc + Harmonic Sharpness + Reverse-Parallel 1-to-1). Every card includes BOTH <b>SOURCE</b> and real <b>TARGET VOICE</b> reference audio!",
    store_key: str = "voicepaw2_exp_v4_ratings",
    html_name: str = "exp_v4_blind.html",
) -> Path:
    """Build 4-tab blind Web UI featuring BOTH SOURCE and TARGET VOICE reference players!"""
    gal_dir = out_dir / "gallery"
    aud_dir = gal_dir / "audio"
    aud_dir.mkdir(parents=True, exist_ok=True)

    # Copy target reference audio clips cleanly
    tgt_url_by_spk: dict[str, str] = {}
    for spk, wp in tgt_ref_wavs.items():
        if wp and Path(wp).exists():
            dst = aud_dir / f"tgt_{spk}.wav"
            w, sr = sf.read(wp, dtype="float32")
            if sr != SR:
                w = resample_audio(w, sr, SR)
            sf.write(dst, np.clip(w, -0.99, 0.99), SR, subtype="PCM_16")
            tgt_url_by_spk[spk] = f"audio/{dst.name}"

    src_url_by_key: dict[str, str] = {}
    for r in records:
        pk = r["pair_key"]
        if pk not in src_url_by_key and r.get("src_wav") and Path(r["src_wav"]).exists():
            sid = hashlib.sha256(f"src_{pk}".encode()).hexdigest()[:10]
            dst = aud_dir / f"src_{sid}.wav"
            w, sr = sf.read(r["src_wav"], dtype="float32")
            if sr != SR:
                w = resample_audio(w, sr, SR)
            sf.write(dst, np.clip(w, -0.99, 0.99), SR, subtype="PCM_16")
            src_url_by_key[pk] = f"audio/{dst.name}"

    rng = random.Random(20261221)
    if tab_meta is None:
        tab_meta = [
            ("rev_one2one", "Tab 1: Reverse-Parallel 1-to-1 vs Zero-Shot (Nahida & Furina)"),
            ("multi_target", "Tab 2: Multi-Target Zero-Shot (Nahida, Furina, Klee, Navia)"),
            ("pitch_64fem", "Tab 3: Pitch & Prosody (Linear vs Fujisaki vs LongCtx-64fem)"),
            ("tier0", "Tab 4: Tier 0 Sanity Gate (4 Target Females)"),
        ]
    first_tab_key = tab_meta[0][0]
    tabs_data: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in tab_meta}

    for tab_key, _ in tab_meta:
        tab_recs = [r for r in records if r.get("tab") == tab_key]
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for r in tab_recs:
            by_pair.setdefault(r["pair_key"], []).append(r)
        for pk, group in sorted(by_pair.items()):
            shuffled = list(group)
            rng.shuffle(shuffled)
            opts = []
            for idx, r in enumerate(shuffled):
                cid = hashlib.sha256(f"{tab_key}_{pk}_{r['system']}".encode()).hexdigest()[:10]
                dst = aud_dir / f"clip_{cid}.wav"
                shutil.copy2(r["wav_path"], dst)
                m = r.get("metrics", {})
                cer_val = m.get("cer", float("nan"))
                cer_s = f"{cer_val * 100:.0f}%" if (isinstance(cer_val, (int, float)) and math.isfinite(cer_val)) else "—"
                opts.append({
                    "id": cid,
                    "letter": chr(ord("A") + idx),
                    "audio": f"audio/{dst.name}",
                    "system": r["system"],
                    "tier": r["tier"],
                    "label": f"{r['tier']} | {r['system']}",
                    "stats": (
                        f"flat14={m.get('flat_1_4k', 0):.3f} | dF={m.get('mel_dF', 0):.3f} | "
                        f"SimT={m.get('sim_tgt', 0):.2f} | AntiM={m.get('anti_male_margin', 0):+.2f} | "
                        f"F0={m.get('conv_med_f0_hz', 0):.0f}Hz (r={m.get('f0_corr', 0):.2f}) | CER={cer_s}"
                    ),
                })
            first = group[0]
            tabs_data[tab_key].append({
                "pair_key": pk,
                "tier": first["tier"],
                "title": f"[{first['tier']}] {first['src_speaker']} -> {first['tgt_speaker']}",
                "text": first.get("gt_text", ""),
                "src_speaker": first["src_speaker"],
                "tgt_speaker": first["tgt_speaker"],
                "src_audio": src_url_by_key.get(pk, ""),
                "tgt_audio": tgt_url_by_spk.get(first["tgt_speaker"], ""),
                "options": opts,
            })

    tab_btns = "\n".join(
        f'  <button class="tab-btn{" active" if i == 0 else ""}" id="btn-{k}" onclick="switchTab(\'{k}\')">{lbl}</button>'
        for i, (k, lbl) in enumerate(tab_meta)
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1120px; margin: 22px auto; padding: 0 16px; background: #0f1117; color: #e6edf3; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #9aa4b2; font-size: 14px; margin-bottom: 16px; }}
  .tabs {{ display: flex; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }}
  .tab-btn {{ background: #161b22; color: #c9d1d9; border: 1px solid #30363d; border-radius: 8px; padding: 10px 16px; cursor: pointer; font-weight: 700; font-size: 14px; }}
  .tab-btn.active {{ background: #1f6feb; color: #fff; border-color: #388bfd; }}
  .bar {{ position: sticky; top: 0; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; z-index: 10; }}
  button.act {{ background: #238636; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }}
  button.act.sec {{ background: #30363d; }}
  .group {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 16px; margin-bottom: 18px; }}
  .ghead {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; border-bottom: 1px solid #262c36; padding-bottom: 12px; margin-bottom: 12px; }}
  .gtitle {{ font-weight: 700; font-size: 16px; color: #79c0ff; }}
  .gtext {{ color: #9aa4b2; font-size: 13px; margin-top: 4px; max-width: 520px; }}
  .refs {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .ref-box {{ display: flex; align-items: center; gap: 8px; background: #0d1117; padding: 6px 10px; border-radius: 8px; border: 1px solid #30363d; }}
  .ref-box.src span {{ font-size: 12px; color: #f0883e; font-weight: 700; }}
  .ref-box.tgt span {{ font-size: 12px; color: #a371f7; font-weight: 700; }}
  .ref-box audio {{ width: 230px; height: 32px; }}
  .opt {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; padding: 8px 10px; border-radius: 8px; background: #0d1117; margin-bottom: 8px; border: 1px solid #21262d; }}
  .letter {{ width: 28px; height: 28px; border-radius: 6px; background: #21262d; color: #e6edf3; display: flex; align-items: center; justify-content: center; font-weight: 800; }}
  .opt audio {{ width: 320px; height: 34px; }}
  .stars {{ display: flex; gap: 4px; }}
  .star {{ background: #21262d; border: 1px solid #30363d; color: #c9d1d9; padding: 5px 10px; border-radius: 6px; cursor: pointer; font-weight: 700; }}
  .star.sel {{ background: #f0883e; color: #000; border-color: #f0883e; }}
  .reveal {{ display: none; width: 100%; font-family: monospace; font-size: 12px; color: #7ee787; padding-left: 40px; }}
  .revealed .reveal {{ display: block; }}
  #summary {{ display: none; background: #161b22; border: 1px solid #238636; border-radius: 10px; padding: 16px; margin-top: 20px; white-space: pre-wrap; font-family: monospace; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="sub">{subtitle}</div>
<div class="tabs">
{tab_btns}
</div>
<div class="bar">
  <span id="prog">Rated: 0</span>
  <button class="act" onclick="revealAll()">Reveal &amp; Show Leaderboard</button>
  <button class="act sec" onclick="copySummary()">Copy Leaderboard</button>
  <button class="act sec" onclick="resetRatings()">Reset</button>
</div>
<div id="list"></div>
<div id="summary"></div>
<script>
const TABS = {json.dumps(tabs_data, ensure_ascii=False)};
const STORE = '{store_key}';
let ratings = JSON.parse(localStorage.getItem(STORE) || '{{}}');
let currentTab = '{first_tab_key}';
let isRevealed = false;
function allOpts() {{ const out = []; Object.values(TABS).forEach(gs => gs.forEach(g => g.options.forEach(o => out.push(o)))); return out; }}
function switchTab(t) {{
  currentTab = t;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('btn-' + t).classList.add('active');
  render();
}}
function render() {{
  const root = document.getElementById('list');
  root.innerHTML = '';
  const groups = TABS[currentTab] || [];
  groups.forEach(g => {{
    const div = document.createElement('div');
    div.className = 'group' + (isRevealed ? ' revealed' : '');
    let optsHtml = '';
    g.options.forEach(o => {{
      const cur = ratings[o.id] || 0;
      const btns = [1,2,3,4,5].map(n => `<button class="star ${{cur===n?'sel':''}}" onclick="rate('${{o.id}}',${{n}})">${{n}}</button>`).join('');
      optsHtml += `<div class="opt"><div class="letter">${{o.letter}}</div><audio controls preload="none" src="${{o.audio}}"></audio><div class="stars">${{btns}}</div><div class="reveal"><b>${{o.label}}</b> — ${{o.stats}}</div></div>`;
    }});
    const tgtBox = g.tgt_audio ? `<div class="ref-box tgt"><span>TARGET (${{g.tgt_speaker}})</span><audio controls preload="none" src="${{g.tgt_audio}}"></audio></div>` : '';
    div.innerHTML = `<div class="ghead"><div><div class="gtitle">${{g.title}}</div><div class="gtext">${{g.text || ''}}</div></div><div class="refs"><div class="ref-box src"><span>SOURCE (${{g.src_speaker}})</span><audio controls preload="none" src="${{g.src_audio}}"></audio></div>${{tgtBox}}</div></div>${{optsHtml}}`;
    root.appendChild(div);
  }});
  const tot = allOpts().length;
  const done = Object.keys(ratings).length;
  document.getElementById('prog').textContent = `Rated: ${{done}} / ${{tot}}`;
}}
function rate(id, n) {{ ratings[id] = n; localStorage.setItem(STORE, JSON.stringify(ratings)); render(); if (isRevealed) buildSummary(); }}
function buildSummary() {{
  let txt = '';
  Object.entries(TABS).forEach(([tab, gs]) => {{
    const bySys = {{}}, byTierSys = {{}};
    gs.forEach(g => g.options.forEach(o => {{
      if (!ratings[o.id]) return;
      (bySys[o.system] ||= []).push(ratings[o.id]);
      (byTierSys[o.tier + ' | ' + o.system] ||= []).push(ratings[o.id]);
    }}));
    const keys = Object.keys(bySys);
    if (!keys.length) return;
    txt += `=== TAB: ${{tab.toUpperCase()}} ===\\n`;
    keys.map(k => [k, bySys[k].reduce((a,b)=>a+b,0)/bySys[k].length, bySys[k].length])
      .sort((a,b)=>b[1]-a[1]).forEach(([k,m,n]) => {{ txt += `${{m.toFixed(2)}} / 5  (n=${{n}})  ${{k}}\\n`; }});
    txt += `--- By Tier ---\\n`;
    Object.keys(byTierSys).map(k => [k, byTierSys[k].reduce((a,b)=>a+b,0)/byTierSys[k].length, byTierSys[k].length])
      .sort((a,b)=>b[1]-a[1]).forEach(([k,m,n]) => {{ txt += `${{m.toFixed(2)}} / 5  (n=${{n}})  ${{k}}\\n`; }});
    txt += '\\n';
  }});
  const s = document.getElementById('summary');
  s.style.display = 'block';
  s.textContent = txt || 'No ratings yet.';
}}
function revealAll() {{ isRevealed = true; render(); buildSummary(); }}
function copySummary() {{ navigator.clipboard.writeText(document.getElementById('summary').textContent); }}
function resetRatings() {{ ratings = {{}}; localStorage.removeItem(STORE); isRevealed = false; document.getElementById('summary').style.display = 'none'; render(); }}
render();
</script>
</body>
</html>"""
    html_p = gal_dir / html_name
    html_p.write_text(html_doc, encoding="utf-8")
    return html_p


def stage_evaluate_all(
    out_dir: Path,
    *,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v4",
    dry_run: bool = False,
) -> Path:
    """Synthesize all 4 Genshin evaluation tabs, score with FourJudgeEvaluator, build gallery & push to HF."""
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    ck_dir = out_dir / "checkpoints"
    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)
    f0_stats = meta["f0_stats_by_spk"]
    spk_name_to_id = meta["spk_name_to_id"]
    jobs = meta["jobs"]

    base_net, _ = _load_vib_vc(ck_dir / "massive_base_95spk.pt", device)
    base_net.eval()

    spec_nets: dict[str, VIBSharpVFlowVC] = {}
    for tgt in SPECIALIST_TARGETS:
        sp = ck_dir / f"{tgt.lower()}_specialist_168m.pt"
        if sp.exists():
            m, _ = _load_vib_vc(sp, device)
            spec_nets[tgt] = m.eval()

    f0_ck = torch.load(ck_dir / "longctx_f0_64fem.pt", map_location="cpu", weights_only=False)
    f0_refiner = StrongerLongCtxF0Refiner(
        f0_ck["num_speakers"], f0_ck["c_dim"], f0_ck["dim"], f0_ck["num_layers"], max_delta=float(f0_ck.get("max_delta", 0.60)),
    ).to(device).eval()
    f0_refiner.load_state_dict({k: v.float() for k, v in f0_ck["state_dict"].items()}, strict=True)

    # Pick clean ~4s reference mel & wav for every target female (shown in Web UI & used as ref_mel!)
    ref_mel_by_tgt: dict[str, Tensor] = {}
    ref_wav_by_tgt: dict[str, str] = {}
    tgt_train_wavs: dict[str, list[Path]] = {}
    for tgt in EVAL_TARGET_FEMALES:
        t_jobs = [j for j in jobs if j["split"] == "train" and j["speaker"] == tgt]
        tgt_train_wavs[tgt] = [Path(j["wav_path"]) for j in t_jobs[:12]]
        best_j = None
        best_diff = 1e9
        for j in t_jobs[:40]:
            d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
            diff = abs(d["mel"].shape[-1] - 360)
            if diff < best_diff:
                best_diff = diff
                best_j = (j, d)
        if best_j is not None:
            j_ref, d_ref = best_j
            rm = d_ref["mel"].float().to(device)
            ref_mel_by_tgt[tgt] = ((rm[:, : min(rm.shape[-1], 320)] - mel_mean) / mel_std).unsqueeze(0)
            ref_wav_by_tgt[tgt] = j_ref["wav_path"]

    vocoder = None if dry_run else BigVGANv2Vocoder(use_pretrained=True).to(device).eval()
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    eval_steps = 4 if dry_run else 16

    def _f0_longctx(d: dict[str, Any], src_spk: str, tgt_spk: str) -> np.ndarray:
        f0_mid = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), f0_stats[src_spk], f0_stats[tgt_spk], strength=0.5)
        nf = d["mel"].shape[-1]
        uv_t = d["uv"].float().unsqueeze(0).to(device)
        rms_t = d["rms"].float().unsqueeze(0).to(device)
        c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        tgt_st = f0_stats[tgt_spk]
        lm, ls = float(tgt_st["log_mean"]), float(tgt_st["log_std"])
        v = (f0_mid > 40.0) & (d["uv"][0].numpy() > 0.5)
        z_in = np.where(v, np.clip((np.log(np.maximum(f0_mid, 1.0)) - lm) / max(ls, 0.08), -3.0, 3.0), 0.0).astype(np.float32)
        z_t = torch.from_numpy(z_in).view(1, 1, nf).to(device)
        t_sid = torch.tensor([int(spk_name_to_id[tgt_spk])], device=device, dtype=torch.long)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_out = f0_refiner(z_t, uv_t, rms_t, c_t, t_sid)[0, 0].float().cpu().numpy()
        out_hz = np.where(v, np.clip(np.exp(z_out * ls + lm), 135.0, 760.0), 0.0)
        return out_hz.astype(np.float32)

    def _synth(
        net: VIBSharpVFlowVC,
        d: dict[str, Any],
        f0_hz_np: np.ndarray,
        tgt_spk: str,
        out_p: Path,
        *,
        coral_in: dict[str, Tensor] | None = None,
        drop_rms_infer: bool = False,
        steps: int = eval_steps,
    ) -> float:
        nf = d["mel"].shape[-1]
        c_in = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        if coral_in is not None:
            c_in = apply_coral_transport(c_in, coral_in, alpha=0.65)
        f0_t = torch.from_numpy(f0_hz_np).view(1, 1, nf).to(device)
        uv_t = d["uv"].float().unsqueeze(0).to(device)
        rms_t = d["rms"].float().unsqueeze(0).to(device)
        t_sid = torch.tensor([int(spk_name_to_id[tgt_spk])], device=device, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cc, _ = net.purify_content(c_in)
            mel_n = net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=t_sid, ref_mel_norm=ref_mel_by_tgt[tgt_spk],
                steps=steps, cfg_scale=1.6, drop_rms_infer=drop_rms_infer, seed=42,
            )
            mel_hat = mel_n.float() * mel_std + mel_mean
            if dry_run or vocoder is None:
                dur_s = nf * BIGVGAN_HOP / SR
                wav = (0.25 * np.sin(2 * np.pi * 300.0 * np.linspace(0, dur_s, int(dur_s * SR), dtype=np.float32))).astype(np.float32)
            else:
                wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        dt = time.perf_counter() - t0
        sf.write(out_p, np.clip(wav, -0.99, 0.99), SR, subtype="PCM_16")
        return dt / max(len(wav) / SR, 1e-3)

    records: list[dict[str, Any]] = []

    def _add(tab: str, pk: str, tier: str, sys_n: str, j: dict[str, Any], tgt: str, wp: Path, rtf: float) -> None:
        records.append({
            "tab": tab, "pair_key": pk, "tier": tier, "system": sys_n,
            "src_speaker": j["speaker"], "tgt_speaker": tgt,
            "src_wav": j["wav_path"], "wav_path": str(wp),
            "gt_text": j.get("text", ""), "rtf": rtf,
        })

    # --- TAB 1: Reverse-Parallel Back-Translation 1-to-1 (Neuvillette & Childe -> Nahida & Furina) ---
    logger.info("Synthesizing Tab 1 (Reverse-Parallel 1-to-1 vs Zero-Shot)...")
    for src_m in ONE_TO_ONE_MALES_V4:
        test_jobs = [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == src_m][: (1 if dry_run else 2)]
        for tgt in SPECIALIST_TARGETS:
            rev_p = ck_dir / f"revbt_{src_m.lower()}_to_{tgt.lower()}.pt"
            cor_p = ck_dir / f"coral_{src_m.lower()}_to_{tgt.lower()}.pt"
            rev_net, _ = _load_vib_vc(rev_p, device)
            rev_net.eval()
            coral_in = torch.load(cor_p, map_location="cpu", weights_only=False)["coral_real2synth"]
            spec_net = spec_nets.get(tgt, base_net)

            for k, j in enumerate(test_jobs):
                d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
                f0_use = _f0_longctx(d, src_m, tgt)
                pk = f"t1_{src_m}_to_{tgt}_{k:02d}"
                tier = f"unseen_{src_m.lower()}_to_{tgt.lower()}"
                for sys_n, net_u, cor_u, dr_rms in [
                    ("01_massive_base_zeroshot", base_net, None, False),
                    ("02_target_specialist_zeroshot", spec_net, None, False),
                    ("03_revbt_1to1_full177m", rev_net, None, False),
                    ("04_revbt_1to1_plus_coral", rev_net, coral_in, False),
                    ("05_revbt_1to1_drop_src_rms", rev_net, coral_in, True),
                ]:
                    wp = wav_dir / f"{pk}_{sys_n}.wav"
                    rtf = _synth(net_u, d, f0_use, tgt, wp, coral_in=cor_u, drop_rms_infer=dr_rms)
                    _add("rev_one2one", pk, tier, sys_n, j, tgt, wp, rtf)
            del rev_net
            free_gpu()

    # --- TAB 2: Multi-Target Zero-Shot (Nahida, Furina, Klee, Navia) across Seen-Deep Dainsleif + Unseen Males ---
    logger.info("Synthesizing Tab 2 (Multi-Target Zero-Shot across Nahida, Furina, Klee, Navia)...")
    male_eval_jobs = [
        ("seen_deep_93hz", [j for j in jobs if j["split"] == "val" and j["speaker"] == SEEN_DEEP_EVAL_MALE][:1]),
        ("unseen_deep_127hz", [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == "Neuvillette"][:1]),
        ("unseen_normal_140hz", [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == "Childe"][:1]),
        ("unseen_smooth_130hz", [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == "Kaeya"][:1]),
    ]
    for tier, m_jobs in male_eval_jobs:
        if not m_jobs:
            continue
        j = m_jobs[0]
        d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        for tgt in EVAL_TARGET_FEMALES:
            f0_nn = _f0_longctx(d, j["speaker"], tgt)
            pk = f"t2_{j['speaker']}_to_{tgt}"
            opts_t2 = [
                ("massive_base_95spk_16step", base_net, False, eval_steps),
                ("massive_base_95spk_8step", base_net, False, 4 if dry_run else 8),
                ("massive_base_drop_rms", base_net, True, eval_steps),
            ]
            if tgt in spec_nets:
                opts_t2.append(("target_specialist_16step", spec_nets[tgt], False, eval_steps))
            for sys_n, net_u, dr_rms, nst in opts_t2:
                wp = wav_dir / f"{pk}_{sys_n}.wav"
                rtf = _synth(net_u, d, f0_nn, tgt, wp, drop_rms_infer=dr_rms, steps=nst)
                _add("multi_target", pk, tier, sys_n, j, tgt, wp, rtf)

    # --- TAB 3: Pitch & Prosody Comparison (Linear vs Fujisaki 0.5 vs LongCtx-F0-64fem) ---
    logger.info("Synthesizing Tab 3 (Pitch & Prosody across Nahida, Furina, Klee, Navia)...")
    for idx_t, tgt in enumerate(EVAL_TARGET_FEMALES):
        m_list = male_eval_jobs[idx_t % len(male_eval_jobs)][1]
        if not m_list:
            continue
        j = m_list[0]
        d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        src_st, tgt_st = f0_stats[j["speaker"]], f0_stats[tgt]
        f0_00 = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), src_st, tgt_st, strength=0.0)
        f0_05 = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), src_st, tgt_st, strength=0.5)
        f0_nn = _f0_longctx(d, j["speaker"], tgt)
        pk = f"t3_{j['speaker']}_to_{tgt}"
        net_u = spec_nets.get(tgt, base_net)
        for sys_n, f0_u in [
            ("pitch_00_linear", f0_00),
            ("pitch_05_fujisaki", f0_05),
            ("pitch_longctx_64fem_060", f0_nn),
        ]:
            wp = wav_dir / f"{pk}_{sys_n}.wav"
            rtf = _synth(net_u, d, f0_u, tgt, wp)
            _add("pitch_64fem", pk, f"tgt_{tgt.lower()}", sys_n, j, tgt, wp, rtf)

    # --- TAB 4: Tier 0 Sanity Gate across ALL 4 Target Females ---
    logger.info("Synthesizing Tab 4 (Tier 0 Sanity Gate across Nahida, Furina, Klee, Navia)...")
    for tgt in EVAL_TARGET_FEMALES:
        val_js = [j for j in jobs if j["split"] == "val" and j["speaker"] == tgt][:1]
        if not val_js:
            continue
        j = val_js[0]
        d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        pk = f"t4_tier0_{tgt}"
        w_gt, sr = sf.read(j["wav_path"], dtype="float32")
        if sr != SR:
            w_gt = resample_audio(w_gt, sr, SR)
        wp_o = wav_dir / f"{pk}_orig_gt.wav"
        sf.write(wp_o, np.clip(w_gt, -0.99, 0.99), SR, subtype="PCM_16")
        _add("tier0", pk, "tier0_same_fem", "orig_gt", j, tgt, wp_o, 0.0)

        wp_b = wav_dir / f"{pk}_bigvgan_gt.wav"
        if dry_run or vocoder is None:
            shutil.copy2(wp_o, wp_b)
        else:
            with torch.no_grad():
                wb = vocoder(d["mel"].float().unsqueeze(0).to(device)).squeeze().detach().cpu().numpy().astype(np.float32)
            sf.write(wp_b, np.clip(wb, -0.99, 0.99), SR, subtype="PCM_16")
        _add("tier0", pk, "tier0_same_fem", "bigvgan_gt", j, tgt, wp_b, 0.0)

        f0_gt = d["f0"][0].float().numpy()
        wp_base = wav_dir / f"{pk}_massive_base_95spk.wav"
        rtf = _synth(base_net, d, f0_gt, tgt, wp_base)
        _add("tier0", pk, "tier0_same_fem", "massive_base_95spk", j, tgt, wp_base, rtf)
        if tgt in spec_nets:
            wp_sp = wav_dir / f"{pk}_target_specialist.wav"
            rtf = _synth(spec_nets[tgt], d, f0_gt, tgt, wp_sp)
            _add("tier0", pk, "tier0_same_fem", "target_specialist", j, tgt, wp_sp, rtf)

    del base_net, spec_nets, f0_refiner, vocoder
    free_gpu()

    if not dry_run and hf_repo:
        hf_push_folder(wav_dir, f"{hf_prefix}/wavs", repo_id=hf_repo, commit_message="exp_v4: upload eval WAVs")

    # Score all clips with FourJudgeEvaluator
    logger.info("Running FourJudgeEvaluator on %d clips...", len(records))
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    if dry_run:
        for r in records:
            w, _ = sf.read(r["wav_path"], dtype="float32")
            foren = band_forensics(w, mel_ext_cpu)
            r["metrics"] = {
                "flat_1_4k": float(foren["flat_1_4k"]), "mel_dF": float(foren["mel_dF"]),
                "sim_tgt": 0.78, "sim_src": 0.14, "anti_male_margin": 0.64,
                "cer": 0.05, "conv_med_f0_hz": 315.0, "f0_corr": 0.95,
            }
    else:
        judge = FourJudgeEvaluator(device=device)
        for tgt, wps in tgt_train_wavs.items():
            judge.register_target_speaker(tgt, wps)
        for i, r in enumerate(records):
            ws, sr_s = sf.read(r["src_wav"], dtype="float32")
            if sr_s != SR:
                ws = resample_audio(ws, sr_s, SR)
            wc, sr_c = sf.read(r["wav_path"], dtype="float32")
            if sr_c != SR:
                wc = resample_audio(wc, sr_c, SR)
            m = judge.evaluate_pair(src_wav_24k=ws, conv_wav_24k=wc, target_speaker=r["tgt_speaker"], gt_text=r["gt_text"])
            m.update(band_forensics(wc, mel_ext_cpu))
            r["metrics"] = m
            if (i + 1) % 25 == 0 or (i + 1) == len(records):
                logger.info("  Scored %d / %d clips", i + 1, len(records))
        judge.unload_gpu_judges()

    (out_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# voicepaw2 `exp_v4` — Massive 95-Speaker Genshin + VIB-DeMasc + Harmonic Sharpness + Reverse-Parallel 1-to-1",
        f"- **Dataset:** 100% Japanese Genshin `501-plus` ({len(meta['speakers'])} major characters, {sum(1 for j in jobs if j['split']=='train'):,} train clips, deepest males in base, zero JVS).",
        "- **Targets:** `Nahida`, `Furina`, `Klee`, `Navia` (with Target Reference audio in Web UI).",
        "- **Weights:** All checkpoints uploaded immediately to `437aewuh/voicepaw2-checkpoints/exp_v4/checkpoints/`.",
        "",
    ]
    tab_titles = {
        "rev_one2one": "## Tab 1: Reverse-Parallel Back-Translation 1-to-1 vs Zero-Shot (`Neuvillette` & `Childe` -> `Nahida` & `Furina`)",
        "multi_target": "## Tab 2: Multi-Target Zero-Shot (`Nahida`, `Furina`, `Klee`, `Navia`)",
        "pitch_64fem": "## Tab 3: Pitch & Prosody (`Linear` vs `Fujisaki 0.5` vs `LongCtx-64fem`)",
        "tier0": "## Tab 4: Tier 0 Sanity Gate (`Nahida`, `Furina`, `Klee`, `Navia`)",
    }
    for tab_k, heading in tab_titles.items():
        lines.append(heading)
        lines.append("| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub = [r for r in records if r["tab"] == tab_k]
        by_sys: dict[str, list[dict[str, Any]]] = {}
        for r in sub:
            by_sys.setdefault(r["system"], []).append(r)
        for sys_n, grp in sorted(by_sys.items()):
            def _avg(key: str) -> float:
                vals = [float(x["metrics"].get(key, float("nan"))) for x in grp]
                vals = [v for v in vals if math.isfinite(v)]
                return float(np.mean(vals)) if vals else float("nan")
            cer_v = _avg("cer")
            cer_s = f"{cer_v * 100:.1f}%" if math.isfinite(cer_v) else "—"
            rtf_v = float(np.mean([x["rtf"] for x in grp]))
            lines.append(
                f"| `{sys_n}` | **{_avg('flat_1_4k'):.3f}** | {_avg('mel_dF'):.3f} | "
                f"{_avg('anti_male_margin'):+.3f} | {_avg('sim_tgt'):.3f} | {_avg('sim_src'):.3f} | "
                f"{cer_s} | {_avg('conv_med_f0_hz'):.0f} ({_avg('f0_corr'):.2f}) | {rtf_v:.3f} |"
            )
        lines.append("")

    summary_p = out_dir / "SUMMARY.md"
    summary_p.write_text("\n".join(lines), encoding="utf-8")
    gal_html = build_v4_blind_gallery(out_dir, records, ref_wav_by_tgt)
    logger.info("Built 4-tab blind Web UI (with SOURCE + TARGET VOICE!) -> %s", gal_html)

    if not dry_run and hf_repo:
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)
    return summary_p


def stage_finalize_eval(
    out_dir: Path,
    data_dir: Path,
    *,
    max_clips_default: int = 750,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v4",
    dry_run: bool = False,
) -> Path:
    """Locally score already-synthesized HF eval WAVs, build Blind Web UI, and push results to HF."""
    from huggingface_hub import hf_hub_download, snapshot_download

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    tok = hf_token()

    # 1. Pull all synthesized WAVs from HF exp_v4/wavs/
    if hf_repo and not dry_run:
        logger.info("[finalize_eval] Pulling synthesized WAVs from hf://%s/%s/wavs/ ...", hf_repo, hf_prefix)
        dl_tmp = out_dir / "_hf_wavs_dl"
        retry_hf(
            snapshot_download,
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=[f"{hf_prefix}/wavs/*.wav"],
            local_dir=str(dl_tmp),
            token=tok,
            max_workers=12,
        )
        src_wav_dir = dl_tmp / hf_prefix / "wavs"
        for wp in sorted(src_wav_dir.glob("*.wav")):
            shutil.copy2(wp, wav_dir / wp.name)
        shutil.rmtree(dl_tmp, ignore_errors=True)
    logger.info("[finalize_eval] Found %d synthesized WAVs in %s", len(list(wav_dir.glob("*.wav"))), wav_dir)

    # 2. Load prep_jobs.json from HF cache (or local out_dir)
    pj_path = out_dir / "prep_jobs.json"
    if not pj_path.exists():
        dl_pj = retry_hf(
            hf_hub_download,
            repo_id=HF_CACHE_DATASET_REPO,
            filename=f"{HF_CACHE_SUBDIR}/prep_jobs.json",
            repo_type="dataset",
            token=tok,
        )
        shutil.copy2(dl_pj, pj_path)
    pj = json.loads(pj_path.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = pj["jobs"]
    speakers: list[dict[str, Any]] = pj["speakers"]

    # 3. Deterministically prepare ONLY the 8 eval speakers locally for exact SOURCE & TARGET reference WAVs!
    eval_speakers = set(EVAL_TARGET_FEMALES) | set(UNSEEN_EVAL_MALES_V4) | {SEEN_DEEP_EVAL_MALE}
    wav_root = data_dir / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)
    missing_spks = [s for s in sorted(eval_speakers) if not (wav_root / s).exists() or not any((wav_root / s).glob("*.wav"))]
    if missing_spks:
        logger.info("[finalize_eval] Deterministically preparing %d eval speakers locally: %s", len(missing_spks), missing_spks)
        plan = discover_major_japanese_501plus()
        plan_by_name = {name: (sid, rel_path, hint) for sid, (name, rel_path, hint) in enumerate(plan)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {}
            for name in missing_spks:
                sid, rel_path, hint = plan_by_name[name]
                cap = 1800 if name in EVAL_TARGET_FEMALES else max_clips_default
                futs[
                    pool.submit(
                        _prepare_single_speaker,
                        spk_id=sid,
                        speaker_name=name,
                        archive_rel=rel_path,
                        gender_hint=hint,
                        is_unseen=False,
                        out_root=data_dir,
                        wav_root=wav_root,
                        target_sr=SR,
                        max_clips_per_speaker=cap,
                        val_clips_per_speaker=6,
                        min_duration=1.2,
                        max_duration=14.0,
                        clean_filter=True,
                        cleanup_zips=True,
                    )
                ] = name
            for fut in as_completed(futs):
                fut.result()
                logger.info("  Prepared local eval reference speaker: %s", futs[fut])

    def _local_wav(remote_path: str) -> str:
        p = Path(remote_path)
        return str(wav_root / p.parent.name / p.name)

    # Pick target reference WAVs (~3.0s clean clip) + 15 train clips per target for FourJudgeEvaluator centroids
    ref_wav_by_tgt: dict[str, str] = {}
    tgt_train_wavs: dict[str, list[str]] = {}
    for tgt in EVAL_TARGET_FEMALES:
        t_jobs = [j for j in jobs if j["split"] == "train" and j["speaker"] == tgt]
        local_list = [_local_wav(j["wav_path"]) for j in t_jobs[:30] if Path(_local_wav(j["wav_path"])).exists()]
        tgt_train_wavs[tgt] = local_list[:15]
        # Pick ~3s reference clip for Web UI TARGET VOICE player
        best_ref = local_list[0]
        best_diff = 1e9
        for lp in local_list[:25]:
            info = sf.info(lp)
            diff = abs(info.duration - 3.2)
            if diff < best_diff:
                best_diff = diff
                best_ref = lp
        ref_wav_by_tgt[tgt] = best_ref

    # 4. Reconstruct the exact 122 evaluation records matching stage_evaluate_all
    records: list[dict[str, Any]] = []

    def _add(tab: str, pk: str, tier: str, sys_n: str, j: dict[str, Any], tgt: str, wp: Path) -> None:
        if not wp.exists():
            raise FileNotFoundError(f"Expected synthesized WAV missing: {wp}")
        src_lp = _local_wav(j["wav_path"])
        if not Path(src_lp).exists():
            raise FileNotFoundError(f"Expected local source WAV missing: {src_lp}")
        records.append({
            "tab": tab, "pair_key": pk, "tier": tier, "system": sys_n,
            "src_speaker": j["speaker"], "tgt_speaker": tgt,
            "src_wav": src_lp, "wav_path": str(wp),
            "gt_text": j.get("text", ""), "rtf": 0.0,
        })

    # Tab 1: Reverse-Parallel 1-to-1
    for src_m in ONE_TO_ONE_MALES_V4:
        test_jobs = [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == src_m][:2]
        for tgt in SPECIALIST_TARGETS:
            for k, j in enumerate(test_jobs):
                pk = f"t1_{src_m}_to_{tgt}_{k:02d}"
                tier = f"unseen_{src_m.lower()}_to_{tgt.lower()}"
                for sys_n in (
                    "01_massive_base_zeroshot",
                    "02_target_specialist_zeroshot",
                    "03_revbt_1to1_full177m",
                    "04_revbt_1to1_plus_coral",
                    "05_revbt_1to1_drop_src_rms",
                ):
                    _add("rev_one2one", pk, tier, sys_n, j, tgt, wav_dir / f"{pk}_{sys_n}.wav")

    # Tab 2: Multi-Target Zero-Shot
    male_eval_jobs = [
        ("seen_deep_93hz", [j for j in jobs if j["split"] == "val" and j["speaker"] == SEEN_DEEP_EVAL_MALE][:1]),
        ("unseen_deep_127hz", [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == "Neuvillette"][:1]),
        ("unseen_normal_140hz", [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == "Childe"][:1]),
        ("unseen_smooth_130hz", [j for j in jobs if j["split"] == "unseen_test" and j["speaker"] == "Kaeya"][:1]),
    ]
    for tier, m_jobs in male_eval_jobs:
        if not m_jobs:
            continue
        j = m_jobs[0]
        for tgt in EVAL_TARGET_FEMALES:
            pk = f"t2_{j['speaker']}_to_{tgt}"
            sys_list = ["massive_base_95spk_16step", "massive_base_95spk_8step", "massive_base_drop_rms"]
            if tgt in SPECIALIST_TARGETS:
                sys_list.append("target_specialist_16step")
            for sys_n in sys_list:
                _add("multi_target", pk, tier, sys_n, j, tgt, wav_dir / f"{pk}_{sys_n}.wav")

    # Tab 3: Pitch & Prosody
    for idx_t, tgt in enumerate(EVAL_TARGET_FEMALES):
        m_list = male_eval_jobs[idx_t % len(male_eval_jobs)][1]
        if not m_list:
            continue
        j = m_list[0]
        pk = f"t3_{j['speaker']}_to_{tgt}"
        for sys_n in ("pitch_00_linear", "pitch_05_fujisaki", "pitch_longctx_64fem_060"):
            _add("pitch_64fem", pk, f"tgt_{tgt.lower()}", sys_n, j, tgt, wav_dir / f"{pk}_{sys_n}.wav")

    # Tab 4: Tier 0 Sanity Gate
    for tgt in EVAL_TARGET_FEMALES:
        val_js = [j for j in jobs if j["split"] == "val" and j["speaker"] == tgt][:1]
        if not val_js:
            continue
        j = val_js[0]
        pk = f"t4_tier0_{tgt}"
        sys_list = ["orig_gt", "bigvgan_gt", "massive_base_95spk"]
        if tgt in SPECIALIST_TARGETS:
            sys_list.append("target_specialist")
        for sys_n in sys_list:
            _add("tier0", pk, "tier0_same_fem", sys_n, j, tgt, wav_dir / f"{pk}_{sys_n}.wav")

    logger.info("[finalize_eval] Matched all %d / %d synthesized WAVs! Running FourJudgeEvaluator on %s...", len(records), len(list(wav_dir.glob("*.wav"))), device)
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    judge = FourJudgeEvaluator(device=device)
    for tgt, wps in tgt_train_wavs.items():
        judge.register_target_speaker(tgt, wps)
    for i, r in enumerate(records):
        ws, sr_s = sf.read(r["src_wav"], dtype="float32")
        if sr_s != SR:
            ws = resample_audio(ws, sr_s, SR)
        wc, sr_c = sf.read(r["wav_path"], dtype="float32")
        if sr_c != SR:
            wc = resample_audio(wc, sr_c, SR)
        m = judge.evaluate_pair(src_wav_24k=ws, conv_wav_24k=wc, target_speaker=r["tgt_speaker"], gt_text=r["gt_text"])
        m.update(band_forensics(wc, mel_ext_cpu))
        r["metrics"] = m
        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            logger.info("  Scored %d / %d clips", i + 1, len(records))
    judge.unload_gpu_judges()

    (out_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# voicepaw2 `exp_v4` — Massive 95-Speaker Genshin + VIB-DeMasc + Harmonic Sharpness + Reverse-Parallel 1-to-1",
        f"- **Dataset:** 100% Japanese Genshin `501-plus` ({len(speakers)} major characters, {sum(1 for j in jobs if j['split']=='train'):,} train clips, deepest males in base, zero JVS).",
        "- **Targets:** `Nahida`, `Furina`, `Klee`, `Navia` (with Target Reference audio in Web UI).",
        "- **Weights:** All checkpoints uploaded immediately to `437aewuh/voicepaw2-checkpoints/exp_v4/checkpoints/`.",
        "",
    ]
    tab_titles = {
        "rev_one2one": "## Tab 1: Reverse-Parallel Back-Translation 1-to-1 vs Zero-Shot (`Neuvillette` & `Childe` -> `Nahida` & `Furina`)",
        "multi_target": "## Tab 2: Multi-Target Zero-Shot (`Nahida`, `Furina`, `Klee`, `Navia`)",
        "pitch_64fem": "## Tab 3: Pitch & Prosody (`Linear` vs `Fujisaki 0.5` vs `LongCtx-64fem`)",
        "tier0": "## Tab 4: Tier 0 Sanity Gate (`Nahida`, `Furina`, `Klee`, `Navia`)",
    }
    for tab_k, heading in tab_titles.items():
        lines.append(heading)
        lines.append("| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        sub = [r for r in records if r["tab"] == tab_k]
        by_sys: dict[str, list[dict[str, Any]]] = {}
        for r in sub:
            by_sys.setdefault(r["system"], []).append(r)
        for sys_n, grp in sorted(by_sys.items()):
            def _avg(key: str) -> float:
                vals = [float(x["metrics"].get(key, float("nan"))) for x in grp]
                vals = [v for v in vals if math.isfinite(v)]
                return float(np.mean(vals)) if vals else float("nan")
            cer_v = _avg("cer")
            cer_s = f"{cer_v * 100:.1f}%" if math.isfinite(cer_v) else "—"
            lines.append(
                f"| `{sys_n}` | **{_avg('flat_1_4k'):.3f}** | {_avg('mel_dF'):.3f} | "
                f"{_avg('anti_male_margin'):+.3f} | {_avg('sim_tgt'):.3f} | {_avg('sim_src'):.3f} | "
                f"{cer_s} | {_avg('conv_med_f0_hz'):.0f} ({_avg('f0_corr'):.2f}) |"
            )
        lines.append("")

    summary_p = out_dir / "SUMMARY.md"
    summary_p.write_text("\n".join(lines), encoding="utf-8")
    gal_html = build_v4_blind_gallery(out_dir, records, ref_wav_by_tgt)
    logger.info("Built 4-tab blind Web UI (with SOURCE + TARGET VOICE!) -> %s", gal_html)

    if not dry_run and hf_repo:
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)
    return summary_p


# ---------------------------------------------------------------------------
# 10. Multi-Stage CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="voicepaw2 exp_v4 massive Genshin-only single-node suite")
    ap.add_argument("--stage", type=str, default="all", choices=[
        "all", "pull_cache", "prep_data", "extract_shard", "merge_meta", "train_base",
        "train_specialist", "train_f0", "train_revbt", "eval", "finalize_eval",
    ])
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/data/exp_v4_genshin"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/exp_v4_out"))
    ap.add_argument("--shard-rank", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--target", type=str, default="Nahida")
    ap.add_argument("--src-male", type=str, default="Neuvillette")
    ap.add_argument("--max-clips-default", type=int, default=750)
    ap.add_argument("--base-steps", type=int, default=22_000)
    ap.add_argument("--spec-steps", type=int, default=5_000)
    ap.add_argument("--f0-steps", type=int, default=10_000)
    ap.add_argument("--rev-steps", type=int, default=1_500)
    ap.add_argument("--fwd-steps", type=int, default=3_500)
    ap.add_argument("--n-synth-pairs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--save-every-minutes", type=float, default=DEFAULT_SAVE_EVERY_MINUTES)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default="exp_v4")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    setup_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    is_rank0 = int(os.environ.get("RANK", "0")) == 0
    if is_rank0 and args.stage in ("all", "prep_data", "train_base"):
        verify_hf_write_access(args.hf_repo, args.hf_prefix, args.out_dir, dry_run=args.dry_run)

    if args.stage == "pull_cache":
        ok = stage_pull_cache(args.out_dir, dry_run=args.dry_run)
        if not ok:
            raise SystemExit(1)
        return
    if args.stage == "prep_data":
        stage_prep_data(args.data_dir, args.out_dir, max_clips_default=args.max_clips_default, dry_run=args.dry_run)
        return
    if args.stage == "extract_shard":
        stage_extract_shard(args.out_dir, shard_rank=args.shard_rank, num_shards=args.num_shards, dry_run=args.dry_run)
        return
    if args.stage == "merge_meta":
        stage_merge_meta(args.out_dir, num_shards=args.num_shards)
        return
    if args.stage == "train_base":
        stage_train_vc(
            args.out_dir, run_name="massive_base_95spk", steps=args.base_steps,
            target_only=None, use_grl=True, batch_size_per_gpu=args.batch_size, lr=3.0e-4,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_specialist":
        stage_train_vc(
            args.out_dir, run_name=f"{args.target.lower()}_specialist_168m", steps=args.spec_steps,
            target_only=args.target, init_ckpt_path=args.out_dir / "checkpoints" / "massive_base_95spk.pt",
            use_grl=False, batch_size_per_gpu=min(24, args.batch_size), lr=6.0e-5,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_f0":
        stage_train_f0_64fem(
            args.out_dir, steps=args.f0_steps, save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_revbt":
        stage_reverse_parallel_one2one(
            args.out_dir, src_male=args.src_male, targets=SPECIALIST_TARGETS,
            base_ckpt=args.out_dir / "checkpoints" / "massive_base_95spk.pt",
            rev_steps=args.rev_steps, fwd_steps=args.fwd_steps, n_synth_pairs=args.n_synth_pairs,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "eval":
        stage_evaluate_all(args.out_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
        return
    if args.stage == "finalize_eval":
        stage_finalize_eval(
            args.out_dir, args.data_dir, max_clips_default=args.max_clips_default,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return

    # Full sequential pipeline (ideal for --dry-run or 1-GPU run)
    t_all = time.perf_counter()
    if not args.dry_run and args.hf_repo:
        hf_pull_state(args.out_dir, repo_id=args.hf_repo, prefix=args.hf_prefix)
    if not stage_pull_cache(args.out_dir, dry_run=args.dry_run):
        stage_prep_data(args.data_dir, args.out_dir, max_clips_default=args.max_clips_default, dry_run=args.dry_run)
        stage_extract_shard(args.out_dir, shard_rank=0, num_shards=1, dry_run=args.dry_run)
        stage_merge_meta(args.out_dir, num_shards=1)
    base_ck = stage_train_vc(
        args.out_dir, run_name="massive_base_95spk", steps=args.base_steps,
        target_only=None, use_grl=True, batch_size_per_gpu=args.batch_size, lr=3.0e-4,
        save_every_minutes=args.save_every_minutes,
        hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
    )
    for tgt in SPECIALIST_TARGETS:
        stage_train_vc(
            args.out_dir, run_name=f"{tgt.lower()}_specialist_168m", steps=args.spec_steps,
            target_only=tgt, init_ckpt_path=base_ck, use_grl=False,
            batch_size_per_gpu=min(24, args.batch_size), lr=6.0e-5,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
    stage_train_f0_64fem(
        args.out_dir, steps=args.f0_steps, save_every_minutes=args.save_every_minutes,
        hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
    )
    for src_m in ONE_TO_ONE_MALES_V4:
        stage_reverse_parallel_one2one(
            args.out_dir, src_male=src_m, targets=SPECIALIST_TARGETS,
            base_ckpt=base_ck, rev_steps=args.rev_steps, fwd_steps=args.fwd_steps,
            n_synth_pairs=args.n_synth_pairs, save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
    summary_p = stage_evaluate_all(args.out_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    logger.info("ALL EXP_V4 STAGES COMPLETED in %.1f min! Summary: %s", (time.perf_counter() - t_all) / 60.0, summary_p)


if __name__ == "__main__":
    main()
