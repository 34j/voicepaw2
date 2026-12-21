"""exp_v5: Hard Discrete Abstraction (FSQ-1000 25Hz & KMeans-256) + Word-Accent Generative Flow-F0
+ Zero Source RMS + 2-Pass Re-Encoded Purification + 1-to-1 on 34j_2023 (Low) & 34j_2026 (Womanly).

Directly addresses exp_v4 blind listening findings:
1. Removes VIBDeMascAdapter's 0.4*cn residual bypass & wide 192-d continuous channel -> forces Kotoba
   features through HARD DISCRETE zero-residual bottlenecks (FSQ-1000 at 25Hz = ~10 bits/40ms, and
   pure KMeans-256 = 8 bits/frame with token jitter) so continuous male vocal-tract timbre CANNOT leak.
2. Drops source RMS completely in all new models (proven +1.00/5 on exp_v4 Childe -> Nahida) and
   applies 75Hz HPF + active-speech -20dBFS RMS normalization to unscaled 34j_2023 & 34j_2026 recordings.
3. Replaces broken LongCtxF0 (2.00/5) with Fujisaki-0.5 (3.50/5) baseline + novel WordAccentFlowF0
   (5-level quantized 110ms word-accent contour -> 1D Flow-Matching female F0 generator).
4. Evaluates BOTH 437aewuh/jvs-34j-2023 (low male) & 437aewuh/jvs-34j-2026 (womanly-attempt male)
   on the EXACT SAME held-out parallel sentences (1.wav..3.wav), plus deep Genshin males (Neuvillette,
   Dainsleif), with strict <=12m rolling HF checkpoints and immediate HF uploads.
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
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from torch import Tensor, nn
from torch.utils.data import DataLoader

from voicepaw2.models.blocks import RMSNorm
from voicepaw2.vocoder import (
    BIGVGAN_HOP,
    BIGVGAN_N_MELS,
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
    compute_f0_speaker_stats,
    fujisaki_breath_pitch_convert,
    grad_reverse,
    norm_kotoba,
    save_and_push_ckpt,
    verify_hf_write_access,
)
from .exp_v4 import (
    EVAL_TARGET_FEMALES,
    MEL_SILENCE_VAL,
    SEEN_DEEP_EVAL_MALE,
    SPECIALIST_TARGETS,
    AsyncHFPusher,
    BatchedKotobaExtractor,
    ShardedGenshinDataset,
    VIBGRLDiscriminators,
    VIBSharpVFlowVC,
    _load_vib_vc,
    _opt_state_to_bf16,
    _opt_state_to_fp32,
    _state_to_bf16,
    _update_ema,
    build_v4_blind_gallery,
    stage_pull_cache,
)
from .phase3_4_vc import SinusoidalEmb
from .qgate import UViTBlock, band_forensics, sample_sway_t, sway_time_schedule

logger = logging.getLogger("vast_bench.exp_v5")

USER_DATASETS = {
    "34j_2023": "437aewuh/jvs-34j-2023",
    "34j_2026": "437aewuh/jvs-34j-2026",
}
USER_EVAL_IDS = [1, 2, 3, 4, 5]  # Strictly held out parallel sentences (1.wav..5.wav)
DEFAULT_SAVE_EVERY_MIN = 12.0  # Strict <=12m rolling HF checkpoints (well under 20m limit!)


# ---------------------------------------------------------------------------
# 1. Studio Preprocessing for Unscaled / Mic-Distance-Drifting User Audio
# ---------------------------------------------------------------------------

def preprocess_user_wav(wav: np.ndarray, sr: int) -> np.ndarray:
    """Clean, HPF, silence-trim, and active-speech RMS-normalize user recordings.

    Handles:
      - Stereo -> mono downmix (2023 is 44.1k stereo; 2026 is 48k mono)
      - 75 Hz 4th-order Butterworth high-pass (kills proximity rumble/plosives)
      - Leading/trailing silence trim with 60ms natural margin
      - Per-clip active-speech RMS normalization to -20 dBFS (0.10) + peak safety (0.95),
        eliminating gain & mic-distance variations across takes!
    """
    w = np.asarray(wav, dtype=np.float32)
    if w.ndim == 2:
        w = w.mean(axis=1)
    if sr != SR:
        w = resample_audio(w, sr, SR)
    w = w - float(np.mean(w))
    if len(w) < int(SR * 0.2):
        return w.astype(np.float32)

    # 75 Hz Butterworth HPF
    sos = butter(4, 75.0 / (0.5 * SR), btype="highpass", output="sos")
    w = sosfiltfilt(sos, w).astype(np.float32)

    # Adaptive active-speech detection (20ms frames)
    frame = int(0.020 * SR)
    hop = int(0.010 * SR)
    n_f = max(1, (len(w) - frame) // hop + 1)
    rms_f = np.array([float(np.sqrt(np.mean(w[i * hop : i * hop + frame] ** 2) + 1e-12)) for i in range(n_f)])
    p95 = float(np.percentile(rms_f, 95))
    thresh = max(p95 * 0.08, 1e-4)
    active = np.where(rms_f > thresh)[0]
    if len(active) > 0:
        st = max(0, int(active[0]) * hop - int(0.06 * SR))
        en = min(len(w), int(active[-1]) * hop + frame + int(0.06 * SR))
        w = w[st:en]
        act_rms = float(np.median(rms_f[active]))
    else:
        act_rms = float(np.sqrt(np.mean(w ** 2) + 1e-12))

    # Normalize active speech to -20 dBFS (0.10) with peak-safe ceiling 0.95
    gain = 0.10 / max(act_rms, 1e-5)
    w = w * gain
    peak = float(np.max(np.abs(w)) + 1e-8)
    if peak > 0.95:
        w = w * (0.95 / peak)
    return w.astype(np.float32)


def load_jvs_parallel100_texts(out_dir: Path) -> dict[int, str]:
    """Load official VOICEACTRESS100_001..100 prompts (local or fallback from HF)."""
    local_p = Path("/home/z/voicepaw2/data/jvs_parallel100_prompts.txt")
    if not local_p.exists():
        local_p = out_dir / "jvs_parallel100_prompts.txt"
    if not local_p.exists():
        # Fallback: check workspace copy uploaded alongside code
        cand = Path("/workspace/voicepaw2/data/jvs_parallel100_prompts.txt")
        if cand.exists():
            local_p = cand
    texts: dict[int, str] = {}
    if local_p.exists():
        for i, raw in enumerate(local_p.read_text(encoding="utf-8").splitlines(), start=1):
            ln = raw.strip()
            if not ln:
                continue
            texts[i] = ln.split(":", 1)[1].strip() if ":" in ln else ln
    return texts


def stage_prep_user_datasets(
    out_dir: Path,
    *,
    dry_run: bool = False,
) -> Path:
    """Download, carefully normalize, and extract Kotoba-v2 + FCPE + BigVGAN mel for 34j_2023 & 34j_2026."""
    user_pack_p = out_dir / "user_datasets.pt"
    if user_pack_p.exists():
        logger.info("[prep_users] Reusing existing %s", user_pack_p)
        return user_pack_p

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    mel_ext = BigVGANMelSpectrogram().to(device).eval()
    kotoba = BatchedKotobaExtractor(device=device, dry_run=dry_run)
    fcpe = None
    if not dry_run:
        import torchfcpe

        fcpe = torchfcpe.spawn_bundled_infer_model(device=str(device))

    texts = load_jvs_parallel100_texts(out_dir)
    user_wav_root = out_dir / "user_wavs"
    user_wav_root.mkdir(parents=True, exist_ok=True)
    tok = hf_token()
    pat = re.compile(r"^[0-9]+\.wav$")

    pack: dict[str, Any] = {"speakers": {}}
    for spk_name, hf_ds_repo in USER_DATASETS.items():
        spk_dir = user_wav_root / spk_name
        spk_dir.mkdir(parents=True, exist_ok=True)
        raw_wavs: list[tuple[int, np.ndarray, Path]] = []

        if dry_run:
            for uid in range(1, 13):
                dur = 2.0
                t = np.linspace(0, dur, int(SR * dur), dtype=np.float32)
                f0_base = 115.0 if "2023" in spk_name else 185.0
                w = (0.15 * np.sin(2 * np.pi * f0_base * t)).astype(np.float32)
                wp = spk_dir / f"{uid}.wav"
                sf.write(wp, w, SR, subtype="PCM_16")
                raw_wavs.append((uid, w, wp))
        else:
            from huggingface_hub import snapshot_download

            dl_dir = out_dir / f"_dl_{spk_name}"
            logger.info("[prep_users] Downloading private dataset %s (%s)...", spk_name, hf_ds_repo)
            retry_hf(
                snapshot_download,
                repo_id=hf_ds_repo,
                repo_type="dataset",
                allow_patterns=["*.wav"],
                local_dir=str(dl_dir),
                token=tok,
                max_workers=12,
            )
            found = sorted(
                [p for p in dl_dir.iterdir() if p.is_file() and pat.match(p.name)],
                key=lambda p: int(p.stem),
            )
            for p in found:
                uid = int(p.stem)
                w_raw, sr_raw = sf.read(p, dtype="float32")
                w_clean = preprocess_user_wav(w_raw, sr_raw)
                wp = spk_dir / f"{uid}.wav"
                sf.write(wp, w_clean, SR, subtype="PCM_16")
                raw_wavs.append((uid, w_clean, wp))
            shutil.rmtree(dl_dir, ignore_errors=True)

        # Batched Kotoba-v2 extraction
        c_list = kotoba.extract_batch([w for _, w, _ in raw_wavs], batch_size=32)
        items: list[dict[str, Any]] = []
        f0_all: list[np.ndarray] = []

        for (uid, w, wp), c_feat in zip(raw_wavs, c_list, strict=True):
            wt = torch.from_numpy(w).unsqueeze(0).to(device)
            with torch.no_grad():
                mel = mel_ext(wt).squeeze(0).float().cpu()  # (100, T)
            nf = mel.shape[-1]

            if dry_run or fcpe is None:
                f0_np = np.full((nf,), 115.0 if "2023" in spk_name else 185.0, dtype=np.float32)
                uv_np = np.ones((nf,), dtype=np.float32)
            else:
                w16 = resample_audio(w, SR, 16_000)
                w16_t = torch.from_numpy(w16).float().view(1, -1, 1).to(device)
                with torch.no_grad():
                    f0_pred = fcpe.infer(
                        w16_t, sr=16_000, decoder_mode="local_argmax", threshold=0.006,
                        f0_min=55.0, f0_max=900.0, interp_uv=False, output_interp_target_length=nf,
                    )
                f0_np = f0_pred.squeeze().float().cpu().numpy().astype(np.float32)
                uv_np = (f0_np > 45.0).astype(np.float32)

            # Per-clip normalized RMS (still stored for exp_v4 baseline compatibility!)
            rms_list = []
            for fi in range(nf):
                st_i = fi * BIGVGAN_HOP
                seg = w[st_i : st_i + BIGVGAN_HOP]
                rms_list.append(float(np.sqrt(np.mean(seg ** 2) + 1e-8)) if len(seg) > 0 else 1e-4)
            rms_np = np.log(np.asarray(rms_list, dtype=np.float32) + 1e-5)
            rms_np = (rms_np - float(np.mean(rms_np))) / max(float(np.std(rms_np)), 0.1)

            f0_all.append(f0_np[uv_np > 0.5])
            items.append({
                "utt_num": uid,
                "split": "user_test" if uid in USER_EVAL_IDS else "user_adapt",
                "speaker": spk_name,
                "wav_path": str(wp),
                "text": texts.get(uid, ""),
                "mel": mel.half(),
                "f0": torch.from_numpy(f0_np).unsqueeze(0).half(),
                "uv": torch.from_numpy(uv_np).unsqueeze(0).half(),
                "rms": torch.from_numpy(rms_np).unsqueeze(0).half(),
                "c": c_feat.half(),
            })

        f0_cat = np.concatenate([x for x in f0_all if len(x) > 0]) if any(len(x) > 0 for x in f0_all) else np.array([150.0], dtype=np.float32)
        st = compute_f0_speaker_stats([f0_cat], [np.ones_like(f0_cat, dtype=np.float32)])
        pack["speakers"][spk_name] = {"items": items, "f0_stats": st}
        logger.info(
            "[prep_users] %s: %d clips (%d test / %d adapt) | median F0 = %.1f Hz (p10=%.0f, p90=%.0f)",
            spk_name, len(items),
            sum(1 for x in items if x["split"] == "user_test"),
            sum(1 for x in items if x["split"] == "user_adapt"),
            math.exp(st["log_mean"]), math.exp(st["quantiles"][1]), math.exp(st["quantiles"][-2]),
        )

    torch.save(pack, user_pack_p)
    del mel_ext, kotoba, fcpe
    free_gpu()
    return user_pack_p


# ---------------------------------------------------------------------------
# 2. Novel Hard Discrete Zero-Residual Bottlenecks (FSQ-1000 25Hz & KMeans-256)
# ---------------------------------------------------------------------------

class HardFSQ25HzBottleneck(nn.Module):
    """ZERO-RESIDUAL 2x temporally downsampled (~25-46 Hz) Hard Finite Scalar Quantization.

    Maps 1280-d continuous Kotoba -> 2x stride -> 4 scalar dims quantized to levels [8, 5, 5, 5]
    (1,000 discrete codes = ~9.97 bits per downsampled frame -> 4,000x tighter than raw float32!).
    NO residual skip! Continuous male formants & chest resonance literally cannot pass through.
    """

    def __init__(self, content_dim: int = 1280, levels: tuple[int, ...] = (8, 5, 5, 5), hidden: int = 384) -> None:
        super().__init__()
        self.levels = list(levels)
        self.n_dims = len(levels)
        self.in_norm = RMSNorm(content_dim)
        self.enc = nn.Sequential(
            nn.Conv1d(content_dim, hidden, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, self.n_dims, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv1d(self.n_dims, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, content_dim, 1),
        )
        self.out_norm = RMSNorm(content_dim)
        self.register_buffer("_levels", torch.tensor(self.levels, dtype=torch.float32).view(1, -1, 1))
        self.register_buffer("_half", ((torch.tensor(self.levels, dtype=torch.float32) - 1.0) / 2.0).view(1, -1, 1))

    def quantize(self, z: Tensor) -> Tensor:
        # Map R -> [-half, +half], round with STE, normalize back to [-1, 1]
        half = self._half.to(z.dtype)
        z_bound = torch.tanh(z) * half
        z_round = torch.round(z_bound)
        z_ste = z_bound + (z_round - z_bound).detach()
        return z_ste / half.clamp_min(1.0)

    def forward(self, c: Tensor) -> tuple[Tensor, Tensor]:
        t_orig = c.shape[-1]
        cn = self.in_norm(c.transpose(1, 2)).transpose(1, 2)
        z_raw = self.enc(cn)          # (B, 4, ceil(T/2))
        z_q = self.quantize(z_raw)    # HARD discrete codes in [-1, 1]!
        # Random 8% discrete token dropout during training to further suppress micro-rhythm leak
        if self.training:
            drop = (torch.rand((z_q.shape[0], 1, z_q.shape[-1]), device=z_q.device) < 0.08).to(z_q.dtype)
            z_q_in = z_q * (1.0 - drop)
        else:
            z_q_in = z_q
        up_low = self.dec(z_q_in)
        up = F.interpolate(up_low, size=t_orig, mode="linear", align_corners=False)
        c_clean = self.out_norm(up.transpose(1, 2)).transpose(1, 2)
        # Upsample z_q for invariance/GRL supervision
        z_up = F.interpolate(z_q, size=t_orig, mode="nearest")
        return c_clean, z_up


class PureKMeans256Bottleneck(nn.Module):
    """PURE 8-BIT DISCRETE PHONETIC UNITS (K=256 KMeans on L2-normalized Kotoba features).

    ZERO continuous features and ZERO encoder gradients can pass through — only integer IDs 0..255!
    During training, applies 15% adjacent-frame jitter + 6% mask to scrub male micro-rhythm too.
    """

    def __init__(self, centroids: Tensor, content_dim: int = 1280, hidden: int = 384) -> None:
        super().__init__()
        k_num = int(centroids.shape[0])
        self.k_num = k_num
        self.register_buffer("centroids", F.normalize(centroids.float(), dim=-1))  # (K, D)
        self.emb = nn.Embedding(k_num + 1, hidden)
        self.mask_id = k_num
        self.ctx = nn.Sequential(
            nn.Conv1d(hidden, hidden, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, content_dim, 1),
        )
        self.out_norm = RMSNorm(content_dim)

    @torch.no_grad()
    def tokenize(self, c: Tensor) -> Tensor:
        # c: (B, D, T) -> integer IDs (B, T) in [0, K-1]
        c_n = F.normalize(c.float(), dim=1)  # (B, D, T)
        sim = torch.einsum("bdt,kd->bkt", c_n, self.centroids.float())
        return sim.argmax(dim=1)  # (B, T)

    def forward(self, c: Tensor) -> tuple[Tensor, Tensor]:
        ids = self.tokenize(c)  # (B, T) PURE DISCRETE INTEGERS!
        if self.training and ids.shape[1] > 4:
            # 15% random +/-1 frame neighbor jitter smears micro-rhythm without harming phonemes
            bsz, t_len = ids.shape
            shift = torch.randint(-1, 2, (bsz, t_len), device=ids.device)
            do_jit = torch.rand((bsz, t_len), device=ids.device) < 0.15
            pos = torch.arange(t_len, device=ids.device).unsqueeze(0).expand(bsz, -1)
            new_pos = (pos + shift * do_jit.long()).clamp(0, t_len - 1)
            ids = torch.gather(ids, 1, new_pos)
            # 6% random token masking
            mask = torch.rand((bsz, t_len), device=ids.device) < 0.06
            ids = torch.where(mask, torch.full_like(ids, self.mask_id), ids)
        e = self.emb(ids).transpose(1, 2)  # (B, H, T)
        out = self.ctx(e)
        c_clean = self.out_norm(out.transpose(1, 2)).transpose(1, 2)
        return c_clean, e


class DiscreteZeroRMSVFlowVC(VIBSharpVFlowVC):
    """VIBSharpVFlowVC upgraded with ZERO-RESIDUAL Discrete Bottleneck & ZERO Source RMS!

    Warm-starts 100% of the 12-layer 768-d U-ViT + speaker/ref/F0 weights from exp_v4's
    `massive_base_95spk.pt`, while completely disabling source RMS and enforcing hard discrete
    abstraction (`fsq_25hz` or `kmeans_256`).
    """

    def __init__(
        self,
        num_speakers: int,
        *,
        bottleneck_type: str = "fsq_25hz",
        kmeans_centroids: Tensor | None = None,
        content_dim: int = 1280,
        dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
    ) -> None:
        super().__init__(
            num_speakers=num_speakers,
            content_dim=content_dim,
            bottleneck=192,
            dim=dim,
            num_layers=num_layers,
            num_heads=num_heads,
        )
        self.bottleneck_type = bottleneck_type
        if bottleneck_type == "fsq_25hz":
            self.demasc = HardFSQ25HzBottleneck(content_dim=content_dim, levels=(8, 5, 5, 5), hidden=min(384, dim))
            self.z_dim = 4
        elif bottleneck_type == "kmeans_256":
            assert kmeans_centroids is not None, "kmeans_centroids required!"
            self.demasc = PureKMeans256Bottleneck(kmeans_centroids, content_dim=content_dim, hidden=min(384, dim))
            self.z_dim = min(384, dim)
        else:
            raise ValueError(f"Unknown bottleneck_type: {bottleneck_type}")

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
        drop_rms_infer: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        # ALWAYS ignore source RMS (zero energy leak!)
        zero_rms = torch.zeros_like(rms)
        return super()._encode_cond(
            c_clean=c_clean, f0=f0, uv=uv, rms=zero_rms,
            speaker_id=speaker_id, ref_mel_norm=ref_mel_norm,
            force_uncond=force_uncond, drop_rms_infer=True,
        )


def _load_discrete_vc(ckpt_path: Path, device: torch.device) -> tuple[DiscreteZeroRMSVFlowVC, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    btype = ck["bottleneck_type"]
    centroids = ck.get("kmeans_centroids")
    m = DiscreteZeroRMSVFlowVC(
        num_speakers=ck["num_speakers"],
        bottleneck_type=btype,
        kmeans_centroids=centroids,
        content_dim=ck["c_dim"],
        dim=ck["dim"],
        num_layers=ck["num_layers"],
        num_heads=ck["num_heads"],
    ).to(device)
    m.load_state_dict({k: v.float() for k, v in ck["ema_state_dict"].items()}, strict=True)
    return m, ck


# ---------------------------------------------------------------------------
# 3. Novel Word/Mora-Level Accent-Conditioned Generative Flow-Matching F0
# ---------------------------------------------------------------------------

def extract_word_level_accent_5lvl(f0_hz: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Abstract continuous F0 into a speaker-agnostic 5-level Japanese word/mora accent contour.

    Steps:
      1. Linearly interpolate log(F0) across short unvoiced consonant gaps.
      2. Heavy 110ms Gaussian smoothing (sigma=10 frames @ 93.75 Hz) — erases male micro-F0,
         glottal fry, vibrato, and chest-register jitter while preserving Japanese word pitch accent!
      3. Utterance-normalize (subtract voiced mean, divide by max(voiced std, 0.12)).
      4. Hard-quantize into 5 discrete relative levels {-1.5, -0.65, 0.0, +0.65, +1.5}
         (Japanese LL / L / M / H / HH word-level pitch accent!) and zero out unvoiced frames.
    """
    n = len(f0_hz)
    v = (f0_hz > 40.0) & (uv > 0.5)
    if v.sum() < 4:
        return np.zeros((n,), dtype=np.float32)
    idx = np.arange(n)
    lf = np.log(np.maximum(f0_hz, 40.0)).astype(np.float64)
    lf_interp = np.interp(idx, idx[v], lf[v])
    lf_smooth = gaussian_filter1d(lf_interp, sigma=10.0)  # ~110ms word/mora timescale!
    mu = float(np.mean(lf_smooth[v]))
    sd = max(float(np.std(lf_smooth[v])), 0.12)
    z = (lf_smooth - mu) / sd
    q = np.zeros_like(z, dtype=np.float32)
    q[z < -1.0] = -1.5
    q[(z >= -1.0) & (z < -0.35)] = -0.65
    q[(z >= -0.35) & (z <= 0.35)] = 0.0
    q[(z > 0.35) & (z <= 1.0)] = 0.65
    q[z > 1.0] = 1.5
    q[~v] = 0.0
    return q.astype(np.float32)


class WordAccentFlowF0(nn.Module):
    """1D Conditional Flow-Matching F0 Generator conditioned ONLY on 5-level word accent + target speaker!

    Generates 100% native female micro-prosody, pitch-reset, and inflection from Gaussian noise
    while obeying the source speaker's Japanese word-level pitch accent (HL vs LH).
    """

    def __init__(self, num_speakers: int, content_dim: int = 1280, dim: int = 256, num_layers: int = 6) -> None:
        super().__init__()
        self.null_spk_id = num_speakers
        self.spk_emb = nn.Embedding(num_speakers + 1, 128)
        self.spk_proj = nn.Linear(128, dim)
        self.t_emb = SinusoidalEmb(dim)
        # Heavily downsampled coarse content (only syllabic/mora cues, no raw timbre)
        self.c_proj = nn.Sequential(nn.Conv1d(content_dim, 64, 1), nn.SiLU(), nn.Conv1d(64, dim, 5, padding=2))
        self.cond_in = nn.Conv1d(3, dim, 5, padding=2)  # [x_t, word_accent_5lvl, uv]
        self.blocks = nn.ModuleList([UViTBlock(dim, num_heads=4, use_skip=False, use_cross=False) for _ in range(num_layers)])
        self.norm = RMSNorm(dim)
        self.v_out = nn.Linear(dim, 1)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def forward_v(self, x_t: Tensor, t: Tensor, accent_5: Tensor, uv: Tensor, c_coarse: Tensor, spk_id: Tensor) -> Tensor:
        # Pool c_coarse heavily (kernel=9) so only syllabic boundaries survive
        c_p = F.avg_pool1d(c_coarse, kernel_size=9, stride=1, padding=4)
        h = (self.cond_in(torch.cat([x_t, accent_5, uv], dim=1)) + self.c_proj(c_p)).transpose(1, 2)
        cond = self.spk_proj(self.spk_emb(spk_id)).unsqueeze(1) + self.t_emb(t).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.v_out(self.norm(h)).transpose(1, 2)

    @torch.inference_mode()
    def sample_z(
        self,
        *,
        accent_5: Tensor,
        uv: Tensor,
        c_coarse: Tensor,
        spk_id: Tensor,
        steps: int = 12,
        cfg_scale: float = 1.6,
        seed: int = 42,
    ) -> Tensor:
        gen = torch.Generator(device=accent_5.device).manual_seed(seed)
        x = torch.randn(accent_5.shape, generator=gen, device=accent_5.device, dtype=torch.float32)
        null_spk = torch.full_like(spk_id, self.null_spk_id)
        ts = torch.tensor(sway_time_schedule(steps, s=-0.8), device=accent_5.device, dtype=torch.float32)
        for i in range(steps):
            t_cur = ts[i].expand(x.shape[0])
            dt = ts[i + 1] - ts[i]
            v_c = self.forward_v(x, t_cur, accent_5, uv, c_coarse, spk_id)
            if cfg_scale > 1.0:
                v_u = self.forward_v(x, t_cur, torch.zeros_like(accent_5), uv, torch.zeros_like(c_coarse), null_spk)
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = v_c
            x = x + dt * v
        return x.clamp(-3.0, 3.0) * uv


# ---------------------------------------------------------------------------
# 4. Stage 1 Workers (4 GPUs in Parallel, Strict <=12m Rolling HF Checkpoints!)
# ---------------------------------------------------------------------------

def fit_kmeans_256(out_dir: Path, *, k: int = 256, dry_run: bool = False) -> Path:
    """Fit K=256 L2-normalized Kotoba-v2 phonetic clusters across all 97 Genshin speakers (~15s!)."""
    kp = out_dir / "checkpoints" / "kmeans256_centroids.pt"
    if kp.exists():
        logger.info("[KMeans-256] Reusing %s", kp)
        return kp

    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    c_dim = int(meta["c_dim"])
    train_jobs = [j for j in meta["jobs"] if j["split"] == "train"]
    rng = random.Random(2026)
    rng.shuffle(train_jobs)
    sample_jobs = train_jobs[: (30 if dry_run else min(1800, len(train_jobs)))]

    vecs: list[np.ndarray] = []
    for j in sample_jobs:
        d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        c = d["c"].float().T.numpy()  # (T, D)
        norms = np.linalg.norm(c, axis=1, keepdims=True) + 1e-6
        c = c / norms
        stride = max(1, len(c) // 40)
        vecs.append(c[::stride])
    x = np.concatenate(vecs, axis=0).astype(np.float32)
    eff_k = min(32 if dry_run else k, len(x))
    logger.info("[KMeans-256] Fitting MiniBatchKMeans(K=%d) on %d normalized Kotoba frames (D=%d)...", eff_k, len(x), c_dim)
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=eff_k, batch_size=4096, max_iter=150, random_state=42, n_init=3)
    km.fit(x)
    centroids = F.normalize(torch.from_numpy(km.cluster_centers_.astype(np.float32)), dim=-1)
    save_and_push_ckpt(
        kp,
        {"centroids": centroids, "k": eff_k, "c_dim": c_dim},
        hf_repo=DEFAULT_HF_REPO,
        hf_rel_path=f"exp_v5/checkpoints/{kp.name}",
        dry_run=dry_run,
    )
    return kp


def stage_train_discrete_base(
    out_dir: Path,
    *,
    bottleneck_type: str,
    run_name: str,
    init_v4_ckpt: Path,
    steps: int = 6000,
    batch_size: int = 24,
    lr: float = 2.0e-4,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MIN,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v5",
    dry_run: bool = False,
) -> Path:
    """Train Hard-FSQ-1000 or Pure-KMeans-256 Zero-RMS VC warm-started from exp_v4 massive_base."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    if ckpt_path.exists():
        logger.info("[%s] Reusing existing %s", run_name, ckpt_path)
        return ckpt_path

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    speakers = meta["speakers"]
    c_dim = int(meta["c_dim"])
    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)

    centroids = None
    if bottleneck_type == "kmeans_256":
        kp = fit_kmeans_256(out_dir, k=256, dry_run=dry_run)
        centroids = torch.load(kp, map_location="cpu", weights_only=False)["centroids"]

    dim = 64 if dry_run else 768
    layers = 4 if dry_run else 12
    heads = 4 if dry_run else 12

    net = DiscreteZeroRMSVFlowVC(
        num_speakers=len(speakers),
        bottleneck_type=bottleneck_type,
        kmeans_centroids=centroids,
        content_dim=c_dim,
        dim=dim,
        num_layers=layers,
        num_heads=heads,
    ).to(device)

    # Warm-start U-ViT decoder + speaker/ref/F0 weights from exp_v4 massive_base_95spk!
    resume_path = ckpt_dir / f"{run_name}_resume.pt"
    start_step = 0
    resume_ck = None
    if resume_path.exists():
        resume_ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        net.load_state_dict({k: v.float() for k, v in resume_ck["state_dict"].items()}, strict=True)
        start_step = int(resume_ck.get("step", 0))
        logger.info("[%s] TRUE-RESUMING from %s at step %d!", run_name, resume_path.name, start_step)
    elif init_v4_ckpt.exists():
        ck_v4 = torch.load(init_v4_ckpt, map_location="cpu", weights_only=False)
        sd_v4 = {k: v.float() for k, v in ck_v4["ema_state_dict"].items() if not k.startswith("demasc.")}
        missing, unexpected = net.load_state_dict(sd_v4, strict=False)
        logger.info(
            "[%s] Warm-started decoder from %s (skipped %d new bottleneck keys, %d unexpected)",
            run_name, init_v4_ckpt.name, len(missing), len(unexpected),
        )

    ema_net = copy.deepcopy(net).eval()
    if resume_ck is not None and resume_ck.get("ema_state_dict") is not None:
        ema_net.load_state_dict({k: v.float() for k, v in resume_ck["ema_state_dict"].items()}, strict=True)

    grl_disc = VIBGRLDiscriminators(c_dim, net.z_dim, len(speakers)).to(device)
    if resume_ck is not None and resume_ck.get("grl_state_dict") is not None:
        grl_disc.load_state_dict({k: v.float() for k, v in resume_ck["grl_state_dict"].items()}, strict=True)

    # Higher LR for fresh discrete bottleneck (3x), gentler LR for warm-started U-ViT decoder (0.75x)
    bn_params = list(net.demasc.parameters()) + list(net.c_proj.parameters())
    bn_ids = {id(p) for p in bn_params}
    dec_params = [p for p in net.parameters() if id(p) not in bn_ids]
    opt = torch.optim.AdamW(
        [
            {"params": bn_params, "lr": lr * 2.5},
            {"params": dec_params, "lr": lr * 0.75},
            {"params": list(grl_disc.parameters()), "lr": lr},
        ],
        betas=(0.9, 0.98), weight_decay=1e-2, fused=(device.type == "cuda"),
    )
    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else batch_size
    eff_seg = 64 if dry_run else 192
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=lr * 0.08)

    if resume_ck is not None:
        if resume_ck.get("opt_state_dict") is not None:
            opt.load_state_dict(_opt_state_to_fp32(resume_ck["opt_state_dict"]))
        if resume_ck.get("sched_state_dict") is not None:
            sched.load_state_dict(resume_ck["sched_state_dict"])
        del resume_ck

    ds = ShardedGenshinDataset(
        out_dir / "clips",
        meta["jobs"],
        c_dim=c_dim,
        seg_frames=eff_seg,
        target_only=None,
        aug_prob=0.55,
        fem_sample_prob=0.70,
        length=(max(0, eff_steps - start_step) + 50) * eff_bsz,
    )
    loader = DataLoader(
        ds, batch_size=eff_bsz, num_workers=0 if dry_run else 4,
        pin_memory=(device.type == "cuda"), persistent_workers=(not dry_run),
        prefetch_factor=None if dry_run else 3,
    )
    all_params = list(net.parameters()) + list(grl_disc.parameters())
    use_bf16 = device.type == "cuda"
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    pusher = AsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run)
    t0 = time.perf_counter()
    last_save_t = time.monotonic()
    it_loader = iter(loader)

    logger.info("[%s] Training (%s, ZERO-RMS) steps %d->%d (bsz=%d, clips=%d)...", run_name, bottleneck_type, start_step + 1, eff_steps, eff_bsz, len(ds.train_jobs))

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

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss_fm, loss_sharp, loss_inv, c_clean, z_bn = net(batch, sharp_weight=0.15)
            ramp = min(1.0, step / 1500.0)
            g_log, s_log = grl_disc(c_clean, z_bn, 0.35 * ramp, 0.18 * ramp)
            loss_grl = 0.10 * F.binary_cross_entropy_with_logits(g_log, batch["is_female"]) + 0.03 * F.cross_entropy(s_log, batch["speaker_id"])
            loss = loss_fm + 0.15 * loss_sharp + 0.35 * loss_inv + loss_grl

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        _update_ema(ema_net, net, decay=0.997 if step > 300 else 0.97)

        if (step - start_step) == 1 or step % (10 if dry_run else 1000) == 0 or step == eff_steps:
            el = time.perf_counter() - t0
            logger.info(
                "[%s] step %d/%d | fm=%.4f sharp=%.4f inv=%.4f grl=%.4f | %.1f it/s",
                run_name, step, eff_steps,
                float(loss_fm.detach()), float(loss_sharp.detach()),
                float(loss_inv.detach()), float(loss_grl.detach()),
                (step - start_step) / max(el, 1e-3),
            )

        if step < eff_steps and ((dry_run and step == eff_steps // 2) or (not dry_run and (time.monotonic() - last_save_t) >= save_every_sec)):
            last_save_t = time.monotonic()
            pusher.save_and_push_async(
                resume_path,
                {
                    "run_name": run_name, "bottleneck_type": bottleneck_type, "kmeans_centroids": centroids,
                    "step": step, "c_dim": c_dim, "dim": dim, "num_layers": layers, "num_heads": heads,
                    "num_speakers": len(speakers), "spk_name_to_id": meta["spk_name_to_id"],
                    "mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"],
                    "f0_stats_by_spk": meta["f0_stats_by_spk"],
                    "state_dict": _state_to_bf16(net.state_dict()),
                    "ema_state_dict": _state_to_bf16(ema_net.state_dict()),
                    "grl_state_dict": _state_to_bf16(grl_disc.state_dict()),
                    "opt_state_dict": _opt_state_to_bf16(opt.state_dict()),
                    "sched_state_dict": sched.state_dict(),
                },
                f"{hf_prefix}/checkpoints/{resume_path.name}",
            )

    pusher.wait()
    save_and_push_ckpt(
        ckpt_path,
        {
            "run_name": run_name, "bottleneck_type": bottleneck_type, "kmeans_centroids": centroids,
            "step": eff_steps, "c_dim": c_dim, "dim": dim, "num_layers": layers, "num_heads": heads,
            "num_speakers": len(speakers), "spk_name_to_id": meta["spk_name_to_id"],
            "mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"],
            "f0_stats_by_spk": meta["f0_stats_by_spk"],
            "ema_state_dict": _state_to_bf16(ema_net.state_dict()),
        },
        hf_repo=hf_repo,
        hf_rel_path=f"{hf_prefix}/checkpoints/{ckpt_path.name}",
        dry_run=dry_run,
    )
    del net, ema_net, grl_disc, opt
    free_gpu()
    return ckpt_path


def stage_train_word_accent_f0(
    out_dir: Path,
    *,
    steps: int = 8000,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MIN,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v5",
    dry_run: bool = False,
) -> Path:
    """Train 1D Flow-Matching Target F0 Generator conditioned on 5-level word accent across all 64 females!"""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "word_accent_flow_f0.pt"
    if ckpt_path.exists():
        logger.info("[WordAccentFlowF0] Reusing %s", ckpt_path)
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
    model = WordAccentFlowF0(len(meta["speakers"]), content_dim=c_dim, dim=dim, num_layers=layers).to(device)
    ema_m = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else 24
    eff_seg = 96 if dry_run else 384
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=2e-5)

    use_bf16 = device.type == "cuda"
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    pusher = AsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run)
    resume_path = ckpt_dir / "word_accent_flow_f0_resume.pt"
    t0 = time.perf_counter()
    last_save_t = time.monotonic()

    logger.info("[WordAccentFlowF0] Training Flow-Matching F0 Generator across %d females (%d steps)...", len(fem_spks), eff_steps)

    for step in range(1, eff_steps + 1):
        z_gt_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        acc_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
        c_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
        spk_b = torch.zeros((eff_bsz,), dtype=torch.long)

        for bi in range(eff_bsz):
            spk = random.choice(target_spks) if (target_spks and random.random() < 0.50) else random.choice(fem_spks)
            j = random.choice(fem_by_spk[spk])
            d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
            t_tot = d["mel"].shape[-1]
            f0_np = d["f0"][0].float().numpy()
            uv_np = d["uv"][0].float().numpy()
            st_m = f0_stats[spk]
            lm, ls = float(st_m["log_mean"]), float(st_m["log_std"])
            v = (f0_np > 40.0) & (uv_np > 0.5)
            z_np = np.where(v, np.clip((np.log(np.maximum(f0_np, 1.0)) - lm) / max(ls, 0.08), -3.0, 3.0), 0.0).astype(np.float32)
            acc_np = extract_word_level_accent_5lvl(f0_np, uv_np)
            c_n = norm_kotoba(d["c"], t_tot)

            if t_tot >= eff_seg:
                st = random.randint(0, t_tot - eff_seg)
                sl = slice(st, st + eff_seg)
                z_gt_b[bi, 0].copy_(torch.from_numpy(z_np[sl]))
                acc_b[bi, 0].copy_(torch.from_numpy(acc_np[sl]))
                uv_b[bi, 0].copy_(torch.from_numpy(uv_np[sl]))
                c_b[bi].copy_(c_n[:, sl])
            else:
                z_gt_b[bi, 0, :t_tot].copy_(torch.from_numpy(z_np))
                acc_b[bi, 0, :t_tot].copy_(torch.from_numpy(acc_np))
                uv_b[bi, 0, :t_tot].copy_(torch.from_numpy(uv_np))
                c_b[bi, :, :t_tot].copy_(c_n)
            spk_b[bi] = int(j["speaker_id"])

        x1 = z_gt_b.to(device)
        acc = acc_b.to(device)
        uv_t = uv_b.to(device)
        c_t = c_b.to(device)
        spk_t = spk_b.to(device)

        # CFG dropout 15%
        drop = torch.rand(eff_bsz, device=device) < 0.15
        spk_in = torch.where(drop, torch.full_like(spk_t, model.null_spk_id), spk_t)
        acc_in = acc * (~drop).float().view(-1, 1, 1)
        c_in = c_t * (~drop).float().view(-1, 1, 1)

        t_fm = sample_sway_t(eff_bsz, device=device)
        x0 = torch.randn_like(x1)
        t_v = t_fm.view(-1, 1, 1)
        xt = (1.0 - t_v) * x0 + t_v * x1
        v_tgt = x1 - x0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            v_pred = model.forward_v(xt, t_fm, acc_in, uv_t, c_in, spk_in)
            w = torch.where(uv_t > 0.5, torch.ones_like(uv_t), torch.full_like(uv_t, 0.15))
            loss = ((v_pred - v_tgt) ** 2 * w).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema_m, model, decay=0.996 if step > 200 else 0.97)

        if step == 1 or step % (10 if dry_run else 2000) == 0 or step == eff_steps:
            logger.info("[WordAccentFlowF0] step %d/%d | fm=%.4f | %.1fs", step, eff_steps, float(loss.detach()), time.perf_counter() - t0)

        if step < eff_steps and not dry_run and (time.monotonic() - last_save_t) >= save_every_sec:
            last_save_t = time.monotonic()
            pusher.save_and_push_async(
                resume_path,
                {
                    "step": step, "dim": dim, "num_layers": layers, "c_dim": c_dim,
                    "num_speakers": len(meta["speakers"]),
                    "state_dict": _state_to_bf16(model.state_dict()),
                    "ema_state_dict": _state_to_bf16(ema_m.state_dict()),
                },
                f"{hf_prefix}/checkpoints/{resume_path.name}",
            )

    pusher.wait()
    save_and_push_ckpt(
        ckpt_path,
        {
            "dim": dim, "num_layers": layers, "c_dim": c_dim, "num_speakers": len(meta["speakers"]),
            "ema_state_dict": _state_to_bf16(ema_m.state_dict()),
        },
        hf_repo=hf_repo,
        hf_rel_path=f"{hf_prefix}/checkpoints/{ckpt_path.name}",
        dry_run=dry_run,
    )
    del model, ema_m, opt
    free_gpu()
    return ckpt_path


def stage_synth_user_revbt_pairs(
    out_dir: Path,
    *,
    base_v4_ckpt: Path,
    rev_steps: int = 800,
    n_synth_pairs: int = 240,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v5",
    dry_run: bool = False,
) -> None:
    """GPU 3 in Stage 1: Synthesize Reverse-Parallel pairs for BOTH 34j_2023 & 34j_2026 -> Nahida & Furina!

    Adapts exp_v4 massive_base onto 95 adapt clips of 34j_2023 (and 34j_2026), converts 240 real
    studio Nahida & Furina clips into synth_34j_2023 & synth_34j_2026 voices, re-encodes with batched
    Kotoba-v2, and immediately pushes compact `revbt_pairs_34j_*.pt` to HF!
    """
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    user_pack = torch.load(out_dir / "user_datasets.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)
    f0_stats = meta["f0_stats_by_spk"]
    c_dim = int(meta["c_dim"])
    use_bf16 = device.type == "cuda"
    eff_bsz = 4 if dry_run else 16
    eff_seg = 64 if dry_run else 192

    vocoder = None if dry_run else BigVGANv2Vocoder(use_pretrained=True).to(device).eval()
    kotoba = BatchedKotobaExtractor(device=device, dry_run=dry_run)

    for user_spk in ("34j_2023", "34j_2026"):
        pairs_p = ckpt_dir / f"revbt_pairs_{user_spk}.pt"
        if pairs_p.exists():
            logger.info("[RevBT-Pairs %s] Reusing existing %s", user_spk, pairs_p.name)
            continue

        u_info = user_pack["speakers"][user_spk]
        adapt_data = [x for x in u_info["items"] if x["split"] == "user_adapt"]
        src_st = u_info["f0_stats"]
        # Reuse a reserved male speaker ID slot (e.g. Neuvillette's slot) during temporary reverse VC
        tmp_sid = int(meta["spk_name_to_id"].get("Neuvillette", 0))

        rev_net, _ = _load_vib_vc(base_v4_ckpt, device)
        rev_net.train()
        opt_rev = torch.optim.AdamW(rev_net.parameters(), lr=1.0e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
        eff_rev = 12 if dry_run else rev_steps
        t0 = time.perf_counter()
        logger.info("[RevBT-Pairs %s] Adapting Reverse VC (Any -> %s) on %d adapt clips (%d steps)...", user_spk, user_spk, len(adapt_data), eff_rev)

        for step in range(1, eff_rev + 1):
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
                "speaker_id": torch.full((eff_bsz,), tmp_sid, device=device, dtype=torch.long),
            }
            opt_rev.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                cc, _ = rev_net.purify_content(c_b.to(device))
                lfm, lsh = rev_net.training_losses(batch, cc, sharp_weight=0.10)
                loss = lfm + 0.10 * lsh
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rev_net.parameters(), 1.0)
            opt_rev.step()
            if step == 1 or step % (10 if dry_run else 400) == 0 or step == eff_rev:
                logger.info("[RevBT-Pairs %s] Reverse VC step %d/%d | fm=%.4f | %.1fs", user_spk, step, eff_rev, float(lfm.detach()), time.perf_counter() - t0)

        rev_net.eval()
        del opt_rev
        free_gpu()

        ref_m = min(adapt_data[:30], key=lambda d: abs(d["mel"].shape[-1] - 280))["mel"].float().to(device)
        ref_m_n = ((ref_m[:, : min(ref_m.shape[-1], 280)] - mel_mean) / mel_std).unsqueeze(0)
        spk_m_t = torch.tensor([tmp_sid], device=device, dtype=torch.long)

        compact_pairs: dict[str, list[tuple[int, Tensor]]] = {}
        for tgt in SPECIALIST_TARGETS:
            tgt_jobs = [j for j in meta["jobs"] if j["split"] == "train" and j["speaker"] == tgt]
            rng_l = random.Random(42 + hash(tgt) % 999)
            rng_l.shuffle(tgt_jobs)
            picked = tgt_jobs[: (6 if dry_run else min(n_synth_pairs, len(tgt_jobs)))]
            tgt_st = f0_stats[tgt]

            t_b = time.perf_counter()
            synth_wavs: list[np.ndarray] = []
            cidxs: list[int] = []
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
                        steps=4 if dry_run else 8, cfg_scale=1.5, seed=700 + idx_p,
                    )
                    mel_m = mel_m_n.float() * mel_std + mel_mean
                    if dry_run or vocoder is None:
                        dur_s = nf * BIGVGAN_HOP / SR
                        wav_m = (0.20 * np.sin(2 * np.pi * 130.0 * np.linspace(0, dur_s, int(dur_s * SR), dtype=np.float32))).astype(np.float32)
                    else:
                        wav_m = vocoder(mel_m).squeeze().detach().cpu().numpy().astype(np.float32)
                synth_wavs.append(wav_m)
                cidxs.append(int(j["clip_idx"]))

            c_synth_list = kotoba.extract_batch(synth_wavs, batch_size=32)
            compact_pairs[tgt] = [(cid, cs.detach().cpu().to(torch.bfloat16)) for cid, cs in zip(cidxs, c_synth_list, strict=True)]
            logger.info("[RevBT-Pairs %s -> %s] Synthesized %d pairs in %.1fs!", user_spk, tgt, len(cidxs), time.perf_counter() - t_b)

        save_and_push_ckpt(
            pairs_p,
            {"src_male": user_spk, "targets": list(SPECIALIST_TARGETS), "pairs_by_tgt": compact_pairs},
            hf_repo=hf_repo,
            hf_rel_path=f"{hf_prefix}/checkpoints/{pairs_p.name}",
            dry_run=dry_run,
        )
        del rev_net
        free_gpu()

    del vocoder, kotoba
    free_gpu()


# ---------------------------------------------------------------------------
# 5. Stage 2: 4-GPU Parallel Discrete 1-to-1 Specialization (34j_2023 & 34j_2026)
# ---------------------------------------------------------------------------

def stage_train_discrete_1to1(
    out_dir: Path,
    *,
    base_discrete_ckpt: Path,
    user_spk: str,
    tag_prefix: str,
    fwd_steps: int = 2000,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v5",
    dry_run: bool = False,
) -> None:
    """Fine-tune Hard-FSQ-1000 or KMeans-256 Zero-RMS 1-to-1 onto 100% REAL Nahida & Furina mels!"""
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    ckpt_dir = out_dir / "checkpoints"
    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)
    spk_name_to_id = meta["spk_name_to_id"]
    c_dim = int(meta["c_dim"])

    pairs_p = ckpt_dir / f"revbt_pairs_{user_spk}.pt"
    pc = torch.load(pairs_p, map_location="cpu", weights_only=False)
    eff_bsz = 4 if dry_run else 16
    eff_seg = 64 if dry_run else 192
    eff_steps = 15 if dry_run else fwd_steps
    use_bf16 = device.type == "cuda"

    for tgt in SPECIALIST_TARGETS:
        mp = ckpt_dir / f"{tag_prefix}_{user_spk}_to_{tgt.lower()}.pt"
        if mp.exists():
            logger.info("[%s] Reusing existing %s", mp.stem, mp.name)
            continue

        fwd_net, base_ck = _load_discrete_vc(base_discrete_ckpt, device)
        ema_fwd = copy.deepcopy(fwd_net).eval()
        fwd_net.train()
        tgt_sid = int(spk_name_to_id[tgt])

        # Load real studio target clips paired with synth_user Kotoba features
        pairs = []
        for cid, c_sm in pc["pairs_by_tgt"][tgt]:
            rd = torch.load(clips_dir / f"{int(cid):06d}.pt", weights_only=False)
            pairs.append({"c_synth": c_sm, "real_data": rd})

        opt_f = torch.optim.AdamW(fwd_net.parameters(), lr=6.0e-5, betas=(0.9, 0.98), weight_decay=1e-2, fused=(device.type == "cuda"))
        sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=max(1, eff_steps), eta_min=1e-5)
        t0 = time.perf_counter()
        logger.info("[%s] Fine-tuning %s 1-to-1 (%s -> %s) for %d steps on %d pairs...", mp.stem, base_ck["bottleneck_type"], user_spk, tgt, eff_steps, len(pairs))

        for step in range(1, eff_steps + 1):
            mel_b = torch.full((eff_bsz, BIGVGAN_N_MELS, eff_seg), MEL_SILENCE_VAL, dtype=torch.float32)
            ref_b = torch.full((eff_bsz, BIGVGAN_N_MELS, eff_seg), MEL_SILENCE_VAL, dtype=torch.float32)
            f0_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
            uv_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
            rms_b = torch.zeros((eff_bsz, 1, eff_seg), dtype=torch.float32)
            c_in_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
            c_orig_b = torch.zeros((eff_bsz, c_dim, eff_seg), dtype=torch.float32)
            vw_b = torch.full((eff_bsz, 1, eff_seg), 0.25, dtype=torch.float32)

            for bi in range(eff_bsz):
                pp = random.choice(pairs)
                rd = pp["real_data"]
                mel = rd["mel"].float()
                t_tot = mel.shape[-1]
                c_real = norm_kotoba(rd["c"], t_tot)
                c_in = norm_kotoba(pp["c_synth"], t_tot) if random.random() < 0.72 else c_real

                if t_tot >= eff_seg:
                    st = random.randint(0, t_tot - eff_seg)
                    sl = slice(st, st + eff_seg)
                    mel_b[bi].copy_(mel[:, sl])
                    f0_b[bi].copy_(rd["f0"][:, sl].float())
                    uv_b[bi].copy_(rd["uv"][:, sl].float())
                    c_in_b[bi].copy_(c_in[:, sl])
                    c_orig_b[bi].copy_(c_real[:, sl])
                    vw_b[bi].fill_(1.0)
                else:
                    mel_b[bi, :, :t_tot].copy_(mel)
                    f0_b[bi, :, :t_tot].copy_(rd["f0"].float())
                    uv_b[bi, :, :t_tot].copy_(rd["uv"].float())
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
                linv = F.l1_loss(c_clean, c_tgt) + (1.0 - F.cosine_similarity(c_clean, c_tgt, dim=1)).mean()
                loss = lfm + 0.15 * lsh + 0.45 * linv

            loss.backward()
            torch.nn.utils.clip_grad_norm_(fwd_net.parameters(), 1.0)
            opt_f.step()
            sched_f.step()
            _update_ema(ema_fwd, fwd_net, decay=0.995 if step > 150 else 0.97)

            if step == 1 or step % (10 if dry_run else 500) == 0 or step == eff_steps:
                logger.info("[%s] step %d/%d | fm=%.4f sharp=%.4f inv=%.4f | %.1fs", mp.stem, step, eff_steps, float(lfm.detach()), float(lsh.detach()), float(linv.detach()), time.perf_counter() - t0)

        save_and_push_ckpt(
            mp,
            {
                "run_name": mp.stem, "bottleneck_type": base_ck["bottleneck_type"],
                "kmeans_centroids": base_ck.get("kmeans_centroids"),
                "src_male": user_spk, "target_speaker": tgt, "step": eff_steps,
                "c_dim": c_dim, "dim": base_ck["dim"], "num_layers": base_ck["num_layers"],
                "num_heads": base_ck["num_heads"], "num_speakers": base_ck["num_speakers"],
                "spk_name_to_id": spk_name_to_id,
                "mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"],
                "f0_stats_by_spk": meta["f0_stats_by_spk"],
                "ema_state_dict": _state_to_bf16(ema_fwd.state_dict()),
            },
            hf_repo=hf_repo,
            hf_rel_path=f"{hf_prefix}/checkpoints/{mp.name}",
            dry_run=dry_run,
        )
        del fwd_net, ema_fwd, opt_f
        free_gpu()


# ---------------------------------------------------------------------------
# 6. Stage 3: 4-Tab Synthesis, 2-Pass Purification, 4-Judge & Blind Web UI!
# ---------------------------------------------------------------------------

def build_v5_blind_gallery(out_dir: Path, records: list[dict[str, Any]], tgt_ref_wavs: dict[str, str]) -> Path:
    """Build 4-tab blind Web UI with SOURCE + TARGET VOICE players for exp_v5."""
    return build_v4_blind_gallery(
        out_dir,
        records,
        tgt_ref_wavs,
        tab_meta=[
            ("user_2023_low", "Tab 1: 34j_2023 (Low Voice) 1-to-1 & Abstraction"),
            ("user_2026_womanly", "Tab 2: 34j_2026 (Womanly Voice) 1-to-1 & Abstraction"),
            ("word_accent_f0", "Tab 3: Word-Accent Generative Flow-F0 vs Fujisaki"),
            ("deep_genshin", "Tab 4: Deep Genshin Males (Neuvillette & Dainsleif)"),
        ],
        title="voicepaw2 exp_v5 — Hard Discrete Abstraction (FSQ-1000 / KMeans-256) + Word-Accent Flow-F0 + 34j (2023 vs 2026)",
        subtitle="Zero-residual discrete bottlenecks (FSQ-1000 25Hz & KMeans-256), zero source RMS, 5-level word-accent generative Flow-F0, and 2-Pass Purification — evaluated on <b>34j_2023 (Low)</b> &amp; <b>34j_2026 (Womanly)</b> parallel sentences plus deep Genshin males. Includes BOTH <b>SOURCE</b> and real <b>TARGET VOICE</b> audio!",
        store_key="voicepaw2_exp_v5_ratings",
        html_name="exp_v5_blind.html",
    )


def stage_evaluate_v5(
    out_dir: Path,
    *,
    v4_ckpt_dir: Path,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v5",
    dry_run: bool = False,
) -> Path:
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    user_pack = torch.load(out_dir / "user_datasets.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    ck_dir = out_dir / "checkpoints"
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)
    f0_stats = meta["f0_stats_by_spk"]
    spk_name_to_id = meta["spk_name_to_id"]
    jobs = meta["jobs"]

    # Load vocoder + Batched Kotoba (for novel 2-Pass Re-Encoded Purification!)
    vocoder = None if dry_run else BigVGANv2Vocoder(use_pretrained=True).to(device).eval()
    kotoba = BatchedKotobaExtractor(device=device, dry_run=dry_run)

    # Target reference mels & WAVs (synthesize target ref WAV from BigVGAN mel if raw Genshin wav isn't on disk!)
    ref_mel_by_tgt: dict[str, Tensor] = {}
    ref_wav_by_tgt: dict[str, str] = {}
    tgt_train_wavs: dict[str, list[str]] = {}
    tgt_ref_dir = out_dir / "tgt_refs"
    tgt_ref_dir.mkdir(parents=True, exist_ok=True)

    for tgt in EVAL_TARGET_FEMALES:
        t_jobs = [j for j in jobs if j["split"] == "train" and j["speaker"] == tgt]
        best_d, best_j, best_diff = None, None, 1e9
        t_wavs: list[str] = []
        for idx_k, j in enumerate(t_jobs[:20]):
            d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
            diff = abs(d["mel"].shape[-1] - 300)
            if diff < best_diff:
                best_diff, best_d, best_j = diff, d, j
            if idx_k < 10:
                if Path(j["wav_path"]).exists():
                    t_wavs.append(j["wav_path"])
                else:
                    rp = tgt_ref_dir / f"{tgt}_{idx_k:02d}.wav"
                    if not rp.exists():
                        if dry_run or vocoder is None:
                            sf.write(rp, np.zeros(SR * 2, dtype=np.float32), SR, subtype="PCM_16")
                        else:
                            with torch.no_grad():
                                wv = vocoder(d["mel"].float().unsqueeze(0).to(device)).squeeze().detach().cpu().numpy().astype(np.float32)
                            sf.write(rp, np.clip(wv, -0.99, 0.99), SR, subtype="PCM_16")
                    t_wavs.append(str(rp))
        tgt_train_wavs[tgt] = t_wavs
        assert best_d is not None and best_j is not None
        m_ref = best_d["mel"].float().to(device)
        ref_mel_by_tgt[tgt] = ((m_ref[:, : min(m_ref.shape[-1], 300)] - mel_mean) / mel_std).unsqueeze(0)
        if Path(best_j["wav_path"]).exists():
            ref_wav_by_tgt[tgt] = best_j["wav_path"]
        else:
            rp = tgt_ref_dir / f"ref_{tgt}.wav"
            if not rp.exists():
                if dry_run or vocoder is None:
                    sf.write(rp, np.zeros(SR * 2, dtype=np.float32), SR, subtype="PCM_16")
                else:
                    with torch.no_grad():
                        wv = vocoder(best_d["mel"].float().unsqueeze(0).to(device)).squeeze().detach().cpu().numpy().astype(np.float32)
                    sf.write(rp, np.clip(wv, -0.99, 0.99), SR, subtype="PCM_16")
            ref_wav_by_tgt[tgt] = str(rp)

    # Load models
    v4_base, _ = _load_vib_vc(v4_ckpt_dir / "massive_base_95spk.pt", device)
    v4_base.eval()
    v4_specs: dict[str, VIBSharpVFlowVC] = {}
    for tgt in SPECIALIST_TARGETS:
        sp = v4_ckpt_dir / f"{tgt.lower()}_specialist_168m.pt"
        if sp.exists():
            sn, _ = _load_vib_vc(sp, device)
            v4_specs[tgt] = sn.eval()

    fsq_base, _ = _load_discrete_vc(ck_dir / "fsq1000_25hz_base.pt", device)
    fsq_base.eval()
    km_base, _ = _load_discrete_vc(ck_dir / "kmeans256_base.pt", device)
    km_base.eval()

    # Load WordAccentFlowF0
    f0_ck = torch.load(ck_dir / "word_accent_flow_f0.pt", map_location="cpu", weights_only=False)
    flow_f0 = WordAccentFlowF0(
        f0_ck["num_speakers"], content_dim=f0_ck["c_dim"], dim=f0_ck["dim"], num_layers=f0_ck["num_layers"],
    ).to(device)
    flow_f0.load_state_dict({k: v.float() for k, v in f0_ck["ema_state_dict"].items()}, strict=True)
    flow_f0.eval()

    eval_steps = 4 if dry_run else 16

    def _f0_gen(d: dict[str, Any], tgt_spk: str) -> np.ndarray:
        nf = d["mel"].shape[-1]
        f0_np = d["f0"][0].float().numpy()
        uv_np = d["uv"][0].float().numpy()
        acc_5 = extract_word_level_accent_5lvl(f0_np, uv_np)
        acc_t = torch.from_numpy(acc_5).view(1, 1, nf).to(device)
        uv_t = torch.from_numpy(uv_np).view(1, 1, nf).to(device)
        c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        t_sid = torch.tensor([int(spk_name_to_id[tgt_spk])], device=device, dtype=torch.long)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_out = flow_f0.sample_z(accent_5=acc_t, uv=uv_t, c_coarse=c_t, spk_id=t_sid, steps=4 if dry_run else 12, cfg_scale=1.6, seed=42)[0, 0].float().cpu().numpy()
        tgt_st = f0_stats[tgt_spk]
        lm, ls = float(tgt_st["log_mean"]), float(tgt_st["log_std"])
        out_hz = np.where(uv_np > 0.5, np.clip(np.exp(z_out * ls + lm), 135.0, 760.0), 0.0)
        return out_hz.astype(np.float32)

    def _synth(net: VIBSharpVFlowVC, c_tensor: Tensor, f0_hz_np: np.ndarray, uv_t: Tensor, rms_t: Tensor, tgt_spk: str, out_p: Path | None, *, drop_rms: bool = True) -> tuple[np.ndarray, float]:
        nf = uv_t.shape[-1]
        f0_t = torch.from_numpy(f0_hz_np).view(1, 1, nf).to(device)
        t_sid = torch.tensor([int(spk_name_to_id[tgt_spk])], device=device, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cc, _ = net.purify_content(c_tensor)
            mel_n = net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=t_sid, ref_mel_norm=ref_mel_by_tgt[tgt_spk],
                steps=eval_steps, cfg_scale=1.6, drop_rms_infer=drop_rms, seed=42,
            )
            mel_hat = mel_n.float() * mel_std + mel_mean
            if dry_run or vocoder is None:
                dur_s = nf * BIGVGAN_HOP / SR
                wav = (0.20 * np.sin(2 * np.pi * 320.0 * np.linspace(0, dur_s, int(dur_s * SR), dtype=np.float32))).astype(np.float32)
            else:
                wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        dt = time.perf_counter() - t0
        wav = np.clip(wav, -0.99, 0.99).astype(np.float32)
        if out_p is not None:
            sf.write(out_p, wav, SR, subtype="PCM_16")
        return wav, dt / max(len(wav) / SR, 1e-3)

    def _synth_2pass(net_pass1: VIBSharpVFlowVC, d: dict[str, Any], f0_hz_np: np.ndarray, tgt_spk: str, out_p: Path) -> float:
        """NOVEL 2-Pass Re-Encoded Purification: Pass 1 (Discrete VC -> female wav) -> Kotoba -> Pass 2 (Specialist)."""
        nf = d["mel"].shape[-1]
        uv_t = d["uv"].float().unsqueeze(0).to(device)
        rms_t = torch.zeros_like(uv_t)
        c1 = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        w1, rtf1 = _synth(net_pass1, c1, f0_hz_np, uv_t, rms_t, tgt_spk, None, drop_rms=True)
        c2_raw = kotoba.extract_batch([w1], batch_size=1)[0]
        c2 = norm_kotoba(c2_raw, nf).unsqueeze(0).to(device)
        polish_net = v4_specs.get(tgt_spk, v4_base)
        _, rtf2 = _synth(polish_net, c2, f0_hz_np, uv_t, rms_t, tgt_spk, out_p, drop_rms=True)
        return rtf1 + rtf2

    records: list[dict[str, Any]] = []

    def _add(tab: str, pk: str, tier: str, sys_n: str, src_spk: str, src_wav: str, tgt: str, wp: Path, gt_text: str, rtf: float) -> None:
        records.append({
            "tab": tab, "pair_key": pk, "tier": tier, "system": sys_n,
            "src_speaker": src_spk, "tgt_speaker": tgt,
            "src_wav": src_wav, "wav_path": str(wp), "gt_text": gt_text, "rtf": rtf,
        })

    # --- TAB 1 & TAB 2: 34j_2023 (Low Voice) & 34j_2026 (Womanly Voice) on EXACT SAME Sentences 1..3 ---
    for tab_k, user_spk in [("user_2023_low", "34j_2023"), ("user_2026_womanly", "34j_2026")]:
        logger.info("Synthesizing %s (%s) across Nahida & Furina...", tab_k, user_spk)
        u_info = user_pack["speakers"][user_spk]
        u_test = [x for x in u_info["items"] if x["split"] == "user_test"][: (1 if dry_run else 3)]
        u_st = u_info["f0_stats"]

        for tgt in SPECIALIST_TARGETS:
            fsq_1to1, _ = _load_discrete_vc(ck_dir / f"fsq1000_{user_spk}_to_{tgt.lower()}.pt", device)
            fsq_1to1.eval()
            km_1to1, _ = _load_discrete_vc(ck_dir / f"kmeans256_{user_spk}_to_{tgt.lower()}.pt", device)
            km_1to1.eval()
            tgt_st = f0_stats[tgt]

            for d in u_test:
                nf = d["mel"].shape[-1]
                uv_t = d["uv"].float().unsqueeze(0).to(device)
                rms_t = d["rms"].float().unsqueeze(0).to(device)
                c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
                f0_fuj = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), u_st, tgt_st, strength=0.5)
                pk = f"{tab_k}_utt{d['utt_num']:02d}_to_{tgt}"
                tier = f"{user_spk}_to_{tgt.lower()}"

                for sys_n, net_u in [
                    ("01_expv4_cont_fujisaki_droprms", v4_specs.get(tgt, v4_base)),
                    ("02_fsq1000_25hz_zeroshot", fsq_base),
                    ("03_kmeans256_zeroshot", km_base),
                    ("04_fsq1000_1to1_revbt", fsq_1to1),
                    ("05_kmeans256_1to1_revbt", km_1to1),
                ]:
                    wp = wav_dir / f"{pk}_{sys_n}.wav"
                    _, rtf = _synth(net_u, c_t, f0_fuj, uv_t, rms_t, tgt, wp, drop_rms=True)
                    _add(tab_k, pk, tier, sys_n, user_spk, d["wav_path"], tgt, wp, d["text"], rtf)

                # System 6: Novel 2-Pass Re-Encoded Purification (FSQ 1-to-1 -> Kotoba -> Specialist)
                wp2 = wav_dir / f"{pk}_06_fsq1000_1to1_2pass.wav"
                rtf2 = _synth_2pass(fsq_1to1, d, f0_fuj, tgt, wp2)
                _add(tab_k, pk, tier, "06_fsq1000_1to1_2pass", user_spk, d["wav_path"], tgt, wp2, d["text"], rtf2)

            del fsq_1to1, km_1to1
            free_gpu()

    # --- TAB 3: Word-Level Accent Generative Flow-F0 vs Fujisaki-0.5 vs Linear ---
    logger.info("Synthesizing Tab 3 (WordAccentFlowF0 vs Fujisaki-0.5 vs Linear)...")
    t3_sources = [
        ("34j_2023", user_pack["speakers"]["34j_2023"]["items"][0], user_pack["speakers"]["34j_2023"]["f0_stats"], "Nahida"),
        ("34j_2026", user_pack["speakers"]["34j_2026"]["items"][0], user_pack["speakers"]["34j_2026"]["f0_stats"], "Furina"),
    ]
    for m_spk, m_split, tgt in [("Neuvillette", "unseen_test", "Klee"), (SEEN_DEEP_EVAL_MALE, "val", "Navia")]:
        mjs = [j for j in jobs if j["split"] == m_split and j["speaker"] == m_spk][:1]
        if mjs:
            j = mjs[0]
            dj = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
            sw = j["wav_path"]
            if not Path(sw).exists():
                sw_p = tgt_ref_dir / f"src_{m_spk}.wav"
                if not sw_p.exists():
                    if dry_run or vocoder is None:
                        sf.write(sw_p, np.zeros(SR * 2, dtype=np.float32), SR, subtype="PCM_16")
                    else:
                        with torch.no_grad():
                            wv = vocoder(dj["mel"].float().unsqueeze(0).to(device)).squeeze().detach().cpu().numpy().astype(np.float32)
                        sf.write(sw_p, np.clip(wv, -0.99, 0.99), SR, subtype="PCM_16")
                sw = str(sw_p)
            dj["wav_path"] = sw
            dj["text"] = j.get("text", "")
            t3_sources.append((m_spk, dj, f0_stats[m_spk], tgt))

    for src_spk, d, src_st, tgt in t3_sources:
        nf = d["mel"].shape[-1]
        uv_t = d["uv"].float().unsqueeze(0).to(device)
        rms_t = torch.zeros_like(uv_t)
        c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        tgt_st = f0_stats[tgt]
        f0_lin = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), src_st, tgt_st, strength=0.0)
        f0_fuj = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), src_st, tgt_st, strength=0.5)
        f0_flow = _f0_gen(d, tgt)
        pk = f"t3_{src_spk}_to_{tgt}"
        for sys_n, f0_u in [
            ("pitch_00_linear", f0_lin),
            ("pitch_05_fujisaki", f0_fuj),
            ("pitch_word_accent_flow_gen", f0_flow),
        ]:
            wp = wav_dir / f"{pk}_{sys_n}.wav"
            _, rtf = _synth(fsq_base, c_t, f0_u, uv_t, rms_t, tgt, wp, drop_rms=True)
            _add("word_accent_f0", pk, f"{src_spk}_to_{tgt.lower()}", sys_n, src_spk, d["wav_path"], tgt, wp, d.get("text", ""), rtf)

    # --- TAB 4: Deep Genshin Males (Neuvillette 127Hz & Dainsleif 93Hz) Abstraction Showdown ---
    logger.info("Synthesizing Tab 4 (Deep Genshin Males: Neuvillette & Dainsleif Abstraction Showdown)...")
    for m_spk, m_split in [("Neuvillette", "unseen_test"), (SEEN_DEEP_EVAL_MALE, "val")]:
        mjs = [j for j in jobs if j["split"] == m_split and j["speaker"] == m_spk][:1]
        if not mjs:
            continue
        j = mjs[0]
        d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        sw = j["wav_path"]
        if not Path(sw).exists():
            sw_p = tgt_ref_dir / f"src_{m_spk}.wav"
            if not sw_p.exists():
                if dry_run or vocoder is None:
                    sf.write(sw_p, np.zeros(SR * 2, dtype=np.float32), SR, subtype="PCM_16")
                else:
                    with torch.no_grad():
                        wv = vocoder(d["mel"].float().unsqueeze(0).to(device)).squeeze().detach().cpu().numpy().astype(np.float32)
                    sf.write(sw_p, np.clip(wv, -0.99, 0.99), SR, subtype="PCM_16")
            sw = str(sw_p)

        nf = d["mel"].shape[-1]
        uv_t = d["uv"].float().unsqueeze(0).to(device)
        rms_t = torch.zeros_like(uv_t)
        c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        for tgt in SPECIALIST_TARGETS:
            f0_fuj = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), d["uv"][0].float().numpy(), f0_stats[m_spk], f0_stats[tgt], strength=0.5)
            f0_flow = _f0_gen(d, tgt)
            pk = f"t4_{m_spk}_to_{tgt}"
            for sys_n, net_u, f0_u in [
                ("01_expv4_cont_fujisaki_droprms", v4_base, f0_fuj),
                ("02_fsq1000_25hz_fujisaki", fsq_base, f0_fuj),
                ("03_kmeans256_fujisaki", km_base, f0_fuj),
                ("04_fsq1000_word_accent_flow_f0", fsq_base, f0_flow),
            ]:
                wp = wav_dir / f"{pk}_{sys_n}.wav"
                _, rtf = _synth(net_u, c_t, f0_u, uv_t, rms_t, tgt, wp, drop_rms=True)
                _add("deep_genshin", pk, f"{m_spk.lower()}_to_{tgt.lower()}", sys_n, m_spk, sw, tgt, wp, j.get("text", ""), rtf)
            wp2 = wav_dir / f"{pk}_05_fsq1000_2pass.wav"
            rtf2 = _synth_2pass(fsq_base, d, f0_fuj, tgt, wp2)
            _add("deep_genshin", pk, f"{m_spk.lower()}_to_{tgt.lower()}", "05_fsq1000_2pass", m_spk, sw, tgt, wp2, j.get("text", ""), rtf2)

    del v4_base, v4_specs, fsq_base, km_base, flow_f0, vocoder, kotoba
    free_gpu()

    if not dry_run and hf_repo:
        hf_push_folder(wav_dir, f"{hf_prefix}/wavs", repo_id=hf_repo, commit_message="exp_v5: upload eval WAVs")

    # FourJudgeEvaluator + band_forensics
    logger.info("Running FourJudgeEvaluator on %d clips...", len(records))
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    if dry_run:
        for r in records:
            w, _ = sf.read(r["wav_path"], dtype="float32")
            foren = band_forensics(w, mel_ext_cpu)
            r["metrics"] = {
                "flat_1_4k": float(foren["flat_1_4k"]), "mel_dF": float(foren["mel_dF"]),
                "sim_tgt": 0.78, "sim_src": 0.12, "anti_male_margin": 0.66,
                "cer": 0.06, "conv_med_f0_hz": 310.0, "f0_corr": 0.96,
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
            if (i + 1) % 20 == 0 or (i + 1) == len(records):
                logger.info("  Scored %d / %d clips", i + 1, len(records))
        judge.unload_gpu_judges()

    (out_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# voicepaw2 `exp_v5` — Hard Discrete Abstraction (`FSQ-1000 25Hz` & `KMeans-256`) + `WordAccentFlowF0` + 2-Pass + `34j` (2023 vs 2026)",
        "- **Core Innovation:** Zero-residual hard discrete bottlenecks (4,000x tighter than continuous Kotoba), zero source RMS, 5-level word-accent Flow-Matching F0 generator, and 2-Pass Re-Encoded Purification.",
        "- **User Voices:** `437aewuh/jvs-34j-2023` (low voice) & `437aewuh/jvs-34j-2026` (womanly attempt), 75Hz HPF + active-speech -20dBFS RMS normalized, parallel held-out `1..3.wav`.",
        "",
    ]
    tab_titles = {
        "user_2023_low": "## Tab 1: `34j_2023` (Low Voice) 1-to-1 & Abstraction (`Nahida` & `Furina`)",
        "user_2026_womanly": "## Tab 2: `34j_2026` (Womanly Voice) 1-to-1 & Abstraction (`Nahida` & `Furina`)",
        "word_accent_f0": "## Tab 3: Pitch Abstraction (`Linear` vs `Fujisaki 0.5` vs `WordAccentFlowF0`)",
        "deep_genshin": "## Tab 4: Deep Genshin Males (`Neuvillette 127Hz` & `Dainsleif 93Hz`)",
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
    gal_html = build_v5_blind_gallery(out_dir, records, ref_wav_by_tgt)
    logger.info("Built exp_v5 4-tab Blind Web UI -> %s", gal_html)

    if not dry_run and hf_repo:
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)
    return summary_p


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="voicepaw2 exp_v5 discrete abstraction + 34j 2023/2026 suite")
    ap.add_argument("--stage", type=str, required=True, choices=[
        "all", "pull_cache", "prep_users", "train_fsq", "train_kmeans", "train_flow_f0",
        "synth_user_pairs", "train_1to1", "eval",
    ])
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/exp_v5_out"))
    ap.add_argument("--v4-ckpt-dir", type=Path, default=Path("/workspace/exp_v4_ckpts"))
    ap.add_argument("--base-steps", type=int, default=6000)
    ap.add_argument("--f0-steps", type=int, default=8000)
    ap.add_argument("--rev-steps", type=int, default=800)
    ap.add_argument("--fwd-steps", type=int, default=2000)
    ap.add_argument("--n-synth-pairs", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--user-spk", type=str, default="34j_2023")
    ap.add_argument("--bottleneck", type=str, default="fsq_25hz", choices=["fsq_25hz", "kmeans_256"])
    ap.add_argument("--save-every-minutes", type=float, default=DEFAULT_SAVE_EVERY_MIN)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default="exp_v5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    setup_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "prep_users", "train_fsq"):
        verify_hf_write_access(args.hf_repo, args.hf_prefix, args.out_dir, dry_run=args.dry_run)

    if args.stage == "pull_cache":
        if not stage_pull_cache(args.out_dir, dry_run=args.dry_run):
            raise SystemExit(1)
        return
    if args.stage == "prep_users":
        stage_prep_user_datasets(args.out_dir, dry_run=args.dry_run)
        return
    if args.stage == "train_fsq":
        stage_train_discrete_base(
            args.out_dir, bottleneck_type="fsq_25hz", run_name="fsq1000_25hz_base",
            init_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt",
            steps=args.base_steps, batch_size=args.batch_size,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_kmeans":
        stage_train_discrete_base(
            args.out_dir, bottleneck_type="kmeans_256", run_name="kmeans256_base",
            init_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt",
            steps=args.base_steps, batch_size=args.batch_size,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_flow_f0":
        stage_train_word_accent_f0(
            args.out_dir, steps=args.f0_steps, save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "synth_user_pairs":
        stage_synth_user_revbt_pairs(
            args.out_dir, base_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt",
            rev_steps=args.rev_steps, n_synth_pairs=args.n_synth_pairs,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_1to1":
        if args.bottleneck == "fsq_25hz":
            base_p = args.out_dir / "checkpoints" / "fsq1000_25hz_base.pt"
            tag = "fsq1000"
        else:
            base_p = args.out_dir / "checkpoints" / "kmeans256_base.pt"
            tag = "kmeans256"
        stage_train_discrete_1to1(
            args.out_dir, base_discrete_ckpt=base_p, user_spk=args.user_spk, tag_prefix=tag,
            fwd_steps=args.fwd_steps, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "eval":
        stage_evaluate_v5(
            args.out_dir, v4_ckpt_dir=args.v4_ckpt_dir,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return

    # Full sequential pipeline (for --dry-run!)
    stage_prep_user_datasets(args.out_dir, dry_run=args.dry_run)
    fsq_ck = stage_train_discrete_base(
        args.out_dir, bottleneck_type="fsq_25hz", run_name="fsq1000_25hz_base",
        init_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt",
        steps=args.base_steps, batch_size=args.batch_size,
        hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
    )
    km_ck = stage_train_discrete_base(
        args.out_dir, bottleneck_type="kmeans_256", run_name="kmeans256_base",
        init_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt",
        steps=args.base_steps, batch_size=args.batch_size,
        hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
    )
    stage_train_word_accent_f0(args.out_dir, steps=args.f0_steps, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    stage_synth_user_revbt_pairs(
        args.out_dir, base_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt",
        rev_steps=args.rev_steps, n_synth_pairs=args.n_synth_pairs,
        hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
    )
    for uspk in ("34j_2023", "34j_2026"):
        stage_train_discrete_1to1(args.out_dir, base_discrete_ckpt=fsq_ck, user_spk=uspk, tag_prefix="fsq1000", fwd_steps=args.fwd_steps, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
        stage_train_discrete_1to1(args.out_dir, base_discrete_ckpt=km_ck, user_spk=uspk, tag_prefix="kmeans256", fwd_steps=args.fwd_steps, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    stage_evaluate_v5(args.out_dir, v4_ckpt_dir=args.v4_ckpt_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
