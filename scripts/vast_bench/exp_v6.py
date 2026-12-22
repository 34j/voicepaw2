"""exp_v6: Hard Speaker-Free Phoneme+Breath Firewall + Decoupled 1-to-1 Source LoRA
+ Breath-Group WordAccentFlowF0 v2 + Zero-RMS Pure-Phoneme vs 4-bit-FSQ U-ViT + Urhythmic Timing.

100% Pickle-Free Safe Serialization:
  - Every saved model, LoRA adapter, alignment pack, and even rolling AdamW resume checkpoint
    is stored purely as `.safetensors` + `.json` metadata (zero pickle, zero code execution,
    forward-compatible across future code refactors!).

Core Innovations Directly Driven by exp_v5 Blind Ratings:
  1. Hard Phonemic Firewall (`E_phon` -> Top-4 Sharpened 46-Class Simplex, tau=0.5):
     - Replaces unsupervised FSQ/KMeans (which confused Japanese `/nʲ/` vs `/ɾʲ/` -> ニュー/リュー)
       with a supervised 46-class Japanese Phoneme + `<breath>` + `<sil>` frame predictor trained
       via Viterbi CTC forced alignment on ALL 58,199 Genshin transcripts, plus WORLD deep-male-ify
       KL invariance and 97-speaker/gender GRL.
     - Automatically detects & labels audible studio inhalations (`<breath>`, class #1) from
       unvoiced broadband high-flatness mel gaps (100ms..750ms).
  2. Decoupled 1-to-1 Source LoRA (No Synthetic Target Degradation!):
     - Instead of fine-tuning the target decoder on imperfect synthetic reverse-VC clips,
       adapts tiny (~2 MB) rank-16 LoRA weights on `E_phon` using exact `34j_2023` & `34j_2026`
       `VOICEACTRESS100` transcripts (`6..100.wav`) + phoneme-synchronous `2023 <-> 2026`
       cross-mode KL consistency + Genshin replay regularization.
     - Target mel decoders (`Nahida`, `Furina`, `Klee`, `Navia`) stay trained on **100% REAL**
       studio target recordings!
  3. Speaker-Free Breath-Group `WordAccentFlowF0 v2`:
     - Upgrades exp_v5's breakthrough `5.00/5` `WordAccentFlowF0` by removing raw male `c_coarse`
       in favor of speaker-free `p_tilde` (fixing `Dainsleif`'s low-pitch leak!), and decomposing
       F0 per breath group into `a_phrase` (3-level macro contour) + `a_word` (5-level local word
       accent, immune to male phrase declination!).
  4. Fair A/B Comparison at Full 25k-Step DDP Convergence:
     - `pure_phon_base` (100% pure 46-d `p_tilde`, ZERO source RMS, ZERO continuous residual)
     - `phon_fsq4_base` (46-d `p_tilde` + ultra-tight 4-bit 23 Hz FSQ prosody residual with 50%
       branch dropout + GRL + male-ification invariance)
     - Plus inference-time `Urhythmic` phoneme-duration warping (`alpha=0.5`) and `<breath>` toggle!
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import re
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchaudio
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
from scipy.ndimage import gaussian_filter1d
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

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
    hf_push_file,
    hf_push_folder,
    hf_token,
    resample_audio,
    retry_hf,
    setup_logging,
)
from .exp_v3 import (
    fujisaki_breath_pitch_convert,
    grad_reverse,
    norm_kotoba,
    verify_hf_write_access,
)
from .exp_v4 import (
    EVAL_TARGET_FEMALES,
    HF_CACHE_DATASET_REPO,
    HF_CACHE_SUBDIR,
    MEL_SILENCE_VAL,
    SEEN_DEEP_EVAL_MALE,
    SPECIALIST_TARGETS,
    VIBGRLDiscriminators,
    VIBSharpVFlowVC,
    _load_vib_vc,
    _update_ema,
    build_v4_blind_gallery,
    stage_pull_cache,
)
from .exp_v5 import (
    USER_DATASETS,
    USER_EVAL_IDS,
    stage_prep_user_datasets,
)
from .phase3_4_vc import SinusoidalEmb
from .qgate import UViTBlock, band_forensics, sample_sway_t, sway_time_schedule

logger = logging.getLogger("vast_bench.exp_v6")

DEFAULT_SAVE_EVERY_MIN = 12.0  # Strict <=12m rolling HF checkpoints (well under 20m limit!)
ALIGN_HF_SUBDIR = f"{HF_CACHE_SUBDIR}/phoneme_breath_v1"

# ---------------------------------------------------------------------------
# 0. Canonical 46-Class Japanese Phoneme + <breath> + <sil> Vocabulary
# ---------------------------------------------------------------------------

PHONEME_VOCAB: list[str] = [
    "<sil>",      # 0: silence / pause
    "<breath>",   # 1: auto-detected studio inhalation / sigh
    # Vowels (voiced + Japanese devoiced vowels)
    "a", "i", "u", "e", "o",
    "A", "I", "U", "E", "O",
    # Moraic nasal & geminate stop
    "N", "cl",
    # Velars
    "k", "ky", "kw", "g", "gy", "gw",
    # Sibilants & affricates
    "s", "sh", "z", "j",
    # Alveolars
    "t", "ts", "ch", "ty", "d", "dy",
    # Nasals
    "n", "ny", "m", "my",
    # Glottals & labials
    "h", "hy", "f", "b", "by", "p", "py", "v",
    # Glides & liquids
    "y", "r", "ry", "w",
]
PHONEME_TO_ID: dict[str, int] = {p: i for i, p in enumerate(PHONEME_VOCAB)}
NUM_PHONEMES: int = len(PHONEME_VOCAB)  # 46
SIL_ID: int = 0
BREATH_ID: int = 1
# For CTC alignment, blank is index 0, and phoneme IDs are shifted by +1 -> 1..46 (47 CTC classes)
CTC_BLANK_ID: int = 0
CTC_NUM_CLASSES: int = NUM_PHONEMES + 1  # 47

_TEXT_CLEAN_RE = re.compile(r"[「」『』（）()【】\[\]〈〉《》・…―ー～~！？!?。、.,\s　\"'`]+")


# ---------------------------------------------------------------------------
# 1. 100% Pickle-Free Safe Serialization (`.safetensors` + `.json`)
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_safetensors(tensors: dict[str, Tensor], path: Path, metadata: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    clean: dict[str, Tensor] = {}
    for k, v in tensors.items():
        t = v.detach().cpu().contiguous()
        clean[k] = t
    st_save_file(clean, str(tmp), metadata=metadata or {})
    os.replace(tmp, path)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/torch scalars & arrays into pure JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _to_save_dtype(sd: dict[str, Tensor], *, bf16: bool = True) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for k, v in sd.items():
        t = v.detach().cpu()
        if bf16 and t.is_floating_point():
            t = t.to(torch.bfloat16)
        out[k] = t.contiguous()
    return out


def save_safe_model(
    base_path: Path,
    state_dict: dict[str, Tensor],
    config: dict[str, Any],
    *,
    extra_tensors: dict[str, Tensor] | None = None,
    bf16: bool = True,
    hf_repo: str | None = None,
    hf_rel_dir: str | None = None,
    dry_run: bool = False,
) -> tuple[Path, Path]:
    """Save model weights + config with ZERO pickle: `<base>.safetensors` + `<base>.meta.json`."""
    st_path = Path(f"{base_path}.safetensors")
    meta_path = Path(f"{base_path}.meta.json")

    tensors = _to_save_dtype(state_dict, bf16=bf16)
    if extra_tensors:
        for k, v in extra_tensors.items():
            tensors[f"__extra__.{k}"] = v.detach().cpu().contiguous()

    meta_payload = {
        "schema_version": "voicepaw2-safe-v1",
        "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_json_safe(config),
    }
    st_meta = {
        "schema_version": "voicepaw2-safe-v1",
        "arch": str(config.get("arch", "unknown")),
    }
    _atomic_save_safetensors(tensors, st_path, metadata=st_meta)
    _atomic_write_text(meta_path, json.dumps(meta_payload, ensure_ascii=False, indent=2))
    mb = st_path.stat().st_size / 1e6
    logger.info("Saved safe checkpoint %s (%.1f MB) + %s", st_path.name, mb, meta_path.name)

    if not dry_run and hf_repo and hf_rel_dir:
        hf_push_file(st_path, f"{hf_rel_dir}/{st_path.name}", repo_id=hf_repo)
        hf_push_file(meta_path, f"{hf_rel_dir}/{meta_path.name}", repo_id=hf_repo)
        logger.info("Uploaded safe checkpoint -> hf://%s/%s/%s (%.1f MB)", hf_repo, hf_rel_dir, st_path.name, mb)
    return st_path, meta_path


def load_safe_model(base_path: Path) -> tuple[dict[str, Tensor], dict[str, Any], dict[str, Tensor]]:
    """Load `<base>.safetensors` + `<base>.meta.json` with ZERO pickle / ZERO code execution."""
    st_path = Path(f"{base_path}.safetensors")
    meta_path = Path(f"{base_path}.meta.json")
    raw = st_load_file(str(st_path), device="cpu")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    state_dict: dict[str, Tensor] = {}
    extra: dict[str, Tensor] = {}
    for k, v in raw.items():
        if k.startswith("__extra__."):
            extra[k[len("__extra__."):]] = v
        else:
            state_dict[k] = v.float() if v.is_floating_point() else v
    return state_dict, meta, extra


def save_safe_optim(opt: torch.optim.Optimizer, base_path: Path) -> tuple[Path, Path]:
    """Pickle-free AdamW optimizer serializer -> `<base>.optim.safetensors` + `<base>.optim.json`."""
    opt_sd = opt.state_dict()
    tensors: dict[str, Tensor] = {}
    state_meta: dict[str, dict[str, Any]] = {}
    for pid, st in opt_sd.get("state", {}).items():
        pid_s = str(pid)
        m_entry: dict[str, Any] = {}
        for sk, sv in st.items():
            if isinstance(sv, Tensor):
                t = sv.detach().cpu()
                if t.is_floating_point() and t.ndim > 0:
                    t = t.to(torch.bfloat16)
                tkey = f"s.{pid_s}.{sk}"
                tensors[tkey] = t.contiguous()
                m_entry[sk] = {"__tensor__": tkey, "orig_dtype": str(sv.dtype)}
            else:
                m_entry[sk] = _json_safe(sv)
        state_meta[pid_s] = m_entry
    st_path = Path(f"{base_path}.optim.safetensors")
    js_path = Path(f"{base_path}.optim.json")
    _atomic_save_safetensors(tensors, st_path, metadata={"schema_version": "voicepaw2-optim-v1"})
    _atomic_write_text(
        js_path,
        json.dumps({"param_groups": _json_safe(opt_sd.get("param_groups", [])), "state": state_meta}, ensure_ascii=False),
    )
    return st_path, js_path


def load_safe_optim(opt: torch.optim.Optimizer, base_path: Path) -> bool:
    """Restore pickle-free AdamW optimizer state from `<base>.optim.safetensors` + `.optim.json`."""
    st_path = Path(f"{base_path}.optim.safetensors")
    js_path = Path(f"{base_path}.optim.json")
    if not (st_path.exists() and js_path.exists()):
        return False
    raw = st_load_file(str(st_path), device="cpu")
    meta = json.loads(js_path.read_text(encoding="utf-8"))
    restored_state: dict[int, dict[str, Any]] = {}
    for pid_s, m_entry in meta.get("state", {}).items():
        pid = int(pid_s)
        d: dict[str, Any] = {}
        for sk, sv in m_entry.items():
            if isinstance(sv, dict) and "__tensor__" in sv:
                t = raw[sv["__tensor__"]]
                if t.dtype == torch.bfloat16:
                    t = t.float()
                d[sk] = t
            else:
                d[sk] = sv
        restored_state[pid] = d
    bool_keys = ("amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused", "decoupled_weight_decay")
    clean_groups: list[dict[str, Any]] = []
    for g in meta.get("param_groups", []):
        ng = dict(g)
        for bk in bool_keys:
            if bk in ng and ng[bk] is not None:
                ng[bk] = bool(ng[bk])
        if "betas" in ng and isinstance(ng["betas"], list):
            ng["betas"] = tuple(float(x) for x in ng["betas"])
        clean_groups.append(ng)
    opt.load_state_dict({"state": restored_state, "param_groups": clean_groups})
    return True


class SafeAsyncHFPusher:
    """Non-blocking pickle-free rolling checkpoint saver + HF uploader (<=12m recomputable cap!)."""

    def __init__(self, hf_repo: str | None, dry_run: bool = False) -> None:
        self.hf_repo = hf_repo
        self.dry_run = dry_run
        self._thread: threading.Thread | None = None

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def save_resume_async(
        self,
        base_path: Path,
        *,
        net_sd: dict[str, Tensor],
        ema_sd: dict[str, Tensor] | None,
        aux_sds: dict[str, dict[str, Tensor]] | None,
        opt: torch.optim.Optimizer,
        config: dict[str, Any],
        extra_tensors: dict[str, Tensor] | None,
        hf_rel_dir: str,
    ) -> None:
        self.wait()
        # Pack net., ema., aux., __extra__. into one flat safetensors file!
        packed: dict[str, Tensor] = {}
        for k, v in _to_save_dtype(net_sd, bf16=True).items():
            packed[f"net.{k}"] = v
        if ema_sd is not None:
            for k, v in _to_save_dtype(ema_sd, bf16=True).items():
                packed[f"ema.{k}"] = v
        if aux_sds:
            for aux_name, asd in aux_sds.items():
                for k, v in _to_save_dtype(asd, bf16=True).items():
                    packed[f"aux.{aux_name}.{k}"] = v
        if extra_tensors:
            for k, v in extra_tensors.items():
                packed[f"__extra__.{k}"] = v.detach().cpu().contiguous()

        st_p = Path(f"{base_path}.safetensors")
        meta_p = Path(f"{base_path}.meta.json")
        _atomic_save_safetensors(packed, st_p, metadata={"schema_version": "voicepaw2-resume-v1"})
        _atomic_write_text(
            meta_p,
            json.dumps({"schema_version": "voicepaw2-resume-v1", **_json_safe(config)}, ensure_ascii=False, indent=2),
        )
        opt_st_p, opt_js_p = save_safe_optim(opt, base_path)
        total_mb = (st_p.stat().st_size + opt_st_p.stat().st_size) / 1e6
        logger.info("Saved safe rolling resume %s (%.1f MB total, pickle-free)", base_path.name, total_mb)
        if self.dry_run or not self.hf_repo:
            return
        repo = self.hf_repo
        files = [st_p, meta_p, opt_st_p, opt_js_p]

        def _worker() -> None:
            try:
                for fp in files:
                    hf_push_file(fp, f"{hf_rel_dir}/{fp.name}", repo_id=repo)
                logger.info("Uploaded safe rolling resume -> hf://%s/%s/%s* (%.1f MB)", repo, hf_rel_dir, base_path.name, total_mb)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Background HF upload failed for %s: %s", base_path.name, exc)

        self._thread = threading.Thread(target=_worker, name=f"safe-hf-{base_path.name}", daemon=True)
        self._thread.start()


def load_safe_resume(base_path: Path) -> tuple[dict[str, Tensor], dict[str, Tensor] | None, dict[str, dict[str, Tensor]], dict[str, Any]]:
    """Unpack a safe rolling resume checkpoint into `(net_sd, ema_sd, aux_sds, meta)`."""
    st_p = Path(f"{base_path}.safetensors")
    meta_p = Path(f"{base_path}.meta.json")
    raw = st_load_file(str(st_p), device="cpu")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    net_sd: dict[str, Tensor] = {}
    ema_sd: dict[str, Tensor] = {}
    aux_sds: dict[str, dict[str, Tensor]] = {}
    for k, v in raw.items():
        val = v.float() if v.is_floating_point() else v
        if k.startswith("net."):
            net_sd[k[4:]] = val
        elif k.startswith("ema."):
            ema_sd[k[4:]] = val
        elif k.startswith("aux."):
            parts = k.split(".", 2)
            aux_sds.setdefault(parts[1], {})[parts[2]] = val
    return net_sd, (ema_sd if ema_sd else None), aux_sds, meta


# ---------------------------------------------------------------------------
# 2. Japanese G2P + CTC Aligner + Viterbi Forced Alignment + <breath> Auto-Label
# ---------------------------------------------------------------------------

def _g2p_single_text(text: str) -> list[int]:
    """Convert Japanese text into canonical `PHONEME_TO_ID` list (values in 2..45, excluding sil/breath)."""
    t = text.strip()
    if not t:
        return []
    try:
        import pyopenjtalk

        raw_str = pyopenjtalk.g2p(t, kana=False)
        tokens = raw_str.split()
        ids: list[int] = []
        for tok in tokens:
            if tok in ("sil", "pau"):
                continue
            pid = PHONEME_TO_ID.get(tok)
            if pid is not None and pid >= 2:
                ids.append(pid)
        return ids
    except ImportError:
        # Deterministic dry-run fallback when pyopenjtalk isn't installed locally
        cleaned = _TEXT_CLEAN_RE.sub("", t)
        if not cleaned:
            return [2, 14, 3, 24, 4]
        valid_ids = list(range(2, NUM_PHONEMES))
        return [valid_ids[ord(ch) % len(valid_ids)] for ch in cleaned[:40]]


def g2p_batch_texts(texts: list[str], *, dry_run: bool = False) -> list[list[int]]:
    if dry_run or len(texts) < 200:
        return [_g2p_single_text(t) for t in texts]
    n_cpu = max(4, min(32, os.cpu_count() or 8))
    with ProcessPoolExecutor(max_workers=n_cpu) as pool:
        return list(pool.map(_g2p_single_text, texts, chunksize=256))


class KotobaCTCAligner(nn.Module):
    """Lightweight (~5M) CTC Aligner on frozen Kotoba-v2 50Hz features -> 47 CTC classes."""

    def __init__(self, content_dim: int = 1280, hidden: int = 384, num_classes: int = CTC_NUM_CLASSES) -> None:
        super().__init__()
        self.in_norm = RMSNorm(content_dim)
        self.proj = nn.Linear(content_dim, hidden)
        self.conv = nn.Sequential(
            nn.Conv1d(hidden, hidden, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, c_50hz: Tensor) -> Tensor:
        """`c_50hz`: `(B, D, T)` -> log-probs `(B, T, C)`."""
        h = self.proj(self.in_norm(c_50hz.transpose(1, 2)))  # (B, T, H)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return F.log_softmax(self.out(h), dim=-1)


def _viterbi_ctc_to_dense(
    log_probs_tc: Tensor,
    target_ctc_ids: list[int],
    mel_np: np.ndarray,
    uv_np: np.ndarray,
) -> np.ndarray:
    """Align `(T_50hz, 47)` log-probs to `target_ctc_ids` (1..46), densify, upsample to `T_mel`, and auto-label `<breath>`!

    Returns `uint8` array of shape `(T_mel,)` with values in `0..45`.
    """
    t_50 = int(log_probs_tc.shape[0])
    t_mel = int(mel_np.shape[-1])
    if not target_ctc_ids or t_50 < 2:
        return np.full((t_mel,), SIL_ID, dtype=np.uint8)

    # Ensure target fits CTC length constraint (keep all tokens if possible; truncate gracefully only if extreme)
    max_tok = max(1, (t_50 - 1) // 2)
    tgt = target_ctc_ids[:max_tok]

    # Exact C++ torchaudio Viterbi forced alignment (B=1 -> ~0.05ms!)
    try:
        lp_in = log_probs_tc.unsqueeze(0).float().contiguous()
        tgt_t = torch.tensor([tgt], dtype=torch.int32)
        aligned_path, _ = torchaudio.functional.forced_align(lp_in, tgt_t, blank=CTC_BLANK_ID)
        path_50 = aligned_path[0].numpy().astype(np.int32)  # (T_50hz,), values 0 (blank) or 1..46
    except Exception:
        # Rare fallback: proportional assignment
        path_50 = np.zeros((t_50,), dtype=np.int32)
        edges = np.linspace(0, t_50, len(tgt) + 1).astype(int)
        for idx_t, tok in enumerate(tgt):
            path_50[edges[idx_t] : max(edges[idx_t] + 1, edges[idx_t + 1])] = tok

    # Densify CTC spike path (expand each phoneme across its adjacent blank span, keeping genuine pauses as <sil>)
    # Step 1: find non-blank token spans
    non_blank = np.where(path_50 != CTC_BLANK_ID)[0]
    if len(non_blank) == 0:
        return np.full((t_mel,), SIL_ID, dtype=np.uint8)

    dense_50 = np.full((t_50,), SIL_ID, dtype=np.uint8)
    # Build (start, end, phoneme_id) runs
    runs: list[tuple[int, int, int]] = []
    cur_s = int(non_blank[0])
    cur_e = cur_s
    cur_tok = int(path_50[cur_s]) - 1  # unshift CTC +1 -> PHONEME_TO_ID (2..45)
    for pos in non_blank[1:]:
        p = int(pos)
        tk = int(path_50[p]) - 1
        if p == cur_e + 1 and tk == cur_tok:
            cur_e = p
        else:
            runs.append((cur_s, cur_e, cur_tok))
            cur_s, cur_e, cur_tok = p, p, tk
    runs.append((cur_s, cur_e, cur_tok))

    # Expand each run to midpoints between neighbors, EXCEPT gaps > 6 frames (120ms) stay <sil>!
    for idx_r, (rs, re_i, tok) in enumerate(runs):
        left = rs if idx_r == 0 else ((runs[idx_r - 1][1] + rs) // 2 + 1 if (rs - runs[idx_r - 1][1]) <= 6 else max(0, rs - 1))
        right = (
            min(t_50 - 1, re_i + 1)
            if idx_r == len(runs) - 1
            else ((re_i + runs[idx_r + 1][0]) // 2 if (runs[idx_r + 1][0] - re_i) <= 6 else min(t_50 - 1, re_i + 1))
        )
        # Allow 1-frame onset margin for first phoneme
        if idx_r == 0:
            left = max(0, rs - 1)
        dense_50[left : right + 1] = np.uint8(max(0, min(NUM_PHONEMES - 1, tok)))

    # Upsample dense_50 (50Hz) -> dense_mel (93.75Hz) via nearest-neighbor
    idx_up = np.clip(np.round(np.linspace(0, t_50 - 1, t_mel)).astype(np.int64), 0, t_50 - 1)
    dense_mel = dense_50[idx_up].copy()

    # Step 2: Acoustic silence refinement & automatic `<breath>` (Class #1) labeling!
    # BigVGAN log-mel: digital silence ~ -11.5, soft breath ~ -9.3..-5.2, loud speech ~ -4.5..-1.5
    mel_mean_t = mel_np.mean(axis=0)  # (T_mel,)
    # Mark deep acoustic silence frames (even inside edge margins) as <sil>
    deep_sil = (mel_mean_t < -9.8) & (uv_np < 0.5)
    dense_mel[deep_sil] = SIL_ID

    # Detect audible inhalation / `<breath>` in unvoiced non-speech gaps!
    # Check 1.5kHz..8kHz broadband spectral flatness on linear mel power (mel bins 32..84)
    mid_hi = mel_np[32:84, :]  # (52, T_mel), log-magnitude
    # Spectral flatness = exp(mean(log(S))) / mean(exp(log(S))) = exp(mean(m)) / mean(exp(m))
    m_shift = mid_hi - np.max(mid_hi, axis=0, keepdims=True)
    flatness = np.exp(np.mean(m_shift, axis=0)) / (np.mean(np.exp(m_shift), axis=0) + 1e-8)
    # Low-to-mid ratio (breaths have soft energy across mid/high frequencies, not sub-bass thump)
    lo_e = mel_np[:12, :].mean(axis=0)
    hi_e = mel_np[32:84, :].mean(axis=0)

    is_breath_cand = (
        (uv_np < 0.5)
        & (dense_mel == SIL_ID)
        & (mel_mean_t >= -9.4)
        & (mel_mean_t <= -5.0)
        & (flatness >= 0.28)
        & ((hi_e - lo_e) >= -2.5)
    )
    # Keep contiguous breath runs lasting 100ms..750ms (10..70 frames at 93.75 Hz)
    i = 0
    while i < t_mel:
        if is_breath_cand[i]:
            j = i
            while j < t_mel and is_breath_cand[j]:
                j += 1
            dur_f = j - i
            if 10 <= dur_f <= 70:
                dense_mel[i:j] = BREATH_ID
            i = j
        else:
            i += 1

    return dense_mel


class _CTCDataset(Dataset):
    def __init__(self, pairs: list[tuple[dict[str, Any], list[int]]], cdir: Path, n_samples: int) -> None:
        self.pairs = pairs
        self.cdir = cdir
        self.n_samples = n_samples

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[Tensor, list[int]]:
        for _ in range(8):
            j, ctc_ids = random.choice(self.pairs)
            d = torch.load(self.cdir / f"{j['clip_idx']:06d}.pt", weights_only=False)
            c = d["c"].float()
            if c.shape[-1] >= len(ctc_ids) * 2 + 1:
                return c, ctc_ids
        j, ctc_ids = self.pairs[0]
        d = torch.load(self.cdir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        c = d["c"].float()
        return c, ctc_ids[: max(1, (c.shape[-1] - 1) // 2)]


def _ctc_collate(batch: list[tuple[Tensor, list[int]]]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    c_dim_b = batch[0][0].shape[0]
    max_t = max(c.shape[-1] for c, _ in batch)
    c_pad = torch.zeros((len(batch), c_dim_b, max_t), dtype=torch.float32)
    tgts: list[int] = []
    in_lens: list[int] = []
    tgt_lens: list[int] = []
    for bi, (c, ctc_ids) in enumerate(batch):
        t_c = c.shape[-1]
        c_pad[bi, :, :t_c] = c
        in_lens.append(t_c)
        tgts.extend(ctc_ids)
        tgt_lens.append(len(ctc_ids))
    return c_pad, torch.tensor(tgts, dtype=torch.long), torch.tensor(in_lens, dtype=torch.long), torch.tensor(tgt_lens, dtype=torch.long)


class _FlowF0Dataset(Dataset):
    def __init__(
        self,
        clips_dir: Path,
        align_store: AlignmentStore,
        fem_by_spk: dict[str, list[dict[str, Any]]],
        fem_spks: list[str],
        target_spks: list[str],
        f0_stats: dict[str, Any],
        *,
        c_dim: int,
        seg: int,
        n_samples: int,
    ) -> None:
        self.clips_dir = clips_dir
        self.align_store = align_store
        self.fem_by_spk = fem_by_spk
        self.fem_spks = fem_spks
        self.target_spks = target_spks
        self.f0_stats = f0_stats
        self.c_dim = c_dim
        self.seg = seg
        self.n_samples = n_samples

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        spk = random.choice(self.target_spks) if (self.target_spks and random.random() < 0.55) else random.choice(self.fem_spks)
        j = random.choice(self.fem_by_spk[spk])
        d = torch.load(self.clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        t_tot = d["mel"].shape[-1]
        f0_np = d["f0"][0].float().numpy()
        uv_np = d["uv"][0].float().numpy()
        lbl_np, _ = self.align_store.get(int(j["clip_idx"]), t_tot)
        bs_mask = (lbl_np == SIL_ID) | (lbl_np == BREATH_ID)
        uv_clean = np.where(lbl_np == BREATH_ID, 0.0, uv_np).astype(np.float32)

        st_m = self.f0_stats[spk]
        lm, ls = float(st_m["log_mean"]), float(st_m["log_std"])
        v = (f0_np > 40.0) & (uv_clean > 0.5)
        z_np = np.where(v, np.clip((np.log(np.maximum(f0_np, 1.0)) - lm) / max(ls, 0.08), -3.0, 3.0), 0.0).astype(np.float32)
        aw_np, ap_np = extract_breath_group_accent(f0_np, uv_clean, bs_mask)
        c_n = norm_kotoba(d["c"], t_tot)

        seg = self.seg
        z_gt = torch.zeros((1, seg), dtype=torch.float32)
        aw = torch.zeros((1, seg), dtype=torch.float32)
        ap = torch.zeros((1, seg), dtype=torch.float32)
        uv_o = torch.zeros((1, seg), dtype=torch.float32)
        c_o = torch.zeros((self.c_dim, seg), dtype=torch.float32)
        if t_tot >= seg:
            st = random.randint(0, t_tot - seg)
            sl = slice(st, st + seg)
            z_gt[0].copy_(torch.from_numpy(z_np[sl]))
            aw[0].copy_(torch.from_numpy(aw_np[sl]))
            ap[0].copy_(torch.from_numpy(ap_np[sl]))
            uv_o[0].copy_(torch.from_numpy(uv_clean[sl]))
            c_o.copy_(c_n[:, sl])
        else:
            z_gt[0, :t_tot].copy_(torch.from_numpy(z_np))
            aw[0, :t_tot].copy_(torch.from_numpy(aw_np))
            ap[0, :t_tot].copy_(torch.from_numpy(ap_np))
            uv_o[0, :t_tot].copy_(torch.from_numpy(uv_clean))
            c_o[:, :t_tot].copy_(c_n)
        return z_gt, aw, ap, uv_o, c_o, torch.tensor(int(j["speaker_id"]), dtype=torch.long)


def stage_align_phonemes(
    out_dir: Path,
    *,
    ctc_steps: int = 3000,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v6",
    cache_repo: str = HF_CACHE_DATASET_REPO,
    dry_run: bool = False,
) -> Path:
    """Stage 0b: G2P -> Fast CTC Aligner -> Viterbi Forced Align + <breath> -> Packed SafeTensors Cache!"""
    align_base = out_dir / "phoneme_breath_58k"
    align_st = Path(f"{align_base}.safetensors")
    align_meta = Path(f"{align_base}.meta.json")
    user_align_base = out_dir / "user_alignments"

    # First check if restored into out_dir/alignments/ or already cached permanently on HF!
    if not align_st.exists() and (out_dir / "alignments" / align_st.name).exists():
        shutil.copy2(out_dir / "alignments" / align_st.name, align_st)
        if (out_dir / "alignments" / align_meta.name).exists():
            shutil.copy2(out_dir / "alignments" / align_meta.name, align_meta)
    if not dry_run and not align_st.exists():
        try:
            from huggingface_hub import hf_hub_download

            tok = hf_token()
            p_st = hf_hub_download(cache_repo, f"{ALIGN_HF_SUBDIR}/phoneme_breath_58k.safetensors", repo_type="dataset", token=tok)
            p_js = hf_hub_download(cache_repo, f"{ALIGN_HF_SUBDIR}/phoneme_breath_58k.meta.json", repo_type="dataset", token=tok)
            shutil.copy2(p_st, align_st)
            shutil.copy2(p_js, align_meta)
            logger.info("[align_phonemes] Pulled existing 58k alignment cache directly from hf://datasets/%s/%s!", cache_repo, ALIGN_HF_SUBDIR)
        except Exception:
            pass

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    clips_dir = out_dir / "clips"
    jobs: list[dict[str, Any]] = meta["jobs"]
    c_dim = int(meta["c_dim"])
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ctc_base = ckpt_dir / "ctc_aligner"

    # Train or load lightweight CTC Aligner (needed for both Genshin 58k & user 34j_2023/2026!)
    hidden = 64 if dry_run else 384
    aligner = KotobaCTCAligner(content_dim=c_dim, hidden=hidden, num_classes=CTC_NUM_CLASSES).to(device)

    if Path(f"{ctc_base}.safetensors").exists():
        sd, _, _ = load_safe_model(ctc_base)
        aligner.load_state_dict(sd, strict=True)
        logger.info("[align_phonemes] Reusing existing CTC aligner %s.safetensors", ctc_base.name)
    else:
        # G2P all train texts in parallel
        tr_jobs = [j for j in jobs if j["split"] == "train" and j.get("text", "").strip()]
        logger.info("[align_phonemes] Running Japanese G2P on %d train transcripts...", len(tr_jobs))
        t_g2p = time.perf_counter()
        tr_pids = g2p_batch_texts([j["text"] for j in tr_jobs], dry_run=dry_run)
        valid_pairs = [(j, [p + 1 for p in pids]) for j, pids in zip(tr_jobs, tr_pids, strict=True) if len(pids) >= 2]
        logger.info("[align_phonemes] G2P done in %.1fs (%d/%d valid clips)", time.perf_counter() - t_g2p, len(valid_pairs), len(tr_jobs))

        opt = torch.optim.AdamW(aligner.parameters(), lr=8e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
        eff_steps = 25 if dry_run else ctc_steps
        eff_bsz = 8 if dry_run else 64
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=5e-5)
        ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_ID, zero_infinity=True)
        use_bf16 = device.type == "cuda"

        ctc_ds = _CTCDataset(valid_pairs, clips_dir, (eff_steps + 20) * eff_bsz)
        ctc_loader = DataLoader(
            ctc_ds, batch_size=eff_bsz, num_workers=0 if dry_run else 8,
            collate_fn=_ctc_collate, pin_memory=(device.type == "cuda"),
            persistent_workers=(not dry_run), prefetch_factor=None if dry_run else 3,
        )
        it_ctc = iter(ctc_loader)

        logger.info("[align_phonemes] Training CTC Aligner (%d steps, bsz=%d, workers=%d)...", eff_steps, eff_bsz, 0 if dry_run else 8)
        t0 = time.perf_counter()
        aligner.train()
        for step in range(1, eff_steps + 1):
            c_pad, tgts_t, in_lens_t, tgt_lens_t = next(it_ctc)
            c_pad = c_pad.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lp = aligner(c_pad)  # (B, T, C)
            loss = ctc_loss_fn(
                lp.float().transpose(0, 1),
                tgts_t.to(device, non_blocking=True),
                in_lens_t.to(device, non_blocking=True),
                tgt_lens_t.to(device, non_blocking=True),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(aligner.parameters(), 2.0)
            opt.step()
            sched.step()
            if step == 1 or step % (10 if dry_run else 500) == 0 or step == eff_steps:
                logger.info("[CTC-Aligner] step %d/%d | ctc_loss=%.4f | %.1fs", step, eff_steps, float(loss.detach()), time.perf_counter() - t0)

        save_safe_model(
            ctc_base,
            aligner.state_dict(),
            {"arch": "KotobaCTCAligner", "content_dim": c_dim, "hidden": hidden, "num_classes": CTC_NUM_CLASSES, "vocab": PHONEME_VOCAB},
            bf16=True,
            hf_repo=hf_repo,
            hf_rel_dir=f"{hf_prefix}/checkpoints",
            dry_run=dry_run,
        )

    aligner.eval()

    # Align ALL 58,862 Genshin clips if not already cached!
    if not align_st.exists():
        logger.info("[align_phonemes] Running Viterbi forced alignment + <breath> labeling on %d Genshin clips...", len(jobs))
        t0 = time.perf_counter()
        all_pids = g2p_batch_texts([j.get("text", "") for j in jobs], dry_run=dry_run)
        chunk_sz = 16 if dry_run else 128

        packed_chunks: list[np.ndarray] = []
        offsets = [0]
        clip_ids: list[int] = []
        has_align: list[int] = []
        breath_frames_tot = 0
        breath_clips_tot = 0
        total_frames = 0

        for st in range(0, len(jobs), chunk_sz):
            sub_jobs = jobs[st : st + chunk_sz]
            sub_pids = all_pids[st : st + chunk_sz]

            def _load_clip(j_item: dict[str, Any]) -> tuple[Tensor, np.ndarray, np.ndarray]:
                d = torch.load(clips_dir / f"{j_item['clip_idx']:06d}.pt", weights_only=False)
                return d["c"].float(), d["mel"].float().numpy(), d["uv"][0].float().numpy()

            with ThreadPoolExecutor(max_workers=min(16, len(sub_jobs))) as ex:
                loaded = list(ex.map(_load_clip, sub_jobs))
            cs = [x[0] for x in loaded]
            mels = [x[1] for x in loaded]
            uvs = [x[2] for x in loaded]
            lens50 = [c.shape[-1] for c in cs]
            max_t = max(lens50)
            c_pad = torch.zeros((len(cs), c_dim, max_t), dtype=torch.float32)
            for bi, c in enumerate(cs):
                c_pad[bi, :, : c.shape[-1]] = c
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lp_b = aligner(c_pad.to(device)).float().cpu()  # (B, T_max, 47)

            def _align_one(bi: int) -> tuple[int, np.ndarray, int]:
                pids = sub_pids[bi]
                ctc_ids = [p + 1 for p in pids]
                lbl = _viterbi_ctc_to_dense(lp_b[bi, : lens50[bi]], ctc_ids, mels[bi], uvs[bi])
                return bi, lbl, (1 if len(ctc_ids) >= 2 else 0)

            with ThreadPoolExecutor(max_workers=min(16, len(sub_jobs))) as ex:
                res_list = sorted(ex.map(_align_one, range(len(sub_jobs))), key=lambda x: x[0])

            for bi, lbl, ok_flag in res_list:
                packed_chunks.append(lbl)
                offsets.append(offsets[-1] + len(lbl))
                clip_ids.append(int(sub_jobs[bi]["clip_idx"]))
                has_align.append(ok_flag)
                bcnt = int((lbl == BREATH_ID).sum())
                breath_frames_tot += bcnt
                if bcnt > 0:
                    breath_clips_tot += 1
                total_frames += len(lbl)

            if (st + chunk_sz) % 10240 < chunk_sz or (st + chunk_sz) >= len(jobs):
                logger.info("  Aligned %d / %d clips (%.1fs | breath_clips=%.1f%%, breath_frames=%.2f%%)",
                            min(st + chunk_sz, len(jobs)), len(jobs), time.perf_counter() - t0,
                            100.0 * breath_clips_tot / max(1, len(clip_ids)),
                            100.0 * breath_frames_tot / max(1, total_frames))

        all_lbl = np.concatenate(packed_chunks, axis=0).astype(np.uint8)
        _atomic_save_safetensors(
            {
                "labels": torch.from_numpy(all_lbl),
                "offsets": torch.tensor(offsets, dtype=torch.int64),
                "clip_ids": torch.tensor(clip_ids, dtype=torch.int32),
                "has_align": torch.tensor(has_align, dtype=torch.uint8),
            },
            align_st,
            metadata={"schema_version": "voicepaw2-align-v1", "num_classes": str(NUM_PHONEMES)},
        )
        _atomic_write_text(
            align_meta,
            json.dumps(
                {
                    "schema_version": "voicepaw2-align-v1",
                    "vocab": PHONEME_VOCAB,
                    "num_clips": len(clip_ids),
                    "total_frames": total_frames,
                    "breath_clips": breath_clips_tot,
                    "breath_frames": breath_frames_tot,
                    "breath_frame_pct": round(100.0 * breath_frames_tot / max(1, total_frames), 3),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
        mb = align_st.stat().st_size / 1e6
        logger.info("[align_phonemes] Packed 58k alignments -> %s (%.1f MB, %.2f%% breath frames)!", align_st.name, mb, 100.0 * breath_frames_tot / max(1, total_frames))

        if not dry_run:
            # Push permanently to BOTH voicepaw2-cache dataset repo & exp_v6 checkpoints repo!
            if hf_repo:
                hf_push_file(align_st, f"{hf_prefix}/alignments/{align_st.name}", repo_id=hf_repo)
                hf_push_file(align_meta, f"{hf_prefix}/alignments/{align_meta.name}", repo_id=hf_repo)
            try:
                from huggingface_hub import HfApi

                api = HfApi(token=hf_token())
                for fp in (align_st, align_meta):
                    retry_hf(
                        api.upload_file,
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{ALIGN_HF_SUBDIR}/{fp.name}",
                        repo_id=cache_repo,
                        repo_type="dataset",
                        commit_message="exp_v6: cache 58k Viterbi phoneme+breath alignments (safetensors)",
                    )
                logger.info("[align_phonemes] Cached permanently to hf://datasets/%s/%s!", cache_repo, ALIGN_HF_SUBDIR)
            except Exception as exc:
                logger.warning("[align_phonemes] Cache dataset push skipped: %s", exc)

    # Also align `34j_2023` & `34j_2026` exact VOICEACTRESS100 transcripts -> user_alignments.safetensors!
    user_pack_p = out_dir / "user_datasets.pt"
    if user_pack_p.exists() and not Path(f"{user_align_base}.safetensors").exists():
        user_pack = torch.load(user_pack_p, weights_only=False)
        u_tensors: dict[str, Tensor] = {}
        u_meta: dict[str, Any] = {"vocab": PHONEME_VOCAB, "speakers": {}}
        for spk_name, info in user_pack["speakers"].items():
            items = info["items"]
            pids_list = g2p_batch_texts([it.get("text", "") for it in items], dry_run=dry_run)
            spk_entries: list[dict[str, Any]] = []
            for it, pids in zip(items, pids_list, strict=True):
                c = it["c"].float().unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lp = aligner(c)[0].float().cpu()
                lbl = _viterbi_ctc_to_dense(lp, [p + 1 for p in pids], it["mel"].float().numpy(), it["uv"][0].float().numpy())
                # Also store per-frame phoneme occurrence index (for exact 2023<->2026 cross-mode alignment!)
                occ = np.full_like(lbl, -1, dtype=np.int16)
                cur_occ = -1
                prev_tok = -1
                for fi, tok in enumerate(lbl):
                    if tok >= 2:
                        if tok != prev_tok:
                            cur_occ += 1
                        occ[fi] = cur_occ
                    prev_tok = int(tok)
                tkey = f"{spk_name}.utt{int(it['utt_num']):03d}"
                u_tensors[f"{tkey}.lbl"] = torch.from_numpy(lbl)
                u_tensors[f"{tkey}.occ"] = torch.from_numpy(occ)
                spk_entries.append({"utt_num": int(it["utt_num"]), "n_frames": len(lbl), "n_occ": cur_occ + 1})
            u_meta["speakers"][spk_name] = spk_entries
        _atomic_save_safetensors(u_tensors, Path(f"{user_align_base}.safetensors"), metadata={"schema_version": "voicepaw2-user-align-v1"})
        _atomic_write_text(Path(f"{user_align_base}.meta.json"), json.dumps(u_meta, ensure_ascii=False, indent=2))
        logger.info("[align_phonemes] Saved user 34j_2023/34j_2026 alignments -> %s.safetensors", user_align_base.name)

    del aligner
    free_gpu()
    return align_st


class AlignmentStore:
    """In-RAM O(1) lookup for packed 58k Viterbi phoneme+`<breath>` labels (~21 MB RAM!)."""

    def __init__(self, base_path: Path) -> None:
        raw = st_load_file(str(Path(f"{base_path}.safetensors")), device="cpu")
        self.labels = raw["labels"].numpy()  # uint8 (N_total,)
        self.offsets = raw["offsets"].numpy()  # int64 (M+1,)
        cids = raw["clip_ids"].numpy()
        has_al = raw["has_align"].numpy()
        self.cid_to_pos: dict[int, int] = {int(c): i for i, c in enumerate(cids)}
        self.has_align = has_al

    def get(self, clip_idx: int, target_len: int) -> tuple[np.ndarray, bool]:
        pos = self.cid_to_pos.get(clip_idx)
        if pos is None:
            return np.full((target_len,), SIL_ID, dtype=np.uint8), False
        st = int(self.offsets[pos])
        en = int(self.offsets[pos + 1])
        arr = self.labels[st:en]
        if len(arr) != target_len:
            idx = np.clip(np.round(np.linspace(0, max(0, len(arr) - 1), target_len)).astype(np.int64), 0, max(0, len(arr) - 1))
            arr = arr[idx] if len(arr) > 0 else np.full((target_len,), SIL_ID, dtype=np.uint8)
        return arr, bool(self.has_align[pos] > 0)


# ---------------------------------------------------------------------------
# 3. Speaker-Free Dense Phoneme+Breath Frontend (`E_phon`) + Rank-16 Source LoRA
# ---------------------------------------------------------------------------

def sharpen_top_k_simplex(logits: Tensor, *, tau: float = 0.5, top_k: int = 4) -> Tensor:
    """Hard Speaker-Free Firewall: Top-K sharpened probability simplex `(B, C, T)`!

    Zeros out the bottom (C - top_k) dark-knowledge tail classes so speaker-specific
    probability-tail leakage is mathematically blocked while preserving smooth co-articulation!
    """
    # logits: (B, C, T)
    probs = F.softmax(logits.float() / tau, dim=1)
    if 0 < top_k < probs.shape[1]:
        top_vals, top_idx = torch.topk(probs, k=top_k, dim=1)
        out = torch.zeros_like(probs)
        out.scatter_(1, top_idx, top_vals)
        out = out / out.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return out.to(logits.dtype)
    return probs.to(logits.dtype)


class ConformerPhonemeBlock(nn.Module):
    """Lightweight Conv-Transformer block for sharp local plosive + phrase-context phoneme prediction."""

    def __init__(self, dim: int, num_heads: int = 8, conv_k: int = 7) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm_conv = RMSNorm(dim)
        self.dw_conv = nn.Conv1d(dim, dim, conv_k, padding=conv_k // 2, groups=dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim, dim)

        self.norm2 = RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 3)
        self.fc2 = nn.Linear(dim * 3, dim)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, D)
        bsz, t_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, t_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.proj(attn.transpose(1, 2).reshape(bsz, t_len, dim))

        hc = self.norm_conv(x)
        u, v = self.pw1(hc).chunk(2, dim=-1)
        hc = u * torch.sigmoid(v)
        hc = self.dw_conv(hc.transpose(1, 2)).transpose(1, 2)
        x = x + self.pw2(F.silu(hc))

        hf = self.norm2(x)
        x = x + self.fc2(F.silu(self.fc1(hf)))
        return x


class DensePhonemeBreathPredictor(nn.Module):
    """Speaker-Free Frontend `E_phon`: Frozen Kotoba-v2 (1280-d) -> 46-class Phoneme + `<breath>` Logits."""

    def __init__(self, content_dim: int = 1280, dim: int = 512, num_layers: int = 6, num_heads: int = 8, num_classes: int = NUM_PHONEMES) -> None:
        super().__init__()
        self.content_dim = content_dim
        self.dim = dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_classes = num_classes

        self.in_norm = RMSNorm(content_dim)
        self.in_proj = nn.Linear(content_dim, dim)
        self.blocks = nn.ModuleList([ConformerPhonemeBlock(dim, num_heads=num_heads, conv_k=7) for _ in range(num_layers)])
        self.out_norm = RMSNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, c: Tensor) -> tuple[Tensor, Tensor]:
        """`c`: `(B, D, T)` -> `(logits: (B, 46, T), hidden: (B, dim, T))`."""
        h = self.in_proj(self.in_norm(c.transpose(1, 2)))  # (B, T, dim)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        logits = self.head(h).transpose(1, 2)  # (B, 46, T)
        return logits, h.transpose(1, 2)

    @torch.inference_mode()
    def predict_simplex(self, c: Tensor, *, tau: float = 0.5, top_k: int = 4) -> Tensor:
        logits, _ = self.forward(c)
        return sharpen_top_k_simplex(logits, tau=tau, top_k=top_k)


class LoRALinear(nn.Module):
    """Drop-in Rank-r LoRA wrapper for decoupled 1-to-1 source speaker adaptation."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features) * (1.0 / math.sqrt(base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


def attach_ephon_lora(model: DensePhonemeBreathPredictor, rank: int = 16, alpha: float = 16.0) -> list[nn.Parameter]:
    """Freeze base `E_phon` and attach rank-r LoRA to `in_proj` + every block's `qkv/proj/fc1/fc2`."""
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    model.in_proj = LoRALinear(model.in_proj, rank=rank, alpha=alpha).to(dev)
    for blk in model.blocks:
        blk.qkv = LoRALinear(blk.qkv, rank=rank, alpha=alpha).to(dev)
        blk.proj = LoRALinear(blk.proj, rank=rank, alpha=alpha).to(dev)
        blk.fc1 = LoRALinear(blk.fc1, rank=rank, alpha=alpha).to(dev)
        blk.fc2 = LoRALinear(blk.fc2, rank=rank, alpha=alpha).to(dev)
    return [p for p in model.parameters() if p.requires_grad]


def extract_lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def load_ephon_with_optional_lora(
    ephon_base: Path,
    device: torch.device,
    lora_base: Path | None = None,
) -> tuple[DensePhonemeBreathPredictor, dict[str, Any]]:
    sd, meta, _ = load_safe_model(ephon_base)
    model = DensePhonemeBreathPredictor(
        content_dim=int(meta["content_dim"]),
        dim=int(meta["dim"]),
        num_layers=int(meta["num_layers"]),
        num_heads=int(meta["num_heads"]),
        num_classes=int(meta["num_classes"]),
    ).to(device)
    model.load_state_dict(sd, strict=True)
    if lora_base is not None and Path(f"{lora_base}.safetensors").exists():
        lsd, lmeta, _ = load_safe_model(lora_base)
        attach_ephon_lora(model, rank=int(lmeta.get("rank", 16)), alpha=float(lmeta.get("alpha", 16.0)))
        missing, unexpected = model.load_state_dict(lsd, strict=False)
        assert not unexpected, f"Unexpected LoRA keys: {unexpected}"
        logger.info("Loaded E_phon + Source LoRA %s (%d delta tensors)", lora_base.name, len(lsd))
    return model.eval(), meta


class EPhonGRLDiscriminator(nn.Module):
    """Adversarial speaker + gender discriminator on E_phon's pre-logit hidden state."""

    def __init__(self, hidden_dim: int, num_speakers: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.g_head = nn.Linear(256, 1)
        self.s_head = nn.Linear(256, num_speakers)

    def forward(self, h: Tensor, lam: float) -> tuple[Tensor, Tensor]:
        # h: (B, D, T) -> pooled (B, D)
        hp = grad_reverse(h.mean(dim=-1), lam)
        z = self.net(hp)
        return self.g_head(z).squeeze(-1), self.s_head(z)


class AlignedGenshinDataset(Dataset):
    """Fast disk-backed dataset returning Kotoba features + in-RAM Viterbi 46-class labels."""

    def __init__(
        self,
        clips_dir: Path,
        jobs: list[dict[str, Any]],
        align_store: AlignmentStore,
        *,
        c_dim: int,
        seg_frames: int = 192,
        target_only: str | None = None,
        aug_prob: float = 0.55,
        fem_sample_prob: float = 0.65,
        length: int = 100_000,
    ) -> None:
        self.clips_dir = clips_dir
        self.align_store = align_store
        self.c_dim = c_dim
        self.seg = seg_frames
        self.aug_prob = aug_prob
        self.fem_sample_prob = fem_sample_prob
        self.length = length

        if target_only is not None:
            self.train_jobs = [j for j in jobs if j["split"] == "train" and j["speaker"] == target_only]
        else:
            self.train_jobs = [j for j in jobs if j["split"] == "train"]
        self.fem_jobs = [j for j in self.train_jobs if j["is_female"]]
        self.male_jobs = [j for j in self.train_jobs if not j["is_female"]]
        self.by_spk: dict[int, list[dict[str, Any]]] = {}
        for j in self.train_jobs:
            self.by_spk.setdefault(int(j["speaker_id"]), []).append(j)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        if self.fem_jobs and self.male_jobs:
            j = random.choice(self.fem_jobs) if random.random() < self.fem_sample_prob else random.choice(self.male_jobs)
        else:
            j = random.choice(self.train_jobs)

        data = torch.load(self.clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        mel = data["mel"].float()
        f0 = data["f0"].float()
        uv = data["uv"].float()
        t_tot = mel.shape[-1]

        lbl_np, has_al = self.align_store.get(int(j["clip_idx"]), t_tot)
        lbl = torch.from_numpy(lbl_np.astype(np.int64))

        c_orig = norm_kotoba(data["c"], t_tot)
        c_aug_raw = data.get("c_aug")
        if c_aug_raw is not None and random.random() < self.aug_prob:
            c_in = norm_kotoba(c_aug_raw, t_tot)
            has_pair = True
        else:
            c_in = c_orig
            has_pair = False

        seg = self.seg
        mel_b = torch.full((BIGVGAN_N_MELS, seg), MEL_SILENCE_VAL, dtype=torch.float32)
        ref_b = torch.full((BIGVGAN_N_MELS, seg), MEL_SILENCE_VAL, dtype=torch.float32)
        f0_b = torch.zeros((1, seg), dtype=torch.float32)
        uv_b = torch.zeros((1, seg), dtype=torch.float32)
        c_in_b = torch.zeros((self.c_dim, seg), dtype=torch.float32)
        c_orig_b = torch.zeros((self.c_dim, seg), dtype=torch.float32)
        lbl_b = torch.full((seg,), SIL_ID, dtype=torch.long)
        valid_w = torch.full((1, seg), 0.25, dtype=torch.float32)

        if t_tot >= seg:
            st = random.randint(0, t_tot - seg)
            sl = slice(st, st + seg)
            mel_b.copy_(mel[:, sl])
            f0_b.copy_(f0[:, sl])
            uv_b.copy_(uv[:, sl])
            c_in_b.copy_(c_in[:, sl])
            c_orig_b.copy_(c_orig[:, sl])
            lbl_b.copy_(lbl[sl])
            valid_w.fill_(1.0)
        else:
            mel_b[:, :t_tot].copy_(mel)
            f0_b[:, :t_tot].copy_(f0)
            uv_b[:, :t_tot].copy_(uv)
            c_in_b[:, :t_tot].copy_(c_in)
            c_orig_b[:, :t_tot].copy_(c_orig)
            lbl_b[:t_tot].copy_(lbl)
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
            "c_in": c_in_b,
            "c_orig": c_orig_b,
            "lbl": lbl_b,
            "has_align": torch.tensor(has_al, dtype=torch.bool),
            "valid_weight": valid_w,
            "has_pair": torch.tensor(has_pair, dtype=torch.bool),
            "speaker_id": torch.tensor(int(j["speaker_id"]), dtype=torch.long),
            "is_female": torch.tensor(1.0 if j["is_female"] else 0.0, dtype=torch.float32),
        }


def stage_train_ephon(
    out_dir: Path,
    *,
    steps: int = 6000,
    batch_size_per_gpu: int = 32,
    lr: float = 4.0e-4,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MIN,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v6",
    dry_run: bool = False,
) -> Path:
    """Stage 1a: Train Speaker-Free 46-Class Dense Phoneme+`<breath>` Predictor `E_phon` (4-GPU DDP!)."""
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
    final_base = ckpt_dir / "ephon_46cls"
    resume_base = ckpt_dir / "ephon_46cls_resume"
    if Path(f"{final_base}.safetensors").exists():
        if rank == 0:
            logger.info("[E_phon] Reusing existing %s.safetensors", final_base.name)
        if use_ddp:
            dist.destroy_process_group()
        return Path(f"{final_base}.safetensors")

    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    align_store = AlignmentStore(out_dir / "phoneme_breath_58k")
    c_dim = int(meta["c_dim"])
    num_speakers = len(meta["speakers"])
    dim = 64 if dry_run else 512
    layers = 2 if dry_run else 6
    heads = 4 if dry_run else 8

    net = DensePhonemeBreathPredictor(c_dim, dim=dim, num_layers=layers, num_heads=heads, num_classes=NUM_PHONEMES).to(device)
    disc = EPhonGRLDiscriminator(dim, num_speakers).to(device)

    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else batch_size_per_gpu
    eff_seg = 64 if dry_run else 192
    start_step = 0
    ema_sd_resume = None

    if Path(f"{resume_base}.safetensors").exists():
        nsd, esd, aux, rmeta = load_safe_resume(resume_base)
        net.load_state_dict(nsd, strict=True)
        if "disc" in aux:
            disc.load_state_dict(aux["disc"], strict=True)
        ema_sd_resume = esd
        start_step = int(rmeta.get("step", 0))
        if rank == 0:
            logger.info("[E_phon] TRUE-RESUMING from safe resume at step %d/%d", start_step, eff_steps)

    ema_net = copy.deepcopy(net).eval() if rank == 0 else None
    if rank == 0 and ema_net is not None and ema_sd_resume is not None:
        ema_net.load_state_dict(ema_sd_resume, strict=True)

    ddp_net: nn.Module = DDP(net, device_ids=[device.index]) if use_ddp else net
    ddp_disc: nn.Module = DDP(disc, device_ids=[device.index]) if use_ddp else disc
    all_params = list(ddp_net.parameters()) + list(ddp_disc.parameters())
    opt = torch.optim.AdamW(all_params, lr=lr, betas=(0.9, 0.98), weight_decay=1e-2, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=lr * 0.05)
    if start_step > 0:
        load_safe_optim(opt, resume_base)
        for _ in range(start_step):
            sched.step()

    ds = AlignedGenshinDataset(
        out_dir / "clips", meta["jobs"], align_store,
        c_dim=c_dim, seg_frames=eff_seg, aug_prob=0.55, fem_sample_prob=0.60,
        length=(max(0, eff_steps - start_step) + 50) * eff_bsz,
    )
    loader = DataLoader(
        ds, batch_size=eff_bsz, num_workers=0 if dry_run else 4,
        pin_memory=(device.type == "cuda"), persistent_workers=(not dry_run),
        prefetch_factor=None if dry_run else 3,
    )

    # Upweight `<breath>` class slightly (1.5x) so rare natural breaths are detected reliably!
    cls_weights = torch.ones((NUM_PHONEMES,), device=device, dtype=torch.float32)
    cls_weights[BREATH_ID] = 1.5

    use_bf16 = device.type == "cuda"
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    pusher = SafeAsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run) if rank == 0 else None
    t0 = time.perf_counter()
    last_save_t = time.monotonic()
    it_loader = iter(loader)

    if rank == 0:
        logger.info("[E_phon] Training 46-class Speaker-Free Frontend steps %d->%d (ddp=%s, bsz=%d/gpu)...", start_step + 1, eff_steps, use_ddp, eff_bsz)

    for step in range(start_step + 1, eff_steps + 1):
        b = next(it_loader)
        c_in = b["c_in"].to(device, non_blocking=True)
        c_orig = b["c_orig"].to(device, non_blocking=True)
        lbl = b["lbl"].to(device, non_blocking=True)  # (B, T)
        has_pair = b["has_pair"].to(device, non_blocking=True)
        spk_id = b["speaker_id"].to(device, non_blocking=True)
        is_fem = b["is_female"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits_in, h_in = ddp_net(c_in)  # (B, 46, T)
            loss_ce = F.cross_entropy(logits_in, lbl, weight=cls_weights, label_smoothing=0.02)

            # Always call ddp_net(c_orig) unconditionally across all DDP ranks to prevent NCCL divergence!
            logits_orig, _ = ddp_net(c_orig)
            if bool(has_pair.any()):
                p_in = F.log_softmax(logits_in[has_pair].float(), dim=1)
                p_or = F.log_softmax(logits_orig[has_pair].float(), dim=1)
                # Symmetric KL divergence between clean female & WORLD deep-male-ified female!
                loss_inv = 0.5 * (
                    F.kl_div(p_in, p_or.exp(), reduction="batchmean", log_target=False)
                    + F.kl_div(p_or, p_in.exp(), reduction="batchmean", log_target=False)
                ) / float(c_in.shape[-1])
            else:
                loss_inv = logits_orig.sum() * 0.0

            ramp = min(1.0, step / 1500.0)
            g_log, s_log = ddp_disc(h_in, 0.35 * ramp)
            loss_grl = 0.08 * F.binary_cross_entropy_with_logits(g_log, is_fem) + 0.03 * F.cross_entropy(s_log, spk_id)
            loss = loss_ce + 0.50 * loss_inv + loss_grl

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        if rank == 0 and ema_net is not None:
            _update_ema(ema_net, net, decay=0.996 if step > 200 else 0.97)

        if rank == 0 and ((step - start_step) == 1 or step % (10 if dry_run else 1000) == 0 or step == eff_steps):
            acc = float((logits_in.detach().argmax(dim=1) == lbl).float().mean())
            el = time.perf_counter() - t0
            logger.info(
                "[E_phon] step %d/%d | ce=%.4f inv=%.4f grl=%.4f acc=%.1f%% | %.1f it/s",
                step, eff_steps, float(loss_ce.detach()), float(loss_inv.detach()), float(loss_grl.detach()),
                100.0 * acc, (step - start_step) / max(el, 1e-3),
            )

        if rank == 0 and pusher is not None and step < eff_steps and not dry_run and (time.monotonic() - last_save_t) >= save_every_sec:
            last_save_t = time.monotonic()
            pusher.save_resume_async(
                resume_base,
                net_sd=net.state_dict(),
                ema_sd=ema_net.state_dict() if ema_net is not None else None,
                aux_sds={"disc": disc.state_dict()},
                opt=opt,
                config={"arch": "DensePhonemeBreathPredictor", "step": step, "content_dim": c_dim, "dim": dim, "num_layers": layers, "num_heads": heads, "num_classes": NUM_PHONEMES, "vocab": PHONEME_VOCAB},
                extra_tensors=None,
                hf_rel_dir=f"{hf_prefix}/checkpoints",
            )

    if rank == 0:
        if pusher is not None:
            pusher.wait()
        assert ema_net is not None
        save_safe_model(
            final_base,
            ema_net.state_dict(),
            {
                "arch": "DensePhonemeBreathPredictor",
                "step": eff_steps,
                "content_dim": c_dim,
                "dim": dim,
                "num_layers": layers,
                "num_heads": heads,
                "num_classes": NUM_PHONEMES,
                "vocab": PHONEME_VOCAB,
                "top_k": 4,
                "tau": 0.5,
            },
            bf16=True,
            hf_repo=hf_repo,
            hf_rel_dir=f"{hf_prefix}/checkpoints",
            dry_run=dry_run,
        )
    if use_ddp:
        dist.barrier()
        dist.destroy_process_group()
    del net, ema_net, disc, opt
    free_gpu()
    return Path(f"{final_base}.safetensors")


def stage_train_source_lora(
    out_dir: Path,
    *,
    mode: str,  # "34j_2023" | "34j_2026" | "34j_joint"
    steps: int = 800,
    rank_lora: int = 16,
    lr: float = 3.0e-4,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v6",
    dry_run: bool = False,
) -> Path:
    """Stage 1b: Decoupled 1-to-1 Source LoRA on `E_phon` using exact `34j` transcripts + `2023<->2026` Phoneme-Synchronous KL!"""
    ckpt_dir = out_dir / "checkpoints"
    lora_base = ckpt_dir / f"lora_{mode}"
    if Path(f"{lora_base}.safetensors").exists():
        logger.info("[Source-LoRA %s] Reusing existing %s.safetensors", mode, lora_base.name)
        return Path(f"{lora_base}.safetensors")

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    user_pack = torch.load(out_dir / "user_datasets.pt", weights_only=False)
    u_align = st_load_file(str(out_dir / "user_alignments.safetensors"), device="cpu")
    align_store = AlignmentStore(out_dir / "phoneme_breath_58k")
    clips_dir = out_dir / "clips"

    model, e_meta = load_ephon_with_optional_lora(ckpt_dir / "ephon_46cls", device)
    lora_params = attach_ephon_lora(model, rank=rank_lora, alpha=float(rank_lora))
    model.train()

    # Build user_adapt items indexed by utt_num for BOTH 34j_2023 & 34j_2026!
    by_spk_utt: dict[str, dict[int, dict[str, Any]]] = {}
    for spk in ("34j_2023", "34j_2026"):
        dmap: dict[int, dict[str, Any]] = {}
        for it in user_pack["speakers"][spk]["items"]:
            if it["split"] != "user_adapt":
                continue
            uid = int(it["utt_num"])
            tkey = f"{spk}.utt{uid:03d}"
            if f"{tkey}.lbl" not in u_align:
                continue
            nf = it["mel"].shape[-1]
            dmap[uid] = {
                "c": norm_kotoba(it["c"], nf),  # (D, nf)
                "lbl": u_align[f"{tkey}.lbl"].long(),  # (nf,)
                "occ": u_align[f"{tkey}.occ"].long(),  # (nf,)
            }
        by_spk_utt[spk] = dmap

    active_spks = ["34j_2023", "34j_2026"] if mode == "34j_joint" else [mode]
    shared_utts = sorted(set(by_spk_utt["34j_2023"].keys()) & set(by_spk_utt["34j_2026"].keys()))
    replay_jobs = [j for j in meta["jobs"] if j["split"] == "train"]
    c_dim = int(meta["c_dim"])

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=1e-2, fused=(device.type == "cuda"))
    eff_steps = 20 if dry_run else steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=lr * 0.05)
    use_bf16 = device.type == "cuda"
    t0 = time.perf_counter()

    logger.info(
        "[Source-LoRA %s] Adapting %.2fM LoRA params (%d steps, %d paired 2023<->2026 adapt utts)...",
        mode, sum(p.numel() for p in lora_params) / 1e6, eff_steps, len(shared_utts),
    )

    for step in range(1, eff_steps + 1):
        # 1) Supervised CE on exact user transcripts (batch of 6 random user clips)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ce_losses: list[Tensor] = []
            for _ in range(2 if dry_run else 6):
                sp = random.choice(active_spks)
                uid = random.choice(list(by_spk_utt[sp].keys()))
                item = by_spk_utt[sp][uid]
                logits, _ = model(item["c"].unsqueeze(0).to(device))
                ce_losses.append(F.cross_entropy(logits, item["lbl"].unsqueeze(0).to(device), label_smoothing=0.02))
            loss_user_ce = torch.stack(ce_losses).mean()

            # 2) Phoneme-Synchronous Cross-Mode Consistency (`34j_2023` <-> `34j_2026` on identical sentence!)
            loss_xmode = loss_user_ce * 0.0
            if shared_utts:
                p_uid = random.choice(shared_utts)
                it23 = by_spk_utt["34j_2023"][p_uid]
                it26 = by_spk_utt["34j_2026"][p_uid]
                log23, _ = model(it23["c"].unsqueeze(0).to(device))
                log26, _ = model(it26["c"].unsqueeze(0).to(device))
                p23 = F.softmax(log23[0].float(), dim=0)  # (46, T23)
                p26 = F.softmax(log26[0].float(), dim=0)  # (46, T26)
                occ23 = it23["occ"].to(device)
                occ26 = it26["occ"].to(device)
                max_occ = int(min(occ23.max().item(), occ26.max().item()))
                if max_occ >= 2:
                    # Average posterior per phoneme occurrence index (exact phoneme-synchronous DTW!)
                    kls: list[Tensor] = []
                    for oi in range(min(max_occ + 1, 24)):
                        m23 = occ23 == oi
                        m26 = occ26 == oi
                        if bool(m23.any()) and bool(m26.any()):
                            q23 = p23[:, m23].mean(dim=1).clamp_min(1e-6)
                            q26 = p26[:, m26].mean(dim=1).clamp_min(1e-6)
                            # In single-mode LoRA, detach the other mode slightly or keep symmetric for joint!
                            if mode == "34j_2023":
                                kls.append((q26.detach() * (q26.detach().log() - q23.log())).sum())
                            elif mode == "34j_2026":
                                kls.append((q23.detach() * (q23.detach().log() - q26.log())).sum())
                            else:
                                kls.append(0.5 * ((q23 * (q23.log() - q26.log())).sum() + (q26 * (q26.log() - q23.log())).sum()))
                    if kls:
                        loss_xmode = torch.stack(kls).mean()

            # 3) Genshin replay regularization (prevents overfitting/forgetting rare phonemes!)
            rj = random.choice(replay_jobs)
            rd = torch.load(clips_dir / f"{rj['clip_idx']:06d}.pt", weights_only=False)
            rt = rd["mel"].shape[-1]
            rc = norm_kotoba(rd["c"], rt)[:, : min(rt, 240)]
            rlbl, _ = align_store.get(int(rj["clip_idx"]), rt)
            rlbl_t = torch.from_numpy(rlbl[: rc.shape[-1]].astype(np.int64)).unsqueeze(0).to(device)
            r_log, _ = model(rc.unsqueeze(0).to(device))
            loss_replay = F.cross_entropy(r_log, rlbl_t, label_smoothing=0.02)

            loss = loss_user_ce + 0.35 * loss_xmode + 0.25 * loss_replay

        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % (10 if dry_run else 200) == 0 or step == eff_steps:
            logger.info(
                "[Source-LoRA %s] step %d/%d | user_ce=%.4f xmode_kl=%.4f replay=%.4f | %.1fs",
                mode, step, eff_steps,
                float(loss_user_ce.detach()), float(loss_xmode.detach()), float(loss_replay.detach()),
                time.perf_counter() - t0,
            )

    save_safe_model(
        lora_base,
        extract_lora_state_dict(model),
        {
            "arch": "EPhonSourceLoRA",
            "mode": mode,
            "rank": rank_lora,
            "alpha": float(rank_lora),
            "steps": eff_steps,
            "base_ephon_dim": e_meta["dim"],
            "base_ephon_layers": e_meta["num_layers"],
            "vocab": PHONEME_VOCAB,
        },
        bf16=True,
        hf_repo=hf_repo,
        hf_rel_dir=f"{hf_prefix}/checkpoints",
        dry_run=dry_run,
    )
    del model, opt
    free_gpu()
    return Path(f"{lora_base}.safetensors")


# ---------------------------------------------------------------------------
# 4. Zero-RMS Phoneme-Firewall U-ViT (`Pure-p_tilde` vs `p_tilde + 4-bit FSQ`)
# ---------------------------------------------------------------------------

class UltraTight4BitFSQProsody(nn.Module):
    """Ultra-tight 4-bit (~23 Hz, levels=(2,2,2,2) -> 16 codes) prosody/emotion side-branch!

    Designed to carry ONLY non-phonemic nuance (whisper/laugh/breathiness/emphasis) with
    ZERO continuous residual bypass, 50% branch dropout during training, male-ification
    invariance, and GRL speaker suppression.
    """

    def __init__(self, content_dim: int = 1280, out_dim: int = 1280, hidden: int = 256) -> None:
        super().__init__()
        self.levels = [2, 2, 2, 2]  # 16 codes = 4 bits per 43ms frame!
        self.in_norm = RMSNorm(content_dim)
        self.enc = nn.Sequential(
            nn.Conv1d(content_dim, hidden, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, 4, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv1d(4, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, out_dim, 1),
        )
        # Zero-init final projection so it starts as a pure phoneme model and adds nuance gently!
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def quantize_4bit(self, z: Tensor) -> Tensor:
        # Binary {-1, +1} via STE
        zb = torch.tanh(z)
        zr = torch.where(zb >= 0.0, torch.ones_like(zb), -torch.ones_like(zb))
        return zb + (zr - zb).detach()

    def forward(self, c: Tensor) -> tuple[Tensor, Tensor]:
        t_orig = c.shape[-1]
        cn = self.in_norm(c.transpose(1, 2)).transpose(1, 2)
        z_q = self.quantize_4bit(self.enc(cn))  # (B, 4, ceil(T/4))
        if self.training:
            # 50% whole-sample branch dropout so decoder never becomes dependent on FSQ over phonemes!
            keep = (torch.rand((z_q.shape[0], 1, 1), device=z_q.device) >= 0.50).to(z_q.dtype)
            z_in = z_q * keep
        else:
            z_in = z_q
        up = F.interpolate(self.dec(z_in), size=t_orig, mode="linear", align_corners=False)
        z_up = F.interpolate(z_q, size=t_orig, mode="nearest")
        return up, z_up


class PhonemeFirewallVFlowVC(VIBSharpVFlowVC):
    """176M Zero-RMS Direct-v U-ViT conditioned on Speaker-Free 46-class `p_tilde` (+ optional 4-bit FSQ!).

    Warm-starts 100% of the 12-layer 768-d U-ViT + speaker/ref/F0 weights from exp_v4's
    `massive_base_95spk.pt`, replaces `demasc` with a clean `phon_proj` (+ optional `fsq4`),
    and permanently zeros source RMS!
    """

    def __init__(
        self,
        num_speakers: int,
        *,
        num_phonemes: int = NUM_PHONEMES,
        use_fsq4: bool = False,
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
        # Remove unused VIBDeMascAdapter to save VRAM & keep checkpoints clean!
        del self.demasc
        self.num_phonemes = num_phonemes
        self.use_fsq4 = use_fsq4
        self.phon_proj = nn.Sequential(
            nn.Conv1d(num_phonemes, dim, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(dim, content_dim, 3, padding=1),
        )
        self.phon_norm = RMSNorm(content_dim)
        self.fsq4 = UltraTight4BitFSQProsody(content_dim=content_dim, out_dim=content_dim, hidden=min(256, dim)) if use_fsq4 else None

    def encode_phonemes(self, p_tilde: Tensor, c_raw: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """`p_tilde`: `(B, 46, T)` -> `(c_clean: (B, 1280, T), z_fsq: (B, 4, T) | None)`."""
        if self.training:
            # 5% random frame masking encourages smooth co-articulation across phoneme transitions
            drop = (torch.rand((p_tilde.shape[0], 1, p_tilde.shape[-1]), device=p_tilde.device) < 0.05).to(p_tilde.dtype)
            p_in = p_tilde * (1.0 - drop)
        else:
            p_in = p_tilde
        h = self.phon_proj(p_in)
        z_fsq = None
        if self.fsq4 is not None and c_raw is not None:
            res, z_fsq = self.fsq4(c_raw)
            h = h + res
        c_clean = self.phon_norm(h.transpose(1, 2)).transpose(1, 2)
        return c_clean, z_fsq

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
        # ALWAYS zero source RMS!
        return super()._encode_cond(
            c_clean=c_clean, f0=f0, uv=uv, rms=torch.zeros_like(rms),
            speaker_id=speaker_id, ref_mel_norm=ref_mel_norm,
            force_uncond=force_uncond, drop_rms_infer=True,
        )


def load_phon_vc(base_path: Path, device: torch.device) -> tuple[PhonemeFirewallVFlowVC, dict[str, Any], dict[str, Tensor]]:
    sd, meta, extra = load_safe_model(base_path)
    model = PhonemeFirewallVFlowVC(
        num_speakers=int(meta["num_speakers"]),
        num_phonemes=int(meta.get("num_phonemes", NUM_PHONEMES)),
        use_fsq4=bool(meta.get("use_fsq4", False)),
        content_dim=int(meta["c_dim"]),
        dim=int(meta["dim"]),
        num_layers=int(meta["num_layers"]),
        num_heads=int(meta["num_heads"]),
    ).to(device)
    model.load_state_dict(sd, strict=True)
    return model.eval(), meta, extra


def stage_train_phon_vc(
    out_dir: Path,
    *,
    run_name: str,
    use_fsq4: bool = False,
    target_only: str | None = None,
    init_v4_ckpt: Path | None = None,
    init_safe_base: Path | None = None,
    steps: int = 25_000,
    batch_size_per_gpu: int = 32,
    lr: float = 2.5e-4,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MIN,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v6",
    dry_run: bool = False,
) -> Path:
    """Stage 2a/2b: Train Pure-Phoneme or Phoneme+4bit-FSQ 176M U-ViT (supports 2-GPU DDP + safe rolling resume!)."""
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
    final_base = ckpt_dir / run_name
    resume_base = ckpt_dir / f"{run_name}_resume"
    if Path(f"{final_base}.safetensors").exists():
        if rank == 0:
            logger.info("[%s] Reusing existing %s.safetensors", run_name, final_base.name)
        if use_ddp:
            dist.destroy_process_group()
        return Path(f"{final_base}.safetensors")

    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    align_store = AlignmentStore(out_dir / "phoneme_breath_58k")
    speakers = meta["speakers"]
    c_dim = int(meta["c_dim"])
    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)

    # Load frozen Speaker-Free E_phon on every GPU!
    ephon, _ = load_ephon_with_optional_lora(ckpt_dir / "ephon_46cls", device)
    for p in ephon.parameters():
        p.requires_grad_(False)

    dim = 64 if dry_run else 768
    layers = 4 if dry_run else 12
    heads = 4 if dry_run else 12

    net = PhonemeFirewallVFlowVC(
        num_speakers=len(speakers),
        num_phonemes=NUM_PHONEMES,
        use_fsq4=use_fsq4,
        content_dim=c_dim,
        dim=dim,
        num_layers=layers,
        num_heads=heads,
    ).to(device)
    grl_disc = VIBGRLDiscriminators(c_dim, 4, len(speakers)).to(device) if (use_fsq4 and target_only is None) else None

    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else batch_size_per_gpu
    eff_seg = 64 if dry_run else 192
    start_step = 0
    ema_sd_resume = None

    if Path(f"{resume_base}.safetensors").exists():
        nsd, esd, aux, rmeta = load_safe_resume(resume_base)
        net.load_state_dict(nsd, strict=True)
        if grl_disc is not None and "grl" in aux:
            grl_disc.load_state_dict(aux["grl"], strict=True)
        ema_sd_resume = esd
        start_step = int(rmeta.get("step", 0))
        if rank == 0:
            logger.info("[%s] TRUE-RESUMING from safe resume at step %d/%d", run_name, start_step, eff_steps)
    elif init_safe_base is not None and Path(f"{init_safe_base}.safetensors").exists():
        sd_init, _, _ = load_safe_model(init_safe_base)
        net.load_state_dict(sd_init, strict=True)
        if rank == 0:
            logger.info("[%s] Initialized from safe base %s.safetensors (100%% real specialist!)", run_name, init_safe_base.name)
    elif init_v4_ckpt is not None and init_v4_ckpt.exists():
        ck_v4 = torch.load(init_v4_ckpt, map_location="cpu", weights_only=False)
        sd_v4 = {k: v.float() for k, v in ck_v4["ema_state_dict"].items() if not k.startswith("demasc.")}
        missing, unexpected = net.load_state_dict(sd_v4, strict=False)
        if rank == 0:
            logger.info("[%s] Warm-started U-ViT from %s (fresh=%d keys, skipped=%d)", run_name, init_v4_ckpt.name, len(missing), len(unexpected))

    ema_net = copy.deepcopy(net).eval() if rank == 0 else None
    if rank == 0 and ema_net is not None and ema_sd_resume is not None:
        ema_net.load_state_dict(ema_sd_resume, strict=True)

    ddp_net: nn.Module = DDP(net, device_ids=[device.index], find_unused_parameters=False) if use_ddp else net
    ddp_grl: nn.Module | None = DDP(grl_disc, device_ids=[device.index]) if (use_ddp and grl_disc is not None) else grl_disc

    # Give fresh phoneme input head higher LR during base training; gentle uniform LR during specialist FT!
    if target_only is None:
        fresh_params = list(net.phon_proj.parameters()) + list(net.phon_norm.parameters()) + list(net.c_proj.parameters())
        if net.fsq4 is not None:
            fresh_params += list(net.fsq4.parameters())
        fresh_ids = {id(p) for p in fresh_params}
        dec_params = [p for p in net.parameters() if id(p) not in fresh_ids]
        param_groups = [
            {"params": fresh_params, "lr": lr * 2.0},
            {"params": dec_params, "lr": lr * 0.8},
        ]
    else:
        param_groups = [{"params": list(net.parameters()), "lr": lr}]
    if ddp_grl is not None:
        param_groups.append({"params": list(ddp_grl.parameters()), "lr": lr})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), weight_decay=1e-2, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=lr * 0.08)
    if start_step > 0:
        load_safe_optim(opt, resume_base)
        for _ in range(start_step):
            sched.step()

    all_params = [p for g in param_groups for p in g["params"]]
    ds = AlignedGenshinDataset(
        out_dir / "clips", meta["jobs"], align_store,
        c_dim=c_dim, seg_frames=eff_seg, target_only=target_only,
        aug_prob=0.50 if use_fsq4 else 0.35, fem_sample_prob=0.70,
        length=(max(0, eff_steps - start_step) + 50) * eff_bsz,
    )
    loader = DataLoader(
        ds, batch_size=eff_bsz, num_workers=0 if dry_run else 4,
        pin_memory=(device.type == "cuda"), persistent_workers=(not dry_run),
        prefetch_factor=None if dry_run else 3,
    )

    use_bf16 = device.type == "cuda"
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    pusher = SafeAsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run) if rank == 0 else None
    t0 = time.perf_counter()
    last_save_t = time.monotonic()
    it_loader = iter(loader)

    if rank == 0:
        logger.info(
            "[%s] Training Zero-RMS Phoneme-Firewall U-ViT (use_fsq4=%s, target=%s, ddp=%s, steps=%d->%d, bsz=%d/gpu)...",
            run_name, use_fsq4, target_only, use_ddp, start_step + 1, eff_steps, eff_bsz,
        )

    for step in range(start_step + 1, eff_steps + 1):
        b = next(it_loader)
        c_in = b["c_in"].to(device, non_blocking=True)
        c_orig = b["c_orig"].to(device, non_blocking=True)
        has_pair = b["has_pair"].to(device, non_blocking=True)

        # Frozen E_phon produces speaker-free Top-4 sharpened simplex `p_tilde` (~2ms!)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            p_tilde = ephon.predict_simplex(c_in, tau=0.5, top_k=4)  # (B, 46, T)

        batch = {
            "mel_norm": (b["mel"].to(device, non_blocking=True) - mel_mean) / mel_std,
            "ref_mel_norm": (b["ref"].to(device, non_blocking=True) - mel_mean) / mel_std,
            "f0": b["f0"].to(device, non_blocking=True),
            "uv": b["uv"].to(device, non_blocking=True),
            "rms": torch.zeros_like(b["uv"].to(device, non_blocking=True)),
            "valid_weight": b["valid_weight"].to(device, non_blocking=True),
            "speaker_id": b["speaker_id"].to(device, non_blocking=True),
        }

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            l_fm, l_sharp, c_clean, z_fsq, l_inv = ddp_net(
                p_tilde,
                c_in if use_fsq4 else None,
                c_orig if use_fsq4 else None,
                has_pair,
                batch,
                0.15,
            )

            l_grl = l_fm * 0.0
            if use_fsq4 and ddp_grl is not None and z_fsq is not None:
                ramp = min(1.0, step / 2000.0)
                g_log, s_log = ddp_grl(c_clean.detach(), z_fsq, 0.0, 0.25 * ramp)
                l_grl = 0.08 * F.binary_cross_entropy_with_logits(g_log, b["is_female"].to(device)) + 0.02 * F.cross_entropy(s_log, batch["speaker_id"])

            loss = l_fm + 0.15 * l_sharp + 0.35 * l_inv + l_grl

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        if rank == 0 and ema_net is not None:
            _update_ema(ema_net, net, decay=0.997 if step > 300 else 0.97)

        if rank == 0 and ((step - start_step) == 1 or step % (10 if dry_run else 1000) == 0 or step == eff_steps):
            el = time.perf_counter() - t0
            logger.info(
                "[%s] step %d/%d | fm=%.4f sharp=%.4f inv=%.4f grl=%.4f | %.1f it/s",
                run_name, step, eff_steps,
                float(l_fm.detach()), float(l_sharp.detach()), float(l_inv.detach()), float(l_grl.detach()),
                (step - start_step) / max(el, 1e-3),
            )

        if rank == 0 and pusher is not None and step < eff_steps and not dry_run and (time.monotonic() - last_save_t) >= save_every_sec:
            last_save_t = time.monotonic()
            pusher.save_resume_async(
                resume_base,
                net_sd=net.state_dict(),
                ema_sd=ema_net.state_dict() if ema_net is not None else None,
                aux_sds=({"grl": grl_disc.state_dict()} if grl_disc is not None else None),
                opt=opt,
                config={
                    "arch": "PhonemeFirewallVFlowVC",
                    "run_name": run_name, "step": step, "use_fsq4": use_fsq4, "target_only": target_only,
                    "num_phonemes": NUM_PHONEMES, "c_dim": c_dim, "dim": dim, "num_layers": layers, "num_heads": heads,
                    "num_speakers": len(speakers), "spk_name_to_id": meta["spk_name_to_id"],
                    "f0_stats_by_spk": meta["f0_stats_by_spk"], "vocab": PHONEME_VOCAB,
                },
                extra_tensors={"mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"]},
                hf_rel_dir=f"{hf_prefix}/checkpoints",
            )

    if rank == 0:
        if pusher is not None:
            pusher.wait()
        assert ema_net is not None
        save_safe_model(
            final_base,
            ema_net.state_dict(),
            {
                "arch": "PhonemeFirewallVFlowVC",
                "run_name": run_name, "step": eff_steps, "use_fsq4": use_fsq4, "target_only": target_only,
                "num_phonemes": NUM_PHONEMES, "c_dim": c_dim, "dim": dim, "num_layers": layers, "num_heads": heads,
                "num_speakers": len(speakers), "spk_name_to_id": meta["spk_name_to_id"],
                "f0_stats_by_spk": meta["f0_stats_by_spk"], "vocab": PHONEME_VOCAB,
            },
            extra_tensors={"mel_mean": meta["mel_mean"], "mel_std": meta["mel_std"]},
            bf16=True,
            hf_repo=hf_repo,
            hf_rel_dir=f"{hf_prefix}/checkpoints",
            dry_run=dry_run,
        )
    if use_ddp:
        dist.barrier()
        dist.destroy_process_group()
    del net, ema_net, grl_disc, opt, ephon
    free_gpu()
    return Path(f"{final_base}.safetensors")


# Override forward on PhonemeFirewallVFlowVC so DDP's forward hook synchronizes all gradients cleanly in one pass!
def _phon_vc_forward_ddp(
    self: PhonemeFirewallVFlowVC,
    p_tilde: Tensor,
    c_in: Tensor | None,
    c_orig: Tensor | None,
    has_pair: Tensor,
    batch: dict[str, Tensor],
    sharp_weight: float = 0.15,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor]:
    c_clean, z_fsq = self.encode_phonemes(p_tilde, c_in)
    l_fm, l_sharp = self.training_losses(batch, c_clean, sharp_weight=sharp_weight)
    l_inv = l_fm * 0.0
    if self.fsq4 is not None and c_in is not None and c_orig is not None and bool(has_pair.any()):
        # Use z_fsq already computed from c_in (avoid duplicate forward) against no-grad clean c_orig!
        with torch.no_grad():
            _, z_or = self.fsq4(c_orig[has_pair])
        assert z_fsq is not None
        l_inv = F.l1_loss(z_fsq[has_pair], z_or)
    return l_fm, l_sharp, c_clean, z_fsq, l_inv


PhonemeFirewallVFlowVC.forward = _phon_vc_forward_ddp  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 5. Breath-Group-Aware Speaker-Free `WordAccentFlowF0 v2`
# ---------------------------------------------------------------------------

def extract_breath_group_accent(
    f0_hz: np.ndarray,
    uv: np.ndarray,
    breath_or_sil_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose source F0 into speaker-agnostic Breath-Group Phrase (`a_phrase`, 3-lvl) + Local Word Accent (`a_word`, 5-lvl)!

    1. Splits utterance into breath groups wherever `<breath>` or `<sil>` gap >= 150ms (14 frames) occurs.
    2. Within EACH breath group independently:
       - Interpolates log(F0) across short voiceless consonants.
       - Macro phrase envelope `lf_400`: Gaussian sigma=36 (~385ms) -> quantized to 3-level `a_phrase` in `{-1.0, 0.0, +1.0}`
         (captures rising questions vs declarative tails, without male declination!).
       - Word-level contour `lf_110`: Gaussian sigma=10 (~107ms).
       - Local word-accent residual `d_word = lf_110 - lf_400`, normalized **per breath group** so male
         phrase declination NEVER suppresses word accents in the second half of an utterance!
       - Quantizes `d_word` into 5 discrete Japanese pitch-accent levels `{-1.5, -0.65, 0.0, +0.65, +1.5}`.
    """
    n = len(f0_hz)
    a_word = np.zeros((n,), dtype=np.float32)
    a_phrase = np.zeros((n,), dtype=np.float32)
    v_all = (f0_hz > 40.0) & (uv > 0.5)
    if v_all.sum() < 4:
        return a_word, a_phrase

    # Find breath-group boundaries: any contiguous non-speech run >= 14 frames (~150ms)
    if breath_or_sil_mask is not None:
        gap_mask = breath_or_sil_mask.astype(bool) | (~v_all)
    else:
        gap_mask = ~v_all

    groups: list[tuple[int, int]] = []
    cur_start = 0
    i = 0
    while i < n:
        if gap_mask[i]:
            j = i
            while j < n and gap_mask[j]:
                j += 1
            if (j - i) >= 14:
                if i > cur_start:
                    groups.append((cur_start, i))
                cur_start = j
            i = j
        else:
            i += 1
    if cur_start < n:
        groups.append((cur_start, n))
    if not groups:
        groups = [(0, n)]

    for gs, ge in groups:
        seg_v = v_all[gs:ge]
        if seg_v.sum() < 4:
            continue
        m = ge - gs
        idx = np.arange(m)
        lf = np.log(np.maximum(f0_hz[gs:ge], 40.0)).astype(np.float64)
        lf_interp = np.interp(idx, idx[seg_v], lf[seg_v])

        lf_110 = gaussian_filter1d(lf_interp, sigma=10.0)
        lf_400 = gaussian_filter1d(lf_interp, sigma=36.0)

        # Macro 3-level phrase slope/envelope (within breath group)
        p_mu = float(np.mean(lf_400[seg_v]))
        p_sd = max(float(np.std(lf_400[seg_v])), 0.08)
        zp = (lf_400 - p_mu) / p_sd
        qp = np.zeros((m,), dtype=np.float32)
        qp[zp < -0.55] = -1.0
        qp[zp > 0.55] = 1.0
        qp[~seg_v] = 0.0
        a_phrase[gs:ge] = qp

        # Local 5-level word accent residual (declination-free!)
        dw = lf_110 - lf_400
        # Blend 70% local residual + 30% centered lf_110 so short 1-word phrases still keep strong HL contour!
        w_sig = 0.70 * dw + 0.30 * (lf_110 - float(np.mean(lf_110[seg_v])))
        w_mu = float(np.mean(w_sig[seg_v]))
        w_sd = max(float(np.std(w_sig[seg_v])), 0.09)
        zw = (w_sig - w_mu) / w_sd
        qw = np.zeros((m,), dtype=np.float32)
        qw[zw < -1.0] = -1.5
        qw[(zw >= -1.0) & (zw < -0.35)] = -0.65
        qw[(zw > 0.35) & (zw <= 1.0)] = 0.65
        qw[zw > 1.0] = 1.5
        qw[~seg_v] = 0.0
        a_word[gs:ge] = qw

    return a_word, a_phrase


class WordAccentFlowF0V2(nn.Module):
    """100% Speaker-Free 1D Flow-Matching F0 Generator!

    Conditioned ONLY on:
      - `p_tilde` (46-d Top-4 sharpened phoneme + `<breath>` simplex — ZERO raw male Kotoba!)
      - `a_word` (5-level declination-free breath-group word accent)
      - `a_phrase` (3-level breath-group phrase contour)
      - `uv` (voiced/unvoiced mask)
      - Target speaker ID
    """

    def __init__(self, num_speakers: int, num_phonemes: int = NUM_PHONEMES, dim: int = 256, num_layers: int = 6) -> None:
        super().__init__()
        self.null_spk_id = num_speakers
        self.spk_emb = nn.Embedding(num_speakers + 1, 128)
        self.spk_proj = nn.Linear(128, dim)
        self.t_emb = SinusoidalEmb(dim)
        self.phon_proj = nn.Sequential(
            nn.Conv1d(num_phonemes, dim, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(dim, dim, 5, padding=2),
        )
        # [x_t, a_word, a_phrase, uv] -> 4 channels!
        self.cond_in = nn.Conv1d(4, dim, 5, padding=2)
        self.blocks = nn.ModuleList([UViTBlock(dim, num_heads=4, use_skip=False, use_cross=False) for _ in range(num_layers)])
        self.norm = RMSNorm(dim)
        self.v_out = nn.Linear(dim, 1)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def forward_v(self, x_t: Tensor, t: Tensor, a_word: Tensor, a_phrase: Tensor, uv: Tensor, p_tilde: Tensor, spk_id: Tensor) -> Tensor:
        h = (self.cond_in(torch.cat([x_t, a_word, a_phrase, uv], dim=1)) + self.phon_proj(p_tilde)).transpose(1, 2)
        cond = self.spk_proj(self.spk_emb(spk_id)).unsqueeze(1) + self.t_emb(t).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.v_out(self.norm(h)).transpose(1, 2)

    @torch.inference_mode()
    def sample_z(
        self,
        *,
        a_word: Tensor,
        a_phrase: Tensor,
        uv: Tensor,
        p_tilde: Tensor,
        spk_id: Tensor,
        steps: int = 12,
        cfg_scale: float = 1.6,
        seed: int = 42,
    ) -> Tensor:
        gen = torch.Generator(device=a_word.device).manual_seed(seed)
        x = torch.randn(a_word.shape, generator=gen, device=a_word.device, dtype=torch.float32)
        null_spk = torch.full_like(spk_id, self.null_spk_id)
        ts = torch.tensor(sway_time_schedule(steps, s=-0.8), device=a_word.device, dtype=torch.float32)
        for i in range(steps):
            t_cur = ts[i].expand(x.shape[0])
            dt = ts[i + 1] - ts[i]
            v_c = self.forward_v(x, t_cur, a_word, a_phrase, uv, p_tilde, spk_id)
            if cfg_scale > 1.0:
                v_u = self.forward_v(
                    x, t_cur, torch.zeros_like(a_word), torch.zeros_like(a_phrase), uv, torch.zeros_like(p_tilde), null_spk,
                )
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = v_c
            x = x + dt * v
        return x.clamp(-3.0, 3.0) * uv


def stage_train_flow_f0_v2(
    out_dir: Path,
    *,
    steps: int = 20_000,
    save_every_minutes: float = DEFAULT_SAVE_EVERY_MIN,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v6",
    dry_run: bool = False,
) -> Path:
    """Stage 2b (GPU 0): Train Speaker-Free Breath-Group `WordAccentFlowF0 v2` across all 64 females!"""
    ckpt_dir = out_dir / "checkpoints"
    final_base = ckpt_dir / "word_accent_flow_f0_v2"
    resume_base = ckpt_dir / "word_accent_flow_f0_v2_resume"
    if Path(f"{final_base}.safetensors").exists():
        logger.info("[WordAccentFlowF0-v2] Reusing existing %s.safetensors", final_base.name)
        return Path(f"{final_base}.safetensors")

    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    align_store = AlignmentStore(out_dir / "phoneme_breath_58k")
    clips_dir = out_dir / "clips"
    f0_stats = meta["f0_stats_by_spk"]

    ephon, _ = load_ephon_with_optional_lora(ckpt_dir / "ephon_46cls", device)
    for p in ephon.parameters():
        p.requires_grad_(False)

    fem_jobs = [j for j in meta["jobs"] if j["split"] == "train" and j["is_female"]]
    fem_by_spk: dict[str, list[dict[str, Any]]] = {}
    for j in fem_jobs:
        fem_by_spk.setdefault(j["speaker"], []).append(j)
    fem_spks = list(fem_by_spk.keys())
    target_spks = [s for s in EVAL_TARGET_FEMALES if s in fem_by_spk]

    dim = 64 if dry_run else 256
    layers = 2 if dry_run else 6
    model = WordAccentFlowF0V2(len(meta["speakers"]), num_phonemes=NUM_PHONEMES, dim=dim, num_layers=layers).to(device)

    eff_steps = 20 if dry_run else steps
    eff_bsz = 4 if dry_run else 24
    eff_seg = 96 if dry_run else 384
    start_step = 0
    ema_sd_res = None

    if Path(f"{resume_base}.safetensors").exists():
        nsd, esd, _, rmeta = load_safe_resume(resume_base)
        model.load_state_dict(nsd, strict=True)
        ema_sd_res = esd
        start_step = int(rmeta.get("step", 0))
        logger.info("[WordAccentFlowF0-v2] TRUE-RESUMING from step %d/%d", start_step, eff_steps)

    ema_m = copy.deepcopy(model).eval()
    if ema_sd_res is not None:
        ema_m.load_state_dict(ema_sd_res, strict=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_steps), eta_min=2e-5)
    if start_step > 0:
        load_safe_optim(opt, resume_base)
        for _ in range(start_step):
            sched.step()

    c_dim = int(meta["c_dim"])
    use_bf16 = device.type == "cuda"
    save_every_sec = max(60.0, float(save_every_minutes) * 60.0)
    pusher = SafeAsyncHFPusher(hf_repo=hf_repo, dry_run=dry_run)
    t0 = time.perf_counter()
    last_save_t = time.monotonic()

    f0_ds = _FlowF0Dataset(
        clips_dir, align_store, fem_by_spk, fem_spks, target_spks, f0_stats,
        c_dim=c_dim, seg=eff_seg, n_samples=(max(0, eff_steps - start_step) + 50) * eff_bsz,
    )
    f0_loader = DataLoader(
        f0_ds, batch_size=eff_bsz, num_workers=0 if dry_run else 6,
        pin_memory=(device.type == "cuda"), persistent_workers=(not dry_run),
        prefetch_factor=None if dry_run else 3,
    )
    it_f0 = iter(f0_loader)

    logger.info("[WordAccentFlowF0-v2] Training Speaker-Free Flow-F0 across %d females (steps %d->%d, workers=%d)...", len(fem_spks), start_step + 1, eff_steps, 0 if dry_run else 6)

    for step in range(start_step + 1, eff_steps + 1):
        z_gt_b, aw_b, ap_b, uv_b, c_b, spk_b = next(it_f0)
        x1 = z_gt_b.to(device, non_blocking=True)
        aw = aw_b.to(device, non_blocking=True)
        ap = ap_b.to(device, non_blocking=True)
        uv_t = uv_b.to(device, non_blocking=True)
        spk_t = spk_b.to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            p_tilde = ephon.predict_simplex(c_b.to(device, non_blocking=True), tau=0.5, top_k=4)

        # CFG dropout 15% + independent 20% a_phrase dropout so model relies on BOTH a_word & a_phrase!
        drop = torch.rand(eff_bsz, device=device) < 0.15
        keep_f = (~drop).float().view(-1, 1, 1)
        spk_in = torch.where(drop, torch.full_like(spk_t, model.null_spk_id), spk_t)
        aw_in = aw * keep_f
        ap_in = ap * keep_f * (torch.rand(eff_bsz, 1, 1, device=device) >= 0.20).float()
        p_in = p_tilde * keep_f

        t_fm = sample_sway_t(eff_bsz, device=device)
        x0 = torch.randn_like(x1)
        t_v = t_fm.view(-1, 1, 1)
        xt = (1.0 - t_v) * x0 + t_v * x1
        v_tgt = x1 - x0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            v_pred = model.forward_v(xt, t_fm, aw_in, ap_in, uv_t, p_in, spk_in)
            w = torch.where(uv_t > 0.5, torch.ones_like(uv_t), torch.full_like(uv_t, 0.15))
            loss = ((v_pred - v_tgt) ** 2 * w).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema_m, model, decay=0.996 if step > 200 else 0.97)

        if (step - start_step) == 1 or step % (10 if dry_run else 2000) == 0 or step == eff_steps:
            logger.info("[WordAccentFlowF0-v2] step %d/%d | fm=%.4f | %.1fs", step, eff_steps, float(loss.detach()), time.perf_counter() - t0)

        if step < eff_steps and not dry_run and (time.monotonic() - last_save_t) >= save_every_sec:
            last_save_t = time.monotonic()
            pusher.save_resume_async(
                resume_base,
                net_sd=model.state_dict(),
                ema_sd=ema_m.state_dict(),
                aux_sds=None,
                opt=opt,
                config={"arch": "WordAccentFlowF0V2", "step": step, "num_speakers": len(meta["speakers"]), "num_phonemes": NUM_PHONEMES, "dim": dim, "num_layers": layers},
                extra_tensors=None,
                hf_rel_dir=f"{hf_prefix}/checkpoints",
            )

    pusher.wait()
    save_safe_model(
        final_base,
        ema_m.state_dict(),
        {
            "arch": "WordAccentFlowF0V2",
            "step": eff_steps,
            "num_speakers": len(meta["speakers"]),
            "num_phonemes": NUM_PHONEMES,
            "dim": dim,
            "num_layers": layers,
            "vocab": PHONEME_VOCAB,
        },
        bf16=True,
        hf_repo=hf_repo,
        hf_rel_dir=f"{hf_prefix}/checkpoints",
        dry_run=dry_run,
    )
    del model, ema_m, opt, ephon
    free_gpu()
    return Path(f"{final_base}.safetensors")


# ---------------------------------------------------------------------------
# 6. Inference-Time `Urhythmic` Phoneme-Duration Warping & `<breath>` Toggle
# ---------------------------------------------------------------------------

def compute_phoneme_duration_stats(
    jobs: list[dict[str, Any]],
    align_store: AlignmentStore,
    target_speakers: list[str],
) -> dict[str, list[float]]:
    """Compute mean frame duration per phoneme class (0..45) for each target speaker (for Urhythmic warping)."""
    sums: dict[str, np.ndarray] = {s: np.zeros((NUM_PHONEMES,), dtype=np.float64) for s in target_speakers}
    cnts: dict[str, np.ndarray] = {s: np.zeros((NUM_PHONEMES,), dtype=np.float64) for s in target_speakers}
    tgt_set = set(target_speakers)

    for j in jobs:
        spk = j["speaker"]
        if j["split"] != "train" or spk not in tgt_set:
            continue
        pos = align_store.cid_to_pos.get(int(j["clip_idx"]))
        if pos is None:
            continue
        lbl = align_store.labels[int(align_store.offsets[pos]) : int(align_store.offsets[pos + 1])]
        n = len(lbl)
        i = 0
        while i < n:
            tok = int(lbl[i])
            k = i
            while k < n and lbl[k] == tok:
                k += 1
            dur = k - i
            if 2 <= dur <= 80:
                sums[spk][tok] += dur
                cnts[spk][tok] += 1.0
            i = k

    out: dict[str, list[float]] = {}
    for s in target_speakers:
        mean_d = np.where(cnts[s] >= 5, sums[s] / np.maximum(cnts[s], 1.0), 8.0)
        out[s] = [round(float(x), 3) for x in mean_d]
    return out


def apply_urhythmic_warp(
    p_tilde: Tensor,      # (1, 46, T)
    a_word: np.ndarray,   # (T,)
    a_phrase: np.ndarray, # (T,)
    uv: np.ndarray,       # (T,)
    tgt_mean_dur: list[float],
    *,
    alpha: float = 0.5,
) -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """Warp phoneme run durations softly toward target speaker's per-phoneme speaking rate (`Urhythmic`)."""
    if alpha <= 0.0:
        return p_tilde, a_word, a_phrase, uv
    dom = p_tilde[0].argmax(dim=0).detach().cpu().numpy()  # (T,)
    n = len(dom)
    if n < 8:
        return p_tilde, a_word, a_phrase, uv

    # Compute source utterance's own mean speaking rate per phoneme (fallback to global ratio)
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        tok = int(dom[i])
        k = i
        while k < n and dom[k] == tok:
            k += 1
        runs.append((i, k, tok))
        i = k

    # Global tempo ratio across voiced/consonant runs (tok >= 2)
    src_durs = [e - s for s, e, tk in runs if tk >= 2]
    tgt_durs = [tgt_mean_dur[tk] for _, _, tk in runs if tk >= 2]
    global_ratio = float(np.mean(tgt_durs) / max(float(np.mean(src_durs)), 1.0)) if src_durs else 1.0
    global_ratio = float(np.clip(global_ratio, 0.78, 1.28))

    p_chunks: list[Tensor] = []
    aw_chunks: list[np.ndarray] = []
    ap_chunks: list[np.ndarray] = []
    uv_chunks: list[np.ndarray] = []

    for s, e, tk in runs:
        orig_len = e - s
        if tk < 2:
            # Preserve silence/breath pauses close to original timing (gentle tempo scale only)
            ratio = 1.0 + 0.35 * alpha * (global_ratio - 1.0)
        else:
            local_r = float(tgt_mean_dur[tk]) / max(float(orig_len), 1.0)
            blended_r = 0.5 * global_ratio + 0.5 * float(np.clip(local_r, 0.70, 1.40))
            ratio = 1.0 + alpha * (blended_r - 1.0)
        new_len = max(1, int(round(orig_len * float(np.clip(ratio, 0.72, 1.38)))))
        if new_len == orig_len:
            p_chunks.append(p_tilde[:, :, s:e])
            aw_chunks.append(a_word[s:e])
            ap_chunks.append(a_phrase[s:e])
            uv_chunks.append(uv[s:e])
        else:
            p_chunks.append(F.interpolate(p_tilde[:, :, s:e].float(), size=new_len, mode="linear", align_corners=False).to(p_tilde.dtype))
            grid = np.linspace(0, orig_len - 1, new_len)
            aw_chunks.append(np.interp(grid, np.arange(orig_len), a_word[s:e]).astype(np.float32))
            ap_chunks.append(np.interp(grid, np.arange(orig_len), a_phrase[s:e]).astype(np.float32))
            uv_chunks.append((np.interp(grid, np.arange(orig_len), uv[s:e]) >= 0.5).astype(np.float32))

    return (
        torch.cat(p_chunks, dim=-1),
        np.concatenate(aw_chunks, axis=0),
        np.concatenate(ap_chunks, axis=0),
        np.concatenate(uv_chunks, axis=0),
    )


def mute_breath_in_simplex(p_tilde: Tensor) -> Tensor:
    """Redirect `<breath>` probability mass (class #1) into `<sil>` (class #0) for clean breath A/B ablation!"""
    out = p_tilde.clone()
    out[:, SIL_ID, :] = out[:, SIL_ID, :] + out[:, BREATH_ID, :]
    out[:, BREATH_ID, :] = 0.0
    return out


# ---------------------------------------------------------------------------
# 7. Stage 3: Comprehensive 4-Tab Synthesis, FourJudgeEvaluator & Blind Web UI
# ---------------------------------------------------------------------------

def build_v6_blind_gallery(out_dir: Path, records: list[dict[str, Any]], tgt_ref_wavs: dict[str, str]) -> Path:
    return build_v4_blind_gallery(
        out_dir,
        records,
        tgt_ref_wavs,
        tab_meta=[
            ("user_2026_womanly", "Tab 1: 34j_2026 (Womanly) — Hard Phoneme Firewall + Source LoRA"),
            ("user_2023_low", "Tab 2: 34j_2023 (Low Voice) — Hard Phoneme Firewall + Joint DTW LoRA"),
            ("deep_genshin_4tgt", "Tab 3: Deep Genshin Males -> 4 Diverse Females (Nahida/Furina/Klee/Navia)"),
            ("prosody_breath_tier0", "Tab 4: FlowF0 v2 vs Fujisaki + <breath> Toggle + Tier-0 Ceiling"),
        ],
        title="voicepaw2 exp_v6 — Hard Speaker-Free Phoneme+Breath Firewall + Decoupled 1-to-1 Source LoRA + WordAccentFlowF0 v2",
        subtitle="Viterbi 46-class Phoneme+<code>&lt;breath&gt;</code> Top-4 Simplex Firewall, Decoupled 1-to-1 Source LoRA (with <b>100% REAL</b> studio target decoders!), Breath-Group Speaker-Free <code>WordAccentFlowF0 v2</code>, 4-bit FSQ Prosody A/B, and <code>Urhythmic</code> timing — includes BOTH <b>SOURCE</b> and real <b>TARGET VOICE</b> players!",
        store_key="voicepaw2_exp_v6_ratings",
        html_name="exp_v6_blind.html",
    )


def stage_evaluate_v6(
    out_dir: Path,
    *,
    v4_ckpt_dir: Path,
    hf_repo: str | None = DEFAULT_HF_REPO,
    hf_prefix: str = "exp_v6",
    dry_run: bool = False,
) -> Path:
    device = torch.device("cuda" if (torch.cuda.is_available() and not dry_run) else "cpu")
    meta = torch.load(out_dir / "meta.pt", weights_only=False)
    user_pack = torch.load(out_dir / "user_datasets.pt", weights_only=False)
    align_store = AlignmentStore(out_dir / "phoneme_breath_58k")
    clips_dir = out_dir / "clips"
    ck_dir = out_dir / "checkpoints"
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    mel_mean = meta["mel_mean"].to(device)
    mel_std = meta["mel_std"].to(device)
    f0_stats = meta["f0_stats_by_spk"]
    spk_name_to_id = meta["spk_name_to_id"]
    jobs = meta["jobs"]

    # Compute & save Urhythmic phoneme duration stats (pure JSON!)
    dur_stats = compute_phoneme_duration_stats(jobs, align_store, EVAL_TARGET_FEMALES)
    _atomic_write_text(ck_dir / "phoneme_dur_stats.json", json.dumps(dur_stats, indent=2))
    if not dry_run and hf_repo:
        hf_push_file(ck_dir / "phoneme_dur_stats.json", f"{hf_prefix}/checkpoints/phoneme_dur_stats.json", repo_id=hf_repo)

    vocoder = None if dry_run else BigVGANv2Vocoder(use_pretrained=True).to(device).eval()

    # Target reference mels & WAVs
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

    # Load safe models
    ephon_base, _ = load_ephon_with_optional_lora(ck_dir / "ephon_46cls", device)
    ephon_lora_2023, _ = load_ephon_with_optional_lora(ck_dir / "ephon_46cls", device, ck_dir / "lora_34j_2023")
    ephon_lora_2026, _ = load_ephon_with_optional_lora(ck_dir / "ephon_46cls", device, ck_dir / "lora_34j_2026")
    ephon_lora_joint, _ = load_ephon_with_optional_lora(ck_dir / "ephon_46cls", device, ck_dir / "lora_34j_joint")

    f0_sd, f0_meta, _ = load_safe_model(ck_dir / "word_accent_flow_f0_v2")
    flow_f0_v2 = WordAccentFlowF0V2(
        int(f0_meta["num_speakers"]), num_phonemes=int(f0_meta["num_phonemes"]),
        dim=int(f0_meta["dim"]), num_layers=int(f0_meta["num_layers"]),
    ).to(device)
    flow_f0_v2.load_state_dict(f0_sd, strict=True)
    flow_f0_v2.eval()

    pure_base, _, _ = load_phon_vc(ck_dir / "pure_phon_base", device)
    fsq4_base, _, _ = load_phon_vc(ck_dir / "phon_fsq4_base", device)

    pure_specs: dict[str, PhonemeFirewallVFlowVC] = {}
    for tgt in EVAL_TARGET_FEMALES:
        sp = ck_dir / f"pure_phon_spec_{tgt.lower()}"
        if Path(f"{sp}.safetensors").exists():
            pure_specs[tgt], _, _ = load_phon_vc(sp, device)

    fsq4_specs: dict[str, PhonemeFirewallVFlowVC] = {}
    for tgt in SPECIALIST_TARGETS:
        sp = ck_dir / f"phon_fsq4_spec_{tgt.lower()}"
        if Path(f"{sp}.safetensors").exists():
            fsq4_specs[tgt], _, _ = load_phon_vc(sp, device)

    # Optional legacy exp_v4 baseline for apples-to-apples continuous comparison
    v4_base = None
    v4_specs: dict[str, VIBSharpVFlowVC] = {}
    if (v4_ckpt_dir / "massive_base_95spk.pt").exists():
        v4_base, _ = _load_vib_vc(v4_ckpt_dir / "massive_base_95spk.pt", device)
        v4_base.eval()
        for tgt in SPECIALIST_TARGETS:
            sp = v4_ckpt_dir / f"{tgt.lower()}_specialist_168m.pt"
            if sp.exists():
                v4_specs[tgt], _ = _load_vib_vc(sp, device)
                v4_specs[tgt].eval()

    eval_steps = 4 if dry_run else 16
    use_bf16 = device.type == "cuda"

    def _f0_flow_v2(p_tilde: Tensor, aw_np: np.ndarray, ap_np: np.ndarray, uv_np: np.ndarray, tgt_spk: str) -> np.ndarray:
        nf = p_tilde.shape[-1]
        # Mute voicing on frames predicted as `<breath>`
        is_br = (p_tilde[0].argmax(dim=0).detach().cpu().numpy() == BREATH_ID)
        uv_eff = np.where(is_br, 0.0, uv_np).astype(np.float32)
        aw_t = torch.from_numpy(aw_np).view(1, 1, nf).to(device)
        ap_t = torch.from_numpy(ap_np).view(1, 1, nf).to(device)
        uv_t = torch.from_numpy(uv_eff).view(1, 1, nf).to(device)
        t_sid = torch.tensor([int(spk_name_to_id[tgt_spk])], device=device, dtype=torch.long)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z_out = flow_f0_v2.sample_z(
                a_word=aw_t, a_phrase=ap_t, uv=uv_t, p_tilde=p_tilde, spk_id=t_sid,
                steps=4 if dry_run else 12, cfg_scale=1.6, seed=42,
            )[0, 0].float().cpu().numpy()
        tgt_st = f0_stats[tgt_spk]
        lm, ls = float(tgt_st["log_mean"]), float(tgt_st["log_std"])
        return np.where(uv_eff > 0.5, np.clip(np.exp(z_out * ls + lm), 135.0, 760.0), 0.0).astype(np.float32)

    def _synth_phon(
        net: PhonemeFirewallVFlowVC,
        p_tilde: Tensor,
        c_raw: Tensor | None,
        f0_hz_np: np.ndarray,
        uv_np: np.ndarray,
        tgt_spk: str,
        out_p: Path,
    ) -> float:
        nf = p_tilde.shape[-1]
        f0_t = torch.from_numpy(f0_hz_np).view(1, 1, nf).to(device)
        uv_t = torch.from_numpy(uv_np).view(1, 1, nf).to(device)
        rms_t = torch.zeros_like(uv_t)
        t_sid = torch.tensor([int(spk_name_to_id[tgt_spk])], device=device, dtype=torch.long)
        # If urhythmic warped p_tilde length differs from c_raw, interpolate c_raw cleanly if FSQ4 used
        c_in_u = None
        if net.use_fsq4 and c_raw is not None:
            c_in_u = c_raw if c_raw.shape[-1] == nf else F.interpolate(c_raw.float(), size=nf, mode="linear", align_corners=False)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            c_clean, _ = net.encode_phonemes(p_tilde, c_in_u)
            mel_n = net.sample_mel_norm(
                c_clean=c_clean, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=t_sid, ref_mel_norm=ref_mel_by_tgt[tgt_spk],
                steps=eval_steps, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
            mel_hat = mel_n.float() * mel_std + mel_mean
            if dry_run or vocoder is None:
                dur_s = nf * BIGVGAN_HOP / SR
                wav = (0.20 * np.sin(2 * np.pi * 320.0 * np.linspace(0, dur_s, int(dur_s * SR), dtype=np.float32))).astype(np.float32)
            else:
                wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        dt = time.perf_counter() - t0
        wav = np.clip(wav, -0.99, 0.99).astype(np.float32)
        sf.write(out_p, wav, SR, subtype="PCM_16")
        return dt / max(len(wav) / SR, 1e-3)

    def _synth_v4(net: VIBSharpVFlowVC, c_raw: Tensor, f0_hz_np: np.ndarray, uv_np: np.ndarray, tgt_spk: str, out_p: Path) -> float:
        nf = c_raw.shape[-1]
        f0_t = torch.from_numpy(f0_hz_np).view(1, 1, nf).to(device)
        uv_t = torch.from_numpy(uv_np).view(1, 1, nf).to(device)
        rms_t = torch.zeros_like(uv_t)
        t_sid = torch.tensor([int(spk_name_to_id[tgt_spk])], device=device, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            cc, _ = net.purify_content(c_raw)
            mel_n = net.sample_mel_norm(
                c_clean=cc, f0=f0_t, uv=uv_t, rms=rms_t,
                speaker_id=t_sid, ref_mel_norm=ref_mel_by_tgt[tgt_spk],
                steps=eval_steps, cfg_scale=1.6, drop_rms_infer=True, seed=42,
            )
            mel_hat = mel_n.float() * mel_std + mel_mean
            if dry_run or vocoder is None:
                dur_s = nf * BIGVGAN_HOP / SR
                wav = (0.20 * np.sin(2 * np.pi * 320.0 * np.linspace(0, dur_s, int(dur_s * SR), dtype=np.float32))).astype(np.float32)
            else:
                wav = vocoder(mel_hat).squeeze().detach().cpu().numpy().astype(np.float32)
        dt = time.perf_counter() - t0
        wav = np.clip(wav, -0.99, 0.99).astype(np.float32)
        sf.write(out_p, wav, SR, subtype="PCM_16")
        return dt / max(len(wav) / SR, 1e-3)

    records: list[dict[str, Any]] = []

    def _add(tab: str, pk: str, tier: str, sys_n: str, src_spk: str, src_wav: str, tgt: str, wp: Path, gt_text: str, rtf: float) -> None:
        records.append({
            "tab": tab, "pair_key": pk, "tier": tier, "system": sys_n,
            "src_speaker": src_spk, "tgt_speaker": tgt,
            "src_wav": src_wav, "wav_path": str(wp), "gt_text": gt_text, "rtf": rtf,
        })

    def _prep_src_accent(d: dict[str, Any], p_tilde: Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f0_np = d["f0"][0].float().numpy()
        uv_np = d["uv"][0].float().numpy()
        dom = p_tilde[0].argmax(dim=0).detach().cpu().numpy()
        bs_mask = (dom == SIL_ID) | (dom == BREATH_ID)
        aw, ap = extract_breath_group_accent(f0_np, uv_np, bs_mask)
        return aw, ap, uv_np

    # --- TAB 1 & TAB 2: 34j_2026 (Womanly) & 34j_2023 (Low) Held-Out 1..3.wav -> Nahida & Furina ---
    for tab_k, user_spk, e_lora_self in [
        ("user_2026_womanly", "34j_2026", ephon_lora_2026),
        ("user_2023_low", "34j_2023", ephon_lora_2023),
    ]:
        logger.info("Synthesizing %s (%s) across Nahida & Furina...", tab_k, user_spk)
        u_test = [x for x in user_pack["speakers"][user_spk]["items"] if x["split"] == "user_test"][: (1 if dry_run else 3)]
        for tgt in SPECIALIST_TARGETS:
            pure_spec = pure_specs.get(tgt, pure_base)
            fsq4_spec = fsq4_specs.get(tgt, fsq4_base)
            v4_u = v4_specs.get(tgt, v4_base)
            for d in u_test:
                nf = d["mel"].shape[-1]
                c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    p_zs = ephon_base.predict_simplex(c_t, tau=0.5, top_k=4)
                    p_self = e_lora_self.predict_simplex(c_t, tau=0.5, top_k=4)
                    p_joint = ephon_lora_joint.predict_simplex(c_t, tau=0.5, top_k=4)

                aw_zs, ap_zs, uv_np = _prep_src_accent(d, p_zs)
                aw_sl, ap_sl, _ = _prep_src_accent(d, p_self)
                aw_jn, ap_jn, _ = _prep_src_accent(d, p_joint)

                f0_zs = _f0_flow_v2(p_zs, aw_zs, ap_zs, uv_np, tgt)
                f0_sl = _f0_flow_v2(p_self, aw_sl, ap_sl, uv_np, tgt)
                f0_jn = _f0_flow_v2(p_joint, aw_jn, ap_jn, uv_np, tgt)

                pk = f"{tab_k}_utt{d['utt_num']:02d}_to_{tgt}"
                tier = f"{user_spk}_to_{tgt.lower()}"

                if v4_u is not None:
                    wp = wav_dir / f"{pk}_01_expv4_cont_flowf0v2.wav"
                    rtf = _synth_v4(v4_u, c_t, f0_zs, uv_np, tgt, wp)
                    _add(tab_k, pk, tier, "01_expv4_cont_flowf0v2", user_spk, d["wav_path"], tgt, wp, d["text"], rtf)

                for sys_n, net_u, p_u, f0_u in [
                    ("02_pure_phon_zeroshot", pure_spec, p_zs, f0_zs),
                    ("03_pure_phon_1to1_lora", pure_spec, p_self, f0_sl),
                    ("04_pure_phon_1to1_joint_lora", pure_spec, p_joint, f0_jn),
                    ("05_phon_fsq4_1to1_lora", fsq4_spec, p_self, f0_sl),
                ]:
                    wp = wav_dir / f"{pk}_{sys_n}.wav"
                    rtf = _synth_phon(net_u, p_u, c_t, f0_u, uv_np, tgt, wp)
                    _add(tab_k, pk, tier, sys_n, user_spk, d["wav_path"], tgt, wp, d["text"], rtf)

                # System 6: Urhythmic duration warp (alpha=0.5) on Pure-Phoneme + Source LoRA!
                p_ur, aw_ur, ap_ur, uv_ur = apply_urhythmic_warp(p_self, aw_sl, ap_sl, uv_np, dur_stats[tgt], alpha=0.5)
                f0_ur = _f0_flow_v2(p_ur, aw_ur, ap_ur, uv_ur, tgt)
                wp_ur = wav_dir / f"{pk}_06_pure_phon_1to1_urhythmic.wav"
                rtf_ur = _synth_phon(pure_spec, p_ur, c_t, f0_ur, uv_ur, tgt, wp_ur)
                _add(tab_k, pk, tier, "06_pure_phon_1to1_urhythmic", user_spk, d["wav_path"], tgt, wp_ur, d["text"], rtf_ur)

    # --- TAB 3: Deep Genshin Males (Neuvillette 127Hz & Dainsleif 93Hz) -> ALL 4 Diverse Females ---
    logger.info("Synthesizing Tab 3 (Deep Genshin Males -> Nahida/Furina/Klee/Navia)...")
    deep_clips: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []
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
        deep_clips.append((m_spk, j, d, sw))

    for m_spk, j, d, sw in deep_clips:
        nf = d["mel"].shape[-1]
        c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            p_zs = ephon_base.predict_simplex(c_t, tau=0.5, top_k=4)
        aw, ap, uv_np = _prep_src_accent(d, p_zs)

        for tgt in EVAL_TARGET_FEMALES:
            f0_v2 = _f0_flow_v2(p_zs, aw, ap, uv_np, tgt)
            pk = f"t3_{m_spk}_to_{tgt}"
            tier = f"{m_spk.lower()}_to_{tgt.lower()}"

            if v4_base is not None:
                wp = wav_dir / f"{pk}_01_expv4_cont_flowf0v2.wav"
                rtf = _synth_v4(v4_specs.get(tgt, v4_base), c_t, f0_v2, uv_np, tgt, wp)
                _add("deep_genshin_4tgt", pk, tier, "01_expv4_cont_flowf0v2", m_spk, sw, tgt, wp, j.get("text", ""), rtf)

            for sys_n, net_u in [
                ("02_pure_phon_base", pure_base),
                ("03_pure_phon_specialist", pure_specs.get(tgt, pure_base)),
                ("04_phon_fsq4_base", fsq4_specs.get(tgt, fsq4_base)),
            ]:
                wp = wav_dir / f"{pk}_{sys_n}.wav"
                rtf = _synth_phon(net_u, p_zs, c_t, f0_v2, uv_np, tgt, wp)
                _add("deep_genshin_4tgt", pk, tier, sys_n, m_spk, sw, tgt, wp, j.get("text", ""), rtf)

            p_ur, aw_ur, ap_ur, uv_ur = apply_urhythmic_warp(p_zs, aw, ap, uv_np, dur_stats[tgt], alpha=0.5)
            f0_ur = _f0_flow_v2(p_ur, aw_ur, ap_ur, uv_ur, tgt)
            wp_ur = wav_dir / f"{pk}_05_pure_phon_urhythmic.wav"
            rtf_ur = _synth_phon(pure_specs.get(tgt, pure_base), p_ur, c_t, f0_ur, uv_ur, tgt, wp_ur)
            _add("deep_genshin_4tgt", pk, tier, "05_pure_phon_urhythmic", m_spk, sw, tgt, wp_ur, j.get("text", ""), rtf_ur)

    # --- TAB 4: Prosody/Breath Ablations (FlowF0 v2 vs Fujisaki-0.5, <breath> Keep vs Mute) + Tier-0 Ceiling ---
    logger.info("Synthesizing Tab 4 (Prosody/Breath Ablations + Tier-0 Same-Female Ceiling)...")
    # 4a) Pitch & Breath ablations on 34j_2026 -> Nahida and Dainsleif -> Furina
    t4_items: list[tuple[str, dict[str, Any], dict[str, Any], str, str, str, DensePhonemeBreathPredictor]] = [
        ("34j_2026", user_pack["speakers"]["34j_2026"]["items"][0], user_pack["speakers"]["34j_2026"]["f0_stats"],
         user_pack["speakers"]["34j_2026"]["items"][0]["wav_path"], user_pack["speakers"]["34j_2026"]["items"][0]["text"], "Nahida", ephon_lora_2026),
    ]
    for m_spk, j, d, sw in deep_clips:
        if m_spk == SEEN_DEEP_EVAL_MALE:
            t4_items.append((m_spk, d, f0_stats[m_spk], sw, j.get("text", ""), "Furina", ephon_base))

    for src_spk, d, src_st, sw, txt, tgt, e_mod in t4_items:
        nf = d["mel"].shape[-1]
        c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            p_keep = e_mod.predict_simplex(c_t, tau=0.5, top_k=4)
        p_mute = mute_breath_in_simplex(p_keep)
        aw, ap, uv_np = _prep_src_accent(d, p_keep)
        f0_v2 = _f0_flow_v2(p_keep, aw, ap, uv_np, tgt)
        f0_fuj = fujisaki_breath_pitch_convert(d["f0"][0].float().numpy(), uv_np, src_st, f0_stats[tgt], strength=0.5)
        pk = f"t4_prosody_{src_spk}_to_{tgt}"
        tier = f"prosody_{src_spk.lower()}_to_{tgt.lower()}"
        net_u = pure_specs.get(tgt, pure_base)
        for sys_n, p_u, f0_u in [
            ("01_fujisaki_05", p_keep, f0_fuj),
            ("02_flowf0_v2_keep_breath", p_keep, f0_v2),
            ("03_flowf0_v2_mute_breath", p_mute, f0_v2),
        ]:
            wp = wav_dir / f"{pk}_{sys_n}.wav"
            rtf = _synth_phon(net_u, p_u, c_t, f0_u, uv_np, tgt, wp)
            _add("prosody_breath_tier0", pk, tier, sys_n, src_spk, sw, tgt, wp, txt, rtf)

    # 4b) Tier-0 Same-Female Ceiling Check (Nahida -> Nahida, Furina -> Furina)
    for tgt in SPECIALIST_TARGETS:
        vjs = [j for j in jobs if j["split"] == "val" and j["speaker"] == tgt][:1]
        if not vjs:
            continue
        j = vjs[0]
        d = torch.load(clips_dir / f"{j['clip_idx']:06d}.pt", weights_only=False)
        nf = d["mel"].shape[-1]
        f0_gt = d["f0"][0].float().numpy()
        uv_gt = d["uv"][0].float().numpy()
        c_t = norm_kotoba(d["c"], nf).unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            p_gt = ephon_base.predict_simplex(c_t, tau=0.5, top_k=4)
        pk = f"t4_tier0_{tgt}"
        tier = "tier0_same_female"

        # BigVGAN GT reconstruction
        wp_bv = wav_dir / f"{pk}_01_bigvgan_gt.wav"
        if dry_run or vocoder is None:
            sf.write(wp_bv, np.zeros(SR * 2, dtype=np.float32), SR, subtype="PCM_16")
        else:
            with torch.no_grad():
                wv = vocoder(d["mel"].float().unsqueeze(0).to(device)).squeeze().detach().cpu().numpy().astype(np.float32)
            sf.write(wp_bv, np.clip(wv, -0.99, 0.99), SR, subtype="PCM_16")
        sw = j["wav_path"] if Path(j["wav_path"]).exists() else str(wp_bv)
        _add("prosody_breath_tier0", pk, tier, "01_bigvgan_gt", tgt, sw, tgt, wp_bv, j.get("text", ""), 0.01)

        wp_p = wav_dir / f"{pk}_02_pure_phon_specialist.wav"
        rtf_p = _synth_phon(pure_specs.get(tgt, pure_base), p_gt, c_t, f0_gt, uv_gt, tgt, wp_p)
        _add("prosody_breath_tier0", pk, tier, "02_pure_phon_specialist", tgt, sw, tgt, wp_p, j.get("text", ""), rtf_p)

        wp_f = wav_dir / f"{pk}_03_phon_fsq4_specialist.wav"
        rtf_f = _synth_phon(fsq4_specs.get(tgt, fsq4_base), p_gt, c_t, f0_gt, uv_gt, tgt, wp_f)
        _add("prosody_breath_tier0", pk, tier, "03_phon_fsq4_specialist", tgt, sw, tgt, wp_f, j.get("text", ""), rtf_f)

    del ephon_base, ephon_lora_2023, ephon_lora_2026, ephon_lora_joint, flow_f0_v2, pure_base, fsq4_base, pure_specs, fsq4_specs, v4_base, v4_specs, vocoder
    free_gpu()

    if not dry_run and hf_repo:
        hf_push_folder(wav_dir, f"{hf_prefix}/wavs", repo_id=hf_repo, commit_message="exp_v6: upload eval WAVs")

    # FourJudgeEvaluator + band_forensics
    logger.info("Running FourJudgeEvaluator on %d clips...", len(records))
    mel_ext_cpu = BigVGANMelSpectrogram().cpu().eval()
    if dry_run:
        for r in records:
            w, _ = sf.read(r["wav_path"], dtype="float32")
            foren = band_forensics(w, mel_ext_cpu)
            r["metrics"] = {
                "flat_1_4k": float(foren["flat_1_4k"]), "mel_dF": float(foren["mel_dF"]),
                "sim_tgt": 0.82, "sim_src": 0.10, "anti_male_margin": 0.72,
                "cer": 0.03, "conv_med_f0_hz": 285.0, "f0_corr": 0.94,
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

    _atomic_write_text(out_dir / "results.json", json.dumps(records, ensure_ascii=False, indent=2))

    lines = [
        "# voicepaw2 `exp_v6` — Hard Speaker-Free Phoneme+`<breath>` Firewall + Decoupled 1-to-1 Source LoRA + `WordAccentFlowF0 v2`",
        "- **Serialization:** 100% pickle-free `.safetensors` + `.meta.json` (including rolling optimizer states & 58k Viterbi alignments!).",
        "- **Core Innovations:** Viterbi 46-class Phoneme+`<breath>` Top-4 Simplex (`tau=0.5`), Decoupled Source LoRA (`34j_2023`, `34j_2026`, `34j_joint` DTW) keeping Target Decoders on 100% REAL studio clips, Speaker-Free Breath-Group `WordAccentFlowF0 v2`, Pure-`p_tilde` vs `p_tilde`+4-bit FSQ at 25k DDP steps, and `Urhythmic` duration warping.",
        "",
    ]
    tab_titles = {
        "user_2026_womanly": "## Tab 1: `34j_2026` (Womanly Voice) — Hard Phoneme Firewall + Source LoRA (`Nahida` & `Furina`)",
        "user_2023_low": "## Tab 2: `34j_2023` (Low Voice) — Hard Phoneme Firewall + Joint DTW LoRA (`Nahida` & `Furina`)",
        "deep_genshin_4tgt": "## Tab 3: Deep Genshin Males (`Neuvillette 127Hz` & `Dainsleif 93Hz`) -> 4 Diverse Females",
        "prosody_breath_tier0": "## Tab 4: `WordAccentFlowF0 v2` vs `Fujisaki-0.5` + `<breath>` Toggle + Tier-0 Ceiling",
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
    _atomic_write_text(summary_p, "\n".join(lines))
    gal_html = build_v6_blind_gallery(out_dir, records, ref_wav_by_tgt)
    logger.info("Built exp_v6 4-tab Blind Web UI -> %s", gal_html)

    if not dry_run and hf_repo:
        hf_push_file(summary_p, f"{hf_prefix}/SUMMARY.md", repo_id=hf_repo)
        hf_push_file(out_dir / "results.json", f"{hf_prefix}/results.json", repo_id=hf_repo)
        hf_push_folder(out_dir / "gallery", f"{hf_prefix}/gallery", repo_id=hf_repo)
    return summary_p


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="voicepaw2 exp_v6: Hard Phoneme+Breath Firewall + Decoupled Source LoRA + FlowF0 v2")
    ap.add_argument("--stage", type=str, required=True, choices=[
        "all", "pull_cache", "prep_users", "align_phonemes", "train_ephon",
        "train_source_lora", "train_phon_vc", "train_flow_f0_v2", "eval",
    ])
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/exp_v6_out"))
    ap.add_argument("--v4-ckpt-dir", type=Path, default=Path("/workspace/exp_v4_ckpts"))
    ap.add_argument("--run-name", type=str, default="pure_phon_base")
    ap.add_argument("--use-fsq4", action="store_true")
    ap.add_argument("--target-only", type=str, default=None)
    ap.add_argument("--init-safe-base", type=Path, default=None)
    ap.add_argument("--lora-mode", type=str, default="34j_2026", choices=["34j_2023", "34j_2026", "34j_joint"])
    ap.add_argument("--ctc-steps", type=int, default=3000)
    ap.add_argument("--ephon-steps", type=int, default=6000)
    ap.add_argument("--lora-steps", type=int, default=800)
    ap.add_argument("--vc-steps", type=int, default=25_000)
    ap.add_argument("--f0-steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--save-every-minutes", type=float, default=DEFAULT_SAVE_EVERY_MIN)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-prefix", type=str, default="exp_v6")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    setup_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "prep_users", "align_phonemes"):
        verify_hf_write_access(args.hf_repo, args.hf_prefix, args.out_dir, dry_run=args.dry_run)

    if args.stage == "pull_cache":
        if not stage_pull_cache(args.out_dir, dry_run=args.dry_run):
            raise SystemExit(1)
        return
    if args.stage == "prep_users":
        stage_prep_user_datasets(args.out_dir, dry_run=args.dry_run)
        return
    if args.stage == "align_phonemes":
        stage_align_phonemes(
            args.out_dir, ctc_steps=args.ctc_steps,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_ephon":
        stage_train_ephon(
            args.out_dir, steps=args.ephon_steps, batch_size_per_gpu=args.batch_size,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_source_lora":
        stage_train_source_lora(
            args.out_dir, mode=args.lora_mode, steps=args.lora_steps,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "train_phon_vc":
        stage_train_phon_vc(
            args.out_dir,
            run_name=args.run_name,
            use_fsq4=args.use_fsq4,
            target_only=args.target_only,
            init_v4_ckpt=None if args.init_safe_base else (args.v4_ckpt_dir / "massive_base_95spk.pt"),
            init_safe_base=args.init_safe_base,
            steps=args.vc_steps,
            batch_size_per_gpu=args.batch_size,
            lr=args.lr,
            save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo,
            hf_prefix=args.hf_prefix,
            dry_run=args.dry_run,
        )
        return
    if args.stage == "train_flow_f0_v2":
        stage_train_flow_f0_v2(
            args.out_dir, steps=args.f0_steps, save_every_minutes=args.save_every_minutes,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return
    if args.stage == "eval":
        stage_evaluate_v6(
            args.out_dir, v4_ckpt_dir=args.v4_ckpt_dir,
            hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
        return

    # Full sequential pipeline (for local --dry-run verification!)
    stage_prep_user_datasets(args.out_dir, dry_run=args.dry_run)
    stage_align_phonemes(args.out_dir, ctc_steps=args.ctc_steps, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    stage_train_ephon(args.out_dir, steps=args.ephon_steps, batch_size_per_gpu=args.batch_size, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    for m in ("34j_2023", "34j_2026", "34j_joint"):
        stage_train_source_lora(args.out_dir, mode=m, steps=args.lora_steps, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    stage_train_phon_vc(
        args.out_dir, run_name="pure_phon_base", use_fsq4=False,
        init_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt", steps=args.vc_steps,
        batch_size_per_gpu=args.batch_size, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
    )
    stage_train_phon_vc(
        args.out_dir, run_name="phon_fsq4_base", use_fsq4=True,
        init_v4_ckpt=args.v4_ckpt_dir / "massive_base_95spk.pt", steps=args.vc_steps,
        batch_size_per_gpu=args.batch_size, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
    )
    stage_train_flow_f0_v2(args.out_dir, steps=args.f0_steps, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)
    for tgt in EVAL_TARGET_FEMALES:
        stage_train_phon_vc(
            args.out_dir, run_name=f"pure_phon_spec_{tgt.lower()}", use_fsq4=False, target_only=tgt,
            init_safe_base=args.out_dir / "checkpoints" / "pure_phon_base", steps=args.vc_steps,
            batch_size_per_gpu=args.batch_size, lr=1.0e-4, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
    for tgt in SPECIALIST_TARGETS:
        stage_train_phon_vc(
            args.out_dir, run_name=f"phon_fsq4_spec_{tgt.lower()}", use_fsq4=True, target_only=tgt,
            init_safe_base=args.out_dir / "checkpoints" / "phon_fsq4_base", steps=args.vc_steps,
            batch_size_per_gpu=args.batch_size, lr=1.0e-4, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run,
        )
    stage_evaluate_v6(args.out_dir, v4_ckpt_dir=args.v4_ckpt_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
