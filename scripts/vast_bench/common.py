"""Shared utilities for the crash-proof Vast.ai exhaustive benchmark suite."""

from __future__ import annotations

import gc
import logging
import math
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pyworld
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from scipy.signal import butter, lfilter, resample_poly

from voicepaw2.dsp import SwiftF0Extractor
from voicepaw2.eval import (
    CAMPPLUS_ONNX,
    CAMPPLUS_REPO,
    _kaldi_fbank_80,
    _pearson_corr,
    compute_acoustic_forensics,
)

logger = logging.getLogger("vast_bench")

SR = 24_000
HOP = 256  # 93.75 Hz = BigVGAN-v2 24k exact grid
DEFAULT_HF_REPO = "437aewuh/voicepaw2-checkpoints"
DEFAULT_HF_PREFIX = "vast_bench_v1"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def retry_hf(fn, *args, retries: int = 6, base_sleep: float = 2.0, **kwargs):
    """Run an HF Hub operation with exponential backoff on transient/429 errors."""
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            sleep_s = min(60.0, base_sleep * (2 ** (attempt - 1)))
            logger.warning(
                "HF op %s failed (attempt %d/%d): %s — retrying in %.1fs",
                getattr(fn, "__name__", str(fn)),
                attempt,
                retries,
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)
    raise RuntimeError(f"HF op failed after {retries} attempts: {last_exc}") from last_exc


def hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def hf_push_file(
    local_path: str | Path,
    path_in_repo: str,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    commit_message: str | None = None,
) -> bool:
    token = hf_token()
    if not token or not repo_id:
        return False
    p = Path(local_path)
    if not p.exists():
        return False
    api = HfApi(token=token)
    try:
        retry_hf(
            api.upload_file,
            path_or_fileobj=str(p),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message or f"vast_bench: update {path_in_repo}",
        )
        return True
    except Exception as exc:
        logger.warning("Failed to push %s to HF: %s", path_in_repo, exc)
        return False


def hf_push_folder(
    local_dir: str | Path,
    path_in_repo: str,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    commit_message: str | None = None,
    allow_patterns: list[str] | None = None,
) -> bool:
    token = hf_token()
    if not token or not repo_id:
        return False
    d = Path(local_dir)
    if not d.exists():
        return False
    api = HfApi(token=token)
    try:
        retry_hf(
            api.upload_folder,
            folder_path=str(d),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=allow_patterns,
            commit_message=commit_message or f"vast_bench: sync {path_in_repo}",
        )
        return True
    except Exception as exc:
        logger.warning("Failed to push folder %s to HF: %s", path_in_repo, exc)
        return False


def hf_pull_state(
    local_out_dir: str | Path,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    prefix: str = DEFAULT_HF_PREFIX,
) -> None:
    """Pull any existing benchmark outputs from HF Hub so a fresh instance resumes seamlessly."""
    token = hf_token()
    if not token or not repo_id:
        return
    out_dir = Path(local_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        dl_root = Path(
            retry_hf(
                snapshot_download,
                repo_id=repo_id,
                repo_type="model",
                allow_patterns=[f"{prefix}/**"],
                token=token,
            )
        )
        src = dl_root / prefix
        if src.exists():
            import shutil

            shutil.copytree(src, out_dir, dirs_exist_ok=True)
            logger.info("Restored prior vast_bench state from hf://%s/%s", repo_id, prefix)
    except Exception as exc:
        logger.info("No prior vast_bench state restored from HF (%s); starting fresh.", exc)


def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if orig_sr == target_sr:
        return x
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(x, target_sr // g, orig_sr // g).astype(np.float32)


def add_mic_noise_reverb(wav: np.ndarray, sr: int, snr_db: float, seed: int) -> np.ndarray:
    """Simulate realistic home microphone: room early reflections + pink/white fan noise."""
    rng = np.random.default_rng(seed)
    ir_len = int(0.18 * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-t / 0.035)
    ir[0] = 1.0
    ir[1:] *= 0.18
    ir /= float(np.sqrt(np.sum(ir**2)) + 1e-8)
    rev = np.convolve(wav, ir, mode="full")[: len(wav)].astype(np.float32)

    white = rng.standard_normal(len(wav)).astype(np.float32)
    b, a = butter(2, min(0.95, 1200.0 / (sr * 0.5)), btype="low")
    pink = lfilter(b, a, white).astype(np.float32)
    noise = 0.7 * pink + 0.3 * white
    sig_rms = float(np.sqrt(np.mean(rev**2) + 1e-10))
    n_rms = float(np.sqrt(np.mean(noise**2) + 1e-10))
    scale = sig_rms * (10.0 ** (-snr_db / 20.0)) / n_rms
    out = rev + noise * scale
    peak = float(np.max(np.abs(out)) + 1e-8)
    if peak > 0.99:
        out = out / peak * 0.99
    return out.astype(np.float32)


def world_formant_pitch_shift(
    wav: np.ndarray,
    sr: int = SR,
    *,
    pitch_semitones: float = 6.0,
    formant_ratio: float = 1.18,
) -> np.ndarray:
    """High-quality WORLD vocoder formant + pitch warp (exact VTLP M->F simulation)."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < int(0.1 * sr):
        return wav.astype(np.float32)
    try:
        _f0, t = pyworld.dio(x, sr, f0_floor=55.0, f0_ceil=900.0, frame_period=10.0)
        f0 = pyworld.stonemask(x, _f0, t, sr)
        sp = pyworld.cheaptrick(x, f0, t, sr)
        ap = pyworld.d4c(x, f0, t, sr)

        # Shift F0 cleanly
        f0_shifted = np.where(f0 > 0, f0 * (2.0 ** (pitch_semitones / 12.0)), 0.0)

        # Warp spectral envelope frequency axis (formant_ratio > 1.0 = shorter/cuter vocal tract!)
        n_bins = sp.shape[1]
        bins_new = np.arange(n_bins, dtype=np.float64)
        bins_src = np.clip(bins_new / max(0.5, formant_ratio), 0.0, n_bins - 1.0)
        sp_warped = np.empty_like(sp)
        for i in range(sp.shape[0]):
            sp_warped[i] = np.interp(bins_src, bins_new, sp[i])

        y = pyworld.synthesize(f0_shifted, sp_warped, ap, sr, frame_period=10.0)
        if len(y) > len(x):
            y = y[: len(x)]
        elif len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        peak = float(np.max(np.abs(y)) + 1e-8)
        orig_peak = float(np.max(np.abs(x)) + 1e-8)
        y = y / peak * min(0.95, orig_peak)
        return y.astype(np.float32)
    except Exception as exc:
        logger.debug("WORLD warp fallback (%s)", exc)
        return wav.astype(np.float32)


def normalize_ja_text(text: str) -> str:
    """Normalize Japanese text for honest Character Error Rate (CER) scoring."""
    s = unicodedata.normalize("NFKC", text or "").strip()
    # Strip punctuation, spaces, brackets, anime ellipses
    s = re.sub(r"[\s。、．，,.!?！？「」『』（）()\[\]・…―ー~〜\-―\"'‘’“”:;：；]+", "", s)
    return s


def compute_cer(pred: str, ref: str) -> float:
    p = list(normalize_ja_text(pred))
    r = list(normalize_ja_text(ref))
    if not r:
        return 0.0
    if not p:
        return 1.0
    n, m = len(r), len(p)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ri = r[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ri == p[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[m]) / float(n)


class FourJudgeEvaluator:
    """Four strictly permissive perceptual/semantic judges for unseen M->F VC evaluation:

    1. WeSpeaker CAM++ ONNX (Apache-2.0): target female sim, source male sim, anti-manliness margin
    2. speechmos DNSMOS ONNX (MIT): OVRL / SIG / BAK (hiss & noise floor)
    3. prj-beatrice/utmos22-torch-native (MIT): UTMOS22 perceptual MOS (1..5)
    4. kotoba-tech/kotoba-whisper-v2.0 (Apache-2.0): exact Japanese CER vs GT Genshin text
    Plus SwiftF0 (MIT) pitch/expression tracking & pure-DSP acoustic hiss forensics.
    """

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._spk_sess: Any = None
        self._dnsmos: Any = None
        self._utmos: Any = None
        self._utmos_tried = False
        self._asr_pipe: Any = None
        self._asr_tried = False
        self._swift = SwiftF0Extractor(fmin=55.0, fmax=1000.0)
        self._tgt_emb_cache: dict[str, np.ndarray] = {}

    def _ensure_spk(self) -> Any:
        if self._spk_sess is None:
            import onnxruntime as ort

            path = retry_hf(hf_hub_download, CAMPPLUS_REPO, CAMPPLUS_ONNX)
            self._spk_sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return self._spk_sess

    def speaker_embedding(self, wav_24k: np.ndarray) -> np.ndarray:
        sess = self._ensure_spk()
        w16 = resample_audio(wav_24k, SR, 16_000)
        fb = _kaldi_fbank_80(w16)[None, :, :]
        inp_name = sess.get_inputs()[0].name
        emb = sess.run(None, {inp_name: fb})[0].reshape(-1).astype(np.float32)
        emb /= float(np.linalg.norm(emb) + 1e-8)
        return emb

    def _ensure_dnsmos(self) -> Any:
        if self._dnsmos is None:
            import importlib

            self._dnsmos = importlib.import_module("speechmos.dnsmos")
        return self._dnsmos

    def _ensure_utmos22(self) -> Any:
        if self._utmos_tried:
            return self._utmos
        self._utmos_tried = True
        try:
            from transformers import AutoModel

            self._utmos = (
                AutoModel.from_pretrained(
                    "prj-beatrice/utmos22-torch-native", trust_remote_code=True
                )
                .to(self.device)
                .eval()
            )
            logger.info("Loaded MIT prj-beatrice/utmos22-torch-native on %s", self.device)
        except Exception as exc:
            logger.warning("UTMOS22 unavailable (%s); continuing without UTMOS22.", exc)
            self._utmos = None
        return self._utmos

    def score_utmos22(self, wav_24k: np.ndarray) -> float | None:
        m = self._ensure_utmos22()
        if m is None:
            return None
        try:
            w16 = resample_audio(wav_24k, SR, 16_000)
            x = torch.from_numpy(w16).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = m(x, sampling_rate=16_000)
                if hasattr(out, "scores"):
                    val = out.scores
                elif isinstance(out, dict):
                    val = next(iter(out.values()))
                elif isinstance(out, (tuple, list)):
                    val = out[0]
                else:
                    val = out
                return float(val.reshape(-1)[0].item())
        except Exception as exc:
            logger.warning("UTMOS22 scoring failed (%s); returning None.", exc)
            return None

    def _ensure_asr(self) -> Any:
        if self._asr_tried:
            return self._asr_pipe
        self._asr_tried = True
        try:
            from transformers import pipeline

            self._asr_pipe = pipeline(
                "automatic-speech-recognition",
                model="kotoba-tech/kotoba-whisper-v2.0",
                torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                device=0 if self.device.type == "cuda" else -1,
            )
            logger.info("Loaded Apache-2.0 kotoba-tech/kotoba-whisper-v2.0 ASR judge.")
        except Exception as exc:
            logger.warning("Kotoba-Whisper ASR judge unavailable (%s).", exc)
            self._asr_pipe = None
        return self._asr_pipe

    def transcribe_ja(self, wav_24k: np.ndarray) -> str:
        pipe = self._ensure_asr()
        if pipe is None:
            return ""
        w16 = resample_audio(wav_24k, SR, 16_000)
        try:
            res = pipe(
                {"array": w16, "sampling_rate": 16_000},
                generate_kwargs={"language": "japanese", "task": "transcribe"},
            )
            return str(res.get("text", "")).strip()
        except Exception as exc:
            logger.debug("ASR transcription failed: %s", exc)
            return ""

    def register_target_speaker(self, speaker_name: str, wav_paths: list[Path]) -> None:
        embs = []
        for p in wav_paths[:12]:
            w, sr = sf.read(p, dtype="float32")
            if sr != SR:
                w = resample_audio(w, sr, SR)
            embs.append(self.speaker_embedding(w))
        if embs:
            mean_e = np.mean(np.stack(embs, axis=0), axis=0)
            mean_e /= float(np.linalg.norm(mean_e) + 1e-8)
            self._tgt_emb_cache[speaker_name] = mean_e.astype(np.float32)

    def unload_gpu_judges(self) -> None:
        self._utmos = None
        self._utmos_tried = False
        self._asr_pipe = None
        self._asr_tried = False
        free_gpu()

    def evaluate_pair(
        self,
        *,
        src_wav_24k: np.ndarray,
        conv_wav_24k: np.ndarray,
        target_speaker: str,
        gt_text: str = "",
    ) -> dict[str, Any]:
        # 1) Speaker similarity & Anti-manliness margin
        src_emb = self.speaker_embedding(src_wav_24k)
        conv_emb = self.speaker_embedding(conv_wav_24k)
        sim_src = float(np.dot(conv_emb, src_emb))
        tgt_emb = self._tgt_emb_cache.get(target_speaker)
        sim_tgt = float(np.dot(conv_emb, tgt_emb)) if tgt_emb is not None else 0.0
        anti_male_margin = sim_tgt - sim_src

        # 2) DNSMOS (clip after polyphase resample to avoid Gibbs overshoot > 1.0!)
        w16 = np.clip(resample_audio(conv_wav_24k, SR, 16_000), -0.999, 0.999)
        dns = self._ensure_dnsmos().run(w16, sr=16_000)
        dns_ovr = float(dns.get("ovrl_mos", 0.0))
        dns_sig = float(dns.get("sig_mos", 0.0))
        dns_bak = float(dns.get("bak_mos", 0.0))

        # 3) UTMOS22
        utmos = self.score_utmos22(conv_wav_24k)

        # 4) Japanese CER (Kotoba-Whisper)
        pred_text = self.transcribe_ja(conv_wav_24k)
        cer = compute_cer(pred_text, gt_text) if gt_text.strip() else float("nan")

        # 5) Acoustic hiss forensics
        forensics = compute_acoustic_forensics(conv_wav_24k, sr=SR)

        # 6) Expression / Pitch correlation (SwiftF0 on source vs converted!)
        nf = max(4, min(len(src_wav_24k), len(conv_wav_24k)) // HOP)
        s_f0, s_uv = self._swift.extract(
            torch.from_numpy(src_wav_24k).unsqueeze(0), sample_rate=SR, target_frames=nf
        )
        c_f0, c_uv = self._swift.extract(
            torch.from_numpy(conv_wav_24k).unsqueeze(0), sample_rate=SR, target_frames=nf
        )
        sf0 = s_f0.squeeze().numpy()
        cf0 = c_f0.squeeze().numpy()
        suv = s_uv.squeeze().numpy() > 0.5
        cuv = c_uv.squeeze().numpy() > 0.5
        both = suv & cuv & (sf0 > 20.0) & (cf0 > 20.0)
        f0_corr = (
            _pearson_corr(np.log(sf0[both]), np.log(cf0[both]))
            if int(np.sum(both)) >= 8
            else 0.0
        )
        tp = int(np.sum(suv & cuv))
        vuv_f1 = (2 * tp) / max(1, int(np.sum(suv)) + int(np.sum(cuv)))
        conv_med_f0 = float(np.median(cf0[cuv & (cf0 > 20.0)])) if np.any(cuv & (cf0 > 20.0)) else 0.0

        # Composite honest score (0..100)
        s_utmos = max(0.0, min(1.0, ((utmos or dns_ovr) - 1.5) / 2.8))
        s_dns = max(0.0, min(1.0, (dns_ovr - 1.5) / 2.2))
        s_bak = max(0.0, min(1.0, (dns_bak - 2.0) / 2.2))
        s_anti = max(0.0, min(1.0, (anti_male_margin + 0.15) / 0.85))
        s_tgt = max(0.0, min(1.0, (sim_tgt - 0.15) / 0.65))
        s_cer = max(0.0, min(1.0, 1.0 - (cer if math.isfinite(cer) else 0.5)))
        s_f0 = max(0.0, min(1.0, (f0_corr + 0.1) / 0.95))
        vc_score = 100.0 * (
            0.22 * s_anti
            + 0.14 * s_tgt
            + 0.22 * s_cer
            + 0.16 * s_utmos
            + 0.10 * s_dns
            + 0.06 * s_bak
            + 0.10 * s_f0
        )

        return {
            "sim_tgt": sim_tgt,
            "sim_src": sim_src,
            "anti_male_margin": anti_male_margin,
            "dnsmos_ovr": dns_ovr,
            "dnsmos_sig": dns_sig,
            "dnsmos_bak": dns_bak,
            "utmos22": float(utmos) if utmos is not None else float("nan"),
            "cer": cer,
            "pred_text": pred_text,
            "gt_text": gt_text,
            "f0_corr": f0_corr,
            "vuv_f1": vuv_f1,
            "conv_med_f0_hz": conv_med_f0,
            "flatness_2_10k": float(forensics["flatness_2_10k"]),
            "hf_lf_db": float(forensics["hf_lf_db"]),
            "quiet_hf_db": float(forensics["quiet_hf_db"]),
            "vc_score": float(vc_score),
        }
