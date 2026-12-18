"""Comprehensive Cross-Gender Voice Conversion Evaluation Suite & Audio Gallery.

Evaluates models honestly on **unseen held-out deep male speakers -> cute anime females**
across both 4-step studio and 1-step realtime modes, computing perceptually aligned metrics
(all strictly permissive MIT / Apache-2.0 or pure DSP):

1. **Perceptual Noise & Quality MOS** (``speechmos`` DNSMOS ONNX, MIT):
   ``vc_dnsmos_ovr``, ``vc_dnsmos_sig``, ``vc_dnsmos_bak`` (background hiss!), ``vc_dnsmos_p808``.
2. **Acoustic Spectral & Hiss Forensics** (pure NumPy/SciPy, always available):
   ``vc_flatness_2_10k``, ``vc_hf_lf_err_db`` (vs real target anime GT!), ``vc_quiet_hf_db``,
   ``vc_hf_mel_jitter``.
3. **Speaker Similarity & Anti-Manliness Margin** (``Wespeaker/wespeaker-voxceleb-campplus-LM``
   ONNX, Apache-2.0): ``vc_spk_sim_target``, ``vc_spk_sim_source``, ``vc_anti_manliness_margin``.
4. **Japanese Phonetic Intelligibility** (frozen ``SpeechContentExtractor`` HuBERT-CTC):
   ``vc_ctc_cos``, ``vc_ctc_per`` (normalized phoneme edit distance).
5. **Musical Expression & Pitch Fidelity** (``SwiftF0`` / YIN + RMS envelope):
   ``vc_f0_corr``, ``vc_f0_rmse_st``, ``vc_voiced_f1``, ``vc_f0_conf``, ``vc_rms_corr``.
6. **Composite ``val/vc_score`` (0..100)** used to pick ``best.safetensors``, plus a rich
   standalone ``samples/index.html`` audio gallery so every checkpoint can be audited by ear.
"""

from __future__ import annotations

import html
import importlib
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch import Tensor

from .content import (
    DEFAULT_CONTENT_MODEL,
    CachedMelFeatureDataset,
    SpeechContentExtractor,
    knn_replace_content,
)
from .dsp import SwiftF0Extractor, map_pitch_to_target
from .vocoder import BIGVGAN_HOP, BIGVGAN_SR, BigVGANMelSpectrogram, BigVGANv2Vocoder

if TYPE_CHECKING:
    from .config import TrainConfig
    from .logging_utils import ExperimentLogger
    from .models import ImprovedMeanFlowVC

logger = logging.getLogger(__name__)

CAMPPLUS_REPO = "Wespeaker/wespeaker-voxceleb-campplus-LM"
CAMPPLUS_ONNX = "voxceleb_CAM++_LM.onnx"
PREFERRED_EVAL_TARGETS: tuple[str, ...] = ("Furina", "Klee", "Sigewinne", "Nahida", "Hu_Tao")


def _resample_to_16k(wav: np.ndarray, sr: int = BIGVGAN_SR) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr != 16_000:
        g = math.gcd(sr, 16_000)
        x = resample_poly(x, 16_000 // g, sr // g).astype(np.float32)
    return np.clip(x, -0.999, 0.999)


def _kaldi_fbank_80(wav_16k: np.ndarray) -> np.ndarray:
    """Pure-NumPy Kaldi-compatible 80-bin log-mel filterbank for WeSpeaker CAM++ ONNX."""
    x = wav_16k.astype(np.float64) * 32768.0
    if len(x) < 400:
        x = np.pad(x, (0, 400 - len(x)))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    win_len, hop_len, n_fft = 400, 160, 512
    n_frames = max(1, 1 + (len(x) - win_len) // hop_len)
    idx = np.arange(win_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    povey = np.hanning(win_len) ** 0.85
    spec = np.abs(np.fft.rfft(frames * povey[None, :], n=n_fft)) ** 2

    def _hz2mel(f: float) -> float:
        return 1127.0 * math.log(1.0 + f / 700.0)

    mel_pts = np.linspace(_hz2mel(20.0), _hz2mel(8000.0), 82)
    hz_pts = 700.0 * (np.exp(mel_pts / 1127.0) - 1.0)
    bins = np.fft.rfftfreq(n_fft, d=1.0 / 16_000.0)
    fb = np.zeros((80, len(bins)), dtype=np.float64)
    for i in range(80):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        fb[i] = np.maximum(
            0.0,
            np.minimum((bins - lo) / max(mid - lo, 1e-6), (hi - bins) / max(hi - mid, 1e-6)),
        )
    fbank = np.log(np.maximum(spec @ fb.T, 1e-10))
    fbank = fbank - fbank.mean(axis=0, keepdims=True)
    return fbank.astype(np.float32)


def compute_acoustic_forensics(wav: np.ndarray, sr: int = BIGVGAN_SR) -> dict[str, float]:
    """Compute spectral flatness (2-10 kHz), HF/LF ratio (dB), and quiet-frame noise floor."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    n_fft, hop = 1024, 256
    if len(x) < n_fft:
        return {"flatness_2_10k": 0.25, "hf_lf_db": -20.0, "quiet_hf_db": -60.0}
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx]
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-9)

    win = np.hanning(n_fft)[None, :]
    pwr = np.abs(np.fft.rfft(frames * win, n=n_fft)) ** 2 + 1e-14
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    lf_mask = (freqs >= 100.0) & (freqs <= 2000.0)
    hf_mask = (freqs >= 2000.0) & (freqs <= min(10_000.0, sr * 0.45))

    p40 = float(np.percentile(rms_db, 40))
    active = rms_db >= p40
    pwr_act = pwr[active] if np.any(active) else pwr
    hf_act = pwr_act[:, hf_mask]
    geo = np.exp(np.mean(np.log(hf_act), axis=1))
    arith = np.mean(hf_act, axis=1)
    flatness = float(np.median(geo / np.maximum(arith, 1e-14)))

    lf_e = float(np.mean(pwr_act[:, lf_mask]))
    hf_e = float(np.mean(hf_act))
    hf_lf_db = 10.0 * math.log10(max(hf_e, 1e-14) / max(lf_e, 1e-14))

    p15 = float(np.percentile(rms_db, 15))
    quiet = rms_db <= p15 + 1e-6
    hf_frame_db = 10.0 * np.log10(np.mean(pwr[:, hf_mask], axis=1) + 1e-14)
    quiet_hf_db = float(np.median(hf_frame_db[quiet])) if np.any(quiet) else -80.0
    return {
        "flatness_2_10k": flatness,
        "hf_lf_db": hf_lf_db,
        "quiet_hf_db": quiet_hf_db,
    }


def _hf_mel_jitter(mel: Tensor) -> float:
    """Temporal jitter in upper 30 mel bins (~5-12 kHz): catches buzzy/metallic shimmer."""
    if mel.shape[-1] < 3:
        return 0.0
    hi = mel[70:, :].float()
    d2 = hi[:, 2:] - 2.0 * hi[:, 1:-1] + hi[:, :-2]
    return float(d2.abs().mean().item())


def _ctc_greedy_collapse(probs: Tensor) -> list[int]:
    ids = probs.argmax(dim=-1).tolist()
    out: list[int] = []
    prev = -1
    for tok in ids:
        if tok not in {prev, 0}:
            out.append(int(tok))
        prev = int(tok)
    return out


def _normalized_edit_distance(a: list[int], b: list[int]) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[m]) / float(max(n, m))


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or len(y) < 4:
        return 0.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if denom < 1e-8:
        return 0.0
    return float(np.clip(np.dot(xm, ym) / denom, -1.0, 1.0))


def _clamp01(val: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 0.0
    return max(0.0, min(1.0, (val - lo) / (hi - lo)))


class PerceptualVCEvaluator:
    """Lazy-loading perceptual & acoustic evaluator for cross-gender Japanese VC."""

    def __init__(
        self,
        *,
        content_model: str = DEFAULT_CONTENT_MODEL,
        use_pretrained: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        """Initialize optional DNSMOS (MIT), CAM++ ONNX (Apache-2.0), and HuBERT-CTC scorers."""
        self.content_model = content_model
        self.use_pretrained = use_pretrained
        self.device = torch.device(device)
        self._dnsmos: Any = None
        self._dnsmos_checked = False
        self._spk_sess: Any = None
        self._spk_checked = False
        self._content_ext: SpeechContentExtractor | None = None
        self._content_checked = False
        self._mel_ext = BigVGANMelSpectrogram().to(self.device)
        # Cache target speaker GT embeddings & HF/LF reference per speaker_id
        self._tgt_spk_emb: dict[int, np.ndarray] = {}
        self._tgt_hf_lf_db: dict[int, float] = {}

    def _ensure_dnsmos(self) -> Any:
        if self._dnsmos_checked:
            return self._dnsmos
        self._dnsmos_checked = True
        if not self.use_pretrained:
            return None
        try:
            self._dnsmos = importlib.import_module("speechmos.dnsmos")
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            logger.info("DNSMOS (speechmos) unavailable (%s); skipping MOS metrics.", exc)
            self._dnsmos = None
        return self._dnsmos

    def _ensure_speaker_encoder(self) -> Any:
        if self._spk_checked:
            return self._spk_sess
        self._spk_checked = True
        if not self.use_pretrained:
            return None
        try:
            ort = importlib.import_module("onnxruntime")
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(CAMPPLUS_REPO, CAMPPLUS_ONNX)
            self._spk_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            logger.info("Loaded Apache-2.0 CAM++ speaker verification ONNX for evaluation.")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.info("CAM++ ONNX speaker encoder unavailable (%s); skipping spk_sim.", exc)
            self._spk_sess = None
        return self._spk_sess

    def offload_to_cpu(self) -> None:
        """Move optional GPU eval encoders back to CPU between validations to save VRAM."""
        if self._content_ext is not None:
            self._content_ext.to("cpu")
            if self._content_ext._model is not None:
                self._content_ext._model.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _ensure_content_ctc(self) -> SpeechContentExtractor | None:
        if self._content_checked:
            if self._content_ext is not None:
                self._content_ext.to(self.device)
                if self._content_ext._model is not None:
                    self._content_ext._model.to(self.device)
            return self._content_ext
        self._content_checked = True
        if not self.use_pretrained:
            return None
        try:
            ext = SpeechContentExtractor(self.content_model, use_pretrained=True).to(self.device)
            ext.load(self.device)
            if ext.is_ctc:
                self._content_ext = ext
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.info("HuBERT-CTC eval scorer unavailable (%s); skipping CTC PER.", exc)
            self._content_ext = None
        return self._content_ext

    def score_dnsmos(self, wav: np.ndarray, sr: int = BIGVGAN_SR) -> dict[str, float] | None:
        """Score DNSMOS (ovrl, sig, bak, p808) on a 24 kHz waveform."""
        scorer = self._ensure_dnsmos()
        if scorer is None:
            return None
        w16 = _resample_to_16k(wav, sr)
        if len(w16) < 4000:
            return None
        try:
            res = scorer.run(w16, sr=16_000)
            return {
                "ovrl": float(res["ovrl_mos"]),
                "sig": float(res["sig_mos"]),
                "bak": float(res["bak_mos"]),
                "p808": float(res["p808_mos"]),
            }
        except (ValueError, RuntimeError) as exc:
            logger.debug("DNSMOS scoring skipped: %s", exc)
            return None

    def embed_speaker(self, wav: np.ndarray, sr: int = BIGVGAN_SR) -> np.ndarray | None:
        """Compute L2-normalized 512-d CAM++ speaker embedding."""
        sess = self._ensure_speaker_encoder()
        if sess is None:
            return None
        w16 = _resample_to_16k(wav, sr)
        feat = _kaldi_fbank_80(w16)[None, :, :]
        emb = sess.run(None, {sess.get_inputs()[0].name: feat})[0][0].astype(np.float32)
        return emb / (float(np.linalg.norm(emb)) + 1e-8)

    def _compute_target_references(
        self,
        val_ds: CachedMelFeatureDataset,
        vocoder: BigVGANv2Vocoder,
        target_ids: list[int],
        samples_dir: Path,
    ) -> None:
        """Cache target female GT speaker embeddings, spectral reference & GT reference wavs."""
        ref_dir = samples_dir / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for tid in target_ids:
            if tid in self._tgt_hf_lf_db:
                continue
            cand_idxs = [i for i, it in enumerate(val_ds.items) if int(it["speaker_id"]) == tid]
            if not cand_idxs:
                continue
            embs: list[np.ndarray] = []
            hf_lfs: list[float] = []
            tgt_name = str(val_ds.speakers[tid]["name"])
            for k, idx in enumerate(cand_idxs[:4]):
                item = val_ds[idx]
                vf = int(item["valid_frames"])
                wav_gt = vocoder(item["mel"][:, :vf].unsqueeze(0).to(self.device))[0].cpu().numpy()
                if k == 0:
                    sf.write(ref_dir / f"tgt_{tgt_name}.wav", wav_gt, BIGVGAN_SR)
                ac = compute_acoustic_forensics(wav_gt, BIGVGAN_SR)
                hf_lfs.append(ac["hf_lf_db"])
                emb = self.embed_speaker(wav_gt, BIGVGAN_SR)
                if emb is not None:
                    embs.append(emb)
            self._tgt_hf_lf_db[tid] = float(np.mean(hf_lfs)) if hf_lfs else -30.0
            if embs:
                mean_e = np.mean(np.stack(embs, axis=0), axis=0)
                self._tgt_spk_emb[tid] = mean_e / (float(np.linalg.norm(mean_e)) + 1e-8)

    def _select_eval_pairs(
        self,
        val_ds: CachedMelFeatureDataset,
        unseen_ds: CachedMelFeatureDataset | None,
        max_pairs: int,
    ) -> tuple[CachedMelFeatureDataset, list[tuple[int, int]]]:
        """Select diverse (source_idx, target_spk_id) pairs prioritizing unseen deep males."""
        # Pick up to 4 diverse cute anime target females
        fem_ids = list(val_ds.female_speaker_ids)
        if not fem_ids:
            return val_ds, []
        name_to_id = {str(val_ds.speakers[sid]["name"]): sid for sid in fem_ids}
        chosen_targets: list[int] = [
            name_to_id[n] for n in PREFERRED_EVAL_TARGETS if n in name_to_id
        ]
        for sid in fem_ids:
            if sid not in chosen_targets:
                chosen_targets.append(sid)
            if len(chosen_targets) >= 4:
                break
        chosen_targets = chosen_targets[:4]

        # Prefer strictly unseen held-out deep males when available!
        if unseen_ds is not None and len(unseen_ds) > 0:
            src_ds = unseen_ds
            # Pick 1 clip per unique unseen male speaker first, then round-robin
            by_spk: dict[int, list[int]] = {}
            for i, it in enumerate(src_ds.items):
                by_spk.setdefault(int(it["speaker_id"]), []).append(i)
            src_indices = [idxs[0] for idxs in by_spk.values()]
        else:
            src_ds = val_ds
            male_by_spk: dict[int, list[int]] = {}
            for i, it in enumerate(src_ds.items):
                if not it["is_female"]:
                    male_by_spk.setdefault(int(it["speaker_id"]), []).append(i)
            src_indices = [idxs[0] for idxs in male_by_spk.values()] or [0]

        pairs: list[tuple[int, int]] = []
        for s_i, src_idx in enumerate(src_indices):
            for t_i, tid in enumerate(chosen_targets):
                if len(pairs) >= max_pairs:
                    break
                # Spread across distinct (src, target) combinations
                if len(src_indices) >= 2 and len(chosen_targets) >= 4 and (s_i + t_i) % 2 != 0:
                    continue
                pairs.append((src_idx, tid))
        if not pairs:
            pairs = [(src_indices[0], chosen_targets[0])]
        return src_ds, pairs[:max_pairs]

    @torch.no_grad()
    def evaluate(
        self,
        *,
        model: ImprovedMeanFlowVC,
        val_ds: CachedMelFeatureDataset,
        unseen_ds: CachedMelFeatureDataset | None,
        vocoder: BigVGANv2Vocoder,
        cfg: TrainConfig,
        out_dir: Path,
        step: int,
        exp_logger: ExperimentLogger | None = None,
        swiftf0: SwiftF0Extractor | None = None,
    ) -> dict[str, float]:
        """Run full same-speaker + unseen cross-gender VC evaluation and write audio gallery."""
        model.eval()
        device = self.device

        # 1) Same-speaker reconstruction mel L1 reference (4-step & 1-step)
        mel_l1_4: list[float] = []
        mel_l1_1: list[float] = []
        n_recon = min(16, len(val_ds))
        for i in range(n_recon):
            item = val_ds[i]
            vf = int(item["valid_frames"])
            mel_gt = item["mel"].unsqueeze(0).to(device)
            content = item["content"].unsqueeze(0).to(device)
            f0 = item["f0"].unsqueeze(0).to(device)
            uv = item["uv"].unsqueeze(0).to(device)
            rms = item["rms"].unsqueeze(0).to(device)
            hnr = item["hnr"].unsqueeze(0).to(device)
            flux = item["flux"].unsqueeze(0).to(device)
            spk = item["speaker_id"].unsqueeze(0).to(device)

            pred_4 = model.sample_mel(
                content=content,
                target_f0=f0,
                uv=uv,
                rms=rms,
                hnr=hnr,
                flux=flux,
                speaker_id=spk,
                steps=cfg.val_steps,
                ode_solver=cfg.val_ode_solver,
                cfg_scale=1.0,
                seed=42,
            )
            pred_1 = model.sample_mel(
                content=content,
                target_f0=f0,
                uv=uv,
                rms=rms,
                hnr=hnr,
                flux=flux,
                speaker_id=spk,
                steps=1,
                ode_solver="euler",
                cfg_scale=1.0,
                seed=42,
            )
            mel_l1_4.append(float(torch.abs(pred_4[..., :vf] - mel_gt[..., :vf]).mean().item()))
            mel_l1_1.append(float(torch.abs(pred_1[..., :vf] - mel_gt[..., :vf]).mean().item()))

        metrics: dict[str, float] = {
            "val/mel_l1_4step": float(np.mean(mel_l1_4)) if mel_l1_4 else 0.0,
            "val/mel_l1_1step": float(np.mean(mel_l1_1)) if mel_l1_1 else 0.0,
        }

        # 2) Unseen Cross-Gender M -> F VC Suite
        src_ds, pairs = self._select_eval_pairs(val_ds, unseen_ds, max_pairs=cfg.eval_max_pairs)
        samples_dir = out_dir / "samples"
        step_dir = samples_dir / f"step_{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        ref_dir = samples_dir / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)

        unique_targets = sorted({tid for _, tid in pairs})
        self._compute_target_references(val_ds, vocoder, unique_targets, samples_dir)

        accum: dict[str, list[float]] = {
            "dnsmos_ovr": [],
            "dnsmos_sig": [],
            "dnsmos_bak": [],
            "dnsmos_p808": [],
            "flatness_2_10k": [],
            "hf_lf_err_db": [],
            "quiet_hf_db": [],
            "hf_mel_jitter": [],
            "spk_sim_target": [],
            "spk_sim_source": [],
            "anti_manliness_margin": [],
            "ctc_cos": [],
            "ctc_per": [],
            "f0_corr": [],
            "f0_rmse_st": [],
            "voiced_f1": [],
            "f0_conf": [],
            "rms_corr": [],
            "f0_med_hz": [],
            "step1_dnsmos_bak": [],
            "step1_flatness_2_10k": [],
            "step1_f0_corr": [],
        }
        gallery_rows: list[dict[str, Any]] = []
        ctc_ext = self._ensure_content_ctc()
        src_cache: dict[int, dict[str, Any]] = {}

        for pair_idx, (src_idx, tgt_id) in enumerate(pairs):
            if src_idx not in src_cache:
                src_item = src_ds[src_idx]
                vf = int(src_item["valid_frames"])
                src_mel = src_item["mel"].unsqueeze(0).to(device)
                src_wav_t = vocoder(src_mel[..., :vf])[0]
                src_wav_np = src_wav_t.cpu().numpy()
                src_name = str(src_item["speaker"])
                src_ref_path = ref_dir / f"src_{src_name}_{src_idx:03d}.wav"
                if not src_ref_path.exists():
                    sf.write(src_ref_path, src_wav_np, BIGVGAN_SR)
                    if exp_logger is not None and pair_idx < 2:
                        exp_logger.log_audio(f"val_src/{src_name}", src_wav_t, BIGVGAN_SR, step)
                src_cache[src_idx] = {
                    "item": src_item,
                    "vf": vf,
                    "name": src_name,
                    "wav_np": src_wav_np,
                    "ref_rel": f"references/{src_ref_path.name}",
                    "spk_emb": self.embed_speaker(src_wav_np, BIGVGAN_SR),
                    "ctc_probs": (
                        ctc_ext.extract_ctc_probs(src_wav_t.to(device))
                        if ctc_ext is not None
                        else None
                    ),
                }

            sc = src_cache[src_idx]
            src_item = sc["item"]
            vf = int(sc["vf"])
            src_name = str(sc["name"])
            tgt_meta = val_ds.speakers[tgt_id]
            tgt_name = str(tgt_meta["name"])

            src_content = src_item["content"].unsqueeze(0).to(device)
            src_f0 = src_item["f0"].unsqueeze(0).to(device)
            src_uv = src_item["uv"].unsqueeze(0).to(device)
            src_rms = src_item["rms"].unsqueeze(0).to(device)
            src_hnr = src_item["hnr"].unsqueeze(0).to(device)
            src_flux = src_item["flux"].unsqueeze(0).to(device)

            mapped_f0, _ = map_pitch_to_target(
                f0=src_f0,
                uv=src_uv,
                src_log_mean=src_item["f0_log_mean"].unsqueeze(0).to(device),
                src_log_std=src_item["f0_log_std"].unsqueeze(0).to(device),
                tgt_log_mean=torch.tensor([float(tgt_meta["f0_log_mean"])], device=device),
                tgt_log_std=torch.tensor([float(tgt_meta["f0_log_std"])], device=device),
            )
            tgt_bank = val_ds.speaker_banks.get(tgt_id)
            ret_content = (
                knn_replace_content(src_content, tgt_bank, index_rate=cfg.val_index_rate)
                if tgt_bank is not None
                else src_content
            )
            tgt_spk = torch.tensor([tgt_id], dtype=torch.long, device=device)

            # 4-step studio generation
            mel_4 = model.sample_mel(
                content=ret_content,
                target_f0=mapped_f0,
                uv=src_uv,
                rms=src_rms,
                hnr=src_hnr,
                flux=src_flux,
                speaker_id=tgt_spk,
                steps=cfg.val_steps,
                ode_solver=cfg.val_ode_solver,
                cfg_scale=cfg.val_cfg_scale,
                pitch_adherence=cfg.val_pitch_adherence,
                breathiness_adherence=cfg.val_breathiness_adherence,
                cfg_zero_star=True,
                seed=42,
            )
            wav_4_t = vocoder(mel_4[..., :vf])[0]
            wav_4_np = wav_4_t.cpu().numpy()

            # 1-step realtime generation
            mel_1 = model.sample_mel(
                content=ret_content,
                target_f0=mapped_f0,
                uv=src_uv,
                rms=src_rms,
                hnr=src_hnr,
                flux=src_flux,
                speaker_id=tgt_spk,
                steps=1,
                ode_solver="euler",
                cfg_scale=cfg.val_cfg_scale,
                pitch_adherence=cfg.val_pitch_adherence,
                breathiness_adherence=cfg.val_breathiness_adherence,
                cfg_zero_star=True,
                seed=42,
            )
            wav_1_t = vocoder(mel_1[..., :vf])[0]
            wav_1_np = wav_1_t.cpu().numpy()

            f4_name = f"4step_{src_name}_to_{tgt_name}.wav"
            f1_name = f"1step_{src_name}_to_{tgt_name}.wav"
            sf.write(step_dir / f4_name, wav_4_np, BIGVGAN_SR)
            sf.write(step_dir / f1_name, wav_1_np, BIGVGAN_SR)

            if exp_logger is not None and pair_idx < 4:
                exp_logger.log_audio(
                    f"val_vc_4step/{src_name}_to_{tgt_name}", wav_4_t, BIGVGAN_SR, step
                )
                exp_logger.log_audio(
                    f"val_vc_1step/{src_name}_to_{tgt_name}", wav_1_t, BIGVGAN_SR, step
                )

            # --- Acoustic forensics ---
            ac4 = compute_acoustic_forensics(wav_4_np, BIGVGAN_SR)
            ac1 = compute_acoustic_forensics(wav_1_np, BIGVGAN_SR)
            tgt_hf_lf = self._tgt_hf_lf_db.get(tgt_id, -30.0)
            hf_err = abs(ac4["hf_lf_db"] - tgt_hf_lf)
            accum["flatness_2_10k"].append(ac4["flatness_2_10k"])
            accum["hf_lf_err_db"].append(hf_err)
            accum["quiet_hf_db"].append(ac4["quiet_hf_db"])
            accum["hf_mel_jitter"].append(_hf_mel_jitter(mel_4[0, :, :vf]))
            accum["step1_flatness_2_10k"].append(ac1["flatness_2_10k"])

            # --- Perceptual DNSMOS ---
            mos4 = self.score_dnsmos(wav_4_np, BIGVGAN_SR)
            mos1 = self.score_dnsmos(wav_1_np, BIGVGAN_SR)
            if mos4 is not None:
                accum["dnsmos_ovr"].append(mos4["ovrl"])
                accum["dnsmos_sig"].append(mos4["sig"])
                accum["dnsmos_bak"].append(mos4["bak"])
                accum["dnsmos_p808"].append(mos4["p808"])
            if mos1 is not None:
                accum["step1_dnsmos_bak"].append(mos1["bak"])

            # --- Speaker Similarity & Anti-Manliness Margin ---
            emb4 = self.embed_speaker(wav_4_np, BIGVGAN_SR)
            sim_t: float | None = None
            sim_s: float | None = None
            if emb4 is not None and tgt_id in self._tgt_spk_emb:
                sim_t = float(np.dot(emb4, self._tgt_spk_emb[tgt_id]))
                accum["spk_sim_target"].append(sim_t)
                if sc["spk_emb"] is not None:
                    sim_s = float(np.dot(emb4, sc["spk_emb"]))
                    accum["spk_sim_source"].append(sim_s)
                    accum["anti_manliness_margin"].append(sim_t - sim_s)

            # --- Japanese CTC Phoneme Intelligibility ---
            ctc_per_val: float | None = None
            if ctc_ext is not None and sc["ctc_probs"] is not None:
                out_probs = ctc_ext.extract_ctc_probs(wav_4_t.to(device))
                if out_probs is not None:
                    p_src = sc["ctc_probs"]
                    t_min = min(p_src.shape[0], out_probs.shape[0])
                    if t_min >= 4:
                        # Exclude CTC blank token (idx 0) on active phoneme frames so silence
                        # doesn't inflate cosine similarity!
                        p_s_nb = p_src[:t_min, 1:]
                        p_o_nb = out_probs[:t_min, 1:]
                        active_ph = p_src[:t_min, 0] < 0.85
                        if active_ph.sum() >= 3:
                            p_s_nb = p_s_nb[active_ph]
                            p_o_nb = p_o_nb[active_ph]
                        cos_v = float(F.cosine_similarity(p_s_nb, p_o_nb, dim=-1).mean().item())
                        accum["ctc_cos"].append(cos_v)
                    ctc_per_val = _normalized_edit_distance(
                        _ctc_greedy_collapse(p_src), _ctc_greedy_collapse(out_probs)
                    )
                    accum["ctc_per"].append(ctc_per_val)

            # --- Pitch & Expression Fidelity (SwiftF0 + RMS) ---
            f0_corr_val: float | None = None
            if swiftf0 is not None and swiftf0.available:
                f0_out4, uv_out4 = swiftf0.extract(
                    wav_4_t.unsqueeze(0), sample_rate=BIGVGAN_SR, target_frames=vf
                )
                ref_f0 = mapped_f0[0, 0, :vf].cpu().numpy()
                ref_uv = src_uv[0, 0, :vf].cpu().numpy() >= 0.45
                out_f0 = f0_out4[0, 0].cpu().numpy()
                out_uv = uv_out4[0, 0].cpu().numpy() >= 0.5
                tp = float(np.sum(ref_uv & out_uv))
                denom_f1 = float(np.sum(ref_uv) + np.sum(out_uv))
                accum["voiced_f1"].append((2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0)
                if np.any(out_uv):
                    accum["f0_conf"].append(float(uv_out4[0, 0].cpu().numpy()[out_uv].mean()))
                    accum["f0_med_hz"].append(float(np.median(out_f0[out_uv])))
                both = ref_uv & out_uv & (ref_f0 > 1.0) & (out_f0 > 1.0)
                if np.sum(both) >= 6:
                    lr = np.log(ref_f0[both])
                    lo = np.log(out_f0[both])
                    f0_corr_val = _pearson_corr(lr, lo)
                    rmse_st = float(np.sqrt(np.mean(((lo - lr) * 12.0 / math.log(2.0)) ** 2)))
                    accum["f0_corr"].append(f0_corr_val)
                    accum["f0_rmse_st"].append(rmse_st)

                # 1-step F0 correlation
                f0_out1, uv_out1 = swiftf0.extract(
                    wav_1_t.unsqueeze(0), sample_rate=BIGVGAN_SR, target_frames=vf
                )
                o1_f0 = f0_out1[0, 0].cpu().numpy()
                o1_uv = uv_out1[0, 0].cpu().numpy() >= 0.5
                b1 = ref_uv & o1_uv & (ref_f0 > 1.0) & (o1_f0 > 1.0)
                if np.sum(b1) >= 6:
                    accum["step1_f0_corr"].append(
                        _pearson_corr(np.log(ref_f0[b1]), np.log(o1_f0[b1]))
                    )

            # RMS dynamics correlation
            win_len = BIGVGAN_HOP * 4
            if len(wav_4_np) >= win_len and len(sc["wav_np"]) >= win_len:
                n_r = min(len(wav_4_np), len(sc["wav_np"])) // BIGVGAN_HOP
                if n_r >= 6:
                    w_s = sc["wav_np"][: n_r * BIGVGAN_HOP].reshape(n_r, BIGVGAN_HOP)
                    w_o = wav_4_np[: n_r * BIGVGAN_HOP].reshape(n_r, BIGVGAN_HOP)
                    r_s = np.log(np.sqrt(np.mean(w_s**2, axis=1) + 1e-8))
                    r_o = np.log(np.sqrt(np.mean(w_o**2, axis=1) + 1e-8))
                    accum["rms_corr"].append(_pearson_corr(r_s, r_o))

            gallery_rows.append({
                "src": src_name,
                "tgt": tgt_name,
                "src_wav": sc["ref_rel"],
                "tgt_wav": f"references/tgt_{tgt_name}.wav",
                "wav_4step": f"step_{step:06d}/{f4_name}",
                "wav_1step": f"step_{step:06d}/{f1_name}",
                "bak_mos": round(mos4["bak"], 2) if mos4 else None,
                "ovr_mos": round(mos4["ovrl"], 2) if mos4 else None,
                "flatness": round(ac4["flatness_2_10k"], 4),
                "spk_tgt": round(sim_t, 3) if sim_t is not None else None,
                "spk_src": round(sim_s, 3) if sim_s is not None else None,
                "ctc_per": round(ctc_per_val, 3) if ctc_per_val is not None else None,
                "f0_corr": round(f0_corr_val, 3) if f0_corr_val is not None else None,
            })

        for key, vals in accum.items():
            if vals:
                metrics[f"val/vc_{key}"] = float(np.mean(vals))

        # 3) Composite perceptually aligned val/vc_score (0..100, higher = better!)
        metrics["val/vc_score"] = self._compute_composite_score(metrics)

        if exp_logger is not None:
            exp_logger.log_scalars(metrics, step)

        # Persist eval_history.jsonl & standalone HTML audio gallery
        self._append_history_and_gallery(
            out_dir=out_dir,
            step=step,
            metrics=metrics,
            rows=gallery_rows,
        )
        return metrics

    @staticmethod
    def _compute_composite_score(m: dict[str, float]) -> float:
        """Combine noise cleanliness, anti-manliness, intelligibility & expression into 0..100."""
        score = 0.0
        weight_sum = 0.0

        # A) Noise & spectral cleanliness (35 pts)
        if "val/vc_dnsmos_bak" in m and "val/vc_dnsmos_ovr" in m:
            score += 15.0 * _clamp01(m["val/vc_dnsmos_bak"], 2.0, 4.1)
            score += 10.0 * _clamp01(m["val/vc_dnsmos_ovr"], 1.8, 3.5)
            score += 5.0 * _clamp01(0.18 - m.get("val/vc_flatness_2_10k", 0.12), 0.0, 0.15)
            score += 5.0 * _clamp01(16.0 - m.get("val/vc_hf_lf_err_db", 8.0), 0.0, 16.0)
            weight_sum += 35.0
        elif "val/vc_flatness_2_10k" in m:
            score += 20.0 * _clamp01(0.18 - m["val/vc_flatness_2_10k"], 0.0, 0.15)
            score += 15.0 * _clamp01(16.0 - m.get("val/vc_hf_lf_err_db", 8.0), 0.0, 16.0)
            weight_sum += 35.0

        # B) Anti-manliness & target female identity (25 pts)
        if "val/vc_spk_sim_target" in m:
            score += 15.0 * _clamp01(m["val/vc_spk_sim_target"], 0.10, 0.65)
            margin = m.get("val/vc_anti_manliness_margin", 0.0)
            score += 10.0 * _clamp01(margin, -0.10, 0.45)
            weight_sum += 25.0

        # C) Japanese intelligibility (20 pts)
        if "val/vc_ctc_cos" in m and "val/vc_ctc_per" in m:
            score += 12.0 * _clamp01(m["val/vc_ctc_cos"], 0.25, 0.90)
            score += 8.0 * _clamp01(1.0 - m["val/vc_ctc_per"], 0.20, 0.95)
            weight_sum += 20.0

        # D) Musical expression & pitch fidelity (20 pts)
        if "val/vc_f0_corr" in m:
            score += 8.0 * _clamp01(m["val/vc_f0_corr"], 0.20, 0.95)
            score += 4.0 * _clamp01(6.0 - m.get("val/vc_f0_rmse_st", 3.0), 0.0, 5.5)
            score += 4.0 * _clamp01(m.get("val/vc_f0_conf", 0.6), 0.40, 0.92)
            weight_sum += 16.0
        if "val/vc_rms_corr" in m:
            score += 4.0 * _clamp01(m["val/vc_rms_corr"], 0.30, 0.95)
            weight_sum += 4.0

        # Fallback if running ultra-minimal offline unit test
        if weight_sum < 1e-6:
            return round(100.0 * _clamp01(2.0 - m.get("val/mel_l1_4step", 1.0), 0.0, 2.0), 2)
        return round(100.0 * (score / weight_sum), 2)

    @staticmethod
    def _append_history_and_gallery(
        *,
        out_dir: Path,
        step: int,
        metrics: dict[str, float],
        rows: list[dict[str, Any]],
    ) -> None:
        hist_path = out_dir / "eval_history.jsonl"
        entry = {"step": step, "metrics": metrics, "samples": rows}
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

        # Rebuild standalone samples/index.html showing latest checkpoints cleanly
        history: list[dict[str, Any]] = []
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    history.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        parts = [
            "<!doctype html><html><head><meta charset='utf-8'>",
            "<title>voicepaw2 Evaluation Gallery</title>",
            (
                "<style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:24px auto;"
                "padding:0 16px;background:#0f1117;color:#e6edf3}h1,h2{color:#fff}"
                "table{width:100%;border-collapse:collapse;margin:12px 0 28px}"
                "th,td{border:1px solid #30363d;padding:8px;text-align:left;font-size:13px}"
                "th{background:#161b22}audio{width:210px;height:32px}"
                ".badge{display:inline-block;padding:2px 8px;border-radius:10px;background:#1f6feb;"
                "color:#fff;font-weight:600;margin-right:6px;font-size:12px}</style></head><body>"
            ),
            f"<h1>voicepaw2 Audio Evaluation Gallery ({html.escape(out_dir.name)})</h1>",
        ]
        for rec in reversed(history[-12:]):
            st = int(rec["step"])
            m = rec["metrics"]
            badges = [
                f"<span class='badge'>vc_score={m.get('val/vc_score', 0):.1f}</span>",
                f"<span class='badge'>mel_4={m.get('val/mel_l1_4step', 0):.3f}</span>",
            ]
            if "val/vc_dnsmos_bak" in m:
                badges.append(
                    f"<span class='badge'>bak_mos={m['val/vc_dnsmos_bak']:.2f}</span>"
                    f"<span class='badge'>ovr_mos={m.get('val/vc_dnsmos_ovr', 0):.2f}</span>"
                )
            if "val/vc_anti_manliness_margin" in m:
                badges.append(
                    f"<span class='badge'>anti_male={m['val/vc_anti_manliness_margin']:+.3f}</span>"
                )
            if "val/vc_ctc_per" in m:
                badges.append(f"<span class='badge'>ctc_per={m['val/vc_ctc_per']:.3f}</span>")
            if "val/vc_f0_corr" in m:
                badges.append(f"<span class='badge'>f0_corr={m['val/vc_f0_corr']:.3f}</span>")
            parts.extend((
                f"<h2>Step {st}</h2><div>{''.join(badges)}</div>",
                (
                    "<table><tr><th>Pair</th><th>Source Male GT</th><th>Target Female GT</th>"
                    "<th>4-Step Studio</th><th>1-Step Realtime</th><th>Metrics</th></tr>"
                ),
            ))
            for row in rec.get("samples", []):
                stat_bits = [f"flat={row['flatness']}"]
                if row.get("bak_mos") is not None:
                    stat_bits.append(f"bak={row['bak_mos']}")
                if row.get("spk_tgt") is not None:
                    stat_bits.append(f"simT={row['spk_tgt']}")
                if row.get("spk_src") is not None:
                    stat_bits.append(f"simS={row['spk_src']}")
                if row.get("f0_corr") is not None:
                    stat_bits.append(f"f0r={row['f0_corr']}")
                src_lbl = html.escape(str(row["src"]))
                tgt_lbl = html.escape(str(row["tgt"]))
                s_wav = html.escape(str(row["src_wav"]))
                t_wav = html.escape(str(row["tgt_wav"]))
                w4 = html.escape(str(row["wav_4step"]))
                w1 = html.escape(str(row["wav_1step"]))
                parts.append(
                    f"<tr><td><b>{src_lbl} -> {tgt_lbl}</b></td>"
                    f"<td><audio controls preload='none' src='{s_wav}'></audio></td>"
                    f"<td><audio controls preload='none' src='{t_wav}'></audio></td>"
                    f"<td><audio controls preload='none' src='{w4}'></audio></td>"
                    f"<td><audio controls preload='none' src='{w1}'></audio></td>"
                    f"<td>{', '.join(stat_bits)}</td></tr>"
                )
            parts.append("</table>")
        parts.append("</body></html>")
        (out_dir / "samples" / "index.html").write_text("\n".join(parts), encoding="utf-8")
