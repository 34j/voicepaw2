"""Unified permissive content encoder adapter shared by Phase 2 & Phase 3/4.

Every candidate returns float32 features of shape ``(T_native, D)`` plus native frame rate.
Supports all 20 permissive + calibration encoders with clean GPU memory management.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from .common import SR, free_gpu, resample_audio, retry_hf

logger = logging.getLogger("vast_bench.encoders")


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    family: str
    license: str
    permissive: bool
    streaming_native: bool
    native_hz: float
    repo_id: str
    tap: str = "last"
    note: str = ""


ENCODER_SPECS: dict[str, EncoderSpec] = {
    "beatrice_v4_ctc_probs": EncoderSpec(
        "beatrice_v4_ctc_probs", "beatrice_hubert", "Apache-2.0", True, False, 50.0,
        "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4", "ctc_probs", "48-d softmax JA phoneme probs",
    ),
    "beatrice_v4_ctc_logits": EncoderSpec(
        "beatrice_v4_ctc_logits", "beatrice_hubert", "Apache-2.0", True, False, 50.0,
        "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4", "ctc_logprobs", "48-d log-softmax JA phoneme logits",
    ),
    "beatrice_v4_last": EncoderSpec(
        "beatrice_v4_last", "beatrice_hubert", "Apache-2.0", True, False, 50.0,
        "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4", "last", "768-d last hidden state",
    ),
    "beatrice_v4_mid": EncoderSpec(
        "beatrice_v4_mid", "beatrice_hubert", "Apache-2.0", True, False, 50.0,
        "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4", "mid", "768-d layer-6 hidden state",
    ),
    "beatrice_v4_last_ctc": EncoderSpec(
        "beatrice_v4_last_ctc", "beatrice_hubert", "Apache-2.0", True, False, 50.0,
        "prj-beatrice/japanese-hubert-base-phoneme-ctc-v4", "last_ctc", "816-d current voicepaw2 default",
    ),
    "beatrice_v5_last": EncoderSpec(
        "beatrice_v5_last", "beatrice_hubert_v5", "Apache-2.0*", True, False, 50.0,
        "prj-beatrice/japanese-hubert-base-phoneme-ctc-v5", "last", "768-d Beatrice v5 last layer",
    ),
    "beatrice_v5_ctc_logits": EncoderSpec(
        "beatrice_v5_ctc_logits", "beatrice_hubert_v5", "Apache-2.0*", True, False, 50.0,
        "prj-beatrice/japanese-hubert-base-phoneme-ctc-v5", "ctc_logprobs", "48-d Beatrice v5 log-probs",
    ),
    "kotoba_whisper_v2_last": EncoderSpec(
        "kotoba_whisper_v2_last", "whisper", "Apache-2.0", True, False, 50.0,
        "kotoba-tech/kotoba-whisper-v2.0", "last", "1280-d JA-distilled Whisper-v3 encoder last",
    ),
    "kotoba_whisper_v2_mid": EncoderSpec(
        "kotoba_whisper_v2_mid", "whisper", "Apache-2.0", True, False, 50.0,
        "kotoba-tech/kotoba-whisper-v2.0", "mid", "1280-d JA-distilled Whisper-v3 encoder L16",
    ),
    "whisper_small_last": EncoderSpec(
        "whisper_small_last", "whisper", "Apache-2.0", True, False, 50.0,
        "openai/whisper-small", "last", "768-d Seed-VC v1 offline encoder last",
    ),
    "whisper_small_mid": EncoderSpec(
        "whisper_small_mid", "whisper", "Apache-2.0", True, False, 50.0,
        "openai/whisper-small", "mid", "768-d Seed-VC v1 offline encoder L6",
    ),
    "reazonspeech_k2_zipformer": EncoderSpec(
        "reazonspeech_k2_zipformer", "reazon_zipformer", "Apache-2.0", True, False, 25.0,
        "reazon-research/reazonspeech-k2-v2", "onnx", "512-d 35k-hr JA Zipformer ONNX",
    ),
    "omniasr_ctc_300m_last": EncoderSpec(
        "omniasr_ctc_300m_last", "omniasr", "Apache-2.0", True, False, 50.0,
        "hf-audio/omniasr-ctc-300m-v2", "last", "1024-d Meta OmniASR-CTC 300M v2",
    ),
    "moonshine_stream_small": EncoderSpec(
        "moonshine_stream_small", "moonshine", "MIT", True, True, 50.0,
        "moonshine-ai/moonshine-streaming-small", "last", "620-d MIT natively streaming ASR",
    ),
    "moonshine_stream_medium": EncoderSpec(
        "moonshine_stream_medium", "moonshine", "MIT", True, True, 50.0,
        "moonshine-ai/moonshine-streaming-medium", "last", "768-d MIT natively streaming ASR",
    ),
    "cosyvoice2_s3tok_v2": EncoderSpec(
        "cosyvoice2_s3tok_v2", "cosyvoice_s3", "Apache-2.0", True, False, 25.0,
        "FunAudioLLM/CosyVoice2-0.5B", "speech_tokenizer_v2.onnx", "25Hz FSQ semantic tokens (3^8 coords + sin/cos)",
    ),
    "cosyvoice3_s3tok_v3": EncoderSpec(
        "cosyvoice3_s3tok_v3", "cosyvoice_s3", "Apache-2.0", True, False, 25.0,
        "FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "speech_tokenizer_v3.onnx", "25Hz CosyVoice3 FSQ semantic tokens",
    ),
    "kyutai_mimi": EncoderSpec(
        "kyutai_mimi", "mimi", "CC-BY-4.0", True, True, 12.5,
        "kyutai/mimi", "semantic", "512-d 12.5Hz true causal streaming codec encoder",
    ),
    "w2v_bert_2_mid": EncoderSpec(
        "w2v_bert_2_mid", "w2vbert", "MIT", True, False, 50.0,
        "facebook/w2v-bert-2.0", "mid", "1024-d 600M multilingual SSL L12",
    ),
    "hubert_xlarge_ll60k_mid": EncoderSpec(
        "hubert_xlarge_ll60k_mid", "hubert_ssl", "Apache-2.0", True, False, 50.0,
        "facebook/hubert-xlarge-ll60k", "mid", "1280-d 964M largest HuBERT-XLarge L24",
    ),
    "hubert_xlarge_ll60k_last": EncoderSpec(
        "hubert_xlarge_ll60k_last", "hubert_ssl", "Apache-2.0", True, False, 50.0,
        "facebook/hubert-xlarge-ll60k", "last", "1280-d 964M largest HuBERT-XLarge last",
    ),
    "hubert_large_ll60k_mid": EncoderSpec(
        "hubert_large_ll60k_mid", "hubert_ssl", "Apache-2.0", True, False, 50.0,
        "facebook/hubert-large-ll60k", "mid", "1024-d 316M HuBERT-Large L12",
    ),
    "omniasr_ctc_1b_last": EncoderSpec(
        "omniasr_ctc_1b_last", "omniasr", "Apache-2.0", True, False, 50.0,
        "hf-audio/omniasr-ctc-1b-v2", "last", "1280-d 1B Meta OmniASR-CTC v2",
    ),
    # Non-permissive calibration yardsticks ONLY
    "yardstick_contentvec": EncoderSpec(
        "yardstick_contentvec", "contentvec", "CC-BY-SA-3.0 (yardstick)", False, False, 50.0,
        "lengyue233/content-vec-best", "last", "768-d RVC/so-vits-svc calibration yardstick",
    ),
    "yardstick_wavlm": EncoderSpec(
        "yardstick_wavlm", "wavlm", "MS/CC-BY-SA (yardstick)", False, False, 50.0,
        "microsoft/wavlm-base-plus", "mid", "768-d WavLM-Base+ L6 calibration yardstick",
    ),
}


def _kaldi_fbank_80_reazon(wav_16k: np.ndarray) -> np.ndarray:
    """Kaldi-style 80-bin log-mel fbank (16 kHz, 25ms win, 10ms hop) for ReazonSpeech k2 ONNX."""
    x = np.asarray(wav_16k, dtype=np.float64).reshape(-1)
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

    mel_pts = np.linspace(_hz2mel(20.0), _hz2mel(7600.0), 82)
    hz_pts = 700.0 * (np.exp(mel_pts / 1127.0) - 1.0)
    bins = np.fft.rfftfreq(n_fft, d=1.0 / 16_000.0)
    fb = np.zeros((80, len(bins)), dtype=np.float64)
    for i in range(80):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        fb[i] = np.maximum(
            0.0,
            np.minimum((bins - lo) / max(mid - lo, 1e-6), (hi - bins) / max(hi - mid, 1e-6)),
        )
    return np.log(np.maximum(spec @ fb.T, 1e-10)).astype(np.float32)


def _whisper_mel_128(wav_16k: np.ndarray) -> np.ndarray:
    """Whisper-v3 128-bin log-mel spectrogram (16 kHz, n_fft=400, hop=160) for CosyVoice S3."""
    x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if len(x) < 400:
        x = np.pad(x, (0, 400 - len(x)))
    mel = librosa.feature.melspectrogram(
        y=x, sr=16_000, n_fft=400, hop_length=160, win_length=400,
        n_mels=128, fmin=0.0, fmax=8000.0, htk=False, norm="slaney", power=2.0,
    )
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)  # (128, T)


def _fsq_indices_to_features(indices: np.ndarray, levels: int = 3, dim: int = 8) -> np.ndarray:
    """Convert CosyVoice FSQ token IDs (0..6560) into exact base-3 FSQ coords + 1-hot per axis (24-d)."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    coords = np.zeros((len(idx), dim), dtype=np.float32)
    onehots = np.zeros((len(idx), dim * levels), dtype=np.float32)
    rem = np.clip(idx, 0, (levels**dim) - 1)
    for d in range(dim):
        digit = rem % levels
        rem = rem // levels
        coords[:, d] = (digit.astype(np.float32) - 1.0)  # {-1, 0, +1}
        onehots[np.arange(len(idx)), d * levels + digit] = 1.0
    return np.concatenate([coords, onehots], axis=-1).astype(np.float32)  # (T, 32)


class UnifiedEncoderAdapter:
    """Loads any encoder from ``ENCODER_SPECS`` and exposes ``extract(wav_24k) -> (T, D)``."""

    def __init__(self, name: str, device: str | torch.device = "cuda") -> None:
        if name not in ENCODER_SPECS:
            raise ValueError(f"Unknown encoder '{name}'. Available: {list(ENCODER_SPECS)}")
        self.spec = ENCODER_SPECS[name]
        self.name = name
        self.device = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._model: Any = None
        self._fe: Any = None
        self._ort: Any = None
        self._load()

    def _load(self) -> None:
        fam = self.spec.family
        repo = self.spec.repo_id
        logger.info("Loading encoder %s (%s) on %s...", self.name, repo, self.device)

        if fam in ("beatrice_hubert", "beatrice_hubert_v5"):
            from transformers import AutoModelForCTC

            self._model = retry_hf(AutoModelForCTC.from_pretrained, repo).to(self.device, dtype=self.dtype).eval()
            return

        if fam == "whisper":
            from transformers import WhisperFeatureExtractor, WhisperModel

            self._fe = retry_hf(WhisperFeatureExtractor.from_pretrained, repo)
            full = retry_hf(WhisperModel.from_pretrained, repo, torch_dtype=self.dtype)
            self._model = full.encoder.to(self.device).eval()
            del full
            return

        if fam == "reazon_zipformer":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            onnx_path = retry_hf(hf_hub_download, repo, "encoder-epoch-99-avg-1.onnx")
            provs = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.device.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._ort = ort.InferenceSession(onnx_path, providers=provs)
            return

        if fam == "cosyvoice_s3":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            onnx_path = retry_hf(hf_hub_download, repo, self.spec.tap)
            provs = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.device.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._ort = ort.InferenceSession(onnx_path, providers=provs)
            return

        if fam == "omniasr":
            from transformers import AutoFeatureExtractor, AutoModel

            self._fe = retry_hf(AutoFeatureExtractor.from_pretrained, repo)
            self._model = retry_hf(AutoModel.from_pretrained, repo).to(self.device, dtype=self.dtype).eval()
            return

        if fam == "moonshine":
            from transformers import AutoFeatureExtractor, AutoModel

            self._fe = retry_hf(AutoFeatureExtractor.from_pretrained, repo)
            full = retry_hf(AutoModel.from_pretrained, repo)
            enc = full.get_encoder() if hasattr(full, "get_encoder") else full.encoder
            self._model = enc.to(self.device, dtype=self.dtype).eval()
            del full
            return

        if fam == "mimi":
            from transformers import AutoFeatureExtractor, MimiModel

            self._fe = retry_hf(AutoFeatureExtractor.from_pretrained, repo)
            self._model = retry_hf(MimiModel.from_pretrained, repo).to(self.device).eval()
            return

        if fam == "w2vbert":
            from transformers import AutoFeatureExtractor, AutoModel

            self._fe = retry_hf(AutoFeatureExtractor.from_pretrained, repo)
            self._model = retry_hf(AutoModel.from_pretrained, repo).to(self.device, dtype=self.dtype).eval()
            return

        if fam in ("contentvec", "wavlm", "hubert_ssl"):
            from transformers import AutoModel

            self._model = retry_hf(AutoModel.from_pretrained, repo).to(self.device, dtype=self.dtype).eval()
            return

        raise ValueError(f"Unsupported encoder family: {fam}")

    @torch.inference_mode()
    def extract(self, wav_24k: np.ndarray, *, target_frames: int | None = None) -> np.ndarray:
        """Extract features ``(T, D)`` float32 (optionally interpolated to ``target_frames``)."""
        fam = self.spec.family
        tap = self.spec.tap
        w = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if len(w) < 480:
            w = np.pad(w, (0, 480 - len(w)))

        if fam in ("beatrice_hubert", "beatrice_hubert_v5"):
            w16 = resample_audio(w, SR, 16_000)
            x = torch.from_numpy(w16).unsqueeze(0).to(self.device, dtype=self.dtype)
            x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True).clamp_min(1e-5))
            out = self._model(x, output_hidden_states=True)
            hs = out.hidden_states
            last = hs[-1][0].float()
            mid = hs[len(hs) // 2][0].float()
            logits = out.logits[0].float()
            if tap == "ctc_probs":
                feat = F.softmax(logits, dim=-1)
            elif tap == "ctc_logprobs":
                feat = F.log_softmax(logits, dim=-1)
            elif tap == "last":
                feat = last
            elif tap == "mid":
                feat = mid
            elif tap == "last_ctc":
                feat = torch.cat([last, F.softmax(logits, dim=-1)], dim=-1)
            else:
                raise ValueError(tap)
            arr = feat.cpu().numpy()

        elif fam == "whisper":
            w16 = resample_audio(w, SR, 16_000)
            n_real_frames = max(1, int(round(len(w16) / 320.0)))  # Whisper encoder = 50 Hz
            inp = self._fe(w16, sampling_rate=16_000, return_tensors="pt")
            feats = inp["input_features"].to(self.device, dtype=self.dtype)
            out = self._model(feats, output_hidden_states=True)
            hs = out.hidden_states
            h = hs[-1][0] if tap == "last" else hs[len(hs) // 2][0]
            arr = h[: min(h.shape[0], n_real_frames)].float().cpu().numpy()

        elif fam == "reazon_zipformer":
            w16 = resample_audio(w, SR, 16_000)
            fb = _kaldi_fbank_80_reazon(w16)[None, :, :]
            lens = np.array([fb.shape[1]], dtype=np.int64)
            enc_out, enc_lens = self._ort.run(None, {"x": fb, "x_lens": lens})
            t_valid = max(1, int(enc_lens[0]))
            arr = enc_out[0, :t_valid].astype(np.float32)

        elif fam == "cosyvoice_s3":
            w16 = resample_audio(w, SR, 16_000)
            mel = _whisper_mel_128(w16)[None, :, :]
            fl = np.array([mel.shape[2]], dtype=np.int32)
            indices = self._ort.run(None, {"feats": mel, "feats_length": fl})[0]
            arr = _fsq_indices_to_features(indices)

        elif fam == "omniasr":
            w16 = resample_audio(w, SR, 16_000)
            inp = self._fe(w16, sampling_rate=16_000, return_tensors="pt")
            inp = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype) for k, v in inp.items()}
            out = self._model(**inp)
            arr = out.last_hidden_state[0].float().cpu().numpy()

        elif fam == "moonshine":
            w16 = resample_audio(w, SR, 16_000)
            inp = self._fe(w16, sampling_rate=16_000, return_tensors="pt")
            kw = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
                for k, v in inp.items()
                if k in ("input_values", "attention_mask")
            }
            out = self._model(**kw)
            arr = out.last_hidden_state[0].float().cpu().numpy()

        elif fam == "mimi":
            # Mimi runs natively at 24 kHz!
            inp = self._fe(raw_audio=w, sampling_rate=SR, return_tensors="pt")
            x = inp["input_values"].to(self.device, dtype=torch.float32)
            # Extract continuous pre-quantization semantic-aligned encoder embeddings
            enc_out = self._model.encoder(x)
            h = enc_out.last_hidden_state if hasattr(enc_out, "last_hidden_state") else enc_out[0]
            # Mimi encoder output is (B, D=512, T_12.5hz) -> transpose to (T, D)
            if h.ndim == 3 and h.shape[1] == 512 and h.shape[2] != 512:
                arr = h[0].transpose(0, 1).float().cpu().numpy()
            else:
                arr = h[0].float().cpu().numpy()

        elif fam == "w2vbert":
            w16 = resample_audio(w, SR, 16_000)
            inp = self._fe(w16, sampling_rate=16_000, return_tensors="pt")
            kw = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype) for k, v in inp.items()}
            out = self._model(**kw, output_hidden_states=True)
            hs = out.hidden_states
            h = hs[len(hs) // 2][0] if tap == "mid" else hs[-1][0]
            arr = h.float().cpu().numpy()

        elif fam in ("contentvec", "wavlm", "hubert_ssl"):
            w16 = resample_audio(w, SR, 16_000)
            x = torch.from_numpy(w16).unsqueeze(0).to(self.device, dtype=self.dtype)
            x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True).clamp_min(1e-5))
            out = self._model(x, output_hidden_states=True)
            hs = out.hidden_states
            h = hs[len(hs) // 2][0] if tap == "mid" else hs[-1][0]
            arr = h.float().cpu().numpy()

        else:
            raise ValueError(fam)

        if target_frames is not None and arr.shape[0] != target_frames:
            t_arr = torch.from_numpy(arr.T).unsqueeze(0)  # (1, D, T)
            t_arr = F.interpolate(t_arr, size=target_frames, mode="linear", align_corners=False)
            arr = t_arr[0].T.numpy()
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def close(self) -> None:
        self._model = None
        self._fe = None
        self._ort = None
        free_gpu()
