"""Optional Stage-2 BigVGAN-v2 Paired Mastering Fine-Tuner.

Fine-tunes NVIDIA's pretrained ``BigVGAN-v2 24k`` generator on a 50/50 mix of
``(VC-generated mel_hat, ground-truth mel_gt) -> ground-truth wav_gt`` using
Multi-Resolution STFT magnitude/convergence loss + exact BigVGAN log-mel L1 loss + EMA.
Eliminates any residual distribution gap between flow-predicted mels and BigVGAN-v2.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.signal import resample_poly
from torch import Tensor, nn
from tqdm import tqdm

from .content import DEFAULT_CONTENT_DIM, DEFAULT_CONTENT_MODEL, CachedMelFeatureDataset
from .models import create_model
from .vocoder import BIGVGAN_HOP, BIGVGAN_SR, BigVGANMelSpectrogram, BigVGANv2Vocoder

if TYPE_CHECKING:
    from .config import VocoderFinetuneConfig

logger = logging.getLogger(__name__)


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT spectral convergence + log-magnitude L1 loss."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
        hop_sizes: tuple[int, ...] = (128, 256, 512),
        win_lengths: tuple[int, ...] = (512, 1024, 2048),
    ) -> None:
        """Initialize STFT window sizes for broadband phase-invariant mastering."""
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def forward(self, pred_wav: Tensor, gt_wav: Tensor) -> Tensor:
        """Compute average spectral convergence + log-magnitude L1 across resolutions."""
        total = pred_wav.new_zeros((), dtype=torch.float32)
        x = pred_wav.float()
        y = gt_wav.float()
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths, strict=True):
            w = torch.hann_window(win, device=x.device, dtype=torch.float32)
            sx = torch.stft(
                x, n_fft=n_fft, hop_length=hop, win_length=win, window=w, return_complex=True
            )
            sy = torch.stft(
                y, n_fft=n_fft, hop_length=hop, win_length=win, window=w, return_complex=True
            )
            mx = torch.sqrt(sx.real.pow(2) + sx.imag.pow(2) + 1e-7)
            my = torch.sqrt(sy.real.pow(2) + sy.imag.pow(2) + 1e-7)
            sc = torch.linalg.matrix_norm(my - mx) / torch.linalg.matrix_norm(my).clamp_min(1e-5)
            sc = sc.mean()
            mag_l1 = F.l1_loss(torch.log(mx.clamp_min(1e-5)), torch.log(my.clamp_min(1e-5)))
            total = total + sc + mag_l1
        return total / float(len(self.fft_sizes))


def _load_wav_segment(wav_path: Path, start_frame: int, seg_frames: int) -> Tensor:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sr != BIGVGAN_SR:
        g = math.gcd(sr, BIGVGAN_SR)
        audio = resample_poly(audio, BIGVGAN_SR // g, sr // g).astype(np.float32)
    start_s = start_frame * BIGVGAN_HOP
    need = seg_frames * BIGVGAN_HOP
    seg = audio[start_s : start_s + need]
    if len(seg) < need:
        seg = np.pad(seg, (0, need - len(seg)))
    return torch.from_numpy(seg.astype(np.float32, copy=False))


def finetune_bigvgan_vocoder(cfg: VocoderFinetuneConfig) -> Path:
    """Fine-tune BigVGAN-v2 24k on 50/50 paired (VC mel_hat, GT mel) -> GT waveform."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = Path(cfg.vc_checkpoint)
    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    cfg_d: dict[str, Any] = meta["config"]
    speakers: list[dict[str, Any]] = meta["speakers"]
    content_model = str(cfg_d.get("content_model", DEFAULT_CONTENT_MODEL))
    content_dim = int(cfg_d.get("content_dim", DEFAULT_CONTENT_DIM))

    vc_model = create_model(
        cfg_d["arch"],
        num_speakers=max((int(s.get("speaker_id", s.get("id", 0))) for s in speakers), default=0)
        + 1,
        model_dim=int(cfg_d.get("model_dim", 384)),
        num_layers=int(cfg_d.get("num_layers", 8)),
        num_heads=int(cfg_d.get("num_heads", 8)),
        content_dim=content_dim,
        bottleneck_type=cfg_d.get("bottleneck_type", "tanh"),
        flow_param=cfg_d.get("flow_param", "x1"),
        residual_mode=bool(cfg_d.get("residual_mode")),
    )
    vc_model.load_state_dict(load_file(str(ckpt), device="cpu"), strict=True)
    vc_model.eval().to(device)
    for p in vc_model.parameters():
        p.requires_grad = False

    ds = CachedMelFeatureDataset(
        cfg.data_dir,
        content_model=content_model,
        use_pretrained=cfg.use_pretrained_content,
        f0_backend=cfg.f0_backend,
        split="train",
        segment_frames=cfg.segment_frames,
        formant_aug_prob=0.0,
        prosody_aug_prob=0.0,
        ram_cache="off",
    )
    # Focus vocoder mastering on studio female clips (fallback to all if none)
    valid_idxs = [
        i for i, it in enumerate(ds.items) if it["is_female"] and (ds.root / it["path"]).exists()
    ]
    if not valid_idxs:
        valid_idxs = [i for i, it in enumerate(ds.items) if (ds.root / it["path"]).exists()]
    if not valid_idxs:
        msg = f"No source .wav files found under {cfg.data_dir} for vocoder fine-tuning."
        raise FileNotFoundError(msg)

    voc_wrapper = BigVGANv2Vocoder(use_pretrained=cfg.use_pretrained_vocoder)
    gen = voc_wrapper.load(device, trainable=True)
    if gen is None:
        msg = "Vocoder fine-tuning requires pretrained BigVGAN-v2 (`use_pretrained_vocoder=True`)."
        raise RuntimeError(msg)

    ema_gen = copy.deepcopy(gen).eval()
    for p in ema_gen.parameters():
        p.requires_grad = False

    mel_ext = BigVGANMelSpectrogram().to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    opt = torch.optim.AdamW(gen.parameters(), lr=cfg.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    use_bf16 = cfg.mixed_precision == "bf16" and device.type == "cuda"

    pbar = tqdm(range(1, cfg.steps + 1), desc="finetune[bigvgan-v2]")
    for step in pbar:
        batch_mels: list[Tensor] = []
        batch_wavs: list[Tensor] = []
        for _ in range(cfg.batch_size):
            idx = random.choice(valid_idxs)
            orig_idx = ds.indices[idx]
            payload = torch.load(
                ds.cache_dir / f"{orig_idx:06d}.pt", map_location="cpu", weights_only=False
            )
            mel_full = payload["mel"].float()
            t_len = mel_full.shape[-1]
            start = random.randint(0, max(0, t_len - cfg.segment_frames))
            wav_seg = _load_wav_segment(ds.root / ds.items[idx]["path"], start, cfg.segment_frames)

            if random.random() < cfg.paired_vc_ratio:
                spk_id = int(payload["speaker_id"])
                c_raw = payload["content"].float()
                c_norm = ds._normalize_content_item(c_raw, spk_id)
                if c_norm.shape[-1] != t_len:
                    c_norm = F.interpolate(
                        c_norm.unsqueeze(0), size=t_len, mode="linear", align_corners=False
                    )[0]
                with torch.no_grad():
                    mel_in = vc_model.sample_mel(
                        content=ds
                        ._crop_or_pad(c_norm, start, cfg.segment_frames)
                        .unsqueeze(0)
                        .to(device),
                        target_f0=ds
                        ._crop_or_pad(payload["f0"].float(), start, cfg.segment_frames)
                        .unsqueeze(0)
                        .to(device),
                        uv=ds
                        ._crop_or_pad(payload["uv"].float(), start, cfg.segment_frames)
                        .unsqueeze(0)
                        .to(device),
                        rms=ds
                        ._crop_or_pad(payload["rms"].float(), start, cfg.segment_frames)
                        .unsqueeze(0)
                        .to(device),
                        hnr=ds
                        ._crop_or_pad(payload["hnr"].float(), start, cfg.segment_frames)
                        .unsqueeze(0)
                        .to(device),
                        flux=ds
                        ._crop_or_pad(payload["flux"].float(), start, cfg.segment_frames)
                        .unsqueeze(0)
                        .to(device),
                        speaker_id=torch.tensor([spk_id], dtype=torch.long, device=device),
                        steps=cfg.vc_sample_steps,
                        ode_solver=cfg.vc_ode_solver,
                        cfg_scale=1.0,
                        seed=step,
                    )[0].cpu()
            else:
                mel_in = ds._crop_or_pad(mel_full, start, cfg.segment_frames)

            batch_mels.append(mel_in)
            batch_wavs.append(wav_seg)

        mel_t = torch.stack(batch_mels, dim=0).to(device)
        wav_gt = torch.stack(batch_wavs, dim=0).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            wav_pred = gen(mel_t)
            if wav_pred.ndim == 3:
                wav_pred = wav_pred.squeeze(1)
            min_len = min(wav_pred.shape[-1], wav_gt.shape[-1])
            wav_pred = wav_pred[..., :min_len]
            wav_gt_c = wav_gt[..., :min_len]

        mel_pred = mel_ext(wav_pred.float())
        mel_gt = mel_ext(wav_gt_c.float())
        loss_mel = F.l1_loss(mel_pred, mel_gt)
        loss_stft = mr_stft(wav_pred, wav_gt_c)
        loss = 45.0 * loss_mel + loss_stft

        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            d = cfg.ema_decay
            for p_ema, p_cur in zip(ema_gen.parameters(), gen.parameters(), strict=True):
                p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)

        if step % 25 == 0 or step == 1:
            pbar.set_postfix(mel=f"{loss_mel.item():.4f}", stft=f"{loss_stft.item():.4f}")

    out_path = Path(cfg.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove weight_norm on a copy before saving clean inference weights
    save_gen = copy.deepcopy(ema_gen).cpu()
    remove_wn = getattr(save_gen, "remove_weight_norm", None)
    if callable(remove_wn):
        remove_wn()
    torch.save({"generator": save_gen.state_dict()}, out_path)
    logger.info("Saved Stage-2 fine-tuned BigVGAN-v2 vocoder -> %s", out_path)
    return out_path
