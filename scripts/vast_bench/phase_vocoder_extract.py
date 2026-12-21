"""Initial Quality Assessment: Extracted VITS-VAE Vocoders from so-vits-svc-fork & RVC v2 vs BigVGAN-v2.

Extracts exact `enc_q` (PosteriorEncoder) + `dec` (NSF-HiFiGAN Generator) weights (`strict=True`)
from:
1. `so-vits-svc-fork` default weight (`therealvul/so-vits-svc-4.0-init`, `G_0.pth`, 44.1 kHz, hop=512)
2. `RVC v2` default weight (`lj1995/VoiceConversionWebUI`, `pretrained_v2/f0G48k.pth`, MIT, 48 kHz, hop=480)
and compares their exact reconstruction ceiling (`enc_q(spec) -> z -> dec(z, f0)`) head-to-head
against `BigVGAN-v2 24k` (112M MIT) and `Orig GT` on 12 cute anime female clips + 4 deep males!

Scores with all 4 permissive judges (WeSpeaker CAM++, DNSMOS, UTMOS22, Kotoba-Whisper CER,
HF hiss forensics, RTF) and saves blind WAVs for listening.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchfcpe
from huggingface_hub import hf_hub_download
from torch import Tensor
from torch.nn.utils import weight_norm

from voicepaw2.vocoder import BigVGANMelSpectrogram, BigVGANv2Vocoder

from .common import (
    SR,
    FourJudgeEvaluator,
    free_gpu,
    hf_push_folder,
    resample_audio,
    retry_hf,
    setup_logging,
)

logger = logging.getLogger("vast_bench.vocoder_extract")


# ---------------------------------------------------------------------------
# Exact Weight-Compatible VITS PosteriorEncoder (enc_q) + NSF-HiFiGAN (dec)
# ---------------------------------------------------------------------------

def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return (kernel_size * dilation - dilation) // 2


def _fused_add_tanh_sigmoid_multiply(a: Tensor, b: Tensor, n_channels: int) -> Tensor:
    in_act = a + b
    t_act = torch.tanh(in_act[:, :n_channels, :])
    s_act = torch.sigmoid(in_act[:, n_channels:, :])
    return t_act * s_act


class WaveNet(nn.Module):
    def __init__(self, hidden_channels: int = 192, kernel_size: int = 5, dilation_rate: int = 1, n_layers: int = 16, gin_channels: int = 256) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight")
        for i in range(n_layers):
            dil = dilation_rate**i
            pad = (kernel_size * dil - dil) // 2
            self.in_layers.append(weight_norm(nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dil, padding=pad), name="weight"))
            res_skip_ch = hidden_channels if i == n_layers - 1 else 2 * hidden_channels
            self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden_channels, res_skip_ch, 1), name="weight"))

    def forward(self, x: Tensor, g: Tensor) -> Tensor:
        out = torch.zeros_like(x)
        g_all = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            g_l = g_all[:, i * 2 * self.hidden_channels : (i + 1) * 2 * self.hidden_channels, :]
            acts = _fused_add_tanh_sigmoid_multiply(x_in, g_l, self.hidden_channels)
            rs = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = x + rs[:, : self.hidden_channels, :]
                out = out + rs[:, self.hidden_channels :, :]
            else:
                out = out + rs
        return out


class PosteriorEncoder(nn.Module):
    def __init__(self, in_channels: int = 1025, out_channels: int = 192, hidden_channels: int = 192, n_layers: int = 16, gin_channels: int = 256) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = WaveNet(hidden_channels, 5, 1, n_layers, gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, spec: Tensor, g: Tensor) -> Tensor:
        h = self.pre(spec)
        h = self.enc(h, g)
        stats = self.proj(h)
        m, _logs = torch.split(stats, self.out_channels, dim=1)
        return m  # Deterministic posterior mean z (cleanest reconstruction!)


class SineGen(nn.Module):
    def __init__(self, samp_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1, noise_std: float = 0.003, voiced_threshold: float = 0.0) -> None:
        super().__init__()
        self.samp_rate = samp_rate
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.voiced_threshold = voiced_threshold

    @torch.no_grad()
    def forward(self, f0: Tensor) -> Tensor:
        # f0: (B, T_samples, 1)
        fn = f0 * torch.arange(1, self.dim + 1, device=f0.device, dtype=f0.dtype).view(1, 1, -1)
        rad_vals = (fn / self.samp_rate) % 1.0
        phase = torch.cumsum(rad_vals, dim=1) * 2.0 * math.pi
        sines = torch.sin(phase) * self.sine_amp
        uv = (f0 > self.voiced_threshold).to(f0.dtype)
        noise = torch.randn_like(sines) * (uv * self.noise_std + (1.0 - uv) * self.sine_amp / 3.0)
        return sines * uv + noise


class SourceModuleHnNSF(nn.Module):
    def __init__(self, sampling_rate: int, harmonic_num: int = 0) -> None:
        super().__init__()
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num=harmonic_num)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)

    def forward(self, f0_up: Tensor) -> Tensor:
        # f0_up: (B, T_samples, 1) -> (B, 1, T_samples)
        sines = self.l_sin_gen(f0_up)
        return torch.tanh(self.l_linear(sines)).transpose(1, 2)


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, int, int] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=_get_padding(kernel_size, d)))
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1)))
            for _ in dilations
        ])

    def forward(self, x: Tensor) -> Tensor:
        for c1, c2 in zip(self.convs1, self.convs2, strict=True):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = xt + x
        return x


class NSFHiFiGANGenerator(nn.Module):
    def __init__(
        self,
        *,
        sr: int,
        upsample_rates: list[int],
        upsample_kernels: list[int],
        harmonic_num: int,
        conv_post_weight_norm: bool,
        conv_post_bias: bool,
        conv_pre_weight_norm: bool = False,
        gin_channels: int = 256,
    ) -> None:
        super().__init__()
        self.upp = int(math.prod(upsample_rates))
        self.num_kernels = 3
        self.num_upsamples = len(upsample_rates)
        self.m_source = SourceModuleHnNSF(sr, harmonic_num=harmonic_num)
        c_pre = nn.Conv1d(192, 512, 7, 1, padding=3)
        self.conv_pre = weight_norm(c_pre) if conv_pre_weight_norm else c_pre
        self.ups = nn.ModuleList()
        self.noise_convs = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernels, strict=True)):
            c_in = 512 // (2**i)
            c_out = 512 // (2 ** (i + 1))
            self.ups.append(weight_norm(nn.ConvTranspose1d(c_in, c_out, k, u, padding=(k - u) // 2)))
            if i + 1 < len(upsample_rates):
                stride_f0 = int(math.prod(upsample_rates[i + 1 :]))
                self.noise_convs.append(
                    nn.Conv1d(1, c_out, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2)
                )
            else:
                self.noise_convs.append(nn.Conv1d(1, c_out, kernel_size=1))
            for rk in (3, 7, 11):
                self.resblocks.append(ResBlock1(c_out, rk))

        c_last = 512 // (2 ** len(upsample_rates))
        cp = nn.Conv1d(c_last, 1, 7, 1, padding=3, bias=conv_post_bias)
        self.conv_post = weight_norm(cp) if conv_post_weight_norm else cp
        self.cond = nn.Conv1d(gin_channels, 512, 1)

    def forward(self, z: Tensor, f0: Tensor, g: Tensor) -> Tensor:
        # z: (B, 192, T), f0: (B, T) -> wav (B, 1, T * upp)
        f0_up = F.interpolate(f0.unsqueeze(1), scale_factor=self.upp, mode="nearest").transpose(1, 2)
        har = self.m_source(f0_up)  # (B, 1, T*upp)
        x = self.conv_pre(z) + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, 0.1)
            x = self.ups[i](x)
            x_src = self.noise_convs[i](har)
            t_min = min(x.shape[-1], x_src.shape[-1])
            x = x[..., :t_min] + x_src[..., :t_min]
            xs = None
            for j in range(self.num_kernels):
                r_out = self.resblocks[i * self.num_kernels + j](x)
                xs = r_out if xs is None else xs + r_out
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)


def _linear_spectrogram(wav: Tensor, n_fft: int = 2048, hop: int = 512) -> Tensor:
    pad = (n_fft - hop) // 2
    y = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    win = torch.hann_window(n_fft, device=wav.device, dtype=wav.dtype)
    stft = torch.stft(y, n_fft, hop_length=hop, win_length=n_fft, window=win, center=False, return_complex=True)
    return torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6)


class ExtractedVitsVocoder:
    """Exact extracted VITS `enc_q` + `dec` wrapper for initial quality assessment."""

    def __init__(self, variant: str, device: torch.device) -> None:
        self.variant = variant
        self.device = device
        if variant == "sovits4_default_44k":
            repo, fname = "therealvul/so-vits-svc-4.0-init", "G_0.pth"
            self.sr, self.hop = 44_100, 512
            self.enc_q = PosteriorEncoder().to(device)
            self.dec = NSFHiFiGANGenerator(
                sr=44_100, upsample_rates=[8, 8, 2, 2, 2], upsample_kernels=[16, 16, 4, 4, 4],
                harmonic_num=8, conv_post_weight_norm=True, conv_post_bias=True, conv_pre_weight_norm=True,
            ).to(device)
        elif variant == "rvc_v2_default_48k":
            repo, fname = "lj1995/VoiceConversionWebUI", "pretrained_v2/f0G48k.pth"
            self.sr, self.hop = 48_000, 480
            self.enc_q = PosteriorEncoder().to(device)
            self.dec = NSFHiFiGANGenerator(
                sr=48_000, upsample_rates=[12, 10, 2, 2], upsample_kernels=[24, 20, 4, 4],
                harmonic_num=0, conv_post_weight_norm=False, conv_post_bias=False,
            ).to(device)
        else:
            raise ValueError(variant)

        ckpt_path = retry_hf(hf_hub_download, repo, fname)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
        encq_sd = {k[len("enc_q.") :]: v for k, v in sd.items() if k.startswith("enc_q.")}
        dec_sd = {k[len("dec.") :]: v for k, v in sd.items() if k.startswith("dec.")}
        self.enc_q.load_state_dict(encq_sd, strict=True)
        self.dec.load_state_dict(dec_sd, strict=True)
        self.enc_q.eval()
        self.dec.eval()
        if "emb_g.weight" in sd:
            self.g = sd["emb_g.weight"].float().mean(dim=0).view(1, 256, 1).to(device)
        else:
            self.g = torch.zeros(1, 256, 1, device=device)
        self.n_params_dec = sum(p.numel() for p in self.dec.parameters())
        self.n_params_encq = sum(p.numel() for p in self.enc_q.parameters())
        self.fcpe = torchfcpe.spawn_bundled_infer_model(device=str(device))
        logger.info(
            "Loaded EXACT %s (strict=True!) | dec=%.2fM enc_q=%.2fM sr=%d hop=%d",
            variant, self.n_params_dec / 1e6, self.n_params_encq / 1e6, self.sr, self.hop,
        )

    @torch.inference_mode()
    def reconstruct(self, wav_24k: np.ndarray) -> np.ndarray:
        w_sr = resample_audio(wav_24k, SR, self.sr)
        wt = torch.from_numpy(w_sr).unsqueeze(0).to(self.device)
        spec = _linear_spectrogram(wt, n_fft=2048, hop=self.hop)  # (1, 1025, T)
        t_len = spec.shape[-1]
        w16 = torch.from_numpy(resample_audio(wav_24k, SR, 16_000)).unsqueeze(0).unsqueeze(-1).to(self.device)
        f0 = self.fcpe.infer(
            w16, sr=16000, decoder_mode="local_argmax", threshold=0.006,
            f0_min=55.0, f0_max=1000.0, interp_uv=False, output_interp_target_length=t_len,
        ).squeeze(-1)  # (1, T)
        z = self.enc_q(spec, self.g)
        y = self.dec(z, f0, self.g).squeeze().cpu().numpy().astype(np.float32)
        y_24k = resample_audio(y, self.sr, SR)
        return np.clip(y_24k[: len(wav_24k)], -0.99, 0.99)


def run_vocoder_assessment(
    data_dir: Path,
    out_dir: Path,
    *,
    hf_repo: str | None = None,
    hf_prefix: str = "vast_bench_v1",
) -> Path:
    v_dir = out_dir / "phase_vocoder"
    v_dir.mkdir(parents=True, exist_ok=True)
    done_file = v_dir / "vocoder_extract.done.json"
    if done_file.exists():
        logger.info("Vocoder extraction assessment already complete (%s); skipping.", done_file)
        return done_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for sp in ("val", "train", "unseen_val"):
        for it in manifest.get(sp, []):
            by_spk.setdefault(it["speaker"], []).append(it)

    test_clips: list[dict[str, Any]] = []
    for spk in ("Furina", "Klee", "Nahida", "Sigewinne"):
        for it in by_spk.get(spk, [])[:3]:
            test_clips.append(it)
    for spk in ("Dainsleif", "Zhongli"):
        for it in by_spk.get(spk, [])[:2]:
            test_clips.append(it)

    wavs_dir = v_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, dict[str, Any]] = {}

    # 1) Orig GT reference
    gt_recs = []
    for i, it in enumerate(test_clips):
        w, sr = sf.read(data_dir / it["path"], dtype="float32")
        if sr != SR:
            w = resample_audio(w, sr, SR)
        out_p = wavs_dir / f"orig_gt__{i:02d}_{it['speaker']}.wav"
        sf.write(out_p, np.clip(w, -0.99, 0.99), SR, subtype="PCM_16")
        gt_recs.append({"idx": i, "speaker": it["speaker"], "gt_text": it.get("text", ""), "src_path": str(data_dir / it["path"]), "wav": str(out_p)})
    generated["orig_gt"] = gt_recs
    timings["orig_gt"] = {"dec_params_m": 0.0, "rtf_gpu": 0.0}

    # 2) BigVGAN-v2 24k (112M MIT)
    mel_ext = BigVGANMelSpectrogram().to(device)
    bigvgan = BigVGANv2Vocoder(use_pretrained=True).to(device).eval()
    bv_recs = []
    t0 = time.perf_counter()
    tot_s = 0.0
    for i, it in enumerate(test_clips):
        w, sr = sf.read(data_dir / it["path"], dtype="float32")
        if sr != SR:
            w = resample_audio(w, sr, SR)
        tot_s += len(w) / SR
        with torch.inference_mode():
            m = mel_ext(torch.from_numpy(w).unsqueeze(0).to(device))
            y = bigvgan(m).squeeze().cpu().numpy().astype(np.float32)
        out_p = wavs_dir / f"bigvgan_v2_24k__{i:02d}_{it['speaker']}.wav"
        sf.write(out_p, np.clip(y[: len(w)], -0.99, 0.99), SR, subtype="PCM_16")
        bv_recs.append({"idx": i, "speaker": it["speaker"], "gt_text": it.get("text", ""), "src_path": str(data_dir / it["path"]), "wav": str(out_p)})
    if device.type == "cuda":
        torch.cuda.synchronize()
    timings["bigvgan_v2_24k"] = {"dec_params_m": 112.4, "rtf_gpu": (time.perf_counter() - t0) / max(1e-6, tot_s)}
    generated["bigvgan_v2_24k"] = bv_recs
    del bigvgan, mel_ext
    free_gpu()

    # 3) Extracted so-vits-svc-fork G_0.pth (44.1k) & RVC v2 f0G48k.pth (48k)
    for var in ("sovits4_default_44k", "rvc_v2_default_48k"):
        try:
            voc = ExtractedVitsVocoder(var, device=device)
            recs = []
            t0 = time.perf_counter()
            tot_s = 0.0
            for i, it in enumerate(test_clips):
                w, sr = sf.read(data_dir / it["path"], dtype="float32")
                if sr != SR:
                    w = resample_audio(w, sr, SR)
                tot_s += len(w) / SR
                y = voc.reconstruct(w)
                out_p = wavs_dir / f"{var}__{i:02d}_{it['speaker']}.wav"
                sf.write(out_p, y, SR, subtype="PCM_16")
                recs.append({"idx": i, "speaker": it["speaker"], "gt_text": it.get("text", ""), "src_path": str(data_dir / it["path"]), "wav": str(out_p)})
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings[var] = {
                "dec_params_m": round(voc.n_params_dec / 1e6, 2),
                "encq_params_m": round(voc.n_params_encq / 1e6, 2),
                "rtf_gpu": (time.perf_counter() - t0) / max(1e-6, tot_s),
            }
            generated[var] = recs
            del voc
            free_gpu()
        except Exception as exc:
            logger.exception("Extracted vocoder %s failed: %s", var, exc)
            timings[var] = {"error": str(exc)}

    # Evaluate all vocoders with the 4 permissive judges!
    judges = FourJudgeEvaluator(device=device)
    for spk in ("Furina", "Klee", "Nahida", "Sigewinne", "Dainsleif", "Zhongli"):
        judges.register_target_speaker(spk, [data_dir / it["path"] for it in by_spk.get(spk, [])[:12]])

    summary: dict[str, Any] = {}
    for name, recs in generated.items():
        scores = []
        for r in recs:
            sw, sr1 = sf.read(r["src_path"], dtype="float32")
            if sr1 != SR:
                sw = resample_audio(sw, sr1, SR)
            cw, _ = sf.read(r["wav"], dtype="float32")
            sc = judges.evaluate_pair(src_wav_24k=sw, conv_wav_24k=cw, target_speaker=r["speaker"], gt_text=r["gt_text"])
            r["metrics"] = sc
            scores.append(sc)

        def _m(k: str, _s: list[dict[str, Any]] = scores) -> float:
            vals = [x[k] for x in _s if isinstance(x.get(k), (int, float)) and np.isfinite(x[k])]
            return float(np.mean(vals)) if vals else float("nan")

        summary[name] = {
            **timings.get(name, {}),
            "sim_self": _m("sim_src"),
            "sim_spk": _m("sim_tgt"),
            "cer": _m("cer"),
            "utmos22": _m("utmos22"),
            "dnsmos_ovr": _m("dnsmos_ovr"),
            "dnsmos_sig": _m("dnsmos_sig"),
            "dnsmos_bak": _m("dnsmos_bak"),
            "f0_corr": _m("f0_corr"),
            "flatness_2_10k": _m("flatness_2_10k"),
            "hf_lf_db": _m("hf_lf_db"),
        }
        logger.info(
            "[VOCODER %s] sim_self=%.3f | CER=%.1f%% | UTMOS=%.2f | DNSMOS=%.2f (bak=%.2f) | flat=%.3f | RTF=%.4f",
            name, summary[name]["sim_self"], summary[name]["cer"] * 100,
            summary[name]["utmos22"], summary[name]["dnsmos_ovr"], summary[name]["dnsmos_bak"],
            summary[name]["flatness_2_10k"], summary[name].get("rtf_gpu", 0.0),
        )
    judges.unload_gpu_judges()

    done_file.write_text(json.dumps({"summary": summary, "samples": generated}, indent=2, ensure_ascii=False), encoding="utf-8")
    if hf_repo:
        hf_push_folder(v_dir, f"{hf_prefix}/phase_vocoder", repo_id=hf_repo, commit_message="vast_bench: vocoder extract assessment")
    return done_file


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-repo", type=str, default=None)
    ap.add_argument("--hf-prefix", type=str, default="vast_bench_v1")
    args = ap.parse_args()
    run_vocoder_assessment(args.data_dir, args.out_dir, hf_repo=args.hf_repo, hf_prefix=args.hf_prefix)


if __name__ == "__main__":
    main()
