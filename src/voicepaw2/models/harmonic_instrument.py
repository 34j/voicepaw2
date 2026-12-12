"""Architecture 1: HarmonicInstrument — Physics-Informed Matryoshka NSF-iSTFT ConvNeXt.

Frame-synchronous musical-instrument voice converter (~7M params):
- Optional Condition Bus (Yingram + Whitened Articulation + Expression + optional F0/SSL)
- GRL Gender & Speaker Adversarial Bottleneck (explicitly removes manliness)
- Matryoshka Elastic ConvNeXt stack with F0-Aware Register FiLM Conditioning
- Differentiable Harmonic-plus-Noise NSF-iSTFT waveform head
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from ..config import AudioConfig, FeatureConfig, ModelConfig
from .common import (
    F0AwareRegisterConditioner,
    GenderSpeakerAdversarialHead,
    MatryoshkaConvNeXtBlock,
    ModelOutput,
    NSFiSTFTHead,
    OptionalConditionBus,
)


class HarmonicInstrumentModel(nn.Module):
    """Physics-informed elastic ConvNeXt + NSF-iSTFT musical-instrument VC model."""

    def __init__(
        self,
        audio_cfg: AudioConfig,
        feat_cfg: FeatureConfig,
        model_cfg: ModelConfig,
    ) -> None:
        """Build encoder bus, GRL head, elastic ConvNeXt backbone, and NSF-iSTFT head."""
        super().__init__()
        self.audio_cfg = audio_cfg
        self.feat_cfg = feat_cfg
        self.model_cfg = model_cfg

        self.condition_bus = OptionalConditionBus(
            audio_cfg=audio_cfg,
            feat_cfg=feat_cfg,
            bottleneck_dim=model_cfg.bottleneck_dim,
        )
        self.grl_head = (
            GenderSpeakerAdversarialHead(
                bottleneck_dim=model_cfg.bottleneck_dim,
                num_speakers=model_cfg.num_speakers,
                grl_lambda=model_cfg.grl_lambda,
            )
            if model_cfg.use_grl_disentangle
            else None
        )
        self.register_cond = F0AwareRegisterConditioner(
            num_speakers=model_cfg.num_speakers,
            speaker_dim=model_cfg.speaker_dim,
            out_dim=model_cfg.hidden_dim,
        )
        self.in_proj = nn.Conv1d(model_cfg.bottleneck_dim, model_cfg.hidden_dim, kernel_size=1)
        dilations = [1, 2, 4, 1, 2, 4, 1, 1]
        self.blocks = nn.ModuleList(
            [
                MatryoshkaConvNeXtBlock(
                    dim=model_cfg.hidden_dim,
                    cond_dim=model_cfg.hidden_dim,
                    kernel_size=model_cfg.conv_kernel_size,
                    dilation=dilations[i % len(dilations)],
                    causal=model_cfg.causal,
                    lookahead_frames=model_cfg.lookahead_frames if i < 2 else 0,
                )
                for i in range(model_cfg.num_layers)
            ]
        )
        self.head = NSFiSTFTHead(
            in_dim=model_cfg.hidden_dim,
            audio_cfg=audio_cfg,
            n_harmonics=model_cfg.nsf_harmonics,
        )

    def forward(
        self,
        *,
        whitened: Tensor,
        yingram: Tensor | None,
        log_mag: Tensor,
        target_f0: Tensor,
        uv: Tensor,
        rms: Tensor,
        hnr: Tensor,
        flux: Tensor,
        speaker_id: Tensor,
        ssl_feat: Tensor | None = None,
        target_mel: Tensor | None = None,
        width_scale: float = 1.0,
        pitch_lock: float = 0.85,
        force_drop_ssl: bool = False,
        force_drop_f0: bool = False,
        grl_lambda: float | None = None,
    ) -> ModelOutput:
        """Run frame-synchronous conversion at active Matryoshka ``width_scale``."""
        del log_mag, target_mel  # Unused by HarmonicInstrument
        bottleneck = self.condition_bus(
            whitened=whitened,
            yingram=yingram,
            target_f0=target_f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            flux=flux,
            ssl_feat=ssl_feat,
            force_drop_ssl=force_drop_ssl,
            force_drop_f0=force_drop_f0,
        )

        adv_spk: Tensor | None = None
        adv_gen: Tensor | None = None
        if self.grl_head is not None:
            adv_spk, adv_gen = self.grl_head(bottleneck, lambd=grl_lambda)

        cond = self.register_cond(
            speaker_id=speaker_id,
            target_f0=target_f0,
            uv=uv,
            rms=rms,
            hnr=hnr,
            pitch_lock=pitch_lock,
        )

        c_active = (
            self.model_cfg.hidden_dim
            if width_scale >= 0.999
            else max(32, int(round(self.model_cfg.hidden_dim * width_scale)))
        )
        c_active = min(c_active, self.model_cfg.hidden_dim)
        h = F.conv1d(
            bottleneck,
            self.in_proj.weight[:c_active],
            self.in_proj.bias[:c_active] if self.in_proj.bias is not None else None,
        )

        for blk in self.blocks:
            h = blk(h, cond, width_scale=width_scale)

        wav, pred_log_mag = self.head(
            h,
            target_f0=target_f0,
            uv=uv,
            pitch_lock=pitch_lock,
            width_scale=width_scale,
        )
        return ModelOutput(
            wav=wav,
            log_mag=pred_log_mag,
            bottleneck=bottleneck,
            adv_speaker_logits=adv_spk,
            adv_gender_logits=adv_gen,
        )
