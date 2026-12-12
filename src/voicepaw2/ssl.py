"""Optional pretrained SSL semantic anchor (WavLM / ContentVec) at 50 Hz.

Completely optional: when ``use_ssl=False`` or ``transformers`` is not installed,
the module gracefully returns ``None`` and imposes zero runtime or memory overhead.
"""

from __future__ import annotations

import importlib
import logging

import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger(__name__)


class OptionalSSLAnchor(nn.Module):
    """Frozen 50 Hz SSL semantic feature extractor (WavLM / HuBERT / ContentVec)."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        sample_rate: int = 24000,
        layer: int = 9,
        enabled: bool = False,
    ) -> None:
        """Initialize optional frozen SSL model if enabled and available."""
        super().__init__()
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.layer = layer
        self.enabled = enabled
        self.model: nn.Module | None = None
        self.output_dim = 768

        if enabled:
            self._load_backbone()

    def _load_backbone(self) -> None:
        try:
            transformers = importlib.import_module("transformers")
            auto_model = transformers.AutoModel
            model = auto_model.from_pretrained(self.model_name)
            model.eval()
            for p in model.parameters():
                p.requires_grad = False
            self.model = model
            cfg = getattr(model, "config", None)
            if cfg is not None and hasattr(cfg, "hidden_size"):
                self.output_dim = int(cfg.hidden_size)
            logger.info("Loaded optional SSL anchor: %s (dim=%d)", self.model_name, self.output_dim)
        except Exception:
            logger.warning(
                "Optional SSL anchor '%s' unavailable (install `transformers` to enable); "
                "continuing with pure DSP instrument bus.",
                self.model_name,
            )
            self.enabled = False
            self.model = None

    @torch.no_grad()
    def forward(self, wav: Tensor, target_frames: int) -> Tensor | None:
        """Extract 50 Hz SSL features of shape ``(B, C, target_frames)`` or ``None``."""
        if not self.enabled or self.model is None:
            return None

        with torch.amp.autocast("cuda", enabled=False):
            x = wav.float()
            # Linear resample to 16 kHz (WavLM/HuBERT native SR; 16 kHz / 320 = 50 Hz)
            if self.sample_rate != 16000:
                target_len = round(x.shape[-1] * 16000 / self.sample_rate)
                x_16k = F.interpolate(
                    x.unsqueeze(1),
                    size=target_len,
                    mode="linear",
                    align_corners=False,
                ).squeeze(1)
            else:
                x_16k = x

            # Normalize per utterance as expected by WavLM/HuBERT
            x_16k = (x_16k - x_16k.mean(dim=-1, keepdim=True)) / x_16k.std(
                dim=-1, keepdim=True
            ).clamp_min(1e-5)

            out = self.model(x_16k, output_hidden_states=True)
            hidden_states = out.hidden_states
            idx = min(self.layer, len(hidden_states) - 1)
            feat = hidden_states[idx].transpose(1, 2).contiguous()  # (B, C, T')
            if feat.shape[-1] != target_frames:
                feat = F.interpolate(
                    feat,
                    size=target_frames,
                    mode="linear",
                    align_corners=False,
                )
            return feat
