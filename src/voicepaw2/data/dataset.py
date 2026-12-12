"""PyTorch Dataset and gender-weighted DataLoader for voicepaw2."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

if TYPE_CHECKING:
    from voicepaw2.config import AudioConfig, TrainConfig


class VoiceDataset(Dataset[dict[str, Any]]):
    """Frame-aligned random-crop audio dataset with speaker pitch-register stats."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        audio_cfg: AudioConfig,
        deterministic: bool = False,
    ) -> None:
        """Load manifest entries and speaker register statistics."""
        self.data_dir = Path(data_dir)
        self.audio_cfg = audio_cfg
        self.deterministic = deterministic

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            msg = f"Manifest not found at {manifest_path}. Run `voicepaw2 prepare` first."
            raise FileNotFoundError(msg)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = manifest[split]
        self.speakers: dict[int, dict[str, Any]] = {
            int(s["speaker_id"]): s for s in manifest["speakers"]
        }
        self.female_speaker_ids: list[int] = [
            int(s["speaker_id"]) for s in manifest["speakers"] if s["gender"] == "female"
        ]
        self.male_speaker_ids: list[int] = [
            int(s["speaker_id"]) for s in manifest["speakers"] if s["gender"] == "male"
        ]
        self.num_speakers = max((int(s["speaker_id"]) for s in manifest["speakers"]), default=0) + 1

    def __len__(self) -> int:
        """Return number of clips in split."""
        return len(self.items)

    def _load_crop(self, path: Path) -> Tensor:
        wav, _sr = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        seg_len = self.audio_cfg.segment_samples
        n = len(wav)
        if n >= seg_len:
            start = (n - seg_len) // 2 if self.deterministic else random.randint(0, n - seg_len)
            crop = wav[start : start + seg_len]
        else:
            pad_total = seg_len - n
            pad_left = pad_total // 2 if self.deterministic else random.randint(0, pad_total)
            crop = np.pad(wav, (pad_left, pad_total - pad_left), mode="constant")
        return torch.from_numpy(np.ascontiguousarray(crop, dtype=np.float32))

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return cropped waveform, speaker ID, gender flag, and pitch stats."""
        item = self.items[index]
        wav = self._load_crop(self.data_dir / item["path"])
        spk_id = int(item["speaker_id"])
        meta = self.speakers[spk_id]
        is_female = bool(item["is_female"])
        return {
            "wav": wav,
            "speaker_id": torch.tensor(spk_id, dtype=torch.long),
            "is_female": torch.tensor(1 if is_female else 0, dtype=torch.long),
            "f0_log_mean": torch.tensor(float(meta["f0_log_mean"]), dtype=torch.float32),
            "f0_log_std": torch.tensor(float(meta["f0_log_std"]), dtype=torch.float32),
            "speaker": str(item["speaker"]),
        }


def build_dataloaders(
    train_cfg: TrainConfig,
) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], VoiceDataset, VoiceDataset]:
    """Create gender-prioritized train DataLoader and deterministic validation DataLoader."""
    train_ds = VoiceDataset(train_cfg.data_dir, "train", train_cfg.audio, deterministic=False)
    val_ds = VoiceDataset(train_cfg.data_dir, "val", train_cfg.audio, deterministic=True)

    # Weight cute anime female clips at ~female_sample_weight (default 72%) and
    # real deep male clips at ~(1 - female_sample_weight) (28%)
    n_fem = sum(1 for it in train_ds.items if it["is_female"])
    n_male = max(1, len(train_ds.items) - n_fem)
    w_fem = train_cfg.female_sample_weight / max(1, n_fem)
    w_male = (1.0 - train_cfg.female_sample_weight) / n_male
    weights = [w_fem if it["is_female"] else w_male for it in train_ds.items]

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )
    use_pin = torch.cuda.is_available()
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        sampler=sampler,
        num_workers=train_cfg.num_workers,
        pin_memory=use_pin,
        drop_last=True,
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds,
        batch_size=min(train_cfg.batch_size, max(1, len(val_ds))),
        shuffle=False,
        num_workers=max(0, min(2, train_cfg.num_workers)),
        pin_memory=use_pin,
        drop_last=False,
    )
    return train_loader, val_loader, train_ds, val_ds
