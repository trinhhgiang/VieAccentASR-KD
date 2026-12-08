from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset


def load_manifest(data_root: str | Path, manifest: str, split: str, group_key: str, group_names: list[str],
                  min_seconds: float, max_seconds: float, max_utts: int | None = None,
                  seed: int = 0) -> pd.DataFrame:
    df = pd.read_csv(Path(data_root) / manifest, dtype={"utt_id": str, "speaker_id": str})
    df = df[df["split"] == split].copy()
    if df.empty:
        raise ValueError(f"split {split!r} not found in {Path(data_root) / manifest}")
    df["text"] = df["text"].fillna("").astype(str)
    unknown = set(df[group_key]) - set(group_names)
    if unknown:
        raise ValueError(f"manifest has {group_key} values not in group.names: {sorted(unknown)}")
    keep = (df["duration"] >= min_seconds) & (df["duration"] <= max_seconds) & (df["text"].str.len() > 0)
    df = df[keep]
    if max_utts is not None and len(df) > max_utts:
        per_group = math.ceil(max_utts / len(group_names))  # stratified, so every group stays represented
        df = pd.concat([g.sample(n=min(len(g), per_group), random_state=seed)
                        for _, g in df.groupby(group_key)])
    df["group_id"] = df[group_key].map({g: i for i, g in enumerate(group_names)}).astype(int)
    return df.sort_values("utt_id").reset_index(drop=True)


def zero_mean_unit_var(x: np.ndarray) -> np.ndarray:
    # identical to Wav2Vec2FeatureExtractor normalisation of an unpadded utterance
    return (x - x.mean()) / np.sqrt(x.var() + 1e-7)


class AsrDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: str | Path, tokenizer, normalize: bool = True):
        self.df = df.reset_index(drop=True)
        self.root = Path(data_root)
        self.tokenizer = tokenizer
        self.normalize = normalize
        self.durations = self.df["duration"].to_numpy(dtype=np.float64)
        self.group_ids = self.df["group_id"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        wav, sr = sf.read(self.root / row["path"], dtype="float32")
        if sr != 16000:
            raise ValueError(f"{row['path']}: expected 16 kHz audio, got {sr}")
        if self.normalize:
            wav = zero_mean_unit_var(wav)
        labels = self.tokenizer(row["text"]).input_ids
        return {"input_values": wav, "labels": labels, "group_id": int(row["group_id"]),
                "utt_id": row["utt_id"]}


def collate(batch: list[dict]) -> dict:
    """Zero-pad waveforms. No attention mask: wav2vec2-base (group-norm feature extractor) is meant to be fed
    zero-padded input without one; true lengths are kept to compute CTC input lengths."""
    lengths = [len(b["input_values"]) for b in batch]
    inputs = torch.zeros(len(batch), max(lengths), dtype=torch.float32)
    for i, b in enumerate(batch):
        inputs[i, : lengths[i]] = torch.from_numpy(b["input_values"])
    label_lengths = [len(b["labels"]) for b in batch]
    labels = torch.zeros(len(batch), max(label_lengths), dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, : label_lengths[i]] = torch.tensor(b["labels"], dtype=torch.long)
    return {
        "input_values": inputs,
        "input_lengths": torch.tensor(lengths, dtype=torch.long),
        "labels": labels,
        "label_lengths": torch.tensor(label_lengths, dtype=torch.long),
        "group_ids": torch.tensor([b["group_id"] for b in batch], dtype=torch.long),
        "utt_ids": [b["utt_id"] for b in batch],
    }
