"""Batch construction. Every sampler exposes `epoch_batches(epoch) -> list[list[int]]`, deterministic in
(seed, epoch), so training can resume mid-epoch by skipping the batches already consumed.

- GroupDurationBatchSampler: CTC-DRO length-matched batching (Bartelds et al., `duration_batch_sampler.py`,
  Apache-2.0): each batch holds ONE group, filled by first-fit-decreasing bin packing up to a target total
  duration; batches of different groups are interleaved proportionally to their counts. Bins are built once
  (as in the original); bin order is reshuffled every epoch.
- DurationBatchSampler: same packing over all groups mixed (default batching for ERM / standard KD).
- FixedBatchSampler: fixed number of utterances per mixed batch (group DRO baseline in the CTC-DRO paper).
"""

from __future__ import annotations

import random

import numpy as np


def pack_first_fit(indices: list[int], durations: np.ndarray, target: float) -> list[list[int]]:
    """First-fit decreasing bin packing. An item longer than `target` gets a bin of its own."""
    order = sorted(indices, key=lambda i: durations[i], reverse=True)
    bins: list[list[int]] = []
    sizes: list[float] = []
    for i in order:
        d = float(durations[i])
        for b, s in enumerate(sizes):
            if s + d <= target:
                bins[b].append(i)
                sizes[b] += d
                break
        else:
            bins.append([i])
            sizes.append(d)
    return bins


class GroupDurationBatchSampler:
    def __init__(self, durations: np.ndarray, group_ids: np.ndarray, target_seconds: float, seed: int = 0):
        self.seed = seed
        groups = sorted(set(int(g) for g in group_ids))
        self.group_bins = {
            g: pack_first_fit([i for i, gi in enumerate(group_ids) if gi == g], durations, target_seconds)
            for g in groups
        }

    def __len__(self) -> int:
        return sum(len(b) for b in self.group_bins.values())

    def num_batches_per_group(self) -> dict[int, int]:
        return {g: len(b) for g, b in self.group_bins.items()}

    def epoch_batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed + epoch)
        per_group = []
        for g in sorted(self.group_bins):
            bins = [list(b) for b in self.group_bins[g]]
            rng.shuffle(bins)
            per_group.append(bins)
        min_len = min(len(b) for b in per_group)
        props = [len(b) // min_len for b in per_group]
        total = sum(len(b) for b in per_group)
        batches: list[list[int]] = []
        pos = [0] * len(per_group)
        while len(batches) < total:  # round-robin, `props[k]` batches of group k per round
            for k, bins in enumerate(per_group):
                for _ in range(props[k]):
                    if pos[k] < len(bins):
                        batches.append(bins[pos[k]])
                        pos[k] += 1
        chunk = sum(props)
        out: list[list[int]] = []
        for start in range(0, len(batches), chunk):
            block = batches[start:start + chunk]
            rng.shuffle(block)
            out.extend(block)
        return out


class DurationBatchSampler:
    def __init__(self, durations: np.ndarray, target_seconds: float, seed: int = 0):
        self.seed = seed
        self.bins = pack_first_fit(list(range(len(durations))), durations, target_seconds)

    def __len__(self) -> int:
        return len(self.bins)

    def epoch_batches(self, epoch: int) -> list[list[int]]:
        bins = [list(b) for b in self.bins]
        random.Random(self.seed + epoch).shuffle(bins)
        return bins


class FixedBatchSampler:
    """Random fixed-size batches; within a window of 50 batches utterances are length-sorted to limit padding."""

    def __init__(self, durations: np.ndarray, batch_size: int, seed: int = 0, window: int = 50):
        self.durations = durations
        self.batch_size = batch_size
        self.seed = seed
        self.window = window

    def __len__(self) -> int:
        return -(-len(self.durations) // self.batch_size)

    def epoch_batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed + epoch)
        idx = list(range(len(self.durations)))
        rng.shuffle(idx)
        span = self.batch_size * self.window
        batches = []
        for start in range(0, len(idx), span):
            block = sorted(idx[start:start + span], key=lambda i: self.durations[i])
            batches += [block[j:j + self.batch_size] for j in range(0, len(block), self.batch_size)]
        rng.shuffle(batches)
        return batches


def build_train_sampler(name: str, durations: np.ndarray, group_ids: np.ndarray, batch_seconds: float,
                        batch_size: int, seed: int):
    if name == "group_duration":
        return GroupDurationBatchSampler(durations, group_ids, batch_seconds, seed)
    if name == "duration":
        return DurationBatchSampler(durations, batch_seconds, seed)
    if name == "fixed":
        return FixedBatchSampler(durations, batch_size, seed)
    raise ValueError(f"unknown sampler {name!r}")


def eval_batches(durations: np.ndarray, target_seconds: float) -> list[list[int]]:
    """Deterministic batches for evaluation: identical composition for every model being compared."""
    return pack_first_fit(list(range(len(durations))), durations, target_seconds)
