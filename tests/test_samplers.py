import numpy as np
import pytest

from vieasr_kd.data.samplers import (
    DurationBatchSampler,
    FixedBatchSampler,
    GroupDurationBatchSampler,
    eval_batches,
    pack_first_fit,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    groups = np.array([0] * 60 + [1] * 30 + [2] * 15)
    durations = rng.uniform(2, 30, size=len(groups))
    return durations, groups


def _covers_once(batches, n):
    flat = [i for b in batches for i in b]
    return sorted(flat) == list(range(n))


def test_pack_first_fit_respects_target():
    d = np.array([10, 9, 8, 7, 3, 2, 40])
    bins = pack_first_fit(list(range(len(d))), d, 20)
    assert _covers_once(bins, len(d))
    for b in bins:
        assert d[b].sum() <= 20 or len(b) == 1  # an oversize item sits alone


def test_group_duration_batches_are_single_group(data):
    durations, groups = data
    s = GroupDurationBatchSampler(durations, groups, target_seconds=100, seed=0)
    batches = s.epoch_batches(0)
    assert _covers_once(batches, len(durations))
    for b in batches:
        assert len(set(groups[b])) == 1
        assert durations[b].sum() <= 100 or len(b) == 1
    assert len(batches) == len(s)


def test_group_duration_interleaves_groups(data):
    durations, groups = data
    batches = GroupDurationBatchSampler(durations, groups, 100, seed=0).epoch_batches(0)
    first_half = {int(groups[b[0]]) for b in batches[: len(batches) // 2]}
    assert first_half == {0, 1, 2}  # every group appears early, not one group after another


def test_samplers_deterministic_per_epoch(data):
    durations, groups = data
    for s in [GroupDurationBatchSampler(durations, groups, 100, seed=1), DurationBatchSampler(durations, 100, 1),
              FixedBatchSampler(durations, 4, 1)]:
        assert s.epoch_batches(2) == s.epoch_batches(2)
        assert s.epoch_batches(2) != s.epoch_batches(3)
        assert _covers_once(s.epoch_batches(0), len(durations))


def test_fixed_batch_size(data):
    durations, _ = data
    batches = FixedBatchSampler(durations, 4, 0).epoch_batches(0)
    assert sum(len(b) == 4 for b in batches) >= len(batches) - 3  # only window remainders may be smaller


def test_eval_batches_deterministic(data):
    durations, _ = data
    assert eval_batches(durations, 60) == eval_batches(durations, 60)
