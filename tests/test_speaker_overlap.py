import pandas as pd
import pytest

from vieasr_kd.data.prepare_vimd import MANIFEST_COLUMNS, merge_manifest, resolve_speaker_overlap


def _df(rows):
    base = dict.fromkeys(MANIFEST_COLUMNS, "")
    return pd.DataFrame([{**base, "duration": 3.6, **r} for r in rows], columns=MANIFEST_COLUMNS)


ROWS = [
    {"utt_id": "a1", "split": "train", "speaker_id": "A"},   # A: train + test -> drop from train
    {"utt_id": "a2", "split": "test", "speaker_id": "A"},
    {"utt_id": "b1", "split": "valid", "speaker_id": "B"},   # B: valid + test -> drop from valid
    {"utt_id": "b2", "split": "test", "speaker_id": "B"},
    {"utt_id": "c1", "split": "train", "speaker_id": "C"},   # C: train + valid -> drop from train
    {"utt_id": "c2", "split": "valid", "speaker_id": "C"},
    {"utt_id": "d1", "split": "train", "speaker_id": "D"},   # D: no overlap
]


def test_resolve_keeps_test_then_valid_intact():
    out, dropped = resolve_speaker_overlap(_df(ROWS))
    assert sorted(out["utt_id"]) == ["a2", "b2", "c2", "d1"]
    assert {(d["speaker_id"], d["kept_in"], d["dropped_from"]) for d in dropped} == {
        ("A", "test", "train"), ("B", "test", "valid"), ("C", "valid", "train")}
    assert (out.groupby("speaker_id")["split"].nunique() == 1).all()


def test_merge_manifest_modes(tmp_path):
    (tmp_path / "manifests").mkdir()
    _df(ROWS).to_csv(tmp_path / "manifests" / "part.csv", index=False)
    with pytest.raises(ValueError, match="speaker leakage"):
        merge_manifest(tmp_path, speaker_overlap="error")
    summary = merge_manifest(tmp_path)  # default: drop
    assert summary["speaker_overlap_in_source"] == 3 and summary["speaker_overlap_across_splits"] == 0
    assert len(summary["speaker_overlap_dropped"]) == 3 and summary["n_utts"] == 4
    assert len(pd.read_csv(tmp_path / "manifest.csv")) == 4
    assert merge_manifest(tmp_path, speaker_overlap="allow")["speaker_overlap_across_splits"] == 3
