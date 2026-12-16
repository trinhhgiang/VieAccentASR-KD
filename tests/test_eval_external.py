"""eval_external: the backend-independent part (test guard, normalisation, metrics, benchmark) with a fake backend.

The real backends (Whisper, ChunkFormer, sherpa-onnx) need network and large models; they are tried on real audio
before each Kaggle session instead.
"""

import json

import pandas as pd
import pytest
from conftest import CONFIGS

from vieasr_kd import eval_external


class FakeBackend:
    """Returns the reference with punctuation/case noise, and a digit for every utterance of one region."""

    n_params = 1234

    def __init__(self, model, device, threads, batch_size):
        self.model = model
        self.device = device
        self.refs = {}

    def transcribe(self, paths):
        out = []
        for p in paths:
            ref = self.refs.get(p.name, "")
            out.append(("Xin 5 " if "North" in p.name else "") + ref.capitalize() + ".")
        return out


@pytest.fixture
def fake(monkeypatch, synthetic_data):
    df = pd.read_csv(synthetic_data / "manifest.csv")
    refs = {p.split("/")[-1]: t for p, t in zip(df["path"], df["text"], strict=True)}

    def make(model, device, threads, batch_size):
        b = FakeBackend(model, device, threads, batch_size)
        b.refs = refs
        return b

    monkeypatch.setitem(eval_external.BACKENDS, "fake", make)
    return synthetic_data


def _args(data, out, *extra):
    return ["--backend", "fake", "--model", "m", "--config", str(CONFIGS / "base.yaml"), "--data-root", str(data),
            "--out", str(out), *extra]


def test_refuses_test_split_without_final(fake, tmp_path):
    with pytest.raises(SystemExit, match="--final"):
        eval_external.main(_args(fake, tmp_path, "--split", "test"))


def test_scores_with_project_normalisation(fake, tmp_path):
    eval_external.main(_args(fake, tmp_path, "--split", "valid"))
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["backend"] == "fake" and m["model"] == "m" and m["n_params"] == 1234
    assert m["groups"]["Central"]["wer"] == 0.0 and m["groups"]["South"]["wer"] == 0.0   # case/punct removed
    assert m["groups"]["North"]["wer"] > 0.0                                               # "xin 5" inserted
    assert m["digit_rate"] == pytest.approx(1 / 3)
    pred = pd.read_json(tmp_path / "predictions.jsonl", lines=True)
    assert {"utt_id", "region", "speaker_id", "ref", "hyp", "raw_hyp", "word_err"} <= set(pred.columns)
    assert pred["raw_hyp"].str.endswith(".").all() and not pred["hyp"].str.contains(r"\.").any()


def test_final_test_and_benchmark(fake, tmp_path):
    eval_external.main(_args(fake, tmp_path, "--split", "test", "--final", "--benchmark", "--repeats", "2"))
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["split"] == "test"
    b = m["benchmark_cpu"]
    assert b["threads"] == 4 and b["audio_s"] > 0 and b["rtf"] >= 0 and b["utt_id"]
