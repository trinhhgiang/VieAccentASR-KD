import math

import pytest

from vieasr_kd.metrics import bootstrap, fairness, paired_bootstrap, summarize, utterance_errors


@pytest.fixture
def scored():
    refs = ["a b c d", "a b", "x y z", "x y", "m n o p", "m n"]
    hyps = ["a b c d", "a c", "x y", "", "m n o p", "m n"]
    df = utterance_errors(refs, hyps)
    df["utt_id"] = [f"u{i}" for i in range(6)]
    df["region"] = ["North", "North", "Central", "Central", "South", "South"]
    df["speaker_id"] = ["s1", "s2", "s3", "s4", "s5", "s6"]
    return df


def test_utterance_errors_counts(scored):
    assert scored["word_err"].tolist() == [0, 1, 1, 2, 0, 0]
    assert scored["word_n"].tolist() == [4, 2, 3, 2, 4, 2]


def test_summarize_group_and_fairness(scored):
    s = summarize(scored, ["North", "Central", "South"])
    assert math.isclose(s["groups"]["North"]["wer"], 1 / 6)
    assert math.isclose(s["groups"]["Central"]["wer"], 3 / 5)
    assert s["groups"]["South"]["wer"] == 0.0
    assert s["worst_group"] == "Central"
    assert math.isclose(s["gap"], 0.6) and math.isclose(s["wer"], 4 / 17)
    assert math.isclose(s["macro_wer"], (1 / 6 + 3 / 5) / 3)


def test_fairness_rel_gap():
    f = fairness({"A": 0.1, "B": 0.15})
    assert math.isclose(f["gap"], 0.05) and math.isclose(f["rel_gap"], 0.5) and f["worst_group"] == "B"


def test_bootstrap_ci_brackets_point(scored):
    ci = bootstrap(scored, ["North", "Central", "South"], n=200, seed=0)
    s = summarize(scored, ["North", "Central", "South"])
    lo, hi = ci["gap"]
    assert lo <= s["gap"] <= hi


def test_paired_bootstrap_identical_runs(scored):
    res = paired_bootstrap(scored, scored.copy(), ["North", "Central", "South"], "gap", n=100)
    assert res["mean_diff"] == 0.0 and res["ci95"] == [0.0, 0.0]


def test_paired_bootstrap_requires_same_utts(scored):
    with pytest.raises(ValueError):
        paired_bootstrap(scored, scored.iloc[:3], ["North", "Central", "South"])


def test_paired_bootstrap_detects_better_run(scored):
    better = scored.copy()
    better["word_err"] = 0
    res = paired_bootstrap(better, scored, ["North", "Central", "South"], "worst_wer", n=200)
    assert res["mean_diff"] < 0 and res["p_value"] < 0.05
