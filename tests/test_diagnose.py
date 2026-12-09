"""Phase-0 diagnostics end to end on CPU with tiny models (no downloads)."""

import json

import pytest
from conftest import CONFIGS, debug_overrides

from vieasr_kd import diagnose, evaluate
from vieasr_kd.config import load_config
from vieasr_kd.train import train


@pytest.fixture(scope="module")
def runs(synthetic_data, tmp_path_factory):
    root = tmp_path_factory.mktemp("diag_runs")
    teacher = train(load_config(CONFIGS / "teacher_ctc_dro.yaml", debug_overrides(synthetic_data, root)))
    evaluate.main(["--run", str(teacher), "--split", "valid", "--data-root", str(synthetic_data)])
    over = debug_overrides(synthetic_data, root, "model.student_keep_layers=[1,3]")
    hard = train(load_config(CONFIGS / "student_hard.yaml", over))
    kd = train(load_config(CONFIGS / "student_kd.yaml", over))
    return teacher, hard, kd


def test_diagnose_all_parts(synthetic_data, runs, tmp_path):
    teacher, hard, kd = runs
    out = tmp_path / "diag"
    diagnose.main(["--teacher", str(teacher), "--students", str(hard), str(kd), "--out", str(out),
                   "--data-root", str(synthetic_data), "--device", "cpu", "--no-fp16", "--train-utts", "12",
                   "--init-layers", "1,3", "0,1", "--grad-batches", "2"])
    res = json.loads((out / "diagnose.json").read_text())
    assert res["train_utts"] == 12 and set(res["train_per_group"].values()) == {4}

    d1 = res["d1"]
    assert set(d1) == {teacher.name, hard.name, kd.name}
    assert d1[teacher.name]["valid"] is not None and "all" in d1[teacher.name]["gen_gap"]
    assert d1[hard.name]["valid"] is None   # students were not scored on valid in this test

    assert set(res["d2"]) == {"1,3", "0,1"}

    for split in ("train", "valid"):
        a = res["d3"][split]["all"]
        assert 0.0 <= a["teacher_blank_share"] <= 1.0 and a["teacher_entropy_t2"] >= a["teacher_entropy_t1"] - 1e-6
        assert set(a["students"]) == {hard.name, kd.name}
        for s in a["students"].values():
            assert 0.0 <= s["agree"] <= 1.0
        assert sum(res["d3"][split][g]["frames"] for g in ("North", "Central", "South")) == a["frames"]

    d4 = res["d4"]
    assert set(d4) == {kd.name}   # only KD students have KD terms
    r = d4[kd.name]
    assert set(r["norm_share"]) == {"ctc", "kl", "feat"} and r["batches"] == 2
    assert sum(r["norm_share"].values()) == pytest.approx(1.0)
    assert sum(r["value_share"].values()) == pytest.approx(1.0)
    assert all(-1.0 <= r[k] <= 1.0 for k in r if k.startswith("cos_"))


def test_train_log_has_no_gpu_memory_on_cpu(runs):
    _, _, kd = runs
    rows = [json.loads(x) for x in (kd / "train_log.jsonl").read_text().splitlines()]
    assert all("max_mem_gb" not in r for r in rows if r["type"] == "train")
