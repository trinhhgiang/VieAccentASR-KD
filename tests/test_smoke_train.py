"""End-to-end CPU smoke tests with a tiny randomly initialised wav2vec2 (no downloads)."""

import json

import pytest
import torch
from conftest import CONFIGS, debug_overrides

from vieasr_kd import benchmark, evaluate
from vieasr_kd.config import load_config
from vieasr_kd.train import train


def _log(run):
    return [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("config", ["teacher_erm", "teacher_naive_dro", "teacher_ctc_dro"])
def test_teacher_runs_and_checkpoints(synthetic_data, tmp_path, config):
    cfg = load_config(CONFIGS / f"{config}.yaml", debug_overrides(synthetic_data, tmp_path))
    run = train(cfg)
    assert (run / "best" / "info.json").is_file()
    assert (run / "last" / "trainer_state.pt").is_file()
    assert (run / "config.yaml").is_file() and (run / "run_meta.json").is_file()
    evals = [r for r in _log(run) if r["type"] == "eval"]
    assert evals and set(evals[-1]["groups"]) == {"North", "Central", "South"}
    q = [r["q"] for r in _log(run) if r["type"] == "train"][-1]
    if cfg.dro.mode == "none":
        assert q == pytest.approx([1 / 3] * 3, abs=1e-5)
    assert sum(q) == pytest.approx(1.0, abs=1e-5)  # logged values are rounded


@pytest.mark.parametrize("config,extra", [("student_hard", []), ("student_kd", []), ("student_grkd", []),
                                          ("student_grkd", ["dro.signal=ctc"]),
                                          ("student_kd", ["kd.blank_neighbors=1"]),
                                          ("student_kd", ["dro.mode=balanced"]),
                                          ("student_kd", ["kd.feature_layers=last", "kd.feature_stage_steps=3",
                                                          "kd.carl_ctc=0.5", "kd.carl_kl=0.5"]),
                                          ("student_kd", ["kd.alpha_ctc=0", "kd.w_feature=0", "kd.blank_neighbors=2",
                                                          "kd.temperature=1.0"]),
                                          ("student_hard", ["model.mask_time_prob=0.25", "model.mask_feature_prob=0.1",
                                                            "model.mask_feature_length=4"])])
def test_student_runs(synthetic_data, tmp_path, config, extra):
    cfg = load_config(CONFIGS / f"{config}.yaml",
                      debug_overrides(synthetic_data, tmp_path, "model.student_keep_layers=[1,3]", *extra))
    run = train(cfg)
    assert (run / "best").is_dir()
    entries = [r for r in _log(run) if r["type"] == "train"]
    if cfg.kd.enabled:
        assert ("kl" in entries[-1]) == (cfg.kd.w_logit > 0) and ("feat" in entries[-1]) == (cfg.kd.w_feature > 0)
        assert cfg.kd.w_logit == 0 or 0.0 <= entries[-1]["kl_sel"] <= 1.0
    if cfg.kd.feature_stage_steps:   # logged at step 1 (stage 1) and at the last step (stage 2, CARL terms on)
        assert entries[0]["stage"] == 1 and "carl_ctc" not in entries[0]
        assert entries[-1]["stage"] == 2 and "carl_ctc" in entries[-1] and "carl_kl" in entries[-1]
    if cfg.dro.mode == "balanced":   # fixed q from training hours, never updated
        assert len({tuple(r["q"]) for r in entries}) == 1 and entries[0]["q"] != [round(1 / 3, 6)] * 3
    from vieasr_kd.models.teacher import load_ctc_model
    assert load_ctc_model(str(run / "best"), freeze_feature_encoder=False).config.num_hidden_layers == 2


def test_resume_continues_from_last(synthetic_data, tmp_path):
    over = debug_overrides(synthetic_data, tmp_path)
    run = train(load_config(CONFIGS / "teacher_ctc_dro.yaml", over))
    state = torch.load(run / "last" / "trainer_state.pt", weights_only=False)
    assert state["step"] == 6
    train(load_config(CONFIGS / "teacher_ctc_dro.yaml", [*over, "optim.max_steps=9"]))  # auto-resume
    steps = [r["step"] for r in _log(run) if r["type"] == "train"]
    assert steps[-1] == 9 and steps.count(1) == 1  # did not restart from step 1
    state2 = torch.load(run / "last" / "trainer_state.pt", weights_only=False)
    assert state2["step"] == 9 and state2["weighter"]["num_updates"] >= state["weighter"]["num_updates"]


def test_time_budget_stops_cleanly(synthetic_data, tmp_path):
    cfg = load_config(CONFIGS / "teacher_erm.yaml",
                      debug_overrides(synthetic_data, tmp_path, "runtime.time_budget_hours=0.0"))
    run = train(cfg)
    assert torch.load(run / "last" / "trainer_state.pt", weights_only=False)["step"] == 1


def test_evaluate_and_benchmark_cli(synthetic_data, tmp_path):
    run = train(load_config(CONFIGS / "teacher_erm.yaml", debug_overrides(synthetic_data, tmp_path)))
    evaluate.main(["--run", str(run), "--split", "valid", "--data-root", str(synthetic_data)])
    m = json.loads((run / "eval" / "valid" / "metrics.json").read_text())
    assert set(m["groups"]) == {"North", "Central", "South"} and "ci95" in m
    assert (run / "eval" / "valid" / "predictions.jsonl").is_file()
    with pytest.raises(SystemExit):
        evaluate.main(["--run", str(run), "--split", "test"])
    evaluate.main(["--run", str(run), "--split", "test", "--final", "--quantize", "int8",
                   "--data-root", str(synthetic_data)])
    assert (run / "eval" / "test_int8" / "metrics.json").is_file()
    benchmark.main(["--run", str(run), "--devices", "cpu", "--quantize", "int8", "--durations", "1",
                    "--repeats", "1", "--warmup", "0", "--threads", "1"])
    eff = json.loads((run / "efficiency.json").read_text())
    assert eff["size_mb"]["int8"] < eff["size_mb"]["fp32"]
