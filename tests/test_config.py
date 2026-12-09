import pytest
from conftest import CONFIGS
from omegaconf.errors import ConfigKeyError

from vieasr_kd.config import load_config, run_dir


def test_experiment_overrides_base_and_cli():
    cfg = load_config(CONFIGS / "teacher_ctc_dro.yaml", ["seed=3", "optim.lr=1e-3", "paths.output_root=/tmp/o"])
    assert cfg.dro.mode == "ctc_dro" and cfg.batching.sampler == "group_duration"
    assert cfg.seed == 3 and cfg.optim.lr == 1e-3
    assert str(run_dir(cfg)) == "/tmp/o/teacher_ctc_dro_s3"


def test_typo_in_override_is_rejected():
    with pytest.raises(ConfigKeyError):
        load_config(CONFIGS / "teacher_erm.yaml", ["optim.lrr=1"])


def test_student_requires_teacher_checkpoint(monkeypatch):
    monkeypatch.delenv("TEACHER_CKPT", raising=False)
    with pytest.raises(ValueError, match="TEACHER_CKPT"):
        load_config(CONFIGS / "student_grkd.yaml")
    monkeypatch.setenv("TEACHER_CKPT", "/some/run/best")
    assert load_config(CONFIGS / "student_grkd.yaml").model.init_from == "/some/run/best"


def test_invalid_choice_is_rejected():
    with pytest.raises(ValueError, match="dro.mode"):
        load_config(CONFIGS / "teacher_erm.yaml", ["dro.mode=bogus"])


def test_debug_shrinks_run():
    cfg = load_config(CONFIGS / "teacher_erm.yaml", ["debug=true"])
    assert cfg.optim.max_steps <= 10 and cfg.data.max_utts_per_split is not None


def test_command_line_beats_debug_defaults():
    cfg = load_config(CONFIGS / "teacher_erm.yaml", ["debug=true", "optim.max_steps=9"])
    assert cfg.optim.max_steps == 9


def test_new_kd_and_dro_options_are_accepted():
    cfg = load_config(CONFIGS / "teacher_erm.yaml", ["dro.mode=balanced", "kd.blank_neighbors=1"])
    assert cfg.dro.mode == "balanced" and cfg.kd.blank_neighbors == 1
