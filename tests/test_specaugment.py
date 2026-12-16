"""SpecAugment feature masking keys: off (null = keep the checkpoint's value) by default, applied when set."""

from conftest import CONFIGS, debug_overrides

from vieasr_kd.config import load_config
from vieasr_kd.models.teacher import TINY, load_ctc_model, load_processor
from vieasr_kd.train import build_models


def test_defaults_leave_checkpoint_masking_untouched():
    for name in ["base", "student_hard", "student_kd", "student_grkd", "teacher_ctc_dro"]:
        cfg = load_config(CONFIGS / f"{name}.yaml", ["model.init_from=/x"])
        assert cfg.model.mask_feature_prob is None
        assert cfg.model.mask_feature_length is None
    model = load_ctc_model(TINY)
    reference = load_ctc_model(TINY, mask_feature_prob=None, mask_feature_length=None)
    assert model.config.mask_feature_prob == reference.config.mask_feature_prob == 0.0


def test_load_ctc_model_applies_feature_masking():
    model = load_ctc_model(TINY, mask_time_prob=0.25, mask_feature_prob=0.1, mask_feature_length=4)
    assert model.config.mask_time_prob == 0.25
    assert model.config.mask_feature_prob == 0.1
    assert model.config.mask_feature_length == 4


def _student(synthetic_data, tmp_path, *extra):
    cfg = load_config(CONFIGS / "student_hard.yaml",
                      debug_overrides(synthetic_data, tmp_path, "model.student_keep_layers=[1,3]", *extra))
    student, teacher = build_models(cfg, load_processor(TINY), resume=None)
    return student


def test_student_gets_feature_masking_only_when_set(synthetic_data, tmp_path):
    default = _student(synthetic_data, tmp_path / "a")
    assert default.config.mask_feature_prob == 0.0
    assert default.config.mask_time_prob == 0.05
    masked = _student(synthetic_data, tmp_path / "b", "model.mask_time_prob=0.25",
                      "model.mask_feature_prob=0.1", "model.mask_feature_length=4")
    assert masked.config.mask_time_prob == 0.25
    assert masked.config.mask_feature_prob == 0.1
    assert masked.config.mask_feature_length == 4
