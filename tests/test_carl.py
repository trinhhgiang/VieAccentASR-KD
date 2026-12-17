"""Full CARL (Tian et al., Interspeech 2022) and the two-stage schedule, checked on compute_losses directly with
a tiny randomly initialised teacher/student pair. With every new key at its default the loss must equal the
pre-CARL formula exactly."""

from contextlib import nullcontext

import pytest
import torch
from conftest import CONFIGS

from vieasr_kd.config import load_config
from vieasr_kd.losses.group_dro import GroupWeighter
from vieasr_kd.losses.kd import (
    combined_kd_per_utt,
    ctc_per_utt,
    feature_cosine_per_utt,
    frame_mask,
    logit_kl_per_utt,
)
from vieasr_kd.models.student import build_student, hidden_layer_map
from vieasr_kd.models.teacher import TINY, blank_id, load_ctc_model, load_processor
from vieasr_kd.train import compute_losses

KEEP = [1, 3]


def _cfg(*extra):
    return load_config(CONFIGS / "student_kd.yaml",
                       ["model.teacher_name=__tiny__", "debug=true", f"model.student_keep_layers={KEEP}", *extra])


@pytest.fixture()
def pair():
    torch.manual_seed(0)
    teacher = load_ctc_model(TINY, processor=load_processor(TINY)).eval()
    student = build_student(teacher, KEEP).eval()   # eval: no dropout, so two forward passes agree
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, student


@pytest.fixture()
def batch(pair):
    teacher, _ = pair
    g = torch.Generator().manual_seed(1)
    blank = blank_id(teacher)
    labels = torch.randint(0, teacher.config.vocab_size, (2, 3), generator=g)
    labels[labels == blank] = (blank + 1) % teacher.config.vocab_size
    return {"input_values": torch.randn(2, 16000, generator=g), "labels": labels,
            "label_lengths": torch.tensor([3, 2]), "group_ids": torch.tensor([0, 2]),
            "input_lengths": torch.tensor([16000, 12000])}


def _run(cfg, pair, batch, step=0):
    teacher, student = pair
    w = GroupWeighter(3, mode="none")
    return compute_losses(cfg, student, teacher, batch, torch.device("cpu"), w, nullcontext,
                          hidden_layer_map(KEEP), step=step)


def _reference_parts(cfg, pair, batch):
    """The pre-CARL loss, recomputed from the loss functions."""
    teacher, student = pair
    x = batch["input_values"]
    out = student(x, output_hidden_states=True)
    with torch.no_grad():
        t_out = teacher(x, output_hidden_states=True)
    frames = student._get_feat_extract_output_lengths(batch["input_lengths"])
    blank = blank_id(student)
    mask = frame_mask(frames, out.logits.shape[1])
    ctc = ctc_per_utt(out.logits, batch["labels"], frames, batch["label_lengths"], blank)
    kl = logit_kl_per_utt(out.logits, t_out.logits, mask, cfg.kd.temperature, blank, cfg.kd.blank_elimination,
                          cfg.kd.blank_neighbors)
    feat_all = feature_cosine_per_utt(out.hidden_states, t_out.hidden_states, hidden_layer_map(KEEP), mask)
    feat_last = feature_cosine_per_utt(out.hidden_states, t_out.hidden_states, hidden_layer_map(KEEP)[-1:], mask)
    st_logits = teacher.lm_head(out.hidden_states[-1])
    carl_ctc = ctc_per_utt(st_logits, batch["labels"], frames, batch["label_lengths"], blank)
    carl_kl = logit_kl_per_utt(st_logits, t_out.logits, mask, cfg.kd.temperature, blank, True,
                               cfg.kd.blank_neighbors)
    return dict(ctc=ctc, kl=kl, feat_all=feat_all, feat_last=feat_last, carl_ctc=carl_ctc, carl_kl=carl_kl)


def test_new_keys_default_to_the_old_loss(pair, batch):
    cfg = _cfg()
    assert cfg.kd.carl_ctc == 0 and cfg.kd.carl_kl == 0 and cfg.kd.feature_stage_steps == 0
    assert cfg.kd.feature_layers == "all"
    _, stats = _run(cfg, pair, batch)
    r = _reference_parts(cfg, pair, batch)
    ref = combined_kd_per_utt(r["ctc"], r["kl"], r["feat_all"], cfg.kd.alpha_ctc, cfg.kd.w_logit, cfg.kd.w_feature)
    assert stats["loss_per_utt"] == pytest.approx(ref.mean().item(), rel=1e-6)
    assert "carl_ctc" not in stats and "stage" not in stats


def test_carl_branch_uses_the_frozen_teacher_classifier(pair, batch):
    cfg = _cfg("kd.carl_ctc=0.5", "kd.carl_kl=0.25")
    loss, stats = _run(cfg, pair, batch)
    r = _reference_parts(cfg, pair, batch)
    base = combined_kd_per_utt(r["ctc"], r["kl"], r["feat_all"], cfg.kd.alpha_ctc, cfg.kd.w_logit, cfg.kd.w_feature)
    ref = base + 0.5 * r["carl_ctc"] + 0.25 * r["carl_kl"]
    assert stats["loss_per_utt"] == pytest.approx(ref.mean().item(), rel=1e-6)
    assert stats["carl_ctc"] == pytest.approx(r["carl_ctc"].mean().item(), rel=1e-6)
    assert stats["carl_kl"] == pytest.approx(r["carl_kl"].mean().item(), rel=1e-6)
    loss.backward()
    teacher, student = pair
    assert all(p.grad is None for p in teacher.parameters())
    assert student.wav2vec2.encoder.layers[-1].attention.q_proj.weight.grad.abs().sum() > 0


def test_carl_kl_always_eliminates_blank_frames(pair, batch):
    """L_CARL-BE is defined with blank-frame elimination (Eq. 9), whatever kd.blank_elimination says."""
    cfg = _cfg("kd.carl_kl=1.0", "kd.blank_elimination=false", "kd.w_logit=0", "kd.w_feature=0")
    _, stats = _run(cfg, pair, batch)
    r = _reference_parts(cfg, pair, batch)
    assert stats["carl_kl"] == pytest.approx(r["carl_kl"].mean().item(), rel=1e-6)


def test_feature_stage_trains_on_features_only(pair, batch):
    cfg = _cfg("kd.feature_stage_steps=5", "kd.feature_layers=last", "kd.carl_ctc=0.5", "kd.carl_kl=0.5")
    r = _reference_parts(cfg, pair, batch)
    _, s1 = _run(cfg, pair, batch, step=4)
    assert s1["stage"] == 1
    assert s1["loss_per_utt"] == pytest.approx((cfg.kd.w_feature * r["feat_last"]).mean().item(), rel=1e-6)
    _, s2 = _run(cfg, pair, batch, step=5)
    assert s2["stage"] == 2
    ref = (combined_kd_per_utt(r["ctc"], r["kl"], r["feat_last"], cfg.kd.alpha_ctc, cfg.kd.w_logit,
                               cfg.kd.w_feature) + 0.5 * r["carl_ctc"] + 0.5 * r["carl_kl"])
    assert s2["loss_per_utt"] == pytest.approx(ref.mean().item(), rel=1e-6)


def test_feature_layers_last_uses_only_the_encoder_output(pair, batch):
    cfg = _cfg("kd.feature_layers=last")
    _, stats = _run(cfg, pair, batch)
    r = _reference_parts(cfg, pair, batch)
    assert stats["feat"] == pytest.approx(r["feat_last"].mean().item(), rel=1e-6)


def test_hilmes_without_ctc_is_pure_kl(pair, batch):
    cfg = _cfg("kd.alpha_ctc=0", "kd.w_feature=0", "kd.blank_neighbors=2", "kd.temperature=1.0")
    _, stats = _run(cfg, pair, batch)
    r = _reference_parts(cfg, pair, batch)
    assert stats["loss_per_utt"] == pytest.approx(r["kl"].mean().item(), rel=1e-6)


@pytest.mark.parametrize("extra,msg", [
    (["kd.enabled=false", "kd.carl_ctc=0.5"], "kd.carl_"),
    (["kd.carl_kl=-1"], "kd.carl_"),
    (["kd.feature_stage_steps=3", "kd.w_feature=0"], "kd.feature_stage_steps"),
    (["kd.feature_stage_steps=100000"], "kd.feature_stage_steps"),
    (["kd.feature_layers=first"], "kd.feature_layers"),
])
def test_invalid_carl_settings_are_rejected(extra, msg):
    with pytest.raises(ValueError, match=msg):
        _cfg(*extra)
