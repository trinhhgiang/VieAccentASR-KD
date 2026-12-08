import pytest
import torch

from vieasr_kd.models.student import build_student, hidden_layer_map
from vieasr_kd.models.teacher import TINY, blank_id, load_ctc_model, load_processor


@pytest.fixture(scope="module")
def teacher():
    proc = load_processor(TINY)
    return load_ctc_model(TINY, processor=proc).eval()


def test_keeping_all_layers_reproduces_teacher(teacher):
    student = build_student(teacher, list(range(teacher.config.num_hidden_layers))).eval()
    x = torch.randn(2, 16000)
    with torch.no_grad():
        assert torch.allclose(student(x).logits, teacher(x).logits, atol=1e-6)


def test_selected_layers_are_copied(teacher):
    student = build_student(teacher, [1, 3])
    assert student.config.num_hidden_layers == 2
    for s, t in [(0, 1), (1, 3)]:
        ws = student.wav2vec2.encoder.layers[s].attention.q_proj.weight
        wt = teacher.wav2vec2.encoder.layers[t].attention.q_proj.weight
        assert torch.equal(ws, wt)
    assert torch.equal(student.lm_head.weight, teacher.lm_head.weight)
    assert blank_id(student) == blank_id(teacher)


def test_hidden_states_align_with_layer_map(teacher):
    keep = [1, 3]
    student = build_student(teacher, keep).eval()
    x = torch.randn(1, 16000)
    with torch.no_grad():
        hs = student(x, output_hidden_states=True).hidden_states
        ht = teacher(x, output_hidden_states=True).hidden_states
    # the input of the first student layer equals the teacher's (shared front-end)
    assert torch.allclose(hs[0], ht[0], atol=1e-6)
    assert hidden_layer_map(keep) == [(1, 2), (2, 4)]
    assert hs[-1].shape == ht[4].shape


def test_invalid_keep_layers(teacher):
    with pytest.raises(ValueError):
        build_student(teacher, [3, 1])
    with pytest.raises(ValueError):
        build_student(teacher, [0, 99])
