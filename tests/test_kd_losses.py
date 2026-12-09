import torch
import torch.nn.functional as F

from vieasr_kd.losses.kd import (
    combined_kd_per_utt,
    ctc_per_utt,
    feature_cosine_per_utt,
    frame_mask,
    kl_frame_selection,
    logit_kl_per_utt,
)

BLANK = 4


def test_frame_mask():
    m = frame_mask(torch.tensor([2, 4]), 4)
    assert m.tolist() == [[True, True, False, False], [True, True, True, True]]


def test_ctc_per_utt_is_unreduced_sum():
    torch.manual_seed(0)
    logits = torch.randn(2, 20, 5)
    labels = torch.tensor([[0, 1, 2], [1, 3, 0]])
    frames, llen = torch.tensor([20, 15]), torch.tensor([3, 2])
    got = ctc_per_utt(logits, labels, frames, llen, BLANK)
    ref = F.ctc_loss(F.log_softmax(logits, -1).transpose(0, 1), labels, frames, llen, blank=BLANK,
                     reduction="sum", zero_infinity=True)
    assert got.shape == (2,) and torch.isclose(got.sum(), ref)


def test_kl_zero_for_identical_and_respects_mask():
    torch.manual_seed(0)
    t = torch.randn(2, 6, 5)
    mask = frame_mask(torch.tensor([6, 3]), 6)
    assert torch.allclose(logit_kl_per_utt(t, t, mask, 2.0, BLANK, False), torch.zeros(2), atol=1e-6)
    s = t.clone()
    s[1, 4:] += 5.0  # differences only on padded frames of utterance 1
    kl = logit_kl_per_utt(s, t, mask, 2.0, BLANK, False)
    assert kl[1].abs() < 1e-6


def test_blank_elimination_skips_teacher_blank_frames():
    t = torch.zeros(1, 3, 5)
    t[0, :, BLANK] = 10.0  # teacher predicts blank everywhere
    s = torch.randn(1, 3, 5)
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert logit_kl_per_utt(s, t, mask, 1.0, BLANK, True).item() == 0.0
    assert logit_kl_per_utt(s, t, mask, 1.0, BLANK, False).item() > 0.0


def test_feature_cosine():
    h = tuple(torch.randn(2, 4, 8) for _ in range(3))
    mask = torch.ones(2, 4, dtype=torch.bool)
    assert torch.allclose(feature_cosine_per_utt(h, h, [(1, 1), (2, 2)], mask), torch.zeros(2), atol=1e-6)
    neg = tuple(-x for x in h)
    assert torch.allclose(feature_cosine_per_utt(h, neg, [(1, 1)], mask), torch.full((2,), 8.0), atol=1e-5)


def test_combined_weights():
    ctc, kl, feat = torch.tensor([10.0]), torch.tensor([4.0]), torch.tensor([2.0])
    assert combined_kd_per_utt(ctc, kl, feat, 0.5, 1.0, 1.0).item() == 5.0 + 2.0 + 2.0
    assert combined_kd_per_utt(ctc, kl, feat, 1.0, 1.0, 0.0).item() == 10.0
    assert combined_kd_per_utt(ctc, None, None, 0.5, 1.0, 1.0).item() == 5.0


def _teacher_with_spikes(spikes, T=10, V=5):
    t = torch.zeros(1, T, V)
    t[0, :, BLANK] = 10.0
    for f in spikes:
        t[0, f, BLANK] = 0.0
        t[0, f, 1] = 10.0
    return t


def test_blank_neighbors_zero_is_plain_blank_elimination():
    torch.manual_seed(0)
    t, s = torch.randn(2, 8, 5), torch.randn(2, 8, 5)
    mask = frame_mask(torch.tensor([8, 5]), 8)
    old = logit_kl_per_utt(s, t, mask, 2.0, BLANK, True)
    assert torch.equal(logit_kl_per_utt(s, t, mask, 2.0, BLANK, True, 0), old)
    assert torch.equal(kl_frame_selection(t, mask, BLANK, True, 0), mask & (t.argmax(-1) != BLANK))


def test_blank_neighbors_widen_spikes_within_length():
    t = _teacher_with_spikes([2, 3, 8])
    mask = frame_mask(torch.tensor([9]), 10)   # frame 9 is padding
    sel = kl_frame_selection(t, mask, BLANK, True, 1)[0].tolist()
    assert sel == [False, True, True, True, True, False, False, True, True, False]
    sel2 = kl_frame_selection(t, mask, BLANK, True, 2)[0].tolist()
    assert sel2 == [True, True, True, True, True, True, True, True, True, False]
    assert kl_frame_selection(t, mask, BLANK, False, 1).equal(mask)   # no elimination: every real frame


def test_blank_neighbors_add_kl_on_neighbouring_blank_frames():
    t = _teacher_with_spikes([4])
    s = torch.zeros(1, 10, 5)                 # student never predicts blank: wrong on teacher-blank frames
    mask = torch.ones(1, 10, dtype=torch.bool)
    kl0 = logit_kl_per_utt(s, t, mask, 1.0, BLANK, True, 0)
    kl1 = logit_kl_per_utt(s, t, mask, 1.0, BLANK, True, 1)
    per_frame = logit_kl_per_utt(s, t, mask, 1.0, BLANK, False) / 10   # identical KL on every blank frame
    assert torch.allclose(kl1 - kl0, 2 * per_frame, rtol=1e-4)
