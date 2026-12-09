import math

import pytest
import torch

from vieasr_kd.losses.group_dro import GroupWeighter


class ReferenceCTCDRO:
    """Group-weight logic of DROCTCLoss.forward from github.com/Bartelds/ctc-dro (Apache-2.0), transcribed
    statement by statement with the CTC computation factored out (it receives per-utterance losses)."""

    def __init__(self, dro_group_count, dro_step_size, dro_q_epsilon, smoothing):
        self.dro_group_count = dro_group_count
        self.dro_step_size = dro_step_size
        self.dro_q = torch.ones(dro_group_count, dtype=torch.float64) * 1.0 / dro_group_count
        self.dro_q_epsilon = dro_q_epsilon
        self.smoothing = smoothing
        self.group_losses = {g: [] for g in range(dro_group_count)}

    def __call__(self, losses, batch_lang_q_indices):
        step_size = self.dro_step_size
        for q_ix in set(batch_lang_q_indices):
            group_losses = torch.tensor([losses[i] for i in range(losses.shape[0])
                                         if batch_lang_q_indices[i] == q_ix], dtype=torch.float64)
            self.group_losses[q_ix].append(torch.sum(group_losses))
        check = all(len(v) > 0 for v in self.group_losses.values())
        if check:
            for g in self.group_losses:
                update_term = sum(self.group_losses[g]) / len(self.group_losses[g])
                if self.smoothing > 0:
                    self.dro_q[g] *= torch.exp((update_term * step_size) / (self.dro_q[g] + self.smoothing))
                else:
                    self.dro_q[g] *= torch.exp(update_term * step_size)
            self.dro_q += self.dro_q_epsilon
            self.dro_q = self.dro_q / self.dro_q.sum()
            for g in self.group_losses:
                self.group_losses[g] = []
        return torch.stack([losses[ix] * self.dro_q[batch_lang_q_indices[ix]] * self.dro_group_count
                            for ix in range(losses.shape[0])])


def _batches(seed=0, n=40):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        gid = i % 3 if i < 30 else 2  # single-group batches, later batches over-represent group 2
        size = 3 + i % 4
        base = [80.0, 140.0, 300.0][gid]
        losses = base + 20 * torch.rand(size, generator=g, dtype=torch.float64)
        out.append((losses, torch.full((size,), gid, dtype=torch.long)))
    return out


@pytest.mark.parametrize("smoothing", [0.0, 0.1, 1.0])
def test_ctc_dro_matches_reference_implementation(smoothing):
    ours = GroupWeighter(3, "ctc_dro", step_size=1e-3, smoothing=smoothing, q_epsilon=1e-10)
    ref = ReferenceCTCDRO(3, 1e-3, 1e-10, smoothing)
    for losses, gids in _batches():
        expected = ref(losses, gids.tolist()).mean()
        got = ours(losses, gids)
        assert torch.allclose(ours.q, ref.dro_q, rtol=1e-12, atol=1e-15)
        assert math.isclose(float(got), float(expected), rel_tol=1e-12)
    assert ours.num_updates > 0


def test_ctc_dro_does_not_overflow_on_huge_losses():
    w = GroupWeighter(2, "ctc_dro", step_size=1.0, smoothing=0.0)
    w(torch.tensor([1e4]), torch.tensor([0]))
    w(torch.tensor([1.0]), torch.tensor([1]))
    assert torch.isfinite(w.q).all() and math.isclose(float(w.q.sum()), 1.0)


def test_ctc_dro_waits_until_every_group_seen():
    w = GroupWeighter(3, "ctc_dro", step_size=1e-2, smoothing=0.1)
    w(torch.tensor([100.0]), torch.tensor([0]))
    w(torch.tensor([100.0]), torch.tensor([1]))
    assert torch.allclose(w.q, torch.full((3,), 1 / 3, dtype=torch.float64)) and w.num_updates == 0
    w(torch.tensor([300.0]), torch.tensor([2]))
    assert w.num_updates == 1 and int(w.q.argmax()) == 2 and math.isclose(float(w.q.sum()), 1.0)


def test_smoothing_dampens_updates():
    def run(smoothing):
        w = GroupWeighter(2, "ctc_dro", step_size=1e-2, smoothing=smoothing)
        for _ in range(20):
            w(torch.tensor([10.0]), torch.tensor([0]))
            w(torch.tensor([200.0]), torch.tensor([1]))
        return float(w.q[1])
    assert run(1.0) < run(0.0)


def test_group_reduction_mean_vs_sum():
    s = GroupWeighter(2, "ctc_dro", step_size=1e-2, smoothing=0.0, group_reduction="sum")
    m = GroupWeighter(2, "ctc_dro", step_size=1e-2, smoothing=0.0, group_reduction="mean")
    for w in (s, m):
        w(torch.tensor([10.0, 10.0, 10.0, 10.0]), torch.tensor([0, 0, 0, 0]))  # 4 short utterances
        w(torch.tensor([30.0]), torch.tensor([1]))                             # 1 long utterance
    assert s.q[0] > s.q[1] and m.q[1] > m.q[0]


def test_naive_matches_sagawa_update():
    w = GroupWeighter(3, "naive", step_size=0.01)
    losses = torch.tensor([1.0, 3.0, 2.0, 6.0], requires_grad=True)
    gids = torch.tensor([0, 0, 1, 1])
    out = w(losses, gids)
    group_loss = torch.tensor([2.0, 4.0, 0.0], dtype=torch.float64)
    q = torch.full((3,), 1 / 3, dtype=torch.float64) * torch.exp(0.01 * group_loss)
    q = q / q.sum()
    assert torch.allclose(w.q, q, atol=1e-9)
    assert math.isclose(float(out), float((group_loss * q).sum()), rel_tol=1e-6)
    out.backward()
    assert losses.grad is not None and (losses.grad > 0).all()


def test_none_mode_is_plain_mean():
    w = GroupWeighter(3, "none")
    x = torch.tensor([1.0, 2.0, 6.0])
    assert float(w(x, torch.tensor([0, 1, 2]))) == 3.0


def test_balanced_mode_fixed_weights():
    hours = [32.26, 24.98, 24.18]
    q = [(1 / h) / sum(1 / x for x in hours) for h in hours]
    w = GroupWeighter(3, "balanced", fixed_q=q)
    x, g = torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([0, 1, 2, 2])
    for _ in range(5):
        out = w(x, g, signal=x * 10)     # signal is ignored, q never moves
    ref = sum(xi * q[gi] * 3 for xi, gi in zip(x.tolist(), g.tolist(), strict=True)) / 4
    assert float(out) == pytest.approx(ref)
    assert w.q.tolist() == pytest.approx(q) and w.num_updates == 0
    assert sum(h * qi * 3 for h, qi in zip(hours, q, strict=True)) / sum(hours) == pytest.approx(0.9835, abs=1e-4)


def test_balanced_mode_needs_fixed_q():
    with pytest.raises(ValueError):
        GroupWeighter(3, "balanced")
    with pytest.raises(ValueError):
        GroupWeighter(3, "none", fixed_q=[1, 1, 1])
    with pytest.raises(ValueError):
        GroupWeighter(3, "balanced", fixed_q=[1, 0, 1])


def test_state_roundtrip():
    a = GroupWeighter(3, "ctc_dro", step_size=1e-2, smoothing=0.1)
    for losses, gids in _batches(n=7):
        a(losses, gids)
    b = GroupWeighter(3, "ctc_dro", step_size=1e-2, smoothing=0.1)
    b.load_state_dict(a.state_dict())
    for losses, gids in _batches(seed=1, n=5):
        assert float(a(losses, gids)) == float(b(losses, gids))
    assert torch.equal(a.q, b.q)


@pytest.mark.parametrize("mode", ["ctc_dro", "naive"])
def test_signal_drives_q_but_loss_is_weighted(mode):
    # The loss is largest for group 0 (e.g. long utterances -> large KL) while the signal (CTC) is largest for
    # group 1: q must follow the signal, and the gradient must still flow through the loss.
    w = GroupWeighter(2, mode, step_size=1e-2, smoothing=0.1)
    gids = torch.tensor([0, 1])
    for _ in range(5):
        loss = torch.tensor([500.0, 50.0], requires_grad=True)
        out = w(loss, gids, signal=torch.tensor([10.0, 200.0]))
    assert int(w.q.argmax()) == 1
    out.backward()
    assert loss.grad is not None and (loss.grad > 0).all()


def test_signal_none_equals_signal_is_loss():
    a, b = (GroupWeighter(3, "ctc_dro", step_size=1e-2, smoothing=0.1) for _ in range(2))
    for losses, gids in _batches(n=6):
        a(losses, gids)
        b(losses, gids, signal=losses.clone())
    assert torch.equal(a.q, b.q)


def test_signal_shape_mismatch_raises():
    with pytest.raises(ValueError):
        GroupWeighter(2, "ctc_dro")(torch.ones(3), torch.tensor([0, 1, 0]), signal=torch.ones(2))
