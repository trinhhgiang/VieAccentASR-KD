"""Group weighting of per-utterance losses: ERM, group DRO (Sagawa et al., 2019) and CTC-DRO.

The ctc_dro mode follows `DROCTCLoss` from https://github.com/Bartelds/ctc-dro (Apache License 2.0,
Copyright the CTC-DRO authors), modified to be loss-agnostic (it weights any per-utterance loss, which is what
group-robust KD needs), to use the model's real blank index outside this module, to work in log space, and to
expose its state for checkpoint/resume. Algorithm as in the original:

  * every batch: the per-utterance losses of each group present are reduced (sum by default) and stored;
  * once every group has been seen at least once: for each group, L_g = mean of its stored batch values,
      q_g <- q_g * exp(step * L_g / (q_g + smoothing))     (smoothing > 0)
      q_g <- q_g * exp(step * L_g)                          (smoothing == 0)
    then q <- (q + eps) / sum(q + eps) and the stored values are cleared;
  * returned loss: mean_i( loss_i * q_{g_i} * G ).

`signal` (optional, same shape as the loss): the values that drive the q update, while the returned loss still
weights the per-utterance loss. Group-robust KD passes the hard-label CTC here so q tracks which group the student
transcribes worst, not which group has the largest KL (that grows with utterance length, not difficulty).

balanced mode: fixed q (e.g. proportional to 1 / training hours of each group, so every group carries the
same loss mass; group reweighting as in Idrissi et al., CLeaR 2022); loss = mean_i( loss_i * q_{g_i} * G ).

naive mode is the online group DRO update of Sagawa et al.: group-mean losses of the batch,
q <- q * exp(step * L) (absent groups have L = 0), normalise, loss = sum_g q_g L_g.
"""

from __future__ import annotations

import torch


class GroupWeighter:
    def __init__(self, num_groups: int, mode: str = "none", step_size: float = 1e-4, smoothing: float = 0.0,
                 group_reduction: str = "sum", q_epsilon: float = 1e-10, fixed_q=None):
        if mode not in {"none", "naive", "ctc_dro", "balanced"}:
            raise ValueError(f"unknown mode {mode!r}")
        if (mode == "balanced") != (fixed_q is not None):
            raise ValueError("fixed_q is required by, and only used in, mode 'balanced'")
        if group_reduction not in {"sum", "mean"}:
            raise ValueError(f"unknown group_reduction {group_reduction!r}")
        self.G = num_groups
        self.mode = mode
        self.step_size = step_size
        self.smoothing = smoothing
        self.group_reduction = group_reduction
        self.eps = q_epsilon
        self.q = torch.full((num_groups,), 1.0 / num_groups, dtype=torch.float64)
        if fixed_q is not None:
            q = torch.as_tensor(fixed_q, dtype=torch.float64)
            if q.shape != (num_groups,) or (q <= 0).any():
                raise ValueError(f"fixed_q must hold {num_groups} positive values, got {fixed_q}")
            self.q = q / q.sum()
        self.pending: list[list[float]] = [[] for _ in range(num_groups)]
        self.num_updates = 0

    def __call__(self, per_utt: torch.Tensor, group_ids: torch.Tensor,
                 signal: torch.Tensor | None = None) -> torch.Tensor:
        if signal is not None and signal.shape != per_utt.shape:
            raise ValueError(f"signal shape {tuple(signal.shape)} != loss shape {tuple(per_utt.shape)}")
        if self.mode == "none":
            return per_utt.mean()
        if self.mode == "naive":
            return self._naive(per_utt, group_ids, signal)
        if self.mode == "balanced":   # fixed group weights, same form as the ctc_dro loss; q never changes
            return (per_utt * (self.q * self.G).to(per_utt.device, per_utt.dtype)[group_ids]).mean()
        return self._ctc_dro(per_utt, group_ids, signal)

    def _normalise_from_log(self, log_q: torch.Tensor) -> None:
        # Same result as the original q <- (q*exp(d) + eps) / sum(q*exp(d) + eps), computed with the max
        # factored out so large losses cannot overflow exp().
        m = log_q.max()
        q = torch.exp(log_q - m) + self.eps * torch.exp(-m)
        self.q = q / q.sum()

    def _naive(self, per_utt: torch.Tensor, group_ids: torch.Tensor,
               signal: torch.Tensor | None = None) -> torch.Tensor:
        G = self.G
        counts = torch.zeros(G, device=per_utt.device, dtype=per_utt.dtype).index_add(
            0, group_ids, torch.ones_like(per_utt))

        def group_mean(v: torch.Tensor) -> torch.Tensor:
            return torch.zeros(G, device=v.device, dtype=v.dtype).index_add(0, group_ids, v) / counts.clamp_min(1.0)

        group_loss = group_mean(per_utt)
        drive = group_loss if signal is None else group_mean(signal.to(per_utt.dtype))
        with torch.no_grad():
            self._normalise_from_log(self.q.log() + self.step_size * drive.detach().double().cpu())
            self.num_updates += 1
        return (group_loss * self.q.to(per_utt.device, per_utt.dtype)).sum()

    def _ctc_dro(self, per_utt: torch.Tensor, group_ids: torch.Tensor,
                 signal: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            values = (per_utt if signal is None else signal).detach().double().cpu()
            gids = group_ids.cpu()
            for g in gids.unique().tolist():
                v = values[gids == g]
                self.pending[g].append(float(v.sum() if self.group_reduction == "sum" else v.mean()))
            if all(self.pending):
                update = torch.tensor([sum(p) / len(p) for p in self.pending], dtype=torch.float64)
                if self.smoothing > 0:
                    delta = self.step_size * update / (self.q + self.smoothing)
                else:
                    delta = self.step_size * update
                self._normalise_from_log(self.q.log() + delta)
                self.pending = [[] for _ in range(self.G)]
                self.num_updates += 1
        weights = (self.q * self.G).to(per_utt.device, per_utt.dtype)[group_ids]
        return (per_utt * weights).mean()

    def state_dict(self) -> dict:
        return {"q": self.q.clone(), "pending": [list(p) for p in self.pending], "num_updates": self.num_updates}

    def load_state_dict(self, state: dict) -> None:
        self.q = state["q"].clone().double()
        self.pending = [list(p) for p in state["pending"]]
        self.num_updates = int(state["num_updates"])
