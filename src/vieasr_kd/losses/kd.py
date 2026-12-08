"""Per-utterance losses. Every function returns a [B] tensor of *sums over frames* (not means), matching the
raw CTC loss scale: CTC-DRO's length-matched batching is designed around losses that scale with duration, and
GroupWeighter needs per-utterance values to aggregate by group.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def frame_mask(frame_lengths: torch.Tensor, num_frames: int) -> torch.Tensor:
    return torch.arange(num_frames, device=frame_lengths.device)[None, :] < frame_lengths[:, None]


def ctc_per_utt(logits: torch.Tensor, labels: torch.Tensor, frame_lengths: torch.Tensor,
                label_lengths: torch.Tensor, blank: int) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # (T, B, V)
    return F.ctc_loss(log_probs, labels, frame_lengths, label_lengths, blank=blank, reduction="none",
                      zero_infinity=True)


def logit_kl_per_utt(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor,
                     temperature: float, blank: int, blank_elimination: bool) -> torch.Tensor:
    """sum_t KL(teacher_t || student_t) * T^2. With blank elimination (CARL), frames where the teacher's
    argmax is blank are skipped: CTC posteriors are dominated by blank frames, which otherwise swamp the
    signal (frame-level KL on raw CTC posteriors is reported to work poorly)."""
    t = temperature
    t_logp = F.log_softmax(teacher_logits.float() / t, dim=-1)
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1) * (t * t)  # (B, T)
    if blank_elimination:
        mask = mask & (teacher_logits.argmax(-1) != blank)
    return (kl * mask).sum(1)


def feature_cosine_per_utt(student_hidden: tuple[torch.Tensor, ...], teacher_hidden: tuple[torch.Tensor, ...],
                           layer_map: list[tuple[int, int]], mask: torch.Tensor) -> torch.Tensor:
    """sum_t (1 - cos(h_s, h_t)), averaged over the mapped layer pairs."""
    per_layer = []
    for s_idx, t_idx in layer_map:
        cos = F.cosine_similarity(student_hidden[s_idx].float(), teacher_hidden[t_idx].float(), dim=-1)
        per_layer.append(((1.0 - cos) * mask).sum(1))
    return torch.stack(per_layer).mean(0)


def combined_kd_per_utt(ctc: torch.Tensor, kl: torch.Tensor | None, feat: torch.Tensor | None,
                        alpha_ctc: float, w_logit: float, w_feature: float) -> torch.Tensor:
    loss = alpha_ctc * ctc
    if kl is not None and w_logit > 0:
        loss = loss + (1.0 - alpha_ctc) * w_logit * kl
    if feat is not None and w_feature > 0:
        loss = loss + w_feature * feat
    return loss
