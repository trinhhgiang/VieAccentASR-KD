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


def kl_frame_selection(teacher_logits: torch.Tensor, mask: torch.Tensor, blank: int, blank_elimination: bool,
                       blank_neighbors: int = 0) -> torch.Tensor:
    """Frames the logit KL is computed on. Without blank elimination: every real frame. With it (CARL): frames
    where the teacher's argmax is not blank, widened by `blank_neighbors` frames on each side (the "symmetric
    selection" of Hilmes et al., Interspeech 2025, Sec. 3.2.1: the surrounding n frames of every teacher
    non-blank frame are also used, so the student also learns the blanks next to each spike). Union, no
    double counting; never beyond the utterance length."""
    if not blank_elimination:
        return mask
    keep = teacher_logits.argmax(-1) != blank
    n = int(blank_neighbors)
    if n > 0:
        keep = F.max_pool1d(keep.float().unsqueeze(1), kernel_size=2 * n + 1, stride=1, padding=n).squeeze(1) > 0
    return mask & keep


def logit_kl_per_utt(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor,
                     temperature: float, blank: int, blank_elimination: bool,
                     blank_neighbors: int = 0) -> torch.Tensor:
    """sum_t KL(teacher_t || student_t) * T^2 over `kl_frame_selection` frames. With blank elimination (CARL),
    frames where the teacher's argmax is blank are skipped: CTC posteriors are dominated by blank frames, which
    otherwise swamp the signal (frame-level KL on raw CTC posteriors is reported to work poorly)."""
    t = temperature
    t_logp = F.log_softmax(teacher_logits.float() / t, dim=-1)
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1) * (t * t)  # (B, T)
    sel = kl_frame_selection(teacher_logits, mask, blank, blank_elimination, blank_neighbors)
    return (kl * sel).sum(1)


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
