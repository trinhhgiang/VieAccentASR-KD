"""Student = the teacher with only some Transformer layers kept.

Copying the CNN feature encoder, projection, positional conv, LM head and the selected layers from the teacher
keeps the tokenizer and the frame rate identical, which frame-level logit/feature distillation requires.
Keeping the last teacher layer (e.g. [2, 5, 8, 11]) keeps the LM head on the representation it was trained on.
"""

from __future__ import annotations

import copy
import re

from transformers import Wav2Vec2ForCTC

_LAYER_KEY = re.compile(r"^wav2vec2\.encoder\.layers\.(\d+)\.(.+)$")


def build_student(teacher: Wav2Vec2ForCTC, keep_layers: list[int], layerdrop: float = 0.0) -> Wav2Vec2ForCTC:
    n_teacher = teacher.config.num_hidden_layers
    keep = [int(k) for k in keep_layers]
    if keep != sorted(set(keep)) or not keep or keep[0] < 0 or keep[-1] >= n_teacher:
        raise ValueError(f"keep_layers must be strictly increasing indices in [0, {n_teacher}), got {keep}")

    config = copy.deepcopy(teacher.config)
    config.num_hidden_layers = len(keep)
    config.layerdrop = layerdrop
    student = Wav2Vec2ForCTC(config)

    position = {t: s for s, t in enumerate(keep)}
    state = {}
    for key, value in teacher.state_dict().items():
        m = _LAYER_KEY.match(key)
        if m is None:
            state[key] = value
        elif int(m.group(1)) in position:
            state[f"wav2vec2.encoder.layers.{position[int(m.group(1))]}.{m.group(2)}"] = value
    student.load_state_dict(state, strict=True)
    return student


def hidden_layer_map(keep_layers: list[int]) -> list[tuple[int, int]]:
    """(student_idx, teacher_idx) into `outputs.hidden_states`, whose entry k is the input of layer k and whose
    last entry is the encoder output; so the output of layer i lives at index i + 1."""
    return [(s + 1, int(t) + 1) for s, t in enumerate(keep_layers)]
