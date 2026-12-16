"""Loading wav2vec2 CTC models and their processors.

Note: for these checkpoints the CTC blank is the *pad* token (`config.pad_token_id`, 109 for the 250h model),
not index 0. Always use `blank_id(model)`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from transformers import (
    AutoProcessor,
    Wav2Vec2Config,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

TINY = "__tiny__"
_VI_CHARS = list("aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệfghiìíỉĩịjklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvwxyỳýỷỹỵz0123456789")


def blank_id(model: Wav2Vec2ForCTC) -> int:
    return int(model.config.pad_token_id)


def load_processor(name_or_path: str) -> Wav2Vec2Processor:
    if name_or_path == TINY:
        return _tiny_processor()
    return AutoProcessor.from_pretrained(name_or_path)


def load_ctc_model(name_or_path: str, layerdrop: float | None = None, mask_time_prob: float | None = None,
                   gradient_checkpointing: bool = False, freeze_feature_encoder: bool = True,
                   processor: Wav2Vec2Processor | None = None, mask_feature_prob: float | None = None,
                   mask_feature_length: int | None = None) -> Wav2Vec2ForCTC:
    overrides = {"ctc_zero_infinity": True}
    for key, value in [("layerdrop", layerdrop), ("mask_time_prob", mask_time_prob),
                       ("mask_feature_prob", mask_feature_prob), ("mask_feature_length", mask_feature_length)]:
        if value is not None:
            overrides[key] = value
    if name_or_path == TINY:
        model = _tiny_model(processor or _tiny_processor(), overrides)
    else:
        model = Wav2Vec2ForCTC.from_pretrained(name_or_path, **overrides)
    if freeze_feature_encoder:
        model.freeze_feature_encoder()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model


def _tiny_processor() -> Wav2Vec2Processor:
    vocab = {c: i for i, c in enumerate(_VI_CHARS + ["|", "<unk>", "<pad>"])}
    path = Path(tempfile.mkdtemp(prefix="tiny_vocab_")) / "vocab.json"
    path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    tok = Wav2Vec2CTCTokenizer(str(path), unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|")
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True,
                                  return_attention_mask=False)
    return Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok)


def _tiny_model(processor: Wav2Vec2Processor, overrides: dict) -> Wav2Vec2ForCTC:
    """A few-hundred-k-parameter wav2vec2 with the real architecture, for CPU smoke tests."""
    tok = processor.tokenizer
    config = Wav2Vec2Config(
        vocab_size=len(tok), pad_token_id=tok.pad_token_id, hidden_size=32, num_hidden_layers=4,
        num_attention_heads=2, intermediate_size=64, conv_dim=(16,) * 7, num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2, feat_extract_norm="group", do_stable_layer_norm=False,
        **overrides,
    )
    torch.manual_seed(0)
    return Wav2Vec2ForCTC(config)
