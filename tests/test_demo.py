import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_app", REPO / "demo" / "app.py")
app = importlib.util.module_from_spec(spec)
sys.modules["demo_app"] = app
spec.loader.exec_module(app)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    teacher = app.Recognizer.load("__tiny__")
    student = app.Recognizer.load("__tiny__", int8=True)
    return app.Demo(teacher, student, app.FeedbackStore(tmp_path_factory.mktemp("fb")))


def test_to_mono_16k_from_numpy_int16_stereo():
    sr = 44100
    data = (np.random.default_rng(0).standard_normal((sr, 2)) * 3000).astype(np.int16)
    wav = app.to_mono_16k((sr, data))
    assert wav.dtype == np.float32 and wav.ndim == 1
    assert abs(len(wav) - 16000) <= 1
    assert np.abs(wav).max() <= 1.0


def test_to_mono_16k_from_file(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros((48000, 1), dtype=np.float32), 48000)
    assert len(app.to_mono_16k(path)) == 16000


def test_recognize_returns_both_models_and_wer(demo):
    wav = 0.1 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000).astype(np.float32)
    res = demo.recognize((16000, wav), ref_text="Xin chào, các bạn!")
    assert res["ref_text"] == "xin chào các bạn"
    assert isinstance(res["hyp_teacher"], str) and isinstance(res["hyp_student"], str)
    assert res["wer_teacher"] is not None and res["wer_teacher"] >= 0
    assert res["audio_seconds"] == 2.0
    assert "INT8" in demo.student.name


def test_recognize_rejects_missing_or_short_audio(demo):
    with pytest.raises(ValueError):
        demo.recognize(None)
    with pytest.raises(ValueError):
        demo.recognize((16000, np.zeros(1000, dtype=np.float32)))


def test_wer_none_without_reference():
    assert app.word_error_rate("", "abc") is None
    assert app.word_error_rate("Một hai ba", "một hai ba") == 0.0


def test_feedback_audio_saved_only_with_consent(demo):
    wav = np.zeros(16000, dtype=np.float32)
    no = demo.store.save({"region": "North", "audio_consent": False}, wav)
    yes = demo.store.save({"region": "South", "audio_consent": True}, wav)
    assert no["audio_file"] == ""
    assert (demo.store.root / yes["audio_file"]).is_file()
    rows = list(csv.DictReader((demo.store.root / "feedback.csv").open(encoding="utf-8")))
    assert [r["region"] for r in rows][-2:] == ["North", "South"]
    assert list(rows[0]) == app.FEEDBACK_FIELDS


def test_build_ui(demo):
    pytest.importorskip("gradio")
    assert app.build_ui(demo) is not None
