"""Web demo: record or upload Vietnamese speech, compare the teacher and the distilled student, leave feedback.

    # local (models: HF ids or checkpoint dirs; __tiny__ = untrained toy model, for testing the UI only)
    TEACHER_MODEL=outputs/teacher_ctc_dro_s0/best STUDENT_MODEL=outputs/student_kd_lr3e4_20k_s0/best \
        python demo/app.py
    # on a Hugging Face Space: set the same variables (and HF_TOKEN for private model repos) as Space secrets

Environment variables
    TEACHER_MODEL   default nguyenvulebinh/wav2vec2-base-vietnamese-250h
    STUDENT_MODEL   default __tiny__ (set it to the distilled checkpoint)
    STUDENT_INT8    0 (default) -> the student runs in FP32, the precision every reported WER uses;
                    1 -> INT8 dynamic quantisation (smaller, about 5% faster on CPU, +0.7 WER points on valid)
    FEEDBACK_DIR    where feedback.csv (and consented audio) are written; default demo_feedback/
    FEEDBACK_REPO   optional private HF dataset repo id; FEEDBACK_DIR is pushed there every few minutes
    CPU_THREADS     torch threads (default 4)

Privacy: audio is processed in memory and is only written to disk when the user ticks the consent box.
The feedback row stores region, optional reference sentence, transcripts, WER, ratings and comment - no name.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:  # local checkout; on a Space the package is copied next to app.py
    sys.path.insert(0, str(_SRC))

from vieasr_kd.data.text import normalize_text  # noqa: E402
from vieasr_kd.models.teacher import load_ctc_model, load_processor  # noqa: E402

SR = 16000
MAX_SECONDS = 30.0
REGIONS = {"Bắc": "North", "Trung": "Central", "Nam": "South", "Khác / không rõ": "Other"}
FEEDBACK_FIELDS = ["timestamp", "session_id", "region", "ref_text", "hyp_teacher", "hyp_student",
                   "wer_teacher", "wer_student", "sec_teacher", "sec_student", "audio_seconds",
                   "rating_teacher", "rating_student", "comment", "audio_consent", "audio_file"]


def to_mono_16k(audio) -> np.ndarray:
    """Accept a file path or a Gradio numpy tuple (sample_rate, data); return float32 mono 16 kHz in [-1, 1]."""
    if isinstance(audio, (str, Path)):
        wav, sr = sf.read(str(audio), dtype="float32", always_2d=True)
    else:
        sr, wav = audio
        wav = np.asarray(wav)
        if np.issubdtype(wav.dtype, np.integer):
            wav = wav.astype(np.float32) / float(np.iinfo(wav.dtype).max + 1)
        wav = wav.astype(np.float32)
        if wav.ndim == 1:
            wav = wav[:, None]
    wav = wav.mean(axis=1)
    if sr != SR:
        wav = soxr.resample(wav, sr, SR, quality="HQ")
    return np.ascontiguousarray(wav, dtype=np.float32)


@dataclass
class Recognizer:
    name: str
    model: torch.nn.Module
    processor: object
    n_params: int

    @classmethod
    def load(cls, name_or_path: str, int8: bool = False) -> Recognizer:
        processor = load_processor(name_or_path)
        model = load_ctc_model(name_or_path, freeze_feature_encoder=False, processor=processor).eval()
        n_params = sum(p.numel() for p in model.parameters())
        if int8:
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        return cls(name_or_path + (" (INT8)" if int8 else ""), model, processor, n_params)

    @torch.no_grad()
    def transcribe(self, wav: np.ndarray) -> tuple[str, float]:
        x = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)  # same per-utterance normalisation as training
        t0 = time.perf_counter()
        logits = self.model(torch.from_numpy(x)[None]).logits
        ids = logits.argmax(-1)[0].tolist()
        text = normalize_text(self.processor.tokenizer.decode(ids))
        return text, time.perf_counter() - t0


def word_error_rate(ref: str, hyp: str) -> float | None:
    ref = normalize_text(ref or "")
    if not ref:
        return None
    import jiwer

    return float(jiwer.wer(ref, normalize_text(hyp) or "<empty>"))


class FeedbackStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "audio").mkdir(exist_ok=True)
        self.csv = self.root / "feedback.csv"
        self.lock = threading.Lock()

    def save(self, row: dict, wav: np.ndarray | None = None) -> dict:
        row = {k: row.get(k, "") for k in FEEDBACK_FIELDS}
        row["timestamp"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        row["session_id"] = row["session_id"] or uuid.uuid4().hex[:12]
        if wav is not None and row["audio_consent"]:
            rel = f"audio/{row['session_id']}.flac"
            sf.write(self.root / rel, wav, SR, format="FLAC", subtype="PCM_16")
            row["audio_file"] = rel
        with self.lock:
            new = not self.csv.exists()
            with self.csv.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FEEDBACK_FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
        return row


class Demo:
    def __init__(self, teacher: Recognizer, student: Recognizer, store: FeedbackStore):
        self.teacher, self.student, self.store = teacher, student, store

    def recognize(self, audio, ref_text: str = "") -> dict:
        if audio is None:
            raise ValueError("Chưa có âm thanh: hãy thu âm hoặc tải tệp lên.")
        wav = to_mono_16k(audio)
        seconds = len(wav) / SR
        if seconds < 0.5:
            raise ValueError("Đoạn âm thanh quá ngắn (< 0.5 giây).")
        if seconds > MAX_SECONDS:
            wav, seconds = wav[: int(MAX_SECONDS * SR)], MAX_SECONDS
        hyp_t, sec_t = self.teacher.transcribe(wav)
        hyp_s, sec_s = self.student.transcribe(wav)
        return {"wav": wav, "audio_seconds": round(seconds, 2), "ref_text": normalize_text(ref_text or ""),
                "hyp_teacher": hyp_t, "hyp_student": hyp_s,
                "sec_teacher": round(sec_t, 3), "sec_student": round(sec_s, 3),
                "wer_teacher": word_error_rate(ref_text, hyp_t), "wer_student": word_error_rate(ref_text, hyp_s)}


def _fmt(res: dict, which: str) -> str:
    sec, audio_s = res[f"sec_{which}"], res["audio_seconds"]
    parts = [f"{sec:.2f} s xử lý · RTF {sec / audio_s:.3f}"]
    if res[f"wer_{which}"] is not None:
        parts.append(f"WER {100 * res[f'wer_{which}']:.1f}%")
    return " · ".join(parts)


def build_ui(demo: Demo):
    import gradio as gr

    with gr.Blocks(title="ASR tiếng Việt: teacher vs student") as ui:
        gr.Markdown(
            "## Nhận dạng tiếng nói tiếng Việt ba miền: mô hình thầy và mô hình trò (đã chưng cất)\n"
            f"Teacher: `{demo.teacher.name}` ({demo.teacher.n_params / 1e6:.1f} M tham số) · "
            f"Student: `{demo.student.name}` ({demo.student.n_params / 1e6:.1f} M tham số). Chạy trên CPU.\n\n"
            "Thu âm (tối đa 30 giây) hoặc tải tệp lên. Nếu bạn đọc một câu cho trước, hãy dán câu đó vào ô "
            "*Câu tham chiếu* để hệ thống tính tỉ lệ lỗi từ (WER).")
        state = gr.State(None)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Âm thanh")
                ref = gr.Textbox(label="Câu tham chiếu (không bắt buộc)", lines=2)
                region = gr.Radio(list(REGIONS), label="Giọng của bạn", value="Khác / không rõ")
                run = gr.Button("Nhận dạng", variant="primary")
            with gr.Column():
                out_t = gr.Textbox(label="Mô hình thầy (teacher)", lines=3)
                info_t = gr.Markdown()
                out_s = gr.Textbox(label="Mô hình trò (student)", lines=3)
                info_s = gr.Markdown()
        gr.Markdown("### Đánh giá của bạn")
        with gr.Row():
            rate_t = gr.Slider(1, 5, step=1, value=3, label="Chất lượng teacher (1 = rất kém, 5 = rất tốt)")
            rate_s = gr.Slider(1, 5, step=1, value=3, label="Chất lượng student (1 = rất kém, 5 = rất tốt)")
        comment = gr.Textbox(label="Nhận xét (không bắt buộc, không ghi thông tin cá nhân)", lines=2)
        consent = gr.Checkbox(label="Tôi đồng ý lưu đoạn ghi âm này cho mục đích đánh giá của đồ án "
                                    "(xem phiếu đồng ý; có thể yêu cầu xoá bất kỳ lúc nào).", value=False)
        send = gr.Button("Gửi đánh giá")
        status = gr.Markdown()

        def on_run(a, r):
            try:
                res = demo.recognize(a, r)
            except ValueError as e:
                raise gr.Error(str(e)) from e
            return res, res["hyp_teacher"], _fmt(res, "teacher"), res["hyp_student"], _fmt(res, "student")

        def on_send(res, reg, rt, rs, cm, ok):
            if res is None:
                return "Hãy bấm *Nhận dạng* trước khi gửi đánh giá."
            row = {k: v for k, v in res.items() if k != "wav"}
            row.update({"region": REGIONS[reg], "rating_teacher": int(rt), "rating_student": int(rs),
                        "comment": (cm or "").strip(), "audio_consent": bool(ok)})
            saved = demo.store.save(row, res["wav"] if ok else None)
            return f"Đã ghi nhận (mã phiên `{saved['session_id']}`). Cảm ơn bạn!"

        run.click(on_run, [audio, ref], [state, out_t, info_t, out_s, info_s])
        send.click(on_send, [state, region, rate_t, rate_s, comment, consent], status)
    return ui


def _start_sync(folder: Path) -> None:
    repo = os.environ.get("FEEDBACK_REPO")
    if not repo:
        return
    from huggingface_hub import CommitScheduler

    CommitScheduler(repo_id=repo, repo_type="dataset", folder_path=folder, path_in_repo="feedback",
                    every=5, private=True)


def main() -> None:
    torch.set_num_threads(int(os.environ.get("CPU_THREADS", "4")))
    teacher = Recognizer.load(os.environ.get("TEACHER_MODEL", "nguyenvulebinh/wav2vec2-base-vietnamese-250h"))
    student = Recognizer.load(os.environ.get("STUDENT_MODEL", "__tiny__"),
                              int8=os.environ.get("STUDENT_INT8", "0") == "1")
    store = FeedbackStore(os.environ.get("FEEDBACK_DIR", "demo_feedback"))
    _start_sync(store.root)
    build_ui(Demo(teacher, student, store)).queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get("HOST", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"), server_port=int(os.environ.get("PORT", "7860")))


if __name__ == "__main__":
    main()
