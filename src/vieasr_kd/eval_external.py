"""Zero-shot scoring of external Vietnamese ASR models on ViMD, with the same text normalisation, utterance filter
and per-region metrics as `vieasr_kd.evaluate`, so the numbers sit in the same table as ours.

    python -m vieasr_kd.eval_external --backend whisper --model vinai/PhoWhisper-tiny --split test --final \
        --out outputs/external/phowhisper_tiny --benchmark
    python -m vieasr_kd.eval_external --backend chunkformer --model khanhld/chunkformer-ctc-large-vie ...
    python -m vieasr_kd.eval_external --backend sherpa --model hynt/Zipformer-30M-RNNT-6000h ...

Backends (all greedy decoding, no external LM):
  whisper      transformers pipeline, language=vi, task=transcribe, 30 s chunking for longer audio; FP16 on GPU.
               Gated repos (PhoWhisper) read the token from the HF_TOKEN environment variable.
  chunkformer  the `chunkformer` package (CTC head, chunk 64, context 128/128).
  sherpa       sherpa-onnx offline transducer (k2 Zipformer RNN-T), FP32 ONNX, always on CPU.

Outputs are not post-processed beyond `normalize_text`: numbers a model writes as digits stay digits and count as
errors against ViMD's spelled-out references; `digit_rate` (share of utterances whose hypothesis has a digit)
reports how much that affects a model. `--benchmark` times one real utterance (the one closest to 10 s) on CPU
with a fixed thread count, batch size 1, median of `--repeats` runs after one warm-up.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from vieasr_kd.config import load_config
from vieasr_kd.data.dataset import load_manifest
from vieasr_kd.data.text import normalize_text
from vieasr_kd.evaluate import score
from vieasr_kd.utils import write_json


def _read(path: Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz audio, got {sr}")
    return wav if wav.ndim == 1 else wav.mean(axis=1)


class WhisperBackend:
    def __init__(self, model: str, device: str, threads: int, batch_size: int):
        import torch
        import transformers
        from packaging.version import Version
        from transformers import pipeline

        torch.set_num_threads(threads)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        # transformers renamed torch_dtype -> dtype in 4.56; the Kaggle image may carry either
        dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
        self.pipe = pipeline("automatic-speech-recognition", model=model, device=device,
                             token=os.environ.get("HF_TOKEN"), **{dtype_kw: dtype})
        self.n_params = sum(p.numel() for p in self.pipe.model.parameters())
        self.batch_size = batch_size
        # force Vietnamese transcription when the checkpoint knows the language token; a checkpoint fine-tuned
        # without language tokens decodes with its own defaults (recorded in metrics.json as language_forced)
        lang_to_id = getattr(self.pipe.model.generation_config, "lang_to_id", None) or {}
        self.language_forced = "<|vi|>" in lang_to_id
        self.generate_kwargs = {"num_beams": 1}
        if self.language_forced:
            self.generate_kwargs.update(language="vi", task="transcribe")

    def transcribe(self, paths: list[Path]) -> list[str]:
        out: list[str] = []
        for i in range(0, len(paths), 64):   # bounded memory: never hold the whole split in RAM
            inputs = [{"raw": _read(p), "sampling_rate": 16000} for p in paths[i: i + 64]]
            # chunking only splits the few utterances over 30 s; shorter ones are a single window
            res = self.pipe(inputs, batch_size=self.batch_size, chunk_length_s=30, ignore_warning=True,
                            generate_kwargs=dict(self.generate_kwargs))
            out.extend(r["text"] for r in res)
        return out


class ChunkFormerBackend:
    def __init__(self, model: str, device: str, threads: int, batch_size: int):
        import torch
        from chunkformer import ChunkFormerModel

        torch.set_num_threads(threads)
        self.model = ChunkFormerModel.from_pretrained(model).to(device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def transcribe(self, paths: list[Path]) -> list[str]:
        import torch

        with torch.no_grad():
            return list(self.model.batch_decode(audio_paths=[str(p) for p in paths], chunk_size=64,
                                                left_context_size=128, right_context_size=128,
                                                total_batch_duration=1800))


class SherpaBackend:
    def __init__(self, model: str, device: str, threads: int, batch_size: int):
        import sherpa_onnx
        from huggingface_hub import snapshot_download

        root = Path(model) if Path(model).is_dir() else Path(snapshot_download(model))

        def one(prefix: str) -> Path:
            hits = [p for p in sorted(root.glob(f"{prefix}-*.onnx")) if ".int8." not in p.name]
            if len(hits) != 1:
                raise FileNotFoundError(f"expected one FP32 {prefix}-*.onnx in {root}, found {hits}")
            return hits[0]

        tokens = root / "tokens.txt" if (root / "tokens.txt").exists() else root / "config.json"  # hynt ships it so
        parts = {k: one(k) for k in ("encoder", "decoder", "joiner")}
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            tokens=str(tokens), encoder=str(parts["encoder"]), decoder=str(parts["decoder"]),
            joiner=str(parts["joiner"]), num_threads=threads, sample_rate=16000, feature_dim=80,
            decoding_method="greedy_search")
        self.n_params = _onnx_params(parts.values())
        self.batch_size = batch_size

    def transcribe(self, paths: list[Path]) -> list[str]:
        out: list[str] = []
        for i in range(0, len(paths), self.batch_size):
            streams = []
            for p in paths[i: i + self.batch_size]:
                s = self.recognizer.create_stream()
                s.accept_waveform(16000, _read(p))
                streams.append(s)
            self.recognizer.decode_streams(streams)
            out.extend(s.result.text for s in streams)
        return out


def _onnx_params(files) -> int | None:
    """Inference parameters (initializers of the exported graphs); None if `onnx` is missing or unusable."""
    try:
        import onnx
        from onnx import numpy_helper

        return int(sum(numpy_helper.to_array(t).size for f in files for t in onnx.load(str(f)).graph.initializer))
    except Exception as e:  # noqa: BLE001 - a parameter count must never sink a scoring run
        print(f"warning: could not count ONNX parameters ({type(e).__name__}: {e})")
        return None


BACKENDS = {"whisper": WhisperBackend, "chunkformer": ChunkFormerBackend, "sherpa": SherpaBackend}


def _benchmark(make, model: str, path: Path, audio_s: float, utt_id: str, threads: int, repeats: int) -> dict:
    backend = make(model, "cpu", threads, 1)
    times = []
    for i in range(1 + repeats):
        t0 = time.perf_counter()
        backend.transcribe([path])
        if i >= 1:
            times.append(time.perf_counter() - t0)
    lat = statistics.median(times)
    return {"utt_id": utt_id, "audio_s": round(audio_s, 3), "threads": threads, "repeats": repeats,
            "latency_ms": round(lat * 1000, 2), "rtf": round(lat / audio_s, 5)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--model", required=True, help="HF id or local dir")
    ap.add_argument("--config", default="configs/base.yaml", help="data paths, utterance filter, groups")
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--final", action="store_true", help="required to score the test split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", help="override paths.data_root")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-utts", type=int, default=None)
    ap.add_argument("--benchmark", action="store_true", help="also time one ~10 s utterance on CPU")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args(argv)

    if args.split == "test" and not args.final:
        raise SystemExit("refusing to score the test split without --final (model selection must use valid)")
    if args.backend not in BACKENDS:
        raise SystemExit(f"unknown backend {args.backend!r}; choose from {sorted(BACKENDS)}")
    make = BACKENDS[args.backend]

    cfg = load_config(args.config)
    data_root = Path(args.data_root or cfg.paths.data_root)
    group_col, groups = cfg.group.key, list(cfg.group.names)
    df = load_manifest(data_root, cfg.paths.manifest, args.split, group_col, groups, cfg.audio.min_seconds,
                       cfg.audio.max_seconds, max_utts=args.max_utts, seed=0)
    paths = [data_root / p for p in df["path"]]

    device = args.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = make(args.model, device, args.threads, args.batch_size)
    t0 = time.perf_counter()
    raw = backend.transcribe(paths)
    seconds = time.perf_counter() - t0
    if len(raw) != len(paths):
        raise RuntimeError(f"backend returned {len(raw)} hypotheses for {len(paths)} utterances")
    hyps = [normalize_text(h) for h in raw]
    pred, summary = score(df, hyps, groups, group_col, n_bootstrap=cfg.eval.bootstrap)
    pred["raw_hyp"] = raw
    summary.update({
        "backend": args.backend, "model": args.model, "split": args.split, "device": device,
        "n_params": backend.n_params, "decode_seconds": round(seconds, 1),
        "audio_hours": round(float(df["duration"].sum()) / 3600, 3),
        "digit_rate": float(np.mean([any(c.isdigit() for c in h) for h in hyps])),
    })
    if hasattr(backend, "language_forced"):
        summary["language_forced"] = backend.language_forced
    del backend
    if args.benchmark:
        i = int((df["duration"] - 10.0).abs().idxmin())
        summary["benchmark_cpu"] = _benchmark(make, args.model, paths[i], float(df["duration"].iloc[i]),
                                              str(df["utt_id"].iloc[i]), args.threads, args.repeats)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred.to_json(out / "predictions.jsonl", orient="records", lines=True, force_ascii=False)
    write_json(summary, out / "metrics.json")
    groups_txt = "  ".join(f"{g}={v['wer']:.4f}" for g, v in summary["groups"].items())
    rtf = f" rtf_cpu={summary['benchmark_cpu']['rtf']}" if args.benchmark else ""
    print(f"[{args.split}] {args.model}: WER={summary['wer']:.4f} {groups_txt} gap={summary['gap']:.4f} "
          f"digits={summary['digit_rate']:.3f} params={summary['n_params']}{rtf} -> {out}")


if __name__ == "__main__":
    main()
