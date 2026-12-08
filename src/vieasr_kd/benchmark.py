"""Efficiency benchmark: parameters, serialized size (FP32/FP16/INT8), latency and real-time factor.

    python -m vieasr_kd.benchmark --run outputs/student_grkd_s0 --devices cuda cpu --quantize int8

Latency uses synthetic audio of fixed durations (the model cost depends only on length), median of `--repeats`
runs after warm-up, batch size 1, a fixed number of CPU threads. RTF = processing time / audio duration.
"""

from __future__ import annotations

import argparse
import io
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from vieasr_kd.evaluate import quantize_int8
from vieasr_kd.models.teacher import load_ctc_model
from vieasr_kd.utils import write_json


def serialized_mb(model, dtype: torch.dtype | None = None) -> float:
    state = model.state_dict()
    if dtype is not None:
        state = {k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v for k, v in state.items()}
    buf = io.BytesIO()
    torch.save(state, buf)
    return round(buf.getbuffer().nbytes / 2**20, 2)


@torch.no_grad()
def time_model(model, device: torch.device, seconds: float, repeats: int, warmup: int, fp16: bool) -> dict:
    x = torch.randn(1, int(16000 * seconds), device=device)
    ctx = torch.autocast("cuda", dtype=torch.float16) if fp16 and device.type == "cuda" else nullcontext()
    times = []
    for i in range(warmup + repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with ctx:
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    lat = statistics.median(times)
    return {"audio_s": seconds, "latency_ms": round(lat * 1000, 2), "rtf": round(lat / seconds, 5)}


def benchmark(ckpt: str, devices: list[str], quantize: str | None, durations: list[float], repeats: int,
              warmup: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    model = load_ctc_model(ckpt, freeze_feature_encoder=False).eval()
    result = {
        "checkpoint": ckpt,
        "n_params": sum(p.numel() for p in model.parameters()),
        "size_mb": {"fp32": serialized_mb(model), "fp16": serialized_mb(model, torch.float16)},
        "cpu_threads": threads,
        "runs": [],
    }
    for dev in devices:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(dev)
        model.to(device)
        precisions = ["fp16", "fp32"] if dev == "cuda" else ["fp32"]
        for prec in precisions:
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for d in durations:
                r = time_model(model, device, d, repeats, warmup, fp16=prec == "fp16")
                r.update({"device": dev, "precision": prec})
                if dev == "cuda":
                    r["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                result["runs"].append(r)
    if quantize == "int8":
        qmodel = quantize_int8(model.cpu())
        result["size_mb"]["int8"] = serialized_mb(qmodel)
        for d in durations:
            r = time_model(qmodel, torch.device("cpu"), d, repeats, warmup, fp16=False)
            r.update({"device": "cpu", "precision": "int8"})
            result["runs"].append(r)
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run")
    src.add_argument("--model")
    ap.add_argument("--checkpoint", default="best")
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--quantize", choices=["int8"], default=None)
    ap.add_argument("--durations", nargs="+", type=float, default=[5.0, 10.0, 20.0])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    ckpt = str(Path(args.run) / args.checkpoint) if args.run else args.model
    out = Path(args.out) if args.out else (Path(args.run) / "efficiency.json" if args.run else None)
    if out is None:
        raise SystemExit("--out is required with --model")
    res = benchmark(ckpt, args.devices, args.quantize, args.durations, args.repeats, args.warmup, args.threads)
    write_json(res, out)
    print(f"params {res['n_params'] / 1e6:.2f} M | size {res['size_mb']} MB")
    for r in res["runs"]:
        print(f"  {r['device']:<4} {r['precision']:<4} {r['audio_s']:>5.1f}s  {r['latency_ms']:>9.1f} ms  "
              f"RTF {r['rtf']:.4f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
