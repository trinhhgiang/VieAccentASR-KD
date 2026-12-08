"""Greedy CTC decoding + per-group WER/CER, fairness metrics and speaker-bootstrap CIs.

    # a trained run (default checkpoint: best)
    python -m vieasr_kd.evaluate --run outputs/teacher_ctc_dro_s0 --split valid
    # zero-shot pretrained model
    python -m vieasr_kd.evaluate --model nguyenvulebinh/wav2vec2-base-vietnamese-250h --split valid --out outputs/b0
    # the test split is only scored with --final (held out until the final evaluation)
    python -m vieasr_kd.evaluate --run outputs/student_grkd_s0 --split test --final
    # INT8 dynamic quantisation on CPU
    python -m vieasr_kd.evaluate --run outputs/student_grkd_s0 --split valid --device cpu --quantize int8

No language model is used: the comparison is about the acoustic models themselves.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from vieasr_kd.config import load_config
from vieasr_kd.data.dataset import AsrDataset, collate, load_manifest
from vieasr_kd.data.samplers import eval_batches
from vieasr_kd.data.text import normalize_text
from vieasr_kd.metrics import bootstrap, summarize, utterance_errors
from vieasr_kd.models.teacher import load_ctc_model, load_processor
from vieasr_kd.utils import get_device, write_json


@torch.no_grad()
def transcribe(model, processor, dataset: AsrDataset, device: torch.device, batch_seconds: float,
               fp16: bool = True, num_workers: int = 0) -> list[str]:
    model.eval()
    use_amp = fp16 and device.type == "cuda"
    hyps: list[str | None] = [None] * len(dataset)
    batches = eval_batches(dataset.durations, batch_seconds)
    loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collate, num_workers=num_workers)
    for idx, batch in zip(batches, loader, strict=True):
        ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
        with ctx:
            logits = model(batch["input_values"].to(device)).logits
        frames = model._get_feat_extract_output_lengths(batch["input_lengths"]).tolist()
        pred = logits.argmax(-1).cpu()
        for row, i in enumerate(idx):
            text = processor.tokenizer.decode(pred[row, : frames[row]].tolist())
            hyps[i] = normalize_text(text)
    return hyps


def score(df: pd.DataFrame, hyps: list[str], groups: list[str], group_col: str,
          n_bootstrap: int = 0, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    pred = df[["utt_id", group_col, "speaker_id", "province_name", "duration", "text"]].rename(
        columns={"text": "ref"}).reset_index(drop=True)
    pred["hyp"] = hyps
    pred = pd.concat([pred, utterance_errors(pred["ref"].tolist(), hyps)], axis=1)
    summary = summarize(pred, groups, group_col)
    if n_bootstrap:
        summary["ci95"] = bootstrap(pred, groups, n=n_bootstrap, seed=seed, group_col=group_col)
    return pred, summary


def quantize_int8(model):
    return torch.ao.quantization.quantize_dynamic(model.cpu(), {torch.nn.Linear}, dtype=torch.qint8)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="training run dir (uses its config.yaml)")
    src.add_argument("--model", help="HF id or checkpoint dir, evaluated with --config")
    ap.add_argument("--checkpoint", default="best", help="best | last | explicit dir (with --run)")
    ap.add_argument("--config", default="configs/base.yaml", help="config for --model")
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test", "field"],
                    help="field = real-world recordings (scripts/build_field_manifest.py), use with --data-root")
    ap.add_argument("--final", action="store_true", help="required to score the test split")
    ap.add_argument("--out", help="output dir (default: <run>/eval/<split>)")
    ap.add_argument("--data-root", help="override paths.data_root")
    ap.add_argument("--device", default=None, help="cuda | cpu")
    ap.add_argument("--quantize", choices=["int8"], default=None)
    ap.add_argument("--max-utts", type=int, default=None)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args(argv)

    if args.split == "test" and not args.final:
        raise SystemExit("refusing to score the test split without --final (model selection must use valid)")

    if args.run:
        run = Path(args.run)
        cfg = OmegaConf.load(run / "config.yaml")
        ckpt = Path(args.checkpoint) if args.checkpoint not in {"best", "last"} else run / args.checkpoint
        default_out = run / "eval" / (args.split + ("_int8" if args.quantize else ""))
    else:
        cfg = load_config(args.config)
        ckpt = args.model
        default_out = None
    out = Path(args.out) if args.out else default_out
    if out is None:
        raise SystemExit("--out is required with --model")
    data_root = args.data_root or cfg.paths.data_root

    device = torch.device(args.device) if args.device else get_device()
    if args.quantize:
        device = torch.device("cpu")
    processor = load_processor(str(ckpt))
    model = load_ctc_model(str(ckpt), freeze_feature_encoder=False, processor=processor)
    n_params = sum(p.numel() for p in model.parameters())
    if args.quantize:
        model = quantize_int8(model)
    model.to(device)

    group_col, groups = cfg.group.key, list(cfg.group.names)
    df = load_manifest(data_root, cfg.paths.manifest, args.split, group_col, groups, cfg.audio.min_seconds,
                       cfg.audio.max_seconds, max_utts=args.max_utts, seed=0)
    ds = AsrDataset(df, data_root, processor.tokenizer,
                    normalize=bool(getattr(processor.feature_extractor, "do_normalize", True)))
    hyps = transcribe(model, processor, ds, device, cfg.eval.batch_seconds, fp16=not args.no_fp16)
    pred, summary = score(df, hyps, groups, group_col, n_bootstrap=cfg.eval.bootstrap)
    summary.update({"checkpoint": str(ckpt), "split": args.split, "quantize": args.quantize,
                    "device": str(device), "n_params": n_params})

    out.mkdir(parents=True, exist_ok=True)
    pred.to_json(out / "predictions.jsonl", orient="records", lines=True, force_ascii=False)
    write_json(summary, out / "metrics.json")
    groups_txt = "  ".join(f"{g}={v['wer']:.4f}" for g, v in summary["groups"].items())
    print(f"[{args.split}] WER={summary['wer']:.4f} macro={summary['macro_wer']:.4f} {groups_txt} "
          f"gap={summary['gap']:.4f} worst={summary['worst_group']} -> {out}")


if __name__ == "__main__":
    main()
