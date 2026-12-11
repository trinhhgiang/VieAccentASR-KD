"""Beam-search decoding with a word n-gram LM (pyctcdecode + `vieasr_kd.ngram.ArpaModel`, no KenLM build) over a trained run, for a grid of (alpha, beta).

    python -m vieasr_kd.ngram --manifest <data_root>/manifest.csv --out lm.arpa
    python -m vieasr_kd.lm_sweep --run outputs/student_kd_20k_s1 --arpa lm.arpa --split valid \
        --alphas 0.3 0.5 0.8 --betas 0 1 2

The model runs once; its log-probabilities are decoded greedily (cross-checked against the stored
`eval/<split>/metrics.json` of the run, so the setup is known to reproduce `vieasr_kd.evaluate`) and then with
the LM at every grid point. Each point is written like `evaluate` output (`metrics.json` with the LM settings,
`predictions.jsonl`) under `<run>/eval/<split>_lm/a<alpha>_b<beta>/`, with a summary in `sweep.json`. This is a
deployment add-on: the model comparisons of the thesis stay greedy, and alpha/beta are chosen on valid only.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from vieasr_kd.data.dataset import AsrDataset, collate, load_manifest
from vieasr_kd.data.samplers import eval_batches
from vieasr_kd.data.text import normalize_text
from vieasr_kd.evaluate import score
from vieasr_kd.models.teacher import load_ctc_model, load_processor
from vieasr_kd.ngram import EOS, ArpaModel
from vieasr_kd.utils import get_device, write_json

CHECK_TOL = 1e-3   # greedy WER here vs the WER stored by evaluate (fp16 kernels may differ per GPU)
UNK_LABEL = "⁇"    # not a word character: dropped by normalize_text like the greedy "<unk>" brackets


@torch.no_grad()
def log_probs(model, dataset: AsrDataset, device: torch.device, batch_seconds: float,
              fp16: bool = True) -> list[np.ndarray]:
    """Per-utterance (frames, vocab) CTC log-probabilities, batched exactly like `evaluate.transcribe`."""
    model.eval()
    use_amp = fp16 and device.type == "cuda"
    out: list[np.ndarray | None] = [None] * len(dataset)
    batches = eval_batches(dataset.durations, batch_seconds)
    loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collate)
    for idx, batch in zip(batches, loader, strict=True):
        ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
        with ctx:
            logits = model(batch["input_values"].to(device)).logits
        frames = model._get_feat_extract_output_lengths(batch["input_lengths"]).tolist()
        lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        for row, i in enumerate(idx):
            out[i] = lp[row, : frames[row]]
    return out


def greedy(tokenizer, lps: list[np.ndarray]) -> list[str]:
    return [normalize_text(tokenizer.decode(lp.argmax(-1).tolist())) for lp in lps]


def ctc_labels(tokenizer, size: int) -> list[str]:
    """pyctcdecode labels for output ids 0..size-1: blank (pad) -> "", word delimiter -> " "."""
    inv = {i: t for t, i in tokenizer.get_vocab().items()}
    labels = []
    for i in range(size):
        tok = inv[i]
        if i == tokenizer.pad_token_id:
            labels.append("")
        elif tok == tokenizer.word_delimiter_token:
            labels.append(" ")
        elif i == tokenizer.unk_token_id:
            labels.append(UNK_LABEL)
        elif tok in tokenizer.all_special_tokens:   # e.g. <s>/</s>: a distinct private-use char, never a word char
            labels.append(chr(0xE000 + i))
        else:
            labels.append(tok)
    return labels


def build_decoder(labels: list[str], arpa: str, alpha: float, beta: float):
    """pyctcdecode beam search with the pure-Python ARPA model in place of a kenlm.Model. pyctcdecode's
    LanguageModel only touches KenLM through `kenlm.State()` in these three methods; the overrides keep its
    scoring (unknown-word offset, end-of-sentence score, alpha/beta, log10 -> ln) unchanged."""
    from pyctcdecode.alphabet import Alphabet
    from pyctcdecode.constants import LOG_BASE_CHANGE_FACTOR
    from pyctcdecode.decoder import BeamSearchDecoderCTC
    from pyctcdecode.language_model import LanguageModel

    class ArpaLanguageModel(LanguageModel):
        def get_start_state(self):
            return self._kenlm_model.begin_state() if self.score_boundary else ()

        def _get_raw_end_score(self, start_state) -> float:
            return self._kenlm_model.base_score(start_state, EOS)[0] if self.score_boundary else 0.0

        def score(self, prev_state, word: str, is_last_word: bool = False):
            lm_score, end_state = self._kenlm_model.base_score(prev_state, word)
            if len(self._unigram_set) > 0 and word not in self._unigram_set or word not in self._kenlm_model:
                lm_score += self.unk_score_offset
            if is_last_word:
                lm_score = lm_score + self._get_raw_end_score(end_state)
            return self.alpha * lm_score * LOG_BASE_CHANGE_FACTOR + self.beta, end_state

    model = ArpaModel(arpa)
    lm = ArpaLanguageModel(model, sorted(model.words), alpha=alpha, beta=beta)
    return BeamSearchDecoderCTC(Alphabet.build_alphabet(labels), lm)


def fmt(x: float) -> str:
    return f"{x:g}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training run dir (uses its config.yaml)")
    ap.add_argument("--checkpoint", default="best")
    ap.add_argument("--arpa", required=True, help="ARPA word LM built from the train split (vieasr_kd.ngram)")
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--final", action="store_true", help="required to score the test split")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.8], help="LM weight")
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0, 2.0], help="word insertion bonus")
    ap.add_argument("--beam-width", type=int, default=50)
    ap.add_argument("--workers", type=int, default=None,
                    help="decoding processes (default: min(4, CPUs); each one forks the parent)")
    ap.add_argument("--expect-wer", type=float, default=None,
                    help="greedy WER the run must reproduce (default: <run>/eval/<split>/metrics.json if present)")
    ap.add_argument("--out", help="default: <run>/eval/<split>_lm")
    ap.add_argument("--data-root", help="override paths.data_root")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-utts", type=int, default=None)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("refusing to score the test split without --final (alpha/beta are chosen on valid)")

    run = Path(args.run)
    cfg = OmegaConf.load(run / "config.yaml")
    ckpt = run / args.checkpoint
    out = Path(args.out) if args.out else run / "eval" / f"{args.split}_lm"
    data_root = args.data_root or cfg.paths.data_root
    device = torch.device(args.device) if args.device else get_device()

    processor = load_processor(str(ckpt))
    model = load_ctc_model(str(ckpt), freeze_feature_encoder=False, processor=processor).to(device)
    group_col, groups = cfg.group.key, list(cfg.group.names)
    df = load_manifest(data_root, cfg.paths.manifest, args.split, group_col, groups, cfg.audio.min_seconds,
                       cfg.audio.max_seconds, max_utts=args.max_utts, seed=0)
    ds = AsrDataset(df, data_root, processor.tokenizer,
                    normalize=bool(getattr(processor.feature_extractor, "do_normalize", True)))
    t0 = time.time()
    lps = log_probs(model, ds, device, cfg.eval.batch_seconds, fp16=not args.no_fp16)
    t_model = time.time() - t0
    del model   # free memory before forking decoder processes (each fork copies the parent)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out.mkdir(parents=True, exist_ok=True)
    pred, summary = score(df, greedy(processor.tokenizer, lps), groups, group_col)
    (out / "greedy").mkdir(exist_ok=True)
    pred.to_json(out / "greedy" / "predictions.jsonl", orient="records", lines=True, force_ascii=False)
    write_json({**summary, "checkpoint": str(ckpt), "split": args.split}, out / "greedy" / "metrics.json")
    stored_path = run / "eval" / args.split / "metrics.json"
    stored = args.expect_wer
    if stored is None and stored_path.is_file() and args.max_utts is None:
        stored = json.loads(stored_path.read_text())["wer"]
    cross = {"stored": None, "ok": True}
    if stored is not None:
        cross = {"stored": stored, "greedy": summary["wer"], "ok": abs(summary["wer"] - stored) <= CHECK_TOL}
        print(f"cross-check {run.name}: stored {args.split} WER {stored:.5f}, greedy here {summary['wer']:.5f}")
        if not cross["ok"]:
            raise SystemExit(f"cross-check failed for {run}: greedy WER {summary['wer']:.5f} vs stored {stored:.5f}")

    labels = ctc_labels(processor.tokenizer, lps[0].shape[-1])
    decoder = build_decoder(labels, str(args.arpa), alpha=args.alphas[0], beta=args.betas[0])
    workers = args.workers or min(4, multiprocessing.cpu_count())
    grid = []
    for alpha in args.alphas:
        for beta in args.betas:
            decoder.reset_params(alpha=alpha, beta=beta)
            t0 = time.time()
            if workers > 1:
                with multiprocessing.get_context("fork").Pool(workers) as pool:
                    texts = decoder.decode_batch(pool, lps, beam_width=args.beam_width)
            else:
                texts = [decoder.decode(lp, beam_width=args.beam_width) for lp in lps]
            secs = time.time() - t0
            hyps = [normalize_text(t) for t in texts]
            p, s = score(df, hyps, groups, group_col, n_bootstrap=cfg.eval.bootstrap)
            name = f"a{fmt(alpha)}_b{fmt(beta)}"
            s.update({"checkpoint": str(ckpt), "split": args.split, "n_utts": len(hyps),
                      "lm": {"arpa": str(args.arpa), "alpha": alpha, "beta": beta, "beam_width": args.beam_width,
                             "decode_seconds": round(secs, 2)}})
            (out / name).mkdir(parents=True, exist_ok=True)
            p.to_json(out / name / "predictions.jsonl", orient="records", lines=True, force_ascii=False)
            write_json(s, out / name / "metrics.json")
            grid.append({"dir": name, "alpha": alpha, "beta": beta, "wer": s["wer"], "macro_wer": s["macro_wer"],
                         "gap": s["gap"], "decode_seconds": round(secs, 2)})
            print(f"[{args.split} LM a={fmt(alpha)} b={fmt(beta)}] WER={s['wer']:.4f} gap={s['gap']:.4f} "
                  f"({secs / len(hyps) * 1000:.1f} ms/utt, {workers} proc)")

    best = min(grid, key=lambda g: g["wer"])
    write_json({"run": str(run), "split": args.split, "n_utts": len(lps), "model_seconds": round(t_model, 2),
                "greedy": {"wer": summary["wer"], "macro_wer": summary["macro_wer"], "gap": summary["gap"]},
                "cross_check": cross, "grid": grid, "best": best}, out / "sweep.json")
    print(f"greedy WER {summary['wer']:.4f} -> best LM {best['dir']} WER {best['wer']:.4f} -> {out}")


if __name__ == "__main__":
    main()
