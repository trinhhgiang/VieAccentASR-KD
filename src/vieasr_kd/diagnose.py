"""Phase-0 diagnostics of docs/12 (no training): why does KD not beat the hard-label student?

    python -m vieasr_kd.diagnose --teacher outputs/teacher_ctc_dro_s0 \
        --students outputs/student_hard_10k_s0 outputs/student_kd_10k_s0 --out outputs/diagnose

Parts (all on the same stratified train subset, `load_manifest(max_utts=--train-utts, seed=0)`, plus valid):
- d1: WER of every model on the train subset (eval mode, no masking), next to its stored valid WER.
      Generalisation gap valid - train per group: student ~ teacher -> underfit; student >> teacher -> overfit.
- d2: WER on valid of students cut from the teacher before any training, one per `--init-layers` set.
- d3: what the teacher signal carries: blank-frame share and entropy (tau 1 and 2) of the teacher, its mean
      top-1 probability on non-blank frames per group, and the frame-level argmax agreement of every student
      with the teacher (all frames / teacher non-blank frames).
- d4: for every KD student: gradient norm of each weighted loss term (CTC, KL, feature) on `--grad-batches`
      training batches of its own sampler, at its best checkpoint, in train mode as during training, plus the
      pairwise cosine between term gradients and each term's share of the loss value. Unweighted by DRO q.
Writes <out>/diagnose.json and prints a short report. Never touches the test split.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from vieasr_kd.data.dataset import AsrDataset, collate, load_manifest
from vieasr_kd.data.samplers import build_train_sampler, eval_batches
from vieasr_kd.evaluate import score, transcribe
from vieasr_kd.losses.kd import ctc_per_utt, feature_cosine_per_utt, frame_mask, logit_kl_per_utt
from vieasr_kd.models.student import build_student, hidden_layer_map
from vieasr_kd.models.teacher import blank_id, load_ctc_model, load_processor
from vieasr_kd.utils import get_device, seed_everything, write_json


def _checkpoint(run: Path) -> Path:
    return run / "best" if (run / "best" / "config.json").is_file() else run


def _run_cfg(run: Path):
    return OmegaConf.load(run / "config.yaml")


def _name(run: Path) -> str:
    return run.name


def _summary_row(summary: dict) -> dict:
    return {"wer": summary["wer"], "macro_wer": summary["macro_wer"], "gap": summary["gap"],
            "groups": {g: v["wer"] for g, v in summary["groups"].items()}}


def stored_valid(run: Path) -> dict | None:
    path = run / "eval" / "valid" / "metrics.json"
    return _summary_row(json.loads(path.read_text())) if path.is_file() else None


# ---------------------------------------------------------------------------------------------------- d1, d2
def d1_train_wer(models: dict, processor, df: pd.DataFrame, ds: AsrDataset, cfg, device, fp16: bool,
                 valid: dict) -> dict:
    groups, key = list(cfg.group.names), cfg.group.key
    out = {}
    for name, model in models.items():
        hyps = transcribe(model, processor, ds, device, cfg.eval.batch_seconds, fp16=fp16)
        _, summary = score(df, hyps, groups, key)
        row = {"train": _summary_row(summary), "valid": valid.get(name)}
        if row["valid"] is not None:
            row["gen_gap"] = {g: row["valid"]["groups"][g] - row["train"]["groups"][g] for g in groups}
            row["gen_gap"]["all"] = row["valid"]["wer"] - row["train"]["wer"]
        out[name] = row
    return out


def d2_init_wer(teacher, processor, df: pd.DataFrame, ds: AsrDataset, cfg, device, fp16: bool,
                layer_sets: list[list[int]]) -> dict:
    groups, key = list(cfg.group.names), cfg.group.key
    out = {}
    for keep in layer_sets:
        student = build_student(teacher, keep).to(device)
        hyps = transcribe(student, processor, ds, device, cfg.eval.batch_seconds, fp16=fp16)
        _, summary = score(df, hyps, groups, key)
        out[",".join(map(str, keep))] = _summary_row(summary)
        del student
    return out


# -------------------------------------------------------------------------------------------------------- d3
class _Acc:
    """Running sums per group name."""

    def __init__(self):
        self.s: dict[str, dict[str, float]] = {}

    def add(self, group: str, key: str, value: float) -> None:
        g = self.s.setdefault(group, {})
        g[key] = g.get(key, 0.0) + float(value)

    def get(self, group: str, key: str) -> float:
        return self.s.get(group, {}).get(key, 0.0)


@torch.no_grad()
def d3_teacher_signal(teacher, students: dict, ds: AsrDataset, cfg, device, fp16: bool) -> dict:
    groups = list(cfg.group.names)
    blank = blank_id(teacher)
    use_amp = fp16 and device.type == "cuda"
    acc = _Acc()
    batches = eval_batches(ds.durations, cfg.eval.batch_seconds)
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate)
    for batch in loader:
        x = batch["input_values"].to(device)
        ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
        with ctx:
            t_logits = teacher(x).logits.float()
            s_logits = {n: m(x).logits.float() for n, m in students.items()}
        frames = teacher._get_feat_extract_output_lengths(batch["input_lengths"]).to(device)
        mask = frame_mask(frames, t_logits.shape[1])
        t_arg = t_logits.argmax(-1)
        nonblank = mask & (t_arg != blank)
        logp1 = F.log_softmax(t_logits, -1)
        ent1 = -(logp1.exp() * logp1).sum(-1)
        logp2 = F.log_softmax(t_logits / 2.0, -1)
        ent2 = -(logp2.exp() * logp2).sum(-1)
        top1 = logp1.max(-1).values.exp()
        for row, gid in enumerate(batch["group_ids"].tolist()):
            g = groups[gid]
            m, nb = mask[row], nonblank[row]
            for key, val in [("frames", m.sum()), ("nonblank", nb.sum()), ("ent1", ent1[row][m].sum()),
                             ("ent2", ent2[row][m].sum()), ("ent1_nb", ent1[row][nb].sum()),
                             ("ent2_nb", ent2[row][nb].sum()), ("top1_nb", top1[row][nb].sum())]:
                acc.add(g, key, val.item())
                acc.add("all", key, val.item())
            for n, sl in s_logits.items():
                s_arg = sl[row].argmax(-1)
                for key, val in [(f"{n}|agree", (s_arg == t_arg[row])[m].sum()),
                                 (f"{n}|agree_nb", (s_arg == t_arg[row])[nb].sum()),
                                 (f"{n}|blank", (s_arg == blank)[m].sum())]:
                    acc.add(g, key, val.item())
                    acc.add("all", key, val.item())
    out = {}
    for g in [*groups, "all"]:
        f, nb = max(acc.get(g, "frames"), 1.0), max(acc.get(g, "nonblank"), 1.0)
        row = {"frames": int(acc.get(g, "frames")),
               "teacher_blank_share": 1.0 - acc.get(g, "nonblank") / f,
               "teacher_entropy_t1": acc.get(g, "ent1") / f, "teacher_entropy_t2": acc.get(g, "ent2") / f,
               "teacher_entropy_t1_nonblank": acc.get(g, "ent1_nb") / nb,
               "teacher_entropy_t2_nonblank": acc.get(g, "ent2_nb") / nb,
               "teacher_top1_prob_nonblank": acc.get(g, "top1_nb") / nb, "students": {}}
        for n in students:
            row["students"][n] = {"agree": acc.get(g, f"{n}|agree") / f,
                                  "agree_nonblank": acc.get(g, f"{n}|agree_nb") / nb,
                                  "blank_share": acc.get(g, f"{n}|blank") / f}
        out[g] = row
    return out


# -------------------------------------------------------------------------------------------------------- d4
def _flat_grad(loss: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params, strict=True)])


def d4_grad_terms(student, teacher, run_cfg, df: pd.DataFrame, data_root: str, processor, device,
                  n_batches: int) -> dict:
    """Weighted terms exactly as compute_losses builds them with dro.mode=none: each term's scalar is
    w * sum_utt(term) / sum(frames). Computed in fp32 (no loss scaling needed)."""
    kd = run_cfg.kd
    w = {"ctc": float(kd.alpha_ctc), "kl": (1.0 - float(kd.alpha_ctc)) * float(kd.w_logit),
         "feat": float(kd.w_feature)}
    terms = [t for t in ("ctc", "kl", "feat") if w[t] > 0]
    layer_map = hidden_layer_map(list(run_cfg.model.student_keep_layers))
    blank = blank_id(student)
    normalize = bool(getattr(processor.feature_extractor, "do_normalize", True))
    ds = AsrDataset(df, data_root, processor.tokenizer, normalize)
    b = run_cfg.batching
    sampler = build_train_sampler(b.sampler, ds.durations, ds.group_ids, b.batch_seconds, b.batch_size,
                                  run_cfg.seed)
    batches = sampler.epoch_batches(0)[:n_batches]
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate)
    params = [p for p in student.parameters() if p.requires_grad]
    seed_everything(int(run_cfg.seed))
    student.train()
    teacher.eval()
    sums = {k: 0.0 for k in [*(f"norm_{t}" for t in terms), "norm_total", "value_total",
                             *(f"value_{t}" for t in terms)]}
    pairs = [(a, c) for i, a in enumerate(terms) for c in terms[i + 1:]]
    for a, c in pairs:
        sums[f"cos_{a}_{c}"] = 0.0
    used = 0
    for batch in loader:
        x = batch["input_values"].to(device)
        need_hidden = "feat" in terms
        out = student(x, output_hidden_states=need_hidden)
        with torch.no_grad():
            t_out = teacher(x, output_hidden_states=need_hidden)
        frames = student._get_feat_extract_output_lengths(batch["input_lengths"]).to(device)
        mask = frame_mask(frames, out.logits.shape[1])
        raw = {"ctc": ctc_per_utt(out.logits, batch["labels"].to(device), frames,
                                  batch["label_lengths"].to(device), blank)}
        if "kl" in terms:
            raw["kl"] = logit_kl_per_utt(out.logits, t_out.logits, mask, kd.temperature, blank,
                                         kd.blank_elimination, int(kd.get("blank_neighbors", 0)))
        if "feat" in terms:
            raw["feat"] = feature_cosine_per_utt(out.hidden_states, t_out.hidden_states, layer_map, mask)
        denom = frames.sum().clamp_min(1)
        losses = {t: w[t] * raw[t].sum() / denom for t in terms}
        grads = {t: _flat_grad(losses[t], params) for t in terms}
        total = sum(grads.values())
        for t in terms:
            sums[f"norm_{t}"] += grads[t].norm().item()
            sums[f"value_{t}"] += losses[t].item()
        sums["norm_total"] += total.norm().item()
        sums["value_total"] += sum(v.item() for v in losses.values())
        for a, c in pairs:
            sums[f"cos_{a}_{c}"] += F.cosine_similarity(grads[a], grads[c], dim=0).item()
        used += 1
        del out, t_out, grads, total
    if not used:
        raise RuntimeError("no training batch for d4")
    res = {k: v / used for k, v in sums.items()}
    res["batches"] = used
    res["weights"] = {t: w[t] for t in terms}
    norm_sum = sum(res[f"norm_{t}"] for t in terms)
    res["norm_share"] = {t: res[f"norm_{t}"] / norm_sum for t in terms}
    res["value_share"] = {t: res[f"value_{t}"] / res["value_total"] for t in terms}
    return res


# ------------------------------------------------------------------------------------------------------ main
def report(res: dict) -> str:
    lines = []
    if "d1" in res:
        lines.append("d1 WER train subset -> valid (gen gap), all / per group")
        for n, r in res["d1"].items():
            v = r["valid"]["wer"] if r["valid"] else float("nan")
            gg = r.get("gen_gap", {})
            lines.append(f"  {n:32s} train {r['train']['wer']:.4f} valid {v:.4f} gen_gap {gg.get('all', math.nan):+.4f} "
                         + " ".join(f"{g}={x:+.4f}" for g, x in gg.items() if g != "all"))
    if "d2" in res:
        lines.append("d2 WER on valid of students cut from the teacher, before training")
        for k, r in res["d2"].items():
            lines.append(f"  [{k}] {r['wer']:.4f}")
    if "d3" in res:
        for split, r in res["d3"].items():
            a = r["all"]
            lines.append(f"d3 [{split}] teacher blank share {a['teacher_blank_share']:.3f} entropy t1 "
                         f"{a['teacher_entropy_t1']:.3f} t2 {a['teacher_entropy_t2']:.3f} | non-blank top1 per "
                         "group " + " ".join(f"{g}={v['teacher_top1_prob_nonblank']:.3f}" for g, v in r.items()
                                             if g != "all"))
            for n, s in a["students"].items():
                lines.append(f"  {n:32s} agree {s['agree']:.4f} agree_nonblank {s['agree_nonblank']:.4f} "
                             f"blank {s['blank_share']:.3f}")
    if "d4" in res:
        for n, r in res["d4"].items():
            lines.append(f"d4 {n}: grad-norm share " + " ".join(f"{t}={v:.3f}" for t, v in r["norm_share"].items())
                         + " | value share " + " ".join(f"{t}={v:.3f}" for t, v in r["value_share"].items())
                         + " | " + " ".join(f"{k}={v:+.3f}" for k, v in r.items() if k.startswith("cos_")))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="teacher run dir (its config.yaml gives groups/eval)")
    ap.add_argument("--students", nargs="*", default=[], help="student run dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--parts", nargs="+", default=["d1", "d2", "d3", "d4"], choices=["d1", "d2", "d3", "d4"])
    ap.add_argument("--train-utts", type=int, default=1500)
    ap.add_argument("--valid-utts", type=int, default=None, help="cap valid (smoke tests)")
    ap.add_argument("--init-layers", nargs="+", default=["2,5,8,11", "0,1,2,11", "0,1,2,3"])
    ap.add_argument("--grad-batches", type=int, default=20)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args(argv)

    t_run = Path(args.teacher)
    cfg = _run_cfg(t_run)
    data_root = args.data_root or cfg.paths.data_root
    device = torch.device(args.device) if args.device else get_device()
    fp16 = not args.no_fp16
    processor = load_processor(str(_checkpoint(t_run)))
    teacher = load_ctc_model(str(_checkpoint(t_run)), freeze_feature_encoder=True, processor=processor).to(device)
    teacher.eval()
    s_runs = [Path(s) for s in args.students]
    students = {}
    for r in s_runs:
        m = load_ctc_model(str(_checkpoint(r)), freeze_feature_encoder=False, processor=processor).to(device)
        m.eval()
        students[_name(r)] = m

    groups, key = list(cfg.group.names), cfg.group.key
    mk = dict(group_key=key, group_names=groups, min_seconds=cfg.audio.min_seconds,
              max_seconds=cfg.audio.max_seconds, seed=0)
    train_df = load_manifest(data_root, cfg.paths.manifest, "train", max_utts=args.train_utts, **mk)
    valid_df = load_manifest(data_root, cfg.paths.manifest, "valid", max_utts=args.valid_utts, **mk)
    normalize = bool(getattr(processor.feature_extractor, "do_normalize", True))
    train_ds = AsrDataset(train_df, data_root, processor.tokenizer, normalize)
    valid_ds = AsrDataset(valid_df, data_root, processor.tokenizer, normalize)
    res: dict = {"train_utts": len(train_df), "train_hours": float(train_df["duration"].sum() / 3600),
                 "train_per_group": train_df[key].value_counts().to_dict(), "valid_utts": len(valid_df),
                 "teacher": t_run.name, "students": list(students)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def save():
        write_json(res, out / "diagnose.json")

    if "d1" in args.parts:
        models = {t_run.name: teacher, **students}
        valid = {t_run.name: stored_valid(t_run), **{_name(r): stored_valid(r) for r in s_runs}}
        res["d1"] = d1_train_wer(models, processor, train_df, train_ds, cfg, device, fp16, valid)
        save()
    if "d2" in args.parts:
        sets = [[int(v) for v in s.split(",")] for s in args.init_layers]
        res["d2"] = d2_init_wer(teacher, processor, valid_df, valid_ds, cfg, device, fp16, sets)
        save()
    if "d3" in args.parts:
        res["d3"] = {"train": d3_teacher_signal(teacher, students, train_ds, cfg, device, fp16),
                     "valid": d3_teacher_signal(teacher, students, valid_ds, cfg, device, fp16)}
        save()
    if "d4" in args.parts:
        res["d4"] = {}
        full_train = load_manifest(data_root, cfg.paths.manifest, "train", max_utts=None, **mk)
        for r, (n, m) in zip(s_runs, students.items(), strict=True):
            rc = _run_cfg(r)
            if not rc.kd.enabled:
                continue
            m.config.mask_time_prob = float(rc.model.mask_time_prob)
            if rc.model.freeze_feature_encoder:
                m.freeze_feature_encoder()   # as in training: the CNN gets no gradient
            res["d4"][n] = d4_grad_terms(m, teacher, rc, full_train, data_root, processor, device,
                                         args.grad_batches)
            m.eval()
            save()
    save()
    print(report(res))
    print(f"-> {out / 'diagnose.json'}")


if __name__ == "__main__":
    main()
