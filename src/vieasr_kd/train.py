"""Single training entry point for every experiment (teacher ERM / group DRO / CTC-DRO, student hard-label /
KD / group-robust KD). All differences live in the config.

    python -m vieasr_kd.train --config configs/teacher_ctc_dro.yaml --set seed=1
    TEACHER_CKPT=outputs/teacher_ctc_dro_s0/best python -m vieasr_kd.train --config configs/student_grkd.yaml

Run directory <output_root>/<experiment>_s<seed>/: config.yaml, run_meta.json, train.log, train_log.jsonl,
best/ (selected by validation `eval.select_metric`), last/ (+ trainer_state.pt, for resuming).
Resuming: automatic from <run>/last, or `--set runtime.resume_from=<run dir or checkpoint dir>` (e.g. the output
of a previous Kaggle session attached as input).
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vieasr_kd.config import load_config, run_dir, save_config
from vieasr_kd.data.dataset import AsrDataset, collate, load_manifest
from vieasr_kd.data.samplers import build_train_sampler
from vieasr_kd.evaluate import score, transcribe
from vieasr_kd.losses.group_dro import GroupWeighter
from vieasr_kd.losses.kd import (
    combined_kd_per_utt,
    ctc_per_utt,
    feature_cosine_per_utt,
    frame_mask,
    kl_frame_selection,
    logit_kl_per_utt,
)
from vieasr_kd.models.student import build_student, hidden_layer_map
from vieasr_kd.models.teacher import blank_id, load_ctc_model, load_processor
from vieasr_kd.utils import append_jsonl, get_device, get_logger, run_metadata, seed_everything, write_json

STATE_FILE = "trainer_state.pt"


def linear_schedule(optimizer, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def find_resume_dir(cfg, out: Path) -> Path | None:
    candidates = []
    if cfg.runtime.resume_from:
        r = Path(cfg.runtime.resume_from)
        candidates += [r, r / "last"]
    candidates.append(out / "last")
    for c in candidates:
        if (c / STATE_FILE).is_file():
            return c
    if cfg.runtime.resume_from:
        raise FileNotFoundError(f"no {STATE_FILE} under {cfg.runtime.resume_from}")
    return None


def save_checkpoint(path: Path, model, processor, state: dict | None = None, extra: dict | None = None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    processor.save_pretrained(tmp)
    if state is not None:
        torch.save(state, tmp / STATE_FILE)
    if extra is not None:
        write_json(extra, tmp / "info.json")
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def build_models(cfg, processor, resume: Path | None):
    """Returns (model to train, frozen KD teacher or None)."""
    m = cfg.model
    source = m.init_from or m.teacher_name
    if not m.student_keep_layers:
        model = load_ctc_model(str(resume or source), layerdrop=m.layerdrop, mask_time_prob=m.mask_time_prob,
                               gradient_checkpointing=m.gradient_checkpointing,
                               freeze_feature_encoder=m.freeze_feature_encoder, processor=processor,
                               mask_feature_prob=m.mask_feature_prob, mask_feature_length=m.mask_feature_length)
        return model, None

    teacher = load_ctc_model(str(source), freeze_feature_encoder=True, processor=processor)
    if resume is not None:
        student = load_ctc_model(str(resume), layerdrop=m.layerdrop, mask_time_prob=m.mask_time_prob,
                                 processor=processor, freeze_feature_encoder=False,
                                 mask_feature_prob=m.mask_feature_prob, mask_feature_length=m.mask_feature_length)
    else:
        student = build_student(teacher, list(m.student_keep_layers), layerdrop=m.layerdrop)
        student.config.mask_time_prob = m.mask_time_prob
        if m.mask_feature_prob is not None:
            student.config.mask_feature_prob = m.mask_feature_prob
        if m.mask_feature_length is not None:
            student.config.mask_feature_length = m.mask_feature_length
    if m.freeze_feature_encoder:
        student.freeze_feature_encoder()
    if m.gradient_checkpointing:
        student.gradient_checkpointing_enable()
    if not cfg.kd.enabled:
        return student, None
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return student, teacher


def compute_losses(cfg, model, teacher, batch, device, weighter: GroupWeighter, amp_ctx, layer_map, step: int = 0):
    kd = cfg.kd
    x = batch["input_values"].to(device, non_blocking=True)
    labels = batch["labels"].to(device)
    label_lengths = batch["label_lengths"].to(device)
    gids = batch["group_ids"].to(device)
    carl_ctc, carl_kl = float(kd.carl_ctc), float(kd.carl_kl)
    use_carl = teacher is not None and (carl_ctc > 0 or carl_kl > 0)
    need_hidden = teacher is not None and (kd.w_feature > 0 or use_carl)
    with amp_ctx():
        out = model(x, output_hidden_states=need_hidden)
    frames = model._get_feat_extract_output_lengths(batch["input_lengths"]).to(device)
    blank = blank_id(model)
    ctc = ctc_per_utt(out.logits, labels, frames, label_lengths, blank)
    stats = {"ctc": ctc.detach().mean().item()}
    per_utt = ctc
    if teacher is not None:
        with torch.no_grad(), amp_ctx():
            t_out = teacher(x, output_hidden_states=need_hidden)
        if t_out.logits.shape != out.logits.shape:
            raise RuntimeError(f"teacher/student frame mismatch {t_out.logits.shape} vs {out.logits.shape}")
        mask = frame_mask(frames, out.logits.shape[1])
        n_nb = int(kd.get("blank_neighbors", 0))
        kl = feat = None
        if kd.w_logit > 0:
            kl = logit_kl_per_utt(out.logits, t_out.logits, mask, kd.temperature, blank, kd.blank_elimination, n_nb)
            stats["kl"] = kl.detach().mean().item()
            sel = kl_frame_selection(t_out.logits, mask, blank, kd.blank_elimination, n_nb)
            stats["kl_sel"] = (sel.sum() / mask.sum().clamp_min(1)).item()   # share of real frames under the KL
        if kd.w_feature > 0:
            fmap = layer_map[-1:] if kd.feature_layers == "last" else layer_map
            feat = feature_cosine_per_utt(out.hidden_states, t_out.hidden_states, fmap, mask)
            stats["feat"] = feat.detach().mean().item()
        stage_steps = int(kd.feature_stage_steps)
        if stage_steps > 0:
            stats["stage"] = 1.0 if step < stage_steps else 2.0
        if step < stage_steps:
            # CARL stage 1 (Tian et al. 2022, Sec. 2.2.1): imitate the teacher's features before using the labels
            per_utt = kd.w_feature * feat
        else:
            per_utt = combined_kd_per_utt(ctc, kl, feat, kd.alpha_ctc, kd.w_logit, kd.w_feature)
            if use_carl:
                # CARL branch (Eq. 6-9): the student's encoder output through the teacher's frozen classifier. Widths
                # match (the student keeps teacher layers), so the Conv1d Tian use to match dimensions is not needed.
                with amp_ctx():
                    st_logits = teacher.lm_head(out.hidden_states[-1])
                c_ctc = ctc_per_utt(st_logits, labels, frames, label_lengths, blank)
                c_kl = logit_kl_per_utt(st_logits, t_out.logits, mask, kd.temperature, blank, True, n_nb)
                stats["carl_ctc"] = c_ctc.detach().mean().item()
                stats["carl_kl"] = c_kl.detach().mean().item()
                per_utt = per_utt + carl_ctc * c_ctc + carl_kl * c_kl
    # Group weighting sees raw per-utterance values (what the DRO step sizes are calibrated for); the scalar
    # used for backprop is then normalised per output frame so its scale does not depend on batch length.
    signal = ctc if cfg.dro.get("signal", "loss") == "ctc" else None   # "loss": q follows the trained loss itself
    weighted = weighter(per_utt, gids, signal)
    loss = weighted * len(per_utt) / frames.sum().clamp_min(1)
    stats["loss_per_utt"] = per_utt.detach().mean().item()
    return loss, stats


def validate(cfg, model, processor, valid_ds, valid_df, device, groups):
    hyps = transcribe(model, processor, valid_ds, device, cfg.eval.batch_seconds, fp16=cfg.optim.fp16,
                      num_workers=cfg.batching.num_workers)
    _, summary = score(valid_df, hyps, groups, cfg.group.key)
    model.train()
    return summary


def train(cfg) -> Path:
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(log_file=out / "train.log")
    start_time = time.time()
    seed_everything(cfg.seed)
    device = get_device()
    use_amp = cfg.optim.fp16 and device.type == "cuda"
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else nullcontext
    groups = list(cfg.group.names)

    resume = find_resume_dir(cfg, out)
    processor = load_processor(str(resume or cfg.model.init_from or cfg.model.teacher_name))
    save_config(cfg, out / "config.yaml")
    write_json(run_metadata(), out / "run_meta.json")
    log.info(f"run dir {out} | device {device} | amp {use_amp} | resume from {resume}")

    mcfg = dict(group_key=cfg.group.key, group_names=groups, min_seconds=cfg.audio.min_seconds,
                max_seconds=cfg.audio.max_seconds, seed=cfg.seed)
    train_df = load_manifest(cfg.paths.data_root, cfg.paths.manifest, cfg.data.train_split,
                             max_utts=cfg.data.max_utts_per_split, **mcfg)
    valid_cap = cfg.eval.max_utts or cfg.data.max_utts_per_split
    valid_df = load_manifest(cfg.paths.data_root, cfg.paths.manifest, cfg.data.valid_split,
                             max_utts=valid_cap, **mcfg)
    normalize = bool(getattr(processor.feature_extractor, "do_normalize", True))
    train_ds = AsrDataset(train_df, cfg.paths.data_root, processor.tokenizer, normalize)
    valid_ds = AsrDataset(valid_df, cfg.paths.data_root, processor.tokenizer, normalize)
    counts = train_df[cfg.group.key].value_counts().to_dict()
    log.info(f"train {len(train_df)} utts {train_df['duration'].sum() / 3600:.2f} h per group {counts} | "
             f"valid {len(valid_df)} utts")
    if cfg.dro.mode != "none" and len(counts) < len(groups):
        raise ValueError(f"group DRO needs training data for every group, got {counts}")

    model, teacher = build_models(cfg, processor, resume)
    model.to(device).train()
    if teacher is not None:
        teacher.to(device)
    layer_map = hidden_layer_map(list(cfg.model.student_keep_layers)) if cfg.model.student_keep_layers else []
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"model params {n_params / 1e6:.2f} M (trainable {n_train / 1e6:.2f} M) | KD teacher: "
             f"{'yes' if teacher is not None else 'no'} | layer map {layer_map}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    total = int(cfg.optim.max_steps)
    scheduler = linear_schedule(optimizer, int(cfg.optim.warmup_ratio * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    fixed_q = None
    if cfg.dro.mode == "balanced":   # fixed q proportional to 1 / training hours: equal loss mass per group
        hours = train_df.groupby(cfg.group.key)["duration"].sum().reindex(groups).to_numpy(dtype=float)
        fixed_q = (1.0 / hours) / (1.0 / hours).sum()
        log.info(f"balanced group weights q {dict(zip(groups, fixed_q.round(4).tolist(), strict=True))}")
    weighter = GroupWeighter(len(groups), cfg.dro.mode, cfg.dro.step_size, cfg.dro.smoothing,
                             cfg.dro.group_reduction, cfg.dro.q_epsilon, fixed_q=fixed_q)
    sampler = build_train_sampler(cfg.batching.sampler, train_ds.durations, train_ds.group_ids,
                                  cfg.batching.batch_seconds, cfg.batching.batch_size, cfg.seed)
    log.info(f"sampler {cfg.batching.sampler}: {len(sampler)} batches/epoch | dro {cfg.dro.mode}")

    step, epoch, batch_pos = 0, 0, 0
    best = math.inf
    if resume is not None:
        st = torch.load(resume / STATE_FILE, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        weighter.load_state_dict(st["weighter"])
        step, epoch, batch_pos, best = st["step"], st["epoch"], st["batch_pos"], st["best"]
        torch.set_rng_state(st["torch_rng"])
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        log.info(f"resumed at step {step}, epoch {epoch}, batch {batch_pos}, best {best:.4f}")

    def trainer_state():
        return {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "weighter": weighter.state_dict(), "step": step,
                "epoch": epoch, "batch_pos": batch_pos, "best": best, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

    def evaluate_and_save():
        nonlocal best
        summary = validate(cfg, model, processor, valid_ds, valid_df, device, groups)
        metric = summary[cfg.eval.select_metric]
        improved = metric < best
        if improved:
            best = metric
            save_checkpoint(out / "best", model, processor, extra={"step": step, "metrics": summary})
        save_checkpoint(out / "last", model, processor, state=trainer_state())
        append_jsonl({"type": "eval", "step": step, **{k: v for k, v in summary.items() if k != "groups"},
                      "groups": {g: v["wer"] for g, v in summary["groups"].items()}}, out / "train_log.jsonl")
        log.info(f"[eval step {step}] wer {summary['wer']:.4f} macro {summary['macro_wer']:.4f} "
                 f"gap {summary['gap']:.4f} worst {summary['worst_group']}={summary['worst_wer']:.4f} "
                 f"{'*best*' if improved else ''}")

    budget_s = float(cfg.runtime.time_budget_hours) * 3600
    accum = int(cfg.optim.grad_accum)
    micro = 0
    running: dict[str, float] = {}
    optimizer.zero_grad(set_to_none=True)
    while step < total:
        batches = sampler.epoch_batches(epoch)
        loader = DataLoader(train_ds, batch_sampler=batches[batch_pos:], collate_fn=collate,
                            num_workers=cfg.batching.num_workers, pin_memory=device.type == "cuda")
        for batch in loader:
            loss, stats = compute_losses(cfg, model, teacher, batch, device, weighter, amp_ctx, layer_map,
                                         step=step)
            scaler.scale(loss / accum).backward()
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v / accum
            batch_pos += 1
            micro += 1
            if micro % accum:
                continue
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.optim.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.runtime.log_every == 0 or step == 1:
                rec = {"type": "train", "step": step, "epoch": epoch, "lr": scheduler.get_last_lr()[0],
                       "grad_norm": float(grad_norm), "q": [round(float(x), 6) for x in weighter.q],
                       "elapsed_min": round((time.time() - start_time) / 60, 2), **running}
                if device.type == "cuda":   # peak since the start of this process (all GPU memory, this device)
                    rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                append_jsonl(rec, out / "train_log.jsonl")
                log.info(f"step {step}/{total} ep {epoch} " + " ".join(
                    f"{k} {v:.4g}" for k, v in running.items()) + f" q {rec['q']}")
            running = {}
            if step % cfg.eval.every_steps == 0 or step == total:
                evaluate_and_save()
            if time.time() - start_time > budget_s and step < total:
                save_checkpoint(out / "last", model, processor, state=trainer_state())
                log.info(f"time budget reached at step {step}; resume with --set runtime.resume_from={out}")
                return out
            if step >= total:
                break
        else:
            epoch += 1
            batch_pos = 0
    log.info(f"done: best {cfg.eval.select_metric} = {best:.4f}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    train(cfg)


if __name__ == "__main__":
    sys.exit(main())
