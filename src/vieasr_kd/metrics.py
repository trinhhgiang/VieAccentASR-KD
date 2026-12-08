"""WER/CER per group, fairness metrics and speaker-level bootstrap.

Group WER is corpus-level (sum of word errors / sum of reference words within the group). Utterances of the same
speaker are correlated, so confidence intervals resample *speakers*, stratified by group.
"""

from __future__ import annotations

import jiwer
import numpy as np
import pandas as pd


def utterance_errors(refs: list[str], hyps: list[str]) -> pd.DataFrame:
    rows = []
    for ref, hyp in zip(refs, hyps, strict=True):
        w = jiwer.process_words(ref, hyp)
        c = jiwer.process_characters(ref, hyp)
        rows.append({
            "word_err": w.substitutions + w.deletions + w.insertions, "word_n": len(ref.split()),
            "sub": w.substitutions, "del": w.deletions, "ins": w.insertions,
            "char_err": c.substitutions + c.deletions + c.insertions, "char_n": len(ref),
        })
    return pd.DataFrame(rows)


def fairness(group_wer: dict[str, float]) -> dict:
    vals = np.array(list(group_wer.values()))
    worst, best = float(vals.max()), float(vals.min())
    return {
        "worst_wer": worst,
        "best_wer": best,
        "worst_group": max(group_wer, key=group_wer.get),
        "gap": worst - best,
        "rel_gap": (worst - best) / best if best > 0 else float("inf"),
        "macro_wer": float(vals.mean()),
        "group_var": float(vals.var()),
    }


def summarize(df: pd.DataFrame, groups: list[str], group_col: str = "region") -> dict:
    """df: one row per utterance with columns from `utterance_errors` + group_col."""
    per_group = {}
    for g in groups:
        sub = df[df[group_col] == g]
        if sub.empty:
            continue
        per_group[g] = {
            "wer": float(sub["word_err"].sum() / sub["word_n"].sum()),
            "cer": float(sub["char_err"].sum() / sub["char_n"].sum()),
            "n_utts": int(len(sub)),
            "n_speakers": int(sub["speaker_id"].nunique()) if "speaker_id" in sub else None,
        }
    out = {
        "wer": float(df["word_err"].sum() / df["word_n"].sum()),  # micro (pooled over words)
        "cer": float(df["char_err"].sum() / df["char_n"].sum()),
        "n_utts": int(len(df)),
        "groups": per_group,
    }
    out.update(fairness({g: v["wer"] for g, v in per_group.items()}))
    return out


def _speaker_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    return df.groupby([group_col, "speaker_id"], as_index=False)[["word_err", "word_n"]].sum()


def bootstrap(df: pd.DataFrame, groups: list[str], n: int = 1000, seed: int = 0,
              group_col: str = "region") -> dict:
    """95% CIs (percentile) of per-group WER, gap, worst and macro WER, resampling speakers within groups."""
    rng = np.random.default_rng(seed)
    spk = _speaker_table(df, group_col)
    present = [g for g in groups if (spk[group_col] == g).any()]
    draws = {g: [] for g in present}
    for g in present:
        s = spk[spk[group_col] == g]
        err, num = s["word_err"].to_numpy(), s["word_n"].to_numpy()
        idx = rng.integers(0, len(s), size=(n, len(s)))
        draws[g] = err[idx].sum(1) / num[idx].sum(1)
    mat = np.stack([draws[g] for g in present], axis=1)  # (n, G)
    stats = {f"wer_{g}": mat[:, i] for i, g in enumerate(present)}
    stats.update({"gap": mat.max(1) - mat.min(1), "worst_wer": mat.max(1), "macro_wer": mat.mean(1)})
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def paired_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, groups: list[str], metric: str = "gap",
                     n: int = 1000, seed: int = 0, group_col: str = "region") -> dict:
    """metric(A) - metric(B) on identical speaker resamples. p_value = share of resamples where A is not
    better (diff >= 0), for metrics where lower is better."""
    keys = ["utt_id", group_col, "speaker_id"]
    merged = df_a[keys + ["word_err", "word_n"]].merge(
        df_b[["utt_id", "word_err"]], on="utt_id", suffixes=("_a", "_b"), validate="one_to_one")
    if len(merged) != len(df_a) or len(merged) != len(df_b):
        raise ValueError("paired bootstrap needs predictions on the same utterances")
    spk = merged.groupby([group_col, "speaker_id"], as_index=False)[["word_err_a", "word_err_b", "word_n"]].sum()
    rng = np.random.default_rng(seed)
    present = [g for g in groups if (spk[group_col] == g).any()]
    wa, wb = [], []
    for g in present:
        s = spk[spk[group_col] == g]
        idx = rng.integers(0, len(s), size=(n, len(s)))
        num = s["word_n"].to_numpy()[idx].sum(1)
        wa.append(s["word_err_a"].to_numpy()[idx].sum(1) / num)
        wb.append(s["word_err_b"].to_numpy()[idx].sum(1) / num)
    a, b = np.stack(wa, 1), np.stack(wb, 1)
    fn = {"gap": lambda m: m.max(1) - m.min(1), "worst_wer": lambda m: m.max(1),
          "macro_wer": lambda m: m.mean(1)}[metric]
    diff = fn(a) - fn(b)
    return {"metric": metric, "mean_diff": float(diff.mean()),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "p_value": float((diff >= 0).mean())}
