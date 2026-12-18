"""Analyse the real-world ("field") evaluation: WER of the teacher and the student, survey scores, and how user
ratings track WER (thesis section "Đánh giá thực tế", plan in fieldtest/survey.md).

    python -m vieasr_kd.evaluate --run <teacher_run> --split field --data-root data/field16k   # both runs first
    python scripts/analyze_field.py --teacher-run <teacher_run> --student-run <student_run> \
        --survey fieldtest/survey_responses.csv --feedback demo_feedback/feedback.csv --out reports/field

Outputs field_summary.json and field_report.md (Vietnamese tables for the thesis). Statistics:
  * WER per region and pooled, 95% CI from a speaker bootstrap within each region;
  * student - teacher on identical speaker resamples (pooled, per region, gap, worst-group WER);
  * survey (columns B1..B6 _teacher / _student, 1-5): per-participant mean of B1-B6, mean per region x model with a
    participant bootstrap CI, Wilcoxon signed-rank test teacher vs student within each region; share of "Có" in B8;
  * demo feedback rows that have a reference sentence: Spearman correlation between rating and that row's WER.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from vieasr_kd.metrics import paired_bootstrap, utterance_errors

REGIONS = ["North", "Central", "South"]
VI = {"North": "Bắc", "Central": "Trung", "South": "Nam"}
ITEMS = [f"B{i}" for i in range(1, 7)]


def load_predictions(run: Path, split: str) -> pd.DataFrame:
    df = pd.read_json(Path(run) / "eval" / split / "predictions.jsonl", lines=True,
                      dtype={"utt_id": str, "speaker_id": str})
    e = utterance_errors(df.ref.fillna("").tolist(), df.hyp.fillna("").tolist())
    df["word_err"], df["word_n"] = e.word_err.values, e.word_n.values
    return df.sort_values("utt_id").reset_index(drop=True)


def _speakers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.groupby(["region", "speaker_id"], as_index=False)[cols].sum()


def wer_table(df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    spk = _speakers(df, ["word_err", "word_n"])
    rng = np.random.default_rng(seed)
    regions, tot_e, tot_n = {}, 0, 0
    for g in [r for r in REGIONS if (spk.region == r).any()]:
        s = spk[spk.region == g]
        idx = rng.integers(0, len(s), size=(n_boot, len(s)))
        e, n = s.word_err.to_numpy()[idx].sum(1), s.word_n.to_numpy()[idx].sum(1)
        tot_e, tot_n = tot_e + e, tot_n + n
        regions[g] = {"wer": float(s.word_err.sum() / s.word_n.sum()), "n_speakers": int(len(s)),
                      "n_utts": int((df.region == g).sum()), "ci95": _ci(e / n)}
    worst = max(regions, key=lambda g: regions[g]["wer"])
    best = min(regions, key=lambda g: regions[g]["wer"])
    return {"pooled": float(df.word_err.sum() / df.word_n.sum()), "pooled_ci95": _ci(tot_e / tot_n),
            "regions": regions, "gap": regions[worst]["wer"] - regions[best]["wer"], "worst_group": worst,
            "n_speakers": int(len(spk)), "n_utts": int(len(df))}


def paired(df_s: pd.DataFrame, df_t: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """student - teacher in WER (fraction) on identical speaker resamples."""
    m = df_s[["utt_id", "region", "speaker_id", "word_err", "word_n"]].merge(
        df_t[["utt_id", "word_err"]], on="utt_id", suffixes=("_s", "_t"), validate="one_to_one")
    if len(m) != len(df_s) or len(m) != len(df_t):
        raise ValueError("teacher and student must be scored on the same utterances")
    spk = _speakers(m, ["word_err_s", "word_err_t", "word_n"])
    rng = np.random.default_rng(seed)
    regions, es_t, et_t, n_t = {}, 0, 0, 0
    for g in [r for r in REGIONS if (spk.region == r).any()]:
        s = spk[spk.region == g]
        idx = rng.integers(0, len(s), size=(n_boot, len(s)))
        es, et, n = (s[c].to_numpy()[idx].sum(1) for c in ("word_err_s", "word_err_t", "word_n"))
        regions[g] = {"mean": float(((es - et) / n).mean()), "ci95": _ci((es - et) / n)}
        es_t, et_t, n_t = es_t + es, et_t + et, n_t + n
    out = {"pooled": {"mean": float(((es_t - et_t) / n_t).mean()), "ci95": _ci((es_t - et_t) / n_t)},
           "regions": regions}
    for metric in ("gap", "worst_wer"):
        r = paired_bootstrap(df_s, df_t, REGIONS, metric, n_boot, seed)
        out[metric] = {"mean": r["mean_diff"], "ci95": r["ci95"]}
    return out


def survey_stats(path: Path, n_boot: int, seed: int) -> dict:
    sv = pd.read_csv(path)
    sv = sv[sv.region.isin(REGIONS)].copy()
    for model in ("teacher", "student"):
        sv[model] = sv[[f"{b}_{model}" for b in ITEMS]].apply(pd.to_numeric, errors="coerce").mean(1)
    rng = np.random.default_rng(seed)
    res = {"n_participants": {}, "mean": {}, "ci95": {}, "wilcoxon_p": {}, "B8_yes_share": {}, "B7_counts": {}}
    for g in REGIONS:
        s = sv[sv.region == g]
        res["n_participants"][g] = int(len(s))
        if s.empty:
            continue
        res["mean"][g], res["ci95"][g] = {}, {}
        for model in ("teacher", "student"):
            v = s[model].dropna().to_numpy()
            res["mean"][g][model] = float(v.mean())
            res["ci95"][g][model] = _ci(v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1))
        d = (s.student - s.teacher).dropna().to_numpy()
        res["wilcoxon_p"][g] = None if len(d) < 2 or np.all(d == 0) else float(stats.wilcoxon(d).pvalue)
        if "B8" in s:
            res["B8_yes_share"][g] = float((s.B8.astype(str).str.strip() == "Có").mean())
        if "B7" in s:
            res["B7_counts"][g] = {str(k): int(v) for k, v in s.B7.value_counts().items()}
    return res


def feedback_stats(path: Path) -> dict:
    fb = pd.read_csv(path)
    has_ref = fb.ref_text.fillna("").astype(str).str.strip() != ""
    sub = fb[has_ref]
    res = {"n_rows": int(len(fb)), "n_with_reference": int(len(sub)), "spearman": {}}
    for model in ("teacher", "student"):
        x = pd.to_numeric(sub[f"rating_{model}"], errors="coerce")
        y = pd.to_numeric(sub[f"wer_{model}"], errors="coerce")
        ok = x.notna() & y.notna()
        if ok.sum() >= 3 and x[ok].nunique() > 1 and y[ok].nunique() > 1:
            r = stats.spearmanr(x[ok], y[ok])
            res["spearman"][model] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(ok.sum())}
        else:
            res["spearman"][model] = {"rho": None, "p": None, "n": int(ok.sum())}
    return res


def _ci(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def analyze(teacher_run: Path, student_run: Path, split: str = "field", survey: Path | None = None,
            feedback: Path | None = None, n_boot: int = 1000, seed: int = 0) -> dict:
    dt, ds = load_predictions(teacher_run, split), load_predictions(student_run, split)
    res = {"split": split, "teacher_run": str(teacher_run), "student_run": str(student_run),
           "wer": {"teacher": wer_table(dt, n_boot, seed), "student": wer_table(ds, n_boot, seed)},
           "paired": paired(ds, dt, n_boot, seed)}
    if survey:
        res["survey"] = survey_stats(Path(survey), n_boot, seed)
    if feedback:
        res["feedback"] = feedback_stats(Path(feedback))
    return res


def _pct(x: float) -> str:
    return f"{100 * x:.2f}".replace(".", ",")


def _diff(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"{100 * d['mean']:+.2f} [{100 * lo:+.2f}; {100 * hi:+.2f}]".replace(".", ",")


def report(res: dict) -> str:
    w = res["wer"]
    lines = ["# Đánh giá thực tế", "",
             f"{w['teacher']['n_speakers']} người nói, {w['teacher']['n_utts']} câu; khoảng tin cậy 95% bootstrap theo "
             "người nói.", "", "| Mô hình | Gộp | Bắc | Trung | Nam | Khoảng cách |", "|---|---|---|---|---|---|"]
    for model, label in (("teacher", "Thầy"), ("student", "Trò")):
        t = w[model]
        regs = " | ".join(_pct(t["regions"][g]["wer"]) if g in t["regions"] else "" for g in REGIONS)
        lines.append(f"| {label} | {_pct(t['pooled'])} | {regs} | {_pct(t['gap'])} |")
    p = res["paired"]
    regs = " | ".join(_diff(p["regions"][g]) if g in p["regions"] else "" for g in REGIONS)
    lines += [f"| Trò − thầy | {_diff(p['pooled'])} | {regs} | {_diff(p['gap'])} |", ""]
    if "survey" in res:
        sv = res["survey"]
        lines += ["## Khảo sát (điểm trung bình B1–B6, thang 1–5)", "",
                  "| Vùng | Số người | Thầy | Trò | Wilcoxon p | Thấy giọng vùng mình bị hiểu kém hơn (B8) |",
                  "|---|---|---|---|---|---|"]
        for g in REGIONS:
            if g not in sv["mean"]:
                continue
            pv = sv["wilcoxon_p"][g]
            m = sv["mean"][g]
            b8 = sv["B8_yes_share"].get(g)
            lines.append(f"| {VI[g]} | {sv['n_participants'][g]} | {m['teacher']:.2f} | {m['student']:.2f} | "
                         f"{'--' if pv is None else f'{pv:.3f}'} | "
                         f"{'' if b8 is None else f'{100 * b8:.0f}%'} |".replace(".", ","))
        lines.append("")
    if "feedback" in res:
        fb = res["feedback"]
        lines += ["## Điểm trong demo so với WER", "",
                  f"{fb['n_with_reference']}/{fb['n_rows']} lượt có câu tham chiếu."]
        for model, label in (("teacher", "Thầy"), ("student", "Trò")):
            r = fb["spearman"][model]
            rho = "--" if r["rho"] is None else f"{r['rho']:.2f} (p = {r['p']:.3f}, n = {r['n']})"
            lines.append(f"- {label}: Spearman giữa điểm và WER = {rho}".replace(".", ","))
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-run", required=True)
    ap.add_argument("--student-run", required=True)
    ap.add_argument("--split", default="field")
    ap.add_argument("--survey", default=None, help="survey responses CSV (fieldtest/survey_responses_template.csv)")
    ap.add_argument("--feedback", default=None, help="demo feedback.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = analyze(Path(args.teacher_run), Path(args.student_run), args.split, args.survey, args.feedback,
                  args.n_boot, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "field_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False,
                                                       default=lambda x: None if isinstance(x, float)
                                                       and math.isnan(x) else x), encoding="utf-8")
    (out / "field_report.md").write_text(report(res), encoding="utf-8")
    print(report(res))


if __name__ == "__main__":
    main()
