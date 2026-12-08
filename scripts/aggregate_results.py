"""Collect evaluate/benchmark outputs of many runs into the thesis tables and a Pareto plot.

    python scripts/aggregate_results.py --runs outputs/*/ --split valid --out reports/results \
        --compare student_kd student_grkd

Per experiment (runs `<experiment>_s<seed>`): mean and std over seeds of overall/macro/per-group WER, gap and
worst-group WER, plus parameters, size and CPU real-time factor from efficiency.json. `--compare A B` adds a
paired speaker-bootstrap test of A - B (gap and worst-group WER) for every seed both experiments share.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from vieasr_kd.metrics import paired_bootstrap  # noqa: E402

RUN_RE = re.compile(r"^(?P<exp>.+)_s(?P<seed>\d+)$")


def load_run(run: Path, split: str) -> dict | None:
    m = RUN_RE.match(run.name)
    metrics_file = run / "eval" / split / "metrics.json"
    if not m or not metrics_file.is_file():
        return None
    met = json.loads(metrics_file.read_text())
    row = {"run": run.name, "experiment": m["exp"], "seed": int(m["seed"]), "wer": met["wer"],
           "macro_wer": met["macro_wer"], "gap": met["gap"], "rel_gap": met["rel_gap"],
           "worst_wer": met["worst_wer"], "worst_group": met["worst_group"], "n_params": met.get("n_params")}
    row.update({f"wer_{g}": v["wer"] for g, v in met["groups"].items()})
    eff_file = run / "efficiency.json"
    if eff_file.is_file():
        eff = json.loads(eff_file.read_text())
        row.update({f"size_mb_{k}": v for k, v in eff["size_mb"].items()})
        for r in eff["runs"]:
            row[f"rtf_{r['device']}_{r['precision']}_{r['audio_s']:g}s"] = r["rtf"]
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", nargs=2, metavar=("EXP_A", "EXP_B"), action="append", default=[])
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [r for r in (load_run(Path(p), args.split) for p in args.runs) if r]
    if not rows:
        raise SystemExit(f"no runs with eval/{args.split}/metrics.json among {args.runs}")
    per_run = pd.DataFrame(rows).sort_values(["experiment", "seed"])
    per_run.to_csv(out / f"runs_{args.split}.csv", index=False)

    numeric = [c for c in per_run.columns if c not in {"run", "experiment", "seed", "worst_group"}]
    agg = per_run.groupby("experiment")[numeric].agg(["mean", "std"])
    seeds = per_run.groupby("experiment")["seed"].nunique()

    def fmt(exp, col, pct=True):
        if (col, "mean") not in agg.columns or pd.isna(agg.loc[exp, (col, "mean")]):
            return "-"
        mu, sd = agg.loc[exp, (col, "mean")], agg.loc[exp, (col, "std")]
        scale = 100 if pct else 1
        return f"{mu * scale:.2f}" + (f" ± {sd * scale:.2f}" if seeds[exp] > 1 else "")

    groups = [c[4:] for c in per_run.columns if c.startswith("wer_")]
    rtf_col = next((c for c in per_run.columns if c.startswith("rtf_cpu_fp32")), None)
    header = ["Model", "seeds", "WER", "Macro", *groups, "Gap", "Worst", "Params (M)", "Size INT8 (MB)",
              f"RTF ({rtf_col[4:]})" if rtf_col else "RTF"]
    lines = [f"Split: {args.split} (WER in %, mean ± std over seeds)", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for exp in agg.index:
        params = agg.loc[exp, ("n_params", "mean")] / 1e6 if ("n_params", "mean") in agg.columns else float("nan")
        cells = [exp, str(seeds[exp]), fmt(exp, "wer"), fmt(exp, "macro_wer"),
                 *[fmt(exp, f"wer_{g}") for g in groups], fmt(exp, "gap"), fmt(exp, "worst_wer"),
                 f"{params:.1f}", fmt(exp, "size_mb_int8", pct=False), fmt(exp, rtf_col, pct=False) if rtf_col else "-"]
        lines.append("| " + " | ".join(cells) + " |")

    for exp_a, exp_b in args.compare:
        lines += ["", f"Paired speaker bootstrap, {exp_a} - {exp_b} (negative = {exp_a} better):"]
        common = sorted(set(per_run.loc[per_run.experiment == exp_a, "seed"])
                        & set(per_run.loc[per_run.experiment == exp_b, "seed"]))
        if not common:
            lines.append("  no shared seeds")
        for seed in common:
            run_dirs = {Path(p).name: Path(p) for p in args.runs}
            preds = [pd.read_json(run_dirs[f"{e}_s{seed}"] / "eval" / args.split / "predictions.jsonl", lines=True,
                                  dtype={"utt_id": str}) for e in (exp_a, exp_b)]
            for metric in ("gap", "worst_wer"):
                r = paired_bootstrap(preds[0], preds[1], groups, metric, n=args.bootstrap, seed=seed)
                lines.append(f"  seed {seed} {metric}: diff {100 * r['mean_diff']:+.2f} pts, 95% CI "
                             f"[{100 * r['ci95'][0]:+.2f}, {100 * r['ci95'][1]:+.2f}], p={r['p_value']:.3f}")
    (out / f"summary_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for exp in agg.index:
        x, y = agg.loc[exp, ("macro_wer", "mean")] * 100, agg.loc[exp, ("gap", "mean")] * 100
        size = 30 + (agg.loc[exp, ("n_params", "mean")] / 1e6 if ("n_params", "mean") in agg.columns else 50)
        ax.scatter(x, y, s=size, alpha=0.7)
        ax.annotate(exp, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("macro WER across regions (%)")
    ax.set_ylabel("WER gap worst - best region (pts)")
    ax.set_title(f"Accuracy vs fairness ({args.split}); marker size ~ params")
    fig.tight_layout()
    fig.savefig(out / f"pareto_{args.split}.png", dpi=130)


if __name__ == "__main__":
    main()
