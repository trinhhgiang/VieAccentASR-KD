"""Thesis figure: accuracy (macro WER) vs fairness (gap) per experiment, coloured by model family.

    python scripts/plot_pareto.py --csv kaggle_out/agg_g4/runs_valid.csv --out ../thesis_soict/Hinh_ve/pareto.png \
        --point b0_zeroshot:B0:Thầy --point teacher_erm:E0:Thầy --point teacher_ctc_dro:E2:Thầy \
        --point student_kd:E4:"Trò 4k bước" --point student_kd_10k:E4:"Trò 10k bước" ...

Each --point is EXPERIMENT:LABEL:FAMILY; values are means over the seeds present in the CSV (runs_valid.csv of
aggregate_results.py). Families get the categorical palette in the order they first appear.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from plot_training import GRID, MUTED, SERIES, TEXT, spread, style_axes  # noqa: E402

MARKERS = ["o", "s", "D", "^"]
PALETTE = [*SERIES, "#f2a600"]   # 4th categorical slot of the validated palette (blue, orange, aqua, yellow)


def parse_point(spec: str) -> tuple[str, str, str]:
    parts = spec.split(":")
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(f"expected EXPERIMENT:LABEL:FAMILY, got {spec!r}")
    return parts[0], parts[1], parts[2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--point", type=parse_point, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    runs = pd.read_csv(args.csv)
    means = runs.groupby("experiment")[["macro_wer", "gap"]].mean() * 100
    missing = [e for e, _, _ in args.point if e not in means.index]
    if missing:
        ap.error(f"experiments not in {args.csv}: {missing}")
    families = list(dict.fromkeys(f for _, _, f in args.point))
    if len(families) > len(PALETTE):
        ap.error(f"at most {len(PALETTE)} families")

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    for k, fam in enumerate(families):
        pts = [(means.loc[e, "macro_wer"], means.loc[e, "gap"], lab) for e, lab, f in args.point if f == fam]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=60, color=PALETTE[k], marker=MARKERS[k],
                   edgecolor="white", linewidth=1.5, zorder=3, label=fam)
        # labels right of each point; within a family, spread them vertically so clustered points stay readable
        ys = spread([p[1] for p in pts], 0.16)
        for (x, y, lab), y_text in zip(pts, ys, strict=True):
            ax.annotate(lab, (x, y), xytext=(x + 0.5, y_text), textcoords="data", va="center", fontsize=8.5,
                        color=TEXT, arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.8})
    ax.set_xlabel("WER trung bình ba vùng (%)", fontsize=9, color=MUTED)
    ax.set_ylabel("Khoảng cách WER giữa vùng kém nhất và tốt nhất (điểm)", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style_axes(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.margins(x=0.12, y=0.1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
