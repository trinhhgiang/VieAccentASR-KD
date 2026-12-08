"""Thesis figure: worst-group valid WER over training steps (left) and the CTC-DRO group weights q (right).

    python scripts/plot_training.py --runs kaggle_out/G1/outputs/teacher_erm_s0 kaggle_out/G1/outputs/teacher_ctc_dro_s0 \
        --labels "E0 ERM" "E2 CTC-DRO" --q-run kaggle_out/G1/outputs/teacher_ctc_dro_s0 \
        --baseline kaggle_out/G1/outputs/b0_zeroshot_s0/eval/valid/metrics.json --out ../thesis_soict/Hinh_ve/g1_training.png

Reads train_log.jsonl (rows with "type" == "train" carry q; rows with "worst_wer" are valid evaluations).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-3 of the dataviz reference palette (validated: CVD dE >= 12.6). Contrast vs white is < 3:1
# for slots 2-3, so every series also gets a direct end label and its own line style.
SERIES = ["#257de0", "#f47230", "#00b894"]
STYLES = ["-", "--", "-."]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
GROUPS_VI = {"North": "Bắc", "Central": "Trung", "South": "Nam"}


def read_log(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines() if line.strip()]


def rolling(xs: list[float], k: int) -> list[float]:
    out, acc = [], 0.0
    for i, x in enumerate(xs):
        acc += x - (xs[i - k] if i >= k else 0.0)
        out.append(acc / min(i + 1, k))
    return out


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, color) -> None:
    ax.plot([x], [y], "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--q-run", type=Path, required=True, help="run whose group weights q are plotted")
    ap.add_argument("--groups", nargs="+", default=["North", "Central", "South"], help="order of q in the log")
    ap.add_argument("--baseline", type=Path, help="metrics.json of the zero-shot model (horizontal reference)")
    ap.add_argument("--smooth", type=int, default=10, help="rolling window over logged q values")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if len(args.labels) != len(args.runs):
        ap.error("one label per run")

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)

    for i, (run, label) in enumerate(zip(args.runs, args.labels, strict=True)):
        ev = [r for r in read_log(run) if "worst_wer" in r]
        xs, ys = [r["step"] for r in ev], [100 * r["worst_wer"] for r in ev]
        a.plot(xs, ys, STYLES[i], color=SERIES[i], linewidth=2, marker="o", markersize=4, label=label)
    if args.baseline:
        b0 = 100 * json.loads(args.baseline.read_text())["worst_wer"]
        a.axhline(b0, color=MUTED, linewidth=1, linestyle=":")
        a.annotate(f"B0 chưa tinh chỉnh: {b0:.1f}", (1.0, b0), xycoords=("axes fraction", "data"),
                   xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)
    a.set_title("(a) WER nhóm kém nhất trên valid (%)", fontsize=10, color=TEXT, loc="left")
    a.set_xlabel("bước tối ưu", fontsize=9, color=MUTED)
    a.legend(frameon=False, fontsize=9, loc="center right")
    style_axes(a)
    a.margins(x=0.05)

    tr = [r for r in read_log(args.q_run) if r.get("type") == "train" and "q" in r]
    steps = [r["step"] for r in tr]
    for g, name in enumerate(args.groups):
        ys = rolling([r["q"][g] for r in tr], args.smooth)
        b.plot(steps, ys, STYLES[g], color=SERIES[g], linewidth=2, label=GROUPS_VI.get(name, name))
        end_label(b, steps[-1], ys[-1], GROUPS_VI.get(name, name), SERIES[g])
    b.axhline(1 / len(args.groups), color=MUTED, linewidth=1, linestyle=":")
    b.set_title("(b) Trọng số nhóm q của CTC-DRO (trung bình trượt)", fontsize=10, color=TEXT, loc="left")
    b.set_xlabel("bước tối ưu", fontsize=9, color=MUTED)
    b.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    style_axes(b)
    b.margins(x=0.12)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
