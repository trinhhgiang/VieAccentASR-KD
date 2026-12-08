"""Dataset statistics from the prepared manifest.

    python scripts/eda.py --manifest data/vimd16k/manifest.csv --out reports/eda \
        --vocab nguyenvulebinh/wav2vec2-base-vietnamese-250h

Writes split x region tables (utterances, hours, speakers, duration, gender), per-province counts, a duration
histogram, and the characters the tokenizer cannot represent (if --vocab is given).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from vieasr_kd.data.text import oov_chars  # noqa: E402


def markdown_table(df: pd.DataFrame) -> str:  # avoids the optional `tabulate` dependency of DataFrame.to_markdown
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def split_region_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["split", "region"])
    return pd.DataFrame({
        "utts": g.size(),
        "hours": (g["duration"].sum() / 3600).round(2),
        "speakers": g["speaker_id"].nunique(),
        "provinces": g["province_code"].nunique(),
        "mean_dur_s": g["duration"].mean().round(2),
        "max_dur_s": g["duration"].max().round(2),
        "female_share": (1 - g["gender"].mean()).round(3),  # ViMD gender: 0 = female, 1 = male
        "words_per_s": (g["text"].apply(lambda s: s.str.split().str.len().sum()) / g["duration"].sum()).round(2),
    }).reset_index()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=None, help="HF id / dir of a processor whose vocab is checked for OOV")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest, dtype={"utt_id": str})
    df["text"] = df["text"].fillna("")

    table = split_region_table(df)
    table.to_csv(out / "split_region.csv", index=False)
    prov = (df.groupby(["split", "region", "province_name"]).agg(utts=("utt_id", "size"),
            hours=("duration", lambda d: round(d.sum() / 3600, 3)), speakers=("speaker_id", "nunique"))
            .reset_index())
    prov.to_csv(out / "provinces.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    for region, g in df.groupby("region"):
        ax.hist(g["duration"], bins=40, alpha=0.5, label=region)
    ax.set_xlabel("duration (s)")
    ax.set_ylabel("utterances")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "duration_hist.png", dpi=120)

    lines = ["# ViMD EDA", "", markdown_table(table), "",
             f"Total: {len(df)} utterances, {df['duration'].sum() / 3600:.2f} h, "
             f"{df['speaker_id'].nunique()} speakers, {df['province_code'].nunique()} provinces.",
             f"Empty transcripts: {(df['text'].str.len() == 0).sum()}"]
    if args.vocab:
        from vieasr_kd.models.teacher import load_processor

        vocab = load_processor(args.vocab).tokenizer.get_vocab()
        oov = oov_chars(df["text"], vocab)
        pd.DataFrame(sorted(oov.items(), key=lambda x: -x[1]), columns=["char", "count"]).to_csv(
            out / "oov_chars.csv", index=False)
        lines.append(f"Characters outside the tokenizer vocabulary: {dict(oov) or 'none'}")
    (out / "eda.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
