"""Error breakdown by region and a sheet for manual error labelling.

    python scripts/error_analysis.py --runs outputs/teacher_ctc_dro_s0 outputs/student_kd_s0 \
        outputs/student_grkd_s0 --split valid --out reports/errors --per-region 40

Outputs: error_rates.csv (substitution/deletion/insertion rate per run x region), top_substitutions.csv
(most frequent ref->hyp word confusions per run x region), labeling_sheet.csv (the same stratified utterances
for every run, side by side, with an empty `error_type` column for manual annotation).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import jiwer
import pandas as pd


def substitutions(refs: list[str], hyps: list[str]) -> Counter:
    pairs: Counter = Counter()
    for ref, hyp in zip(refs, hyps, strict=True):
        out = jiwer.process_words(ref, hyp)
        r_words, h_words = out.references[0], out.hypotheses[0]
        for chunk in out.alignments[0]:
            if chunk.type == "substitute":
                for r, h in zip(r_words[chunk.ref_start_idx:chunk.ref_end_idx],
                                h_words[chunk.hyp_start_idx:chunk.hyp_end_idx], strict=True):
                    pairs[(r, h)] += 1
    return pairs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-region", type=int, default=40, help="utterances per region in the labelling sheet")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--group-col", default="region")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    preds = {Path(r).name: pd.read_json(Path(r) / "eval" / args.split / "predictions.jsonl", lines=True,
                                        dtype={"utt_id": str}) for r in args.runs}
    rates, subs = [], []
    for name, df in preds.items():
        for region, g in df.groupby(args.group_col):
            n = g["word_n"].sum()
            rates.append({"run": name, "region": region, "utts": len(g), "ref_words": int(n),
                          "wer": g["word_err"].sum() / n, "sub_rate": g["sub"].sum() / n,
                          "del_rate": g["del"].sum() / n, "ins_rate": g["ins"].sum() / n})
            for (r, h), c in substitutions(g["ref"].tolist(), g["hyp"].tolist()).most_common(args.top):
                subs.append({"run": name, "region": region, "ref": r, "hyp": h, "count": c})
    pd.DataFrame(rates).to_csv(out / "error_rates.csv", index=False)
    pd.DataFrame(subs).to_csv(out / "top_substitutions.csv", index=False)

    first = next(iter(preds.values()))
    common = set.intersection(*(set(df["utt_id"]) for df in preds.values()))
    base = first[first["utt_id"].isin(common)]
    sample = pd.concat([g.sample(n=min(len(g), args.per_region), random_state=0)
                        for _, g in base.groupby(args.group_col)])
    sheet = sample[["utt_id", args.group_col, "province_name", "speaker_id", "ref"]].copy()
    for name, df in preds.items():
        sheet = sheet.merge(df[["utt_id", "hyp", "word_err"]].rename(
            columns={"hyp": f"hyp__{name}", "word_err": f"err__{name}"}), on="utt_id")
    sheet["error_type"] = ""  # e.g. regional_pronunciation | tone | proper_noun | number | homophone | noise
    sheet["notes"] = ""
    sheet.to_csv(out / "labeling_sheet.csv", index=False)
    print(pd.DataFrame(rates).round(4).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
