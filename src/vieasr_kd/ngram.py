"""Word n-gram LM with interpolated Kneser-Ney smoothing, written as an ARPA file (pure Python, no KenLM build).

    python -m vieasr_kd.ngram --manifest <data_root>/manifest.csv --out lm.arpa      # train split only

Used only by `vieasr_kd.lm_sweep` (beam search with pyctcdecode); the acoustic-model comparisons of the thesis
stay greedy. Smoothing follows Chen & Goodman (1998) interpolated KN with one discount per order,
D_n = n1 / (n1 + 2 n2): the highest order uses raw counts, lower orders continuation counts (number of distinct
left neighbours), except n-grams starting with <s>, which keep raw counts because nothing can precede them
(as KenLM does). The unigram level interpolates with a uniform distribution over the vocabulary plus <unk>.
Interpolated probabilities are stored for seen n-grams and the interpolation weights as back-off weights, so
standard ARPA back-off reproduces the interpolated model exactly.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from vieasr_kd.data.text import normalize_text

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


def count_ngrams(sentences: Iterable[Sequence[str]], order: int) -> list[Counter]:
    counts = [Counter() for _ in range(order)]
    for words in sentences:
        if not words:
            continue
        toks = [BOS, *words, EOS]
        for n in range(1, order + 1):
            for i in range(len(toks) - n + 1):
                counts[n - 1][tuple(toks[i:i + n])] += 1
    return counts


def adjusted_counts(counts: list[Counter]) -> list[Counter]:
    """Raw counts at the highest order; continuation counts below it (raw for n-grams that start with <s>)."""
    order = len(counts)
    adj = [Counter() for _ in range(order)]
    adj[-1] = Counter(counts[-1])
    for n in range(order - 1, 0, -1):          # adjusted counts of order n from the raw (n+1)-grams
        left = Counter(g[1:] for g in counts[n])
        for g, c in counts[n - 1].items():
            if g == (BOS,):
                continue
            adj[n - 1][g] = c if g[0] == BOS else left[g]
    return adj


def discount(values: Iterable[int]) -> float:
    coc = Counter(v for v in values if v in (1, 2))
    n1, n2 = coc[1], coc[2]
    d = n1 / (n1 + 2 * n2) if n1 and n2 else 0.5
    return min(max(d, 0.05), 0.95)


def kneser_ney(counts: list[Counter]) -> tuple[list[dict], list[dict], list[float]]:
    """Interpolated KN probabilities of the seen n-grams and back-off weights of their contexts."""
    order = len(counts)
    adj = adjusted_counts(counts)
    discounts = [discount(adj[n].values()) for n in range(order)]
    probs: list[dict] = [{} for _ in range(order)]
    bows: list[dict] = [{} for _ in range(order)]

    vocab = [g[0] for g in adj[0]] + [UNK]
    total = sum(adj[0].values())
    d = discounts[0]
    uniform = d * len(adj[0]) / total / len(vocab)
    for (w,), a in adj[0].items():
        probs[0][(w,)] = max(a - d, 0.0) / total + uniform
    probs[0][(UNK,)] = uniform

    for n in range(1, order):
        d = discounts[n]
        ctx_total, ctx_types = defaultdict(int), defaultdict(int)
        for g, a in adj[n].items():
            ctx_total[g[:-1]] += a
            ctx_types[g[:-1]] += 1
        gamma = {h: d * ctx_types[h] / ctx_total[h] for h in ctx_total}
        for g, a in adj[n].items():
            h = g[:-1]
            probs[n][g] = max(a - d, 0.0) / ctx_total[h] + gamma[h] * probs[n - 1][g[1:]]
        bows[n - 1].update(gamma)
    return probs, bows, discounts


def write_arpa(path: Path, probs: list[dict], bows: list[dict]) -> None:
    order = len(probs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unigrams = {(BOS,): None, **probs[0]}
    with path.open("w", encoding="utf-8") as f:
        f.write("\\data\\\n")
        f.write(f"ngram 1={len(unigrams)}\n")
        for n in range(1, order):
            f.write(f"ngram {n + 1}={len(probs[n])}\n")
        for n in range(order):
            f.write(f"\n\\{n + 1}-grams:\n")
            table = unigrams if n == 0 else probs[n]
            for g in sorted(table):
                p = -99.0 if table[g] is None else math.log10(table[g])
                line = f"{p:.7f}\t{' '.join(g)}"
                if n < order - 1 and g in bows[n]:
                    line += f"\t{math.log10(bows[n][g]):.7f}"
                f.write(line + "\n")
        f.write("\n\\end\\\n")


def build_arpa(sentences: Iterable[Sequence[str]], path: Path, order: int = 3) -> dict:
    counts = count_ngrams(sentences, order)
    probs, bows, discounts = kneser_ney(counts)
    write_arpa(path, probs, bows)
    return {"order": order, "counts": [len(probs[0]) + 1] + [len(p) for p in probs[1:]], "discounts": discounts,
            "tokens": sum(c for g, c in counts[0].items() if g != (BOS,))}


class ArpaModel:
    """Back-off scoring of an ARPA file in pure Python, with the KenLM semantics pyctcdecode relies on
    (log10 scores; a state is the tuple of the last order-1 words; an unknown word scores p(<unk>) after the
    context's back-offs and resets the context). Replaces the KenLM bindings, which need a C++ build."""

    def __init__(self, path: Path | str):
        self.table: dict[tuple[str, ...], tuple[float, float]] = {}
        order = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("\\") and line.endswith("-grams:"):
                    order = int(line[1:line.index("-")])
                    continue
                parts = line.split("\t")
                if order and len(parts) >= 2:
                    self.table[tuple(parts[1].split(" "))] = (float(parts[0]),
                                                              float(parts[2]) if len(parts) > 2 else 0.0)
        self.order = order
        self.unk = self.table[(UNK,)][0]
        self.words = {g[0] for g in self.table if len(g) == 1} - {BOS, EOS, UNK}

    def __contains__(self, word: str) -> bool:
        return word in self.words

    def begin_state(self) -> tuple[str, ...]:
        return (BOS,)

    def base_score(self, state: tuple[str, ...], word: str) -> tuple[float, tuple[str, ...]]:
        """log10 p(word | state) and the next state."""
        known = word in self.words or word == EOS
        ctx, total = state, 0.0
        while True:
            hit = self.table.get(ctx + (word,)) if known else None
            if hit is not None:
                total += hit[0]
                break
            if not ctx:
                total += self.unk
                break
            total += self.table.get(ctx, (0.0, 0.0))[1]
            ctx = ctx[1:]
        nxt = (state + (word,))[-(self.order - 1):] if known and self.order > 1 else ()
        return total, nxt

    def score(self, sentence: str) -> float:
        """log10 probability of a whole sentence with <s> ... </s>, like kenlm.Model.score(s, bos=True, eos=True)."""
        state, total = self.begin_state(), 0.0
        for w in [*sentence.split(), EOS]:
            s, state = self.base_score(state, w)
            total += s
        return total


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="manifest.csv with split and text columns")
    ap.add_argument("--out", required=True, help="ARPA file to write")
    ap.add_argument("--split", default="train", choices=["train"], help="only the training text may build the LM")
    ap.add_argument("--order", type=int, default=3)
    args = ap.parse_args(argv)
    df = pd.read_csv(args.manifest, usecols=["split", "text"])
    texts = df.loc[df["split"] == args.split, "text"].fillna("").astype(str)
    stats = build_arpa((normalize_text(t).split() for t in texts), Path(args.out), args.order)
    print(f"{args.order}-gram LM from {len(texts)} {args.split} sentences, {stats['tokens']} tokens: "
          f"n-grams {stats['counts']}, discounts {[round(d, 3) for d in stats['discounts']]} -> {args.out}")


if __name__ == "__main__":
    main()
