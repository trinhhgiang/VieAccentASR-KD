import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sentences_to_latex", ROOT / "scripts" / "sentences_to_latex.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_real_sentences_parse_into_five_groups_of_twelve():
    rows = mod.parse(ROOT / "fieldtest" / "sentences.tsv")
    assert len(rows) == 60
    groups = [g for g, _, _ in rows]
    assert sorted(set(groups)) == ["A", "B", "C", "D", "E"]
    assert all(groups.count(g) == 12 for g in "ABCDE")


def test_longtable_escapes_and_has_one_row_per_sentence(tmp_path):
    tsv = tmp_path / "s.tsv"
    tsv.write_text("# Nhóm A (S001): x\nS001\tGiá 50% & hơn\nS002\tBình thường\n", encoding="utf-8")
    out = tmp_path / "t.tex"
    mod.main(["--sentences", str(tsv), "--out", str(out)])
    body = out.read_text(encoding="utf-8")
    assert r"50\% \& hơn" in body
    assert body.count(r"\\") >= 2 and "S002 & A & Bình thường" in body
    assert r"\begin{longtable}" in body and r"\end{longtable}" in body
