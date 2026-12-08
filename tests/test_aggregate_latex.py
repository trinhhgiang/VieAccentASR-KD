import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("aggregate_results", REPO / "scripts" / "aggregate_results.py")
agg = importlib.util.module_from_spec(spec)
sys.modules["aggregate_results"] = agg
spec.loader.exec_module(agg)


def _metrics(base: float) -> dict:
    groups = {"North": base, "Central": base + 0.05, "South": base + 0.02}
    return {"wer": base + 0.02, "macro_wer": base + 0.023, "gap": 0.05, "rel_gap": 0.05 / base,
            "worst_wer": base + 0.05, "worst_group": "Central", "n_params": 37_750_000,
            "groups": {g: {"wer": w} for g, w in groups.items()}}


def test_latex_table(tmp_path):
    runs = []
    for exp, base in [("student_kd", 0.20), ("student_grkd", 0.19)]:
        for seed in (0, 1):
            d = tmp_path / "outputs" / f"{exp}_s{seed}" / "eval" / "valid"
            d.mkdir(parents=True)
            (d / "metrics.json").write_text(json.dumps(_metrics(base + 0.01 * seed)))
            runs.append(str(d.parents[1]))
    out = tmp_path / "rep"
    agg.main(["--runs", *runs, "--split", "valid", "--out", str(out), "--latex"])
    tex = (out / "table_valid.tex").read_text(encoding="utf-8")
    assert r"\begin{tabular}" in tex and r"\toprule" in tex
    assert r"student\_grkd" in tex and "$\\pm$" in tex
    assert tex.count(r" \\") == 3  # header + 2 experiments
