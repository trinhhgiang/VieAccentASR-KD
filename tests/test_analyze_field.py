import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analyze_field", REPO / "scripts" / "analyze_field.py")
af = importlib.util.module_from_spec(spec)
sys.modules["analyze_field"] = af
spec.loader.exec_module(af)

REGIONS = ["North", "Central", "South"]


def _run(root: Path, name: str, wrong_every: int) -> Path:
    """A run directory with eval/field/predictions.jsonl: every `wrong_every`-th utterance has one wrong word."""
    rows = []
    k = 0
    for region in REGIONS:
        for s in range(4):
            for u in range(5):
                ref = "xin chào các bạn"
                hyp = "xin chào các bàn" if k % wrong_every == 0 else ref
                rows.append({"utt_id": f"{region[0]}{s}_{u}", "region": region, "speaker_id": f"{region[0]}{s}",
                             "ref": ref, "hyp": hyp})
                k += 1
    run = root / name
    (run / "eval" / "field").mkdir(parents=True)
    pd.DataFrame(rows).to_json(run / "eval" / "field" / "predictions.jsonl", orient="records", lines=True,
                               force_ascii=False)
    return run


def _survey(path: Path) -> Path:
    rows = []
    for region in REGIONS:
        for p in range(4):
            row = {"participant_id": f"{region[0]}{p:02d}", "region": region}
            for b in range(1, 7):
                row[f"B{b}_teacher"] = 4
                row[f"B{b}_student"] = 4 - (p % 2) if region != "South" else 4   # South: no difference
            row["B7"] = "Như nhau"
            row["B8"] = "Có" if region == "Central" else "Không"
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _feedback(path: Path) -> Path:
    rows = []
    for i in range(12):
        wer = i / 12
        rows.append({"region": REGIONS[i % 3], "ref_text": "xin chào", "wer_teacher": wer, "wer_student": wer,
                     "rating_teacher": 5 - i // 3, "rating_student": 5 - i // 3})
    rows.append({"region": "North", "ref_text": "", "wer_teacher": "", "wer_student": "",
                 "rating_teacher": 3, "rating_student": 3})   # no reference: excluded from the correlation
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_wer_tables_and_paired_difference(tmp_path):
    teacher = _run(tmp_path, "teacher", wrong_every=10)
    student = _run(tmp_path, "student", wrong_every=2)
    res = af.analyze(teacher, student, split="field", n_boot=200)
    t, s = res["wer"]["teacher"], res["wer"]["student"]
    assert t["pooled"] == pytest.approx(6 / 240)   # 6 of 60 utterances wrong, 4 words each
    assert s["pooled"] == pytest.approx(30 / 240)
    assert set(t["regions"]) == set(REGIONS) and t["n_speakers"] == 12
    d = res["paired"]["pooled"]
    assert d["mean"] > 0 and d["ci95"][0] > 0          # student clearly worse
    assert set(res["paired"]["regions"]) == set(REGIONS)
    assert "gap" in res["paired"] and "worst_wer" in res["paired"]


def test_survey_scores_and_wilcoxon(tmp_path):
    teacher = _run(tmp_path, "teacher", wrong_every=10)
    student = _run(tmp_path, "student", wrong_every=10)
    res = af.analyze(teacher, student, split="field", survey=_survey(tmp_path / "survey.csv"), n_boot=200)
    sv = res["survey"]
    assert sv["n_participants"] == {"North": 4, "Central": 4, "South": 4}
    assert sv["mean"]["North"]["teacher"] == pytest.approx(4.0)
    assert sv["mean"]["North"]["student"] == pytest.approx(3.5)
    assert sv["wilcoxon_p"]["South"] is None          # all differences zero: test undefined, reported as None
    assert 0 < sv["wilcoxon_p"]["North"] <= 1
    assert sv["B8_yes_share"]["Central"] == pytest.approx(1.0) and sv["B8_yes_share"]["North"] == 0


def test_feedback_spearman_uses_rows_with_a_reference(tmp_path):
    teacher = _run(tmp_path, "teacher", wrong_every=10)
    student = _run(tmp_path, "student", wrong_every=10)
    res = af.analyze(teacher, student, split="field", feedback=_feedback(tmp_path / "fb.csv"), n_boot=200)
    fb = res["feedback"]
    assert fb["n_rows"] == 13 and fb["n_with_reference"] == 12
    assert fb["spearman"]["teacher"]["rho"] < -0.9


def test_cli_writes_json_and_markdown(tmp_path):
    teacher = _run(tmp_path, "teacher", wrong_every=10)
    student = _run(tmp_path, "student", wrong_every=3)
    out = tmp_path / "report"
    af.main(["--teacher-run", str(teacher), "--student-run", str(student), "--out", str(out), "--n-boot", "100",
             "--survey", str(_survey(tmp_path / "s.csv"))])
    summary = json.loads((out / "field_summary.json").read_text())
    assert summary["wer"]["student"]["pooled"] > summary["wer"]["teacher"]["pooled"]
    md = (out / "field_report.md").read_text()
    assert "Trung" in md and "Wilcoxon" in md
    assert np.isfinite(summary["paired"]["pooled"]["mean"])
