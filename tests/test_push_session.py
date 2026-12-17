import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("push_session", ROOT / "kaggle" / "push_session.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_build_writes_jobs_and_kernel_sources(tmp_path):
    jobs = [mod.parse_job("teacher_ctc_dro:seed=0"), mod.parse_job("student_grkd:seed=0,dro.step_size=3.0e-5")]
    out = mod.build("g2", jobs, ["g1"], b0=False, require_gpus=2, commit="main", user="u", out=tmp_path)
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "u/vieaccentasr-kd-g2" and meta["is_private"] and meta["enable_gpu"]
    assert meta["kernel_sources"] == ["u/vieaccentasr-kd-prepare-vimd", "u/vieaccentasr-kd-g1"]
    cell = "".join(json.loads((out / "notebook.ipynb").read_text())["cells"][1]["source"])
    ns: dict = {}
    exec(cell, ns)  # the generated configuration cell is valid Python
    assert ns["JOBS"] == jobs and ns["RUN_B0"] is False and ns["REQUIRE_GPUS"] == 2
    assert jobs[1]["set"] == ["seed=0", "dro.step_size=3.0e-5"]


def test_parse_job_keeps_list_values_whole():
    job = mod.parse_job("student_hard:seed=0,experiment=x,model.student_keep_layers=[0,1,2,11]")
    assert job["set"] == ["seed=0", "experiment=x", "model.student_keep_layers=[0,1,2,11]"]


def test_build_eval_only_session(tmp_path):
    runs = ["teacher_ctc_dro_s0", "student_kd_10k_s0"]
    out = mod.build("g6", [], ["g1", "g4"], b0=True, require_gpus=1, commit="abc", user="u", out=tmp_path,
                    eval_runs=runs, split="test")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["u/vieaccentasr-kd-prepare-vimd", "u/vieaccentasr-kd-g1", "u/vieaccentasr-kd-g4"]
    cells = ["".join(c["source"]) for c in json.loads((out / "notebook.ipynb").read_text())["cells"]]
    ns: dict = {}
    exec(cells[1], ns)
    assert ns["JOBS"] == [] and ns["EVAL_RUNS"] == runs and ns["EVAL_SPLIT"] == "test" and ns["RUN_B0"] is True
    assert any("if EVAL_RUNS:" in c and "--final" in c for c in cells)  # eval-only cell scores the test split


def test_build_diagnose_session(tmp_path):
    runs = ["student_hard_10k_s0", "student_kd_10k_s0"]
    out = mod.build("g7", [], ["g1", "g4"], b0=False, require_gpus=1, commit="abc", user="u", out=tmp_path,
                    diagnose=runs)
    cells = ["".join(c["source"]) for c in json.loads((out / "notebook.ipynb").read_text())["cells"]]
    ns: dict = {}
    exec(cells[1], ns)
    assert ns["JOBS"] == [] and ns["EVAL_RUNS"] == [] and ns["DIAGNOSE"] == runs and ns["EVAL_SPLIT"] == "valid"
    diag = [c for c in cells if c.startswith("if DIAGNOSE:")]
    assert len(diag) == 1 and "vieasr_kd.diagnose" in diag[0] and "--final" not in diag[0]
    assert any("glob.glob(\"/kaggle/working/outputs/*/eval\")" in c and "aggregate_results" in c for c in cells)


def test_default_train_notebook_has_guard_and_g1_jobs():
    nb = json.loads((ROOT / "kaggle" / "train" / "notebook.ipynb").read_text())
    src = ["".join(c["source"]) for c in nb["cells"]]
    ns: dict = {}
    exec(src[1], ns)
    assert [j["config"] for j in ns["JOBS"]] == ["configs/teacher_ctc_dro.yaml", "configs/teacher_erm.yaml"]
    assert "trinhhgiang" in ns["REPO"] and ns["EVAL_RUNS"] == [] and ns["DIAGNOSE"] == []
    assert any("REQUIRE_GPUS" in s and "raise RuntimeError" in s for s in src)


def _slug(title: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def test_titles_resolve_to_ids(tmp_path):
    """Kaggle derives the notebook slug from its title; a mismatch silently creates a differently named kernel."""
    out = mod.build("g1", [mod.parse_job("teacher_erm:seed=0")], [], True, 2, "main", "u", tmp_path)
    metas = [json.loads((out / "kernel-metadata.json").read_text())]
    metas += [json.loads((ROOT / "kaggle" / d / "kernel-metadata.json").read_text()) for d in ("prepare_data", "train")]
    for m in metas:
        assert m["id"].split("/", 1)[1] == _slug(m["title"])


def test_teacher_run_defaults_to_e2_and_can_be_changed(tmp_path):
    jobs = [mod.parse_job("student_kd:seed=0")]
    cells = {}
    for name, kw in [("default", {}), ("new", {"teacher_run": "teacher_ctc_dro_lr1e4_15ep_s0"})]:
        out = mod.build(f"g_{name}", jobs, ["g20"], b0=False, require_gpus=2, commit="abc", user="u",
                        out=tmp_path / name, **kw)
        cells[name] = "".join(json.loads((out / "notebook.ipynb").read_text())["cells"][1]["source"])
    ns_default: dict = {}
    ns_new: dict = {}
    exec(cells["default"], ns_default)
    exec(cells["new"], ns_new)
    assert ns_default["TEACHER_RUN"] == "teacher_ctc_dro_s0"
    assert ns_new["TEACHER_RUN"] == "teacher_ctc_dro_lr1e4_15ep_s0"
    assert cells["default"] == mod.config_cell(jobs, False, 2, "abc")   # unchanged default output
