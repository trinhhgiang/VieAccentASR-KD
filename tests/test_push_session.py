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
    assert meta["id"] == "u/vieasr-kd-g2" and meta["is_private"] and meta["enable_gpu"]
    assert meta["kernel_sources"] == ["u/vieasr-kd-prepare-vimd", "u/vieasr-kd-g1"]
    cell = "".join(json.loads((out / "notebook.ipynb").read_text())["cells"][1]["source"])
    ns: dict = {}
    exec(cell, ns)  # the generated configuration cell is valid Python
    assert ns["JOBS"] == jobs and ns["RUN_B0"] is False and ns["REQUIRE_GPUS"] == 2
    assert jobs[1]["set"] == ["seed=0", "dro.step_size=3.0e-5"]


def test_default_train_notebook_has_guard_and_g1_jobs():
    nb = json.loads((ROOT / "kaggle" / "train" / "notebook.ipynb").read_text())
    src = ["".join(c["source"]) for c in nb["cells"]]
    ns: dict = {}
    exec(src[1], ns)
    assert [j["config"] for j in ns["JOBS"]] == ["configs/teacher_ctc_dro.yaml", "configs/teacher_erm.yaml"]
    assert "trinhhgiang" in ns["REPO"]
    assert any("REQUIRE_GPUS" in s and "raise RuntimeError" in s for s in src)
