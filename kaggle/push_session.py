"""Push one training session of kaggle/RUNBOOK.md as its own private Kaggle notebook.

Each session is a separate kernel (`<user>/vieaccentasr-kd-<session>`) so later sessions can attach earlier outputs
through `kernel_sources` (a kernel cannot attach its own output). The data comes from the output of
`<user>/vieaccentasr-kd-prepare-vimd`.

    python kaggle/push_session.py g1 --jobs teacher_ctc_dro:seed=0 teacher_erm:seed=0 --b0
    python kaggle/push_session.py g2 --after g1 --jobs student_hard:seed=0 student_kd:seed=0
    python kaggle/push_session.py g1 --jobs ... --dry-run          # only write build/kaggle/<session>/
    python kaggle/push_session.py g6 --after g1 g3 --eval-runs teacher_ctc_dro_s0 teacher_erm_s0 --split test \
        --require-gpus 1                                            # score attached checkpoints, no training
    python kaggle/push_session.py g7 --after g1 g4 g5 --diagnose student_hard_10k_s0 student_kd_10k_s0 \
        --require-gpus 1                                            # phase-0 diagnostics (docs/12), no training

A job is `<config name>[:key=value[,key=value...]]`. The CLI push starts the notebook on Kaggle's default
accelerator, where the REQUIRE_GPUS guard stops it within a minute; then open the notebook on kaggle.com, set
Accelerator = GPU T4 x2 and Save & Run All.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREPARE_SLUG = "vieaccentasr-kd-prepare-vimd"


def kaggle_user() -> str:
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    return json.loads(cfg.read_text())["username"]


def parse_job(spec: str) -> dict:
    name, _, sets = spec.partition(":")
    config = f"configs/{name}.yaml"
    if not (ROOT / config).is_file():
        raise SystemExit(f"unknown config {config}")
    return {"config": config, "set": split_overrides(sets)}


def split_overrides(sets: str) -> list[str]:
    """Split `k=v,k=v` on commas outside brackets, so list values like `x=[0,1,2,11]` stay whole."""
    out, depth, cur = [], 0, ""
    for ch in sets:
        depth += {"[": 1, "]": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    if depth:
        raise SystemExit(f"unbalanced brackets in {sets!r}")
    return [s for s in out if s]


def config_cell(jobs: list[dict], b0: bool, require_gpus: int, commit: str, eval_runs: list[str] = (),
                split: str = "valid", diagnose: list[str] = (), teacher_run: str = "teacher_ctc_dro_s0") -> str:
    job_lines = "\n".join(f"    {json.dumps(j, ensure_ascii=False)}," for j in jobs)
    return (f'REPO = "https://github.com/trinhhgiang/VieAccentASR-KD.git"   # public\n'
            f'COMMIT = "{commit}"\n\n'
            f"JOBS = [\n{job_lines}\n]\n"
            f'TEACHER_RUN = "{teacher_run}"    # checkpoint used by student configs (TEACHER_CKPT)\n'
            f'EVAL_SPLIT = "{split}"                  # the test split is only scored at the very end (evaluate --final)\n'
            f"EVAL_RUNS = {json.dumps(list(eval_runs))}\n"
            f"DIAGNOSE = {json.dumps(list(diagnose))}\n"
            "RUN_BENCHMARK = True\n"
            f"RUN_B0 = {b0}\n"
            f"REQUIRE_GPUS = {require_gpus}")


def to_source(text: str) -> list[str]:
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def build(session: str, jobs: list[dict], after: list[str], b0: bool, require_gpus: int, commit: str,
          user: str, out: Path, eval_runs: list[str] = (), split: str = "valid",
          diagnose: list[str] = (), teacher_run: str = "teacher_ctc_dro_s0") -> Path:
    nb = json.loads((HERE / "train" / "notebook.ipynb").read_text(encoding="utf-8"))
    cell = nb["cells"][1]
    if "JOBS = [" not in "".join(cell["source"]):
        raise SystemExit("train notebook layout changed: cell 1 is no longer the configuration cell")
    cell["source"] = to_source(config_cell(jobs, b0, require_gpus, commit, eval_runs, split, diagnose,
                                                teacher_run))
    meta = json.loads((HERE / "train" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update({
        "id": f"{user}/vieaccentasr-kd-{session}",
        "title": f"VieAccentASR-KD {session}",
        "is_private": True,
        "dataset_sources": [],
        "kernel_sources": [f"{user}/{PREPARE_SLUG}"] + [f"{user}/vieaccentasr-kd-{s}" for s in after],
    })
    out.mkdir(parents=True, exist_ok=True)
    (out / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session name, e.g. g1")
    ap.add_argument("--jobs", nargs="+", default=[], help="<config>[:k=v,k=v]")
    ap.add_argument("--eval-runs", nargs="+", default=[], help="score these attached runs (<exp>_s<seed>), no training")
    ap.add_argument("--diagnose", nargs="+", default=[],
                    help="phase-0 diagnostics (vieasr_kd.diagnose) of these attached student runs vs TEACHER_RUN")
    ap.add_argument("--split", choices=["valid", "test"], default="valid", help="split scored by the session")
    ap.add_argument("--after", nargs="*", default=[], help="earlier sessions whose outputs to attach")
    ap.add_argument("--b0", action="store_true", help="also evaluate the zero-shot 250h checkpoint")
    ap.add_argument("--require-gpus", type=int, default=2)
    ap.add_argument("--commit", default="main")
    ap.add_argument("--user", default=None, help="Kaggle user (default: ~/.kaggle/kaggle.json)")
    ap.add_argument("--teacher-run", default="teacher_ctc_dro_s0",
                    help="attached teacher run (<exp>_s<seed>) the student jobs start from and distil")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.jobs and not args.eval_runs and not args.diagnose:
        ap.error("give --jobs, --eval-runs and/or --diagnose")
    user = args.user or kaggle_user()
    out = build(args.session, [parse_job(j) for j in args.jobs], args.after, args.b0, args.require_gpus,
                args.commit, user, ROOT / "build" / "kaggle" / args.session, args.eval_runs, args.split, args.diagnose,
                args.teacher_run)
    print(f"wrote {out}")
    if not args.dry_run:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(out)], check=True)


if __name__ == "__main__":
    main()
