"""Load experiment configs: configs/base.yaml <- experiment yaml <- `--set key=value` overrides."""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

SAMPLERS = {"duration", "group_duration", "fixed"}
DRO_MODES = {"none", "naive", "ctc_dro", "balanced"}
DRO_SIGNALS = {"loss", "ctc"}
GROUP_REDUCTIONS = {"sum", "mean"}

DEBUG_OVERRIDES = {
    "data": {"max_utts_per_split": 24},
    "optim": {"max_steps": 6, "grad_accum": 1, "fp16": False},
    "eval": {"every_steps": 3, "max_utts": 8, "bootstrap": 50},
    "batching": {"num_workers": 0, "batch_seconds": 60.0, "batch_size": 4},
    "runtime": {"log_every": 1},
}


def on_kaggle() -> bool:
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/input").is_dir()


def find_kaggle_data_root(manifest: str = "manifest.csv") -> str | None:
    """Attached datasets are mounted under /kaggle/input with a layout that depends on how they were created;
    locate the directory holding the ViMD manifest instead of assuming one."""
    base = Path("/kaggle/input")
    if not base.is_dir():
        return None
    for depth in range(1, 5):
        hits = sorted(base.glob("/".join(["*"] * depth) + f"/{manifest}"))
        if hits:
            return str(hits[0].parent)
    return None


def _resolve_path(value: str | None, env_var: str, kaggle_default: str | None, local_default: str) -> str:
    if value:
        return str(value)
    if os.environ.get(env_var):
        return os.environ[env_var]
    if on_kaggle() and kaggle_default:
        return kaggle_default
    return local_default


def load_config(path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    path = Path(path)
    base_path = path.parent / "base.yaml"
    base = OmegaConf.load(base_path)
    OmegaConf.set_struct(base, True)  # unknown keys in experiment files / overrides are errors (catches typos)
    layers = [base]
    if path.resolve() != base_path.resolve():
        layers.append(OmegaConf.load(path))
    cli = OmegaConf.from_dotlist(list(overrides or []))
    cfg = OmegaConf.merge(*layers, cli)
    if cfg.debug:  # precedence: base < experiment < debug defaults < command line
        cfg = OmegaConf.merge(*layers, DEBUG_OVERRIDES, cli)
    OmegaConf.resolve(cfg)

    kaggle_data = find_kaggle_data_root(cfg.paths.manifest) if on_kaggle() and not cfg.paths.data_root else None
    cfg.paths.data_root = _resolve_path(cfg.paths.data_root, "DATA_ROOT", kaggle_data, "data/vimd16k")
    cfg.paths.output_root = _resolve_path(
        cfg.paths.output_root, "OUTPUT_ROOT", "/kaggle/working/outputs", "outputs"
    )
    validate(cfg)
    return cfg


def validate(cfg: DictConfig) -> None:
    errors = []
    if cfg.batching.sampler not in SAMPLERS:
        errors.append(f"batching.sampler must be one of {sorted(SAMPLERS)}, got {cfg.batching.sampler!r}")
    if cfg.dro.mode not in DRO_MODES:
        errors.append(f"dro.mode must be one of {sorted(DRO_MODES)}, got {cfg.dro.mode!r}")
    if cfg.dro.group_reduction not in GROUP_REDUCTIONS:
        errors.append(f"dro.group_reduction must be one of {sorted(GROUP_REDUCTIONS)}")
    if cfg.dro.get("signal", "loss") not in DRO_SIGNALS:
        errors.append(f"dro.signal must be one of {sorted(DRO_SIGNALS)}, got {cfg.dro.signal!r}")
    if cfg.kd.enabled and not cfg.model.student_keep_layers:
        errors.append("kd.enabled requires model.student_keep_layers")
    if cfg.model.student_keep_layers and not cfg.model.init_from and not cfg.debug:
        errors.append(
            "student runs need the trained teacher: export TEACHER_CKPT=<run>/best or --set model.init_from=..."
        )
    if not 0.0 <= cfg.kd.alpha_ctc <= 1.0:
        errors.append("kd.alpha_ctc must be in [0, 1]")
    carl = (float(cfg.kd.carl_ctc), float(cfg.kd.carl_kl))
    if min(carl) < 0 or (max(carl) > 0 and not cfg.kd.enabled):
        errors.append("kd.carl_ctc / kd.carl_kl must be >= 0 and need kd.enabled")
    stage = int(cfg.kd.feature_stage_steps)
    if stage < 0 or (stage > 0 and not (cfg.kd.enabled and cfg.kd.w_feature > 0 and stage < cfg.optim.max_steps)):
        errors.append("kd.feature_stage_steps needs kd.enabled, kd.w_feature > 0 and fewer steps than optim.max_steps")
    if cfg.kd.feature_layers not in ("all", "last"):
        errors.append(f"kd.feature_layers must be 'all' or 'last', got {cfg.kd.feature_layers!r}")
    if len(cfg.group.names) < 2:
        errors.append("group.names needs at least two groups")
    if errors:
        raise ValueError("Invalid config:\n  - " + "\n  - ".join(errors))


def run_dir(cfg: DictConfig) -> Path:
    return Path(cfg.paths.output_root) / f"{cfg.experiment}_s{cfg.seed}"


def save_config(cfg: DictConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)
