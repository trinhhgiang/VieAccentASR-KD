import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
WORDS = ["xin", "chào", "các", "bạn", "một", "hai", "ba", "nhà", "đường", "người", "ăn", "cơm", "đi", "về"]
REGIONS = ["North", "Central", "South"]


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory) -> Path:
    """Tiny ViMD-shaped dataset: 3 splits x 3 regions, disjoint speakers, 16 kHz FLAC."""
    root = tmp_path_factory.mktemp("vimd_synth")
    rng = random.Random(0)
    nrng = np.random.default_rng(0)
    rows = []
    for split, per_region in [("train", 10), ("valid", 4), ("test", 4)]:
        (root / "audio" / split).mkdir(parents=True)
        for r_i, region in enumerate(REGIONS):
            for k in range(per_region):
                utt = f"{split}_{region}_{k:03d}"
                dur = rng.uniform(1.5, 3.5)
                t = np.arange(int(16000 * dur)) / 16000
                wav = 0.3 * np.sin(2 * np.pi * (200 + 50 * r_i) * t) + 0.05 * nrng.standard_normal(len(t))
                rel = f"audio/{split}/{utt}.flac"
                sf.write(root / rel, wav.astype(np.float32), 16000, format="FLAC", subtype="PCM_16")
                text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 4)))
                rows.append({"utt_id": utt, "split": split, "path": rel, "duration": round(len(t) / 16000, 4),
                             "orig_sr": 44100, "orig_channels": 2, "text_raw": text.capitalize() + ".",
                             "text": text, "region": region, "province_code": r_i, "province_name": region,
                             "speaker_id": f"spk_{split}_{region}_{k % 3}", "gender": k % 2})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root


def debug_overrides(data_root: Path, out_root: Path, *extra: str) -> list[str]:
    return [f"paths.data_root={data_root}", f"paths.output_root={out_root}", "model.teacher_name=__tiny__",
            "debug=true", *extra]
