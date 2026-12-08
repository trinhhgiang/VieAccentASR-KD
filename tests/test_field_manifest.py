import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from vieasr_kd import evaluate

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_field_manifest", REPO / "scripts" / "build_field_manifest.py")
bfm = importlib.util.module_from_spec(spec)
sys.modules["build_field_manifest"] = bfm
spec.loader.exec_module(bfm)


def _tone(sr, seconds, ch):
    t = np.arange(int(sr * seconds)) / sr
    x = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    return np.stack([x] * ch, axis=1) if ch > 1 else x


def make_inputs(root: Path):
    rec = root / "recordings"
    speakers = [("spk_n1", "North", "Hà Nội", "F"), ("spk_c1", "Central", "Huế", "M"),
                ("spk_s1", "South", "Cần Thơ", "F"), ("spk_x", "Other", "", "")]
    for spk, *_ in speakers:
        (rec / spk).mkdir(parents=True)
        sf.write(rec / spk / "S001.wav", _tone(44100, 1.6, 2), 44100)
        sf.write(rec / spk / "S002.flac", _tone(48000, 1.4, 1), 48000)
    sf.write(rec / "spk_n1" / "S999.wav", _tone(16000, 1.2, 1), 16000)        # unknown sentence id
    (rec / "spk_unknown").mkdir()
    sf.write(rec / "spk_unknown" / "S001.wav", _tone(16000, 1.2, 1), 16000)   # no consent record
    pd.DataFrame(speakers, columns=["speaker_id", "region", "province_name", "gender"]).to_csv(
        root / "speakers.csv", index=False)
    (root / "sentences.tsv").write_text("# id\ttext\nS001\tXin chào, các bạn!\nS002\tMột hai ba.\n",
                                        encoding="utf-8")
    fb = root / "fb"
    (fb / "audio").mkdir(parents=True)
    sf.write(fb / "audio" / "abc.flac", _tone(16000, 1.5, 1), 16000)
    with (fb / "feedback.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "region", "ref_text", "audio_file"])
        w.writeheader()
        w.writerow({"session_id": "abc", "region": "South", "ref_text": "đi về nhà", "audio_file": "audio/abc.flac"})
        w.writerow({"session_id": "noaudio", "region": "North", "ref_text": "x", "audio_file": ""})
    return rec, root / "speakers.csv", root / "sentences.tsv", fb / "feedback.csv"


def test_build_field_manifest_and_evaluate(tmp_path):
    rec, spk, sent, fb = make_inputs(tmp_path)
    out = tmp_path / "field16k"
    bfm.main(["--recordings", str(rec), "--speakers", str(spk), "--sentences", str(sent), "--feedback", str(fb),
              "--out", str(out)])
    df = pd.read_csv(out / "manifest.csv", dtype=str)
    assert sorted(df["utt_id"]) == ["demo_abc", "spk_c1_S001", "spk_c1_S002", "spk_n1_S001", "spk_n1_S002",
                                    "spk_s1_S001", "spk_s1_S002"]
    assert set(df["split"]) == {"field"} and set(df["region"]) == {"North", "Central", "South"}
    assert df.loc[df.utt_id == "spk_n1_S001", "text"].item() == "xin chào các bạn"
    for p in df["path"]:
        info = sf.info(out / p)
        assert info.samplerate == 16000 and info.channels == 1
    assert abs(float(df.loc[df.utt_id == "spk_n1_S001", "duration"].item()) - 1.6) < 0.01

    ev = tmp_path / "eval"
    evaluate.main(["--model", "__tiny__", "--config", str(REPO / "configs" / "base.yaml"), "--split", "field",
                   "--data-root", str(out), "--out", str(ev), "--device", "cpu", "--no-fp16"])
    met = json.loads((ev / "metrics.json").read_text())
    assert met["split"] == "field" and met["n_utts"] == 7
    assert set(met["groups"]) == {"North", "Central", "South"}
