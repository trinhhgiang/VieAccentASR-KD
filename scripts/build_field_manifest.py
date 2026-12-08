"""Build the real-world ("field") test set: 16 kHz mono FLAC + a manifest with the ViMD schema, split=field.

Two sources, usable together:

1. Protocol recordings (fieldtest/recording_protocol.md):
       <recordings>/<speaker_id>/<sentence_id>.<wav|flac|ogg|mp3|webm|m4a>
       <speakers.csv>  speaker_id,region,province_name,gender      (region: North | Central | South)
       <sentences>     fieldtest/sentences.tsv: sentence_id<TAB>text
2. Demo feedback (demo/app.py): rows of feedback.csv with a reference sentence, a consented audio file and a
   region in North/Central/South. Each such row becomes one utterance; speaker = session (unknown identity).

    python scripts/build_field_manifest.py --recordings fieldtest/recordings --speakers fieldtest/speakers.csv \
        --sentences fieldtest/sentences.tsv --feedback demo_feedback/feedback.csv --out data/field16k
    python -m vieasr_kd.evaluate --run outputs/student_grkd_s0 --split field --data-root data/field16k

Only speakers who signed the consent form may appear in speakers.csv; nothing produced here is committed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

from vieasr_kd.data.text import normalize_text

SR = 16000
GROUPS = ("North", "Central", "South")
AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3", ".webm", ".m4a", ".aac", ".opus"}


def read_audio(path: Path) -> tuple[np.ndarray, int, int]:
    """Return (float32 [n, ch], sample_rate, channels). Falls back to ffmpeg for containers libsndfile lacks."""
    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return wav, sr, wav.shape[1]
    except (sf.LibsndfileError, RuntimeError):
        if not shutil.which("ffmpeg"):
            raise RuntimeError(f"cannot decode {path}: install ffmpeg or convert it to WAV") from None
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "a.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), str(out)], check=True)
            wav, sr = sf.read(str(out), dtype="float32", always_2d=True)
        return wav, sr, wav.shape[1]


def convert(src: Path, dst: Path) -> dict:
    wav, sr, ch = read_audio(src)
    mono = wav.mean(axis=1)
    if sr != SR:
        mono = soxr.resample(mono, sr, SR, quality="HQ")
    peak = float(np.abs(mono).max()) if len(mono) else 0.0
    if peak > 1.0:
        mono = mono / peak
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, mono.astype(np.float32), SR, format="FLAC", subtype="PCM_16")
    return {"duration": round(len(mono) / SR, 3), "orig_sr": sr, "orig_channels": ch}


def from_recordings(recordings: Path, speakers_csv: Path, sentences: Path) -> list[dict]:
    spk = pd.read_csv(speakers_csv, dtype=str).set_index("speaker_id")
    sent = pd.read_csv(sentences, sep="\t", header=None, names=["sentence_id", "text"], dtype=str,
                       comment="#").set_index("sentence_id")["text"]
    rows = []
    for f in sorted(p for p in recordings.rglob("*") if p.suffix.lower() in AUDIO_EXT):
        speaker, sid = f.parent.name, f.stem
        if speaker not in spk.index:
            print(f"skip {f}: speaker {speaker} not in {speakers_csv} (no consent record)", file=sys.stderr)
            continue
        if sid not in sent.index:
            print(f"skip {f}: sentence id {sid} not in {sentences}", file=sys.stderr)
            continue
        info = spk.loc[speaker]
        rows.append({"src": f, "utt_id": f"{speaker}_{sid}", "text_raw": sent[sid], "region": info["region"],
                     "province_name": info.get("province_name", ""), "speaker_id": speaker,
                     "gender": info.get("gender", ""), "source": "protocol"})
    return rows


def from_feedback(feedback_csv: Path) -> list[dict]:
    fb = pd.read_csv(feedback_csv, dtype=str).fillna("")
    keep = fb[(fb["audio_file"] != "") & (fb["ref_text"] != "") & fb["region"].isin(GROUPS)]
    return [{"src": feedback_csv.parent / r.audio_file, "utt_id": f"demo_{r.session_id}", "text_raw": r.ref_text,
             "region": r.region, "province_name": "", "speaker_id": f"demo_{r.session_id}", "gender": "",
             "source": "demo"} for r in keep.itertuples()]


def build(rows: list[dict], out: Path) -> pd.DataFrame:
    records = []
    for r in rows:
        if r["region"] not in GROUPS:
            print(f"skip {r['utt_id']}: region {r['region']!r} not in {GROUPS}", file=sys.stderr)
            continue
        rel = f"audio/field/{r['utt_id']}.flac"
        meta = convert(Path(r["src"]), out / rel)
        records.append({"utt_id": r["utt_id"], "split": "field", "path": rel, **meta, "text_raw": r["text_raw"],
                        "text": normalize_text(r["text_raw"]), "region": r["region"], "province_code": "",
                        "province_name": r["province_name"] or "unknown", "speaker_id": r["speaker_id"],
                        "gender": r["gender"], "source": r["source"]})
    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit("no usable recordings found")
    if df["utt_id"].duplicated().any():
        raise SystemExit(f"duplicate utt_id: {df.loc[df.utt_id.duplicated(), 'utt_id'].tolist()[:5]}")
    df.to_csv(out / "manifest.csv", index=False)
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", type=Path)
    ap.add_argument("--speakers", type=Path)
    ap.add_argument("--sentences", type=Path, default=Path("fieldtest/sentences.tsv"))
    ap.add_argument("--feedback", type=Path, help="demo feedback.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rows = []
    if args.recordings:
        if not args.speakers:
            ap.error("--recordings needs --speakers")
        rows += from_recordings(args.recordings, args.speakers, args.sentences)
    if args.feedback:
        rows += from_feedback(args.feedback)
    if not rows:
        ap.error("give --recordings/--speakers and/or --feedback")
    args.out.mkdir(parents=True, exist_ok=True)
    df = build(rows, args.out)
    summary = df.groupby("region").agg(utts=("utt_id", "size"), speakers=("speaker_id", "nunique"),
                                       minutes=("duration", lambda d: round(d.sum() / 60, 1)))
    print(summary.to_string())
    print(f"-> {args.out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
