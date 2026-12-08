"""One-off conversion of ViMD (HF parquet, mixed 44.1 kHz stereo / 48 kHz mono WAV) to 16 kHz mono FLAC.

Shards are processed independently (download -> decode -> downmix -> resample -> FLAC -> delete shard), so
disk usage stays at a few shards at a time and an interrupted run resumes where it stopped. Output:

    <out>/audio/<split>/<utt_id>.flac
    <out>/manifests/<shard>.csv       one part per processed shard (acts as the "done" marker)
    <out>/manifest.csv                merged manifest used by training
    <out>/prepare_summary.json        counts / hours / speakers per split x region + integrity checks

ViMD is CC-BY-NC-ND-4.0: the converted dataset is a derivative and must stay private.

    python -m vieasr_kd.data.prepare_vimd --out data/vimd16k --splits test --max-shards 1
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import soxr

from vieasr_kd.data.text import normalize_text
from vieasr_kd.utils import write_json

DEFAULT_REPO = "nguyendv02/ViMD_Dataset"
TARGET_SR = 16000
SPLITS = ("train", "valid", "test")
MANIFEST_COLUMNS = [
    "utt_id", "split", "path", "duration", "orig_sr", "orig_channels", "text_raw", "text",
    "region", "province_code", "province_name", "speaker_id", "gender",
]


def list_shards(source: str, split: str) -> list[str]:
    prefix = f"{split}-"
    if Path(source).is_dir():
        names = [p.name for p in (Path(source) / "data").glob(f"{prefix}*.parquet")]
    else:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(source, repo_type="dataset")
        names = [Path(f).name for f in files if f.startswith(f"data/{prefix}") and f.endswith(".parquet")]
    return sorted(names)


def _fetch_shard(source: str, shard: str, download_dir: Path) -> tuple[Path, bool]:
    if Path(source).is_dir():
        return Path(source) / "data" / shard, False
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(source, f"data/{shard}", repo_type="dataset", local_dir=str(download_dir))
    return Path(path), True


def to_mono_16k(raw: bytes) -> tuple[np.ndarray, int, int]:
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    channels = audio.shape[1]
    mono = audio.mean(axis=1)
    if sr != TARGET_SR:
        mono = soxr.resample(mono, sr, TARGET_SR, quality="HQ")
    return np.clip(mono, -1.0, 1.0).astype(np.float32), sr, channels


def process_shard(source: str, split: str, shard: str, out_dir: str, keep_download: bool = False,
                  max_rows: int | None = None) -> dict:
    out = Path(out_dir)
    part_path = out / "manifests" / f"{Path(shard).stem}.csv"
    if part_path.exists():
        return {"shard": shard, "skipped": True}
    audio_dir = out / "audio" / split
    audio_dir.mkdir(parents=True, exist_ok=True)

    local, downloaded = _fetch_shard(source, shard, out / "_downloads")
    rows = []
    pf = pq.ParquetFile(local)
    for rg in range(pf.num_row_groups):
        for rec in pf.read_row_group(rg).to_pylist():
            if max_rows is not None and len(rows) >= max_rows:
                break
            utt_id = Path(rec["filename"]).stem
            wav, sr, channels = to_mono_16k(rec["audio"]["bytes"])
            rel = f"audio/{split}/{utt_id}.flac"
            sf.write(out / rel, wav, TARGET_SR, format="FLAC", subtype="PCM_16")
            rows.append({
                "utt_id": utt_id, "split": split, "path": rel, "duration": round(len(wav) / TARGET_SR, 4),
                "orig_sr": sr, "orig_channels": channels, "text_raw": rec["text"],
                "text": normalize_text(rec["text"]), "region": rec["region"],
                "province_code": rec["province_code"], "province_name": rec["province_name"],
                "speaker_id": rec["speakerID"], "gender": rec["gender"],
            })

    part_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = part_path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, part_path)  # atomic: a part file only exists once the shard is fully converted
    if downloaded and not keep_download:
        local.unlink(missing_ok=True)
    return {"shard": shard, "rows": len(rows), "skipped": False}


SPLIT_PRIORITY = ("test", "valid", "train")  # an overlapping speaker is kept only in the highest-priority split


def resolve_speaker_overlap(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Drop the utterances of speakers found in several splits from every split but the highest-priority one.

    The official test (and then valid) split is kept intact so results stay comparable with published ViMD
    numbers; the leaking utterances are removed from train (or from valid when the overlap is valid/test).
    """
    spk_splits = df.groupby("speaker_id")["split"].agg(lambda s: set(s))
    overlap = spk_splits[spk_splits.map(len) > 1]
    dropped, keep = [], pd.Series(True, index=df.index)
    for spk, splits in overlap.items():
        kept_split = next(s for s in SPLIT_PRIORITY if s in splits)
        for s in sorted(splits - {kept_split}):
            mask = (df["speaker_id"] == spk) & (df["split"] == s)
            dropped.append({"speaker_id": spk, "kept_in": kept_split, "dropped_from": s, "utts": int(mask.sum()),
                            "hours": round(float(df.loc[mask, "duration"].sum()) / 3600, 4)})
            keep &= ~mask
    return df[keep].reset_index(drop=True), dropped


def merge_manifest(out_dir: str | Path, speaker_overlap: str = "drop") -> dict:
    out = Path(out_dir)
    parts = sorted((out / "manifests").glob("*.csv"))
    if not parts:
        raise FileNotFoundError(f"no manifest parts in {out / 'manifests'}")
    df = pd.concat([pd.read_csv(p, dtype={"utt_id": str}) for p in parts], ignore_index=True)
    df = df.sort_values(["split", "utt_id"]).reset_index(drop=True)

    dup = df["utt_id"][df["utt_id"].duplicated()].unique().tolist()
    if dup:
        raise ValueError(f"{len(dup)} duplicated utt_id across shards, e.g. {dup[:5]}")

    spk_splits = df.groupby("speaker_id")["split"].nunique()
    overlap = spk_splits[spk_splits > 1].index.tolist()
    dropped: list[dict] = []
    if overlap and speaker_overlap == "error":
        raise ValueError(f"speaker leakage: {len(overlap)} speakers in several splits, e.g. {overlap[:5]}")
    if overlap and speaker_overlap == "drop":
        df, dropped = resolve_speaker_overlap(df)
    remaining = df.groupby("speaker_id")["split"].nunique()
    remaining = int((remaining > 1).sum())

    df.to_csv(out / "manifest.csv", index=False)
    summary = {
        "n_utts": int(len(df)),
        "hours": round(float(df["duration"].sum()) / 3600, 3),
        "speaker_overlap_in_source": len(overlap),
        "speaker_overlap_dropped": dropped,
        "speaker_overlap_across_splits": remaining,
        "orig_formats": {f"{sr}Hz_{ch}ch": int(n) for (sr, ch), n in
                         Counter(zip(df["orig_sr"], df["orig_channels"], strict=True)).items()},
        "per_split_region": [
            {"split": s, "region": r, "utts": int(len(g)), "hours": round(float(g["duration"].sum()) / 3600, 3),
             "speakers": int(g["speaker_id"].nunique())}
            for (s, r), g in df.groupby(["split", "region"])
        ],
        "empty_texts": int((df["text"].fillna("").str.len() == 0).sum()),
    }
    write_json(summary, out / "prepare_summary.json")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=DEFAULT_REPO, help="HF dataset id or local dir containing data/*.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--max-shards", type=int, default=None, help="per split, for quick local samples")
    ap.add_argument("--max-rows-per-shard", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--keep-downloads", action="store_true")
    ap.add_argument("--speaker-overlap", choices=["drop", "error", "allow"], default="drop",
                    help="speakers found in several source splits: drop them from train (or valid) keeping "
                         "test/valid intact (default), fail, or keep as is")
    args = ap.parse_args(argv)

    jobs = []
    for split in args.splits:
        shards = list_shards(args.source, split)
        if not shards:
            raise SystemExit(f"no shards found for split {split!r} in {args.source}")
        jobs += [(split, s) for s in shards[: args.max_shards]]
    print(f"{len(jobs)} shards to process with {args.workers} workers -> {args.out}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_shard, args.source, split, shard, args.out, args.keep_downloads,
                               args.max_rows_per_shard) for split, shard in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            status = "skip (already done)" if res["skipped"] else f"{res['rows']} utts"
            print(f"[{i}/{len(jobs)}] {res['shard']}: {status}", flush=True)

    shutil.rmtree(Path(args.out) / "_downloads", ignore_errors=True)
    summary = merge_manifest(args.out, speaker_overlap=args.speaker_overlap)
    print(f"manifest: {summary['n_utts']} utts, {summary['hours']} h, formats {summary['orig_formats']}")
    for d in summary["speaker_overlap_dropped"]:
        print(f"  speaker overlap: {d['speaker_id']} kept in {d['kept_in']}, dropped {d['utts']} utts "
              f"({d['hours']} h) from {d['dropped_from']}")
    for row in summary["per_split_region"]:
        print(f"  {row['split']:<5} {row['region']:<7} utts={row['utts']:>6} hours={row['hours']:>7} "
              f"speakers={row['speakers']}")


if __name__ == "__main__":
    main()
