"""Data preparation: Common Voice Arabic (MSA), as packaged by Paper 1's authors.

Mozilla removed Common Voice from the Hugging Face Hub, so we read the copy that
Paper 1 published (otozz/MSA_train_set, otozz/MSA_test_set). Those parquet files
also contain precomputed Whisper features (~1 MB/row); we range-read only the
columns we need, so a full 10+ hour subset is a few hundred MB, not 45 GB.

Common Voice's official train/test split is speaker-disjoint; we additionally
hold out whole speakers (client_id) for validation, so no speaker leaks across
train/validation/test (a limitation we raised about Paper 1).

Usage:
    python data.py --out data --train-hours 12 --test-clips 3000
"""
import argparse
import io
import random

import fsspec
import pyarrow.parquet as pq
import requests
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict

from normalize import clean

COLUMNS = ["audio", "sentence", "client_id", "age", "gender"]
SR = 16_000
MAX_SECONDS = 15.0  # ArTST pre-training max length; Whisper allows 30 s


def parquet_urls(repo: str) -> list[str]:
    r = requests.get(f"https://datasets-server.huggingface.co/parquet?dataset={repo}", timeout=60)
    r.raise_for_status()
    return [f["url"] for f in r.json()["parquet_files"]]


def read_rows(repo: str, max_seconds_total: float, max_clips: int, seed: int):
    """Yield cleaned rows from random row groups (~90 clips each) across all shards until a budget
    is reached. Shards are ordered by speaker, so sampling row groups everywhere gives speaker variety."""
    fs = fsspec.filesystem("https")
    groups = []
    for url in parquet_urls(repo):
        with fs.open(url, block_size=2**20) as f:
            groups += [(url, i) for i in range(pq.ParquetFile(f).metadata.num_row_groups)]
    random.Random(seed).shuffle(groups)
    total_s, n = 0.0, 0
    for url, i in groups:
        with fs.open(url, block_size=2**22) as f:  # HTTP range reads: only our columns are fetched
            table = pq.ParquetFile(f).read_row_group(i, columns=COLUMNS)
        for row in table.to_pylist():
            audio_bytes = row["audio"]["bytes"]
            dur = sf.info(io.BytesIO(audio_bytes)).duration
            text = clean(row["sentence"] or "")
            if not text or dur > MAX_SECONDS or dur < 0.5:
                continue
            yield {
                "audio": {"bytes": audio_bytes, "path": row["audio"].get("path")},
                "text": text,
                "speaker": row["client_id"],
                "age": row["age"] or "unknown",
                "gender": row["gender"] or "unknown",
                "duration": dur,
            }
            total_s += dur
            n += 1
            if total_s >= max_seconds_total or n >= max_clips:
                return
        print(f"  {repo}: {n} clips, {total_s / 3600:.2f} h so far")


def to_dataset(rows: list[dict]) -> Dataset:
    return Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=SR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train-hours", type=float, default=12.0)
    ap.add_argument("--test-clips", type=int, default=3000)
    ap.add_argument("--val-fraction", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    train_rows = list(read_rows("otozz/MSA_train_set", a.train_hours * 3600, 10**9, a.seed))
    test_rows = list(read_rows("otozz/MSA_test_set", 10**9, a.test_clips, a.seed))

    # speaker-disjoint validation split
    speakers = sorted({r["speaker"] for r in train_rows})
    random.Random(a.seed).shuffle(speakers)
    target = a.val_fraction * len(train_rows)
    val_spk, count = set(), 0
    per_spk = {}
    for r in train_rows:
        per_spk[r["speaker"]] = per_spk.get(r["speaker"], 0) + 1
    for s in speakers:
        if count >= target:
            break
        val_spk.add(s)
        count += per_spk[s]

    ds = DatasetDict(
        train=to_dataset([r for r in train_rows if r["speaker"] not in val_spk]),
        validation=to_dataset([r for r in train_rows if r["speaker"] in val_spk]),
        test=to_dataset(test_rows),
    )
    ds.save_to_disk(a.out)
    for k, v in ds.items():
        print(f"{k}: {len(v)} clips, {sum(v['duration']) / 3600:.2f} h, {len(set(v['speaker']))} speakers")


if __name__ == "__main__":
    main()
