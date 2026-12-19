"""Data preparation: MSA + dialectal Arabic from four open corpora.

| source     | Hub repo                | variety                                   | used for          |
|------------|-------------------------|-------------------------------------------|-------------------|
| cv         | otozz/MSA_*_set         | MSA (Common Voice, read speech)           | train/val/test    |
| casablanca | UBC-NLP/Casablanca      | 8 country dialects (TV series)            | train/val/test    |
| sada       | MohamedRashad/SADA22    | Saudi: Najdi, Hijazi, Khaliji (TV shows)  | train/val/test    |
| mgb3       | ArabicSpeech/MGB-3      | Egyptian (YouTube), 4 references in test  | train/val/test    |

* Common Voice was removed from the Hub; we read the copy Paper 1's authors published.
* Casablanca only has validation/test splits: we train on its validation split and
  test on its test split. Mauritanian and Yemeni are NOT trained on at all, so they
  measure zero-shot generalisation to unseen dialects (Paper 2's held-out test).
* We range-read only the needed parquet columns and random row groups, so nothing
  close to the full corpora (SADA alone is 48 GB) is downloaded.
* Validation never shares a speaker (CV) or recording/show (Casablanca, MGB-3) with
  training. All audio is stored as 16 kHz FLAC.

Every row: audio, text, refs (list of references), dialect, source, gender, age,
speaker, duration.

Usage:
    python data.py --out data_dialects
"""

import argparse
import io
import random

import fsspec
import librosa
import pyarrow.parquet as pq
import requests
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict

from normalize import clean

SR = 16_000
MAX_SECONDS = 15.0  # ArTST pre-training max length; Whisper allows 30 s
UNSEEN = {"Mauritanian", "Yemeni"}
CASABLANCA = {
    "Algeria": "Algerian",
    "Egypt": "Egyptian",
    "Jordan": "Jordanian",
    "Mauritania": "Mauritanian",
    "Morocco": "Moroccan",
    "Palestine": "Palestinian",
    "UAE": "Emirati",
    "Yemen": "Yemeni",
}
SADA_DIALECTS = {"Najdi", "Hijazi", "Khaliji"}
CV_COLUMNS = ["audio", "sentence", "client_id", "age", "gender"]  # skip 1 MB/row Whisper features


def gender(g) -> str:
    g = (g or "").strip().lower()
    return "male" if g.startswith("m") else "female" if g.startswith("f") else "unknown"


# --- one mapper per corpus: parquet row -> our row (or None to skip) -------------


def cv(r, split):
    return dict(text=r["sentence"], dialect="MSA", speaker=r["client_id"],
                gender=gender(r["gender"]), age=r["age"] or "unknown")


def casablanca(country):
    def f(r, split):
        # seg_id = "<recording>_<segment>": group by recording for disjoint splits
        return dict(text=r["transcription"], dialect=CASABLANCA[country],
                    speaker=f"{country}-{r['seg_id'].split('_')[0]}",
                    gender=gender(r["gender"]), age="unknown")
    return f


def sada(r, split):
    if r["speaker_dialect"] not in SADA_DIALECTS:  # skips MSA, multi-speaker, unknown
        return None
    return dict(text=r["cleaned_text"], dialect=r["speaker_dialect"], speaker="sada",
                gender=gender(r["speaker_gender"]),
                age=(r["speaker_age"] or "Unknown").split(" --")[0].lower())


def mgb3(r, split):
    refs = [r["text"]] if split == "train" else [r[f"text_annotater_{i}"] for i in range(1, 5)]
    return dict(text=refs[0], refs=refs, dialect="Egyptian",
                speaker=r["id"].split("_first_")[0], gender="unknown", age="unknown")


# --- generic reader --------------------------------------------------------------


def parquet_files(repo, config=None, split=None):
    r = requests.get(f"https://datasets-server.huggingface.co/parquet?dataset={repo}", timeout=60)
    r.raise_for_status()
    return [f["url"] for f in r.json()["parquet_files"]
            if (config is None or f["config"] == config) and (split is None or f["split"] == split)]


def to_16k(audio_bytes):
    """Return (bytes, duration); re-encodes to 16 kHz FLAC if needed (Casablanca is 44.1 kHz)."""
    info = sf.info(io.BytesIO(audio_bytes))
    if info.samplerate == SR and info.channels == 1:
        return audio_bytes, info.duration
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True)
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="FLAC")
    return buf.getvalue(), len(y) / SR


def read(repo, split, mapper, source, config=None, hours=float("inf"), clips=10**9, seed=42, columns=None):
    """Rows from random row groups (~100 clips each) until `hours` or `clips` is reached."""
    fs = fsspec.filesystem("https")
    groups = []
    for url in parquet_files(repo, config, split):
        with fs.open(url, block_size=2**20) as f:
            groups += [(url, i) for i in range(pq.ParquetFile(f).metadata.num_row_groups)]
    random.Random(seed).shuffle(groups)
    out, total = [], 0.0
    for url, i in groups:
        with fs.open(url, block_size=2**22) as f:  # HTTP range reads: only the row group
            table = pq.ParquetFile(f).read_row_group(i, columns=columns)
        for r in table.to_pylist():
            row = mapper(r, split)
            if row is None:
                continue
            row["text"] = clean(row["text"] or "")
            row["refs"] = [clean(t or "") for t in row.get("refs", [row["text"]])]
            if not row["text"]:
                continue
            row["audio"], row["duration"] = to_16k(r["audio"]["bytes"])
            if not 0.5 <= row["duration"] <= MAX_SECONDS:
                continue
            row["source"] = source
            out.append(row)
            total += row["duration"]
            if total >= hours * 3600 or len(out) >= clips:
                break
        else:
            print(f"  {source}/{config or ''}/{split}: {len(out)} clips, {total / 3600:.2f} h")
            continue
        break
    print(f"  {source}/{config or ''}/{split}: {len(out)} clips, {total / 3600:.2f} h  [done]")
    return out


def hold_out_groups(rows, fraction, seed):
    """Split rows into (train, val) so that no `speaker` group is in both."""
    groups = sorted({r["speaker"] for r in rows})
    random.Random(seed).shuffle(groups)
    size = {}
    for r in rows:
        size[r["speaker"]] = size.get(r["speaker"], 0) + 1
    val, n = set(), 0
    for g in groups:
        if n >= fraction * len(rows):
            break
        val.add(g)
        n += size[g]
    return [r for r in rows if r["speaker"] not in val], [r for r in rows if r["speaker"] in val]


def to_dataset(rows):
    rows = [{**r, "audio": {"bytes": r["audio"], "path": None}} for r in rows]
    return Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=SR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_dialects")
    ap.add_argument("--cv-hours", type=float, default=10.0)
    ap.add_argument("--sada-hours", type=float, default=5.0)
    ap.add_argument("--casablanca-hours", type=float, default=10.0, help="per dialect (all of it is ~1 h)")
    ap.add_argument("--mgb3-hours", type=float, default=10.0, help="all of it is ~4.5 h")
    ap.add_argument("--cv-test", type=int, default=3000)
    ap.add_argument("--casablanca-test", type=int, default=500, help="clips per dialect")
    ap.add_argument("--sada-test", type=int, default=1500)
    ap.add_argument("--mgb3-test", type=int, default=10**9, help="default: all 2,467")
    ap.add_argument("--val-per-source", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-hours", type=float, help="MSA-only mode (colab.ipynb): Common Voice only")
    ap.add_argument("--test-clips", type=int, help="MSA-only mode: Common Voice test clips")
    a = ap.parse_args()
    s = a.seed
    msa_only = a.train_hours is not None
    if msa_only:
        a.cv_hours, a.cv_test = a.train_hours, a.test_clips or a.cv_test

    train, val, test = [], [], []

    # MSA
    tr, va = hold_out_groups(read("otozz/MSA_train_set", "train", cv, "cv", hours=a.cv_hours, seed=s, columns=CV_COLUMNS), 0.08, s)
    train += tr
    val += va[: a.val_per_source]
    test += read("otozz/MSA_test_set", "train", cv, "cv", clips=a.cv_test, seed=s, columns=CV_COLUMNS)
    if msa_only:
        val += va[a.val_per_source:]  # keep all held-out speakers, as before
        return save(DatasetDict(train=to_dataset(train), validation=to_dataset(val), test=to_dataset(test)), a.out)

    # Casablanca: train on validation split (seen dialects only), test on test split
    for country, dialect in CASABLANCA.items():
        if dialect not in UNSEEN:
            tr, va = hold_out_groups(read("UBC-NLP/Casablanca", "validation", casablanca(country),
                                          "casablanca", config=country, hours=a.casablanca_hours, seed=s), 0.1, s)
            train += tr
            val += va[: a.val_per_source // 3]
        test += read("UBC-NLP/Casablanca", "test", casablanca(country), "casablanca",
                     config=country, clips=a.casablanca_test, seed=s)

    # SADA (Saudi)
    train += read("MohamedRashad/SADA22", "train", sada, "sada", hours=a.sada_hours, seed=s)
    val += read("MohamedRashad/SADA22", "validation", sada, "sada", clips=a.val_per_source, seed=s)
    test += read("MohamedRashad/SADA22", "test", sada, "sada", clips=a.sada_test, seed=s)

    # MGB-3 (Egyptian)
    train += read("ArabicSpeech/MGB-3", "train", mgb3, "mgb3", hours=a.mgb3_hours, seed=s)
    val += read("ArabicSpeech/MGB-3", "validation", mgb3, "mgb3", clips=a.val_per_source, seed=s)
    test += read("ArabicSpeech/MGB-3", "test", mgb3, "mgb3", clips=a.mgb3_test, seed=s)

    save(DatasetDict(train=to_dataset(train), validation=to_dataset(val), test=to_dataset(test)), a.out)


def save(ds, out):
    ds.save_to_disk(out)
    for k, v in ds.items():
        print(f"\n{k}: {len(v)} clips, {sum(v['duration']) / 3600:.2f} h")
        df = v.remove_columns("audio").to_pandas()
        print(df.groupby(["source", "dialect"]).duration.agg(clips="count", hours=lambda d: d.sum() / 3600).round(2))


if __name__ == "__main__":
    main()
