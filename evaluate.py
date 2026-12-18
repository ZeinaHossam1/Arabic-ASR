"""Evaluation: WER/CER overall and per gender / age group, error analysis, speed.

    python evaluate.py --model runs/whisper/best --data data --out results/whisper_ft
    python evaluate.py --model openai/whisper-small --data data --out results/whisper_zeroshot

Writes <out>/predictions.csv and <out>/report.md.
"""
import argparse
import collections
import os
import time

import jiwer
import pandas as pd
import torch
from datasets import load_from_disk

from normalize import normalize
from transcribe import ASR


def error_pairs(refs, hyps, top=20):
    """Most frequent word substitutions, deletions and insertions."""
    out = jiwer.process_words(refs, hyps)
    c = collections.Counter()
    for r, h, chunks in zip(out.references, out.hypotheses, out.alignments):
        for ch in chunks:
            if ch.type == "substitute":
                for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                    c[("sub", r[i], h[j])] += 1
            elif ch.type == "delete":
                for i in range(ch.ref_start_idx, ch.ref_end_idx):
                    c[("del", r[i], "")] += 1
            elif ch.type == "insert":
                for j in range(ch.hyp_start_idx, ch.hyp_end_idx):
                    c[("ins", "", h[j])] += 1
    return out, c.most_common(top)


def score(df):
    return 100 * jiwer.wer(list(df.ref), list(df.hyp)), 100 * jiwer.cer(list(df.ref), list(df.hyp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    ds = load_from_disk(a.data)[a.split]
    if a.limit:
        ds = ds.select(range(min(a.limit, len(ds))))
    asr = ASR(a.model)

    hyps, t0 = [], time.time()
    for i in range(0, len(ds), a.batch_size):
        b = ds[i : i + a.batch_size]
        hyps += [h[0][0] for h in asr([x["array"] for x in b["audio"]], beams=a.beams)]
        print(f"\r{len(hyps)}/{len(ds)}", end="", flush=True)
    secs = time.time() - t0
    print()

    df = pd.DataFrame({"ref_raw": ds["text"], "hyp_raw": hyps, "gender": ds["gender"], "age": ds["age"],
                       "duration": ds["duration"]})
    df["ref"] = df.ref_raw.map(normalize)
    df["hyp"] = df.hyp_raw.map(normalize)
    df = df[df.ref.str.len() > 0]
    df["hyp"] = df.hyp.where(df.hyp.str.len() > 0, "<empty>")
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "predictions.csv"), index=False, encoding="utf-8")

    wer, cer = score(df)
    audio_h = df.duration.sum() / 3600
    lines = [
        f"# Evaluation: `{a.model}` on {a.split} ({len(df)} clips, {audio_h:.2f} h)",
        "",
        f"- **WER {wer:.2f}%  |  CER {cer:.2f}%** (Alef/Yaa/Taa-normalised, diacritics removed)",
        f"- Unnormalised WER: {100 * jiwer.wer(list(df.ref_raw), list(df.hyp_raw.where(df.hyp_raw.str.len() > 0, '<empty>'))):.2f}%",
        f"- Decoding: beams={a.beams}, {secs / len(df):.3f} s/clip, real-time factor {secs / (audio_h * 3600):.3f}"
        f" on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        f"- Parameters: {sum(p.numel() for p in asr.model.parameters()) / 1e6:.0f}M",
        "",
    ]
    for col in ("gender", "age"):
        lines += [f"## By {col}", "", f"| {col} | clips | WER | CER |", "|---|---|---|---|"]
        for k, g in df.groupby(col):
            w, c = score(g)
            lines.append(f"| {k} | {len(g)} | {w:.2f} | {c:.2f} |")
        lines.append("")

    out, pairs = error_pairs(list(df.ref), list(df.hyp))
    lines += [
        "## Error breakdown",
        "",
        f"substitutions {out.substitutions}, deletions {out.deletions}, insertions {out.insertions}, hits {out.hits}",
        "",
        "| type | reference | hypothesis | count |",
        "|---|---|---|---|",
    ]
    lines += [f"| {t} | {r} | {h} | {n} |" for (t, r, h), n in pairs]
    report = "\n".join(lines)
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write(report)
    print(report)


if __name__ == "__main__":
    main()
