"""Evaluation: WER/CER overall, per dialect (seen vs unseen), per gender and age,
MGB-3 multi-reference scores, dialect-ID accuracy, error analysis and speed.

    python evaluate.py --model runs/whisper_pooled/best --out results/whisper_pooled
    python evaluate.py --model openai/whisper-small --out results/whisper_zeroshot
    python evaluate.py --model runs/artst/best --out results/artst_beam5 --beams 5 --per-dialect 100

Writes <out>/predictions.csv, <out>/report.md and <out>/summary.json.
"""

import argparse
import collections
import json
import os
import time

import jiwer
import pandas as pd
import torch
from datasets import load_from_disk

from data import UNSEEN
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


def table(df, cols):
    rows = [f"| {' | '.join(cols)} | clips | WER | CER |", "|" + "---|" * (len(cols) + 3)]
    for k, g in df.groupby(cols):
        k = k if isinstance(k, tuple) else (k,)
        w, c = score(g)
        rows.append(f"| {' | '.join(map(str, k))} | {len(g)} | {w:.2f} | {c:.2f} |")
    return rows + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data_dialects")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--per-dialect", type=int, default=0, help="cap clips per (source, dialect); 0 = all")
    ap.add_argument("--limit", type=int, default=0, help="cap total clips; 0 = all")
    a = ap.parse_args()

    ds = load_from_disk(a.data)[a.split]
    meta = ds.remove_columns("audio").to_pandas()
    # MSA-only data from colab.ipynb has no dialect columns
    meta["dialect"] = meta.get("dialect", "MSA")
    meta["source"] = meta.get("source", "cv")
    if "refs" not in meta:
        meta["refs"] = meta.text.map(lambda t: [t])
    if a.per_dialect:
        meta = meta.groupby(["source", "dialect"]).head(a.per_dialect)
    if a.limit:
        meta = meta.head(a.limit)
    order = meta.sort_values("duration").index.tolist()  # similar lengths per batch -> less padding
    ds, meta = ds.select(order), meta.loc[order].reset_index(drop=True)
    asr = ASR(a.model)

    hyps, dia, t0 = [], [], time.time()
    for i in range(0, len(ds), a.batch_size):
        b = ds[i : i + a.batch_size]
        for h in asr([x["array"] for x in b["audio"]], beams=a.beams):
            hyps.append(h[0][0])
            dia.append(h[0][2])
        print(f"\r{len(hyps)}/{len(ds)}", end="", flush=True)
    secs = time.time() - t0
    print()

    df = meta.drop(columns=["refs"]).rename(columns={"text": "ref_raw"})
    df["hyp_raw"], df["pred_dialect"] = hyps, dia
    df["ref"] = df.ref_raw.map(normalize)
    df["hyp"] = df.hyp_raw.map(normalize).where(lambda s: s.str.len() > 0, "<empty>")
    df["seen"] = ~df.dialect.isin(UNSEEN)
    refs = meta.refs.map(lambda rs: [normalize(r) for r in rs if normalize(r)] or ["<empty>"])
    df = df[df.ref.str.len() > 0]
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "predictions.csv"), index=False, encoding="utf-8")

    wer, cer = score(df)
    audio_h = df.duration.sum() / 3600
    lines = [
        f"# Evaluation: `{a.model}` on {a.split} ({len(df)} clips, {audio_h:.2f} h)",
        "",
        f"- **WER {wer:.2f}%  |  CER {cer:.2f}%** (Alef/Yaa/Taa-normalised, diacritics removed)",
        f"- Decoding: beams={a.beams}, {secs / len(df):.3f} s/clip, real-time factor {secs / (audio_h * 3600):.3f}"
        f" on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        f"- Parameters: {sum(p.numel() for p in asr.model.parameters()) / 1e6:.0f}M",
        "",
        "## By dialect (unseen = never in training)",
        "",
    ]
    summary = {"model": a.model, "beams": a.beams, "wer": wer, "cer": cer, "by_dialect": {}}
    lines += [f"| source | dialect | seen | clips | WER | CER |", "|---|---|---|---|---|---|"]
    for (src, d), g in df.groupby(["source", "dialect"]):
        w, c = score(g)
        summary["by_dialect"][f"{d} ({src})"] = round(w, 2)
        lines.append(f"| {src} | {d} | {'yes' if g.seen.iloc[0] else '**no**'} | {len(g)} | {w:.2f} | {c:.2f} |")
    lines.append("")
    for name, part in (("MSA", df[df.dialect == "MSA"]), ("all dialects", df[df.dialect != "MSA"]),
                       ("seen dialects", df[df.seen & (df.dialect != "MSA")]), ("unseen dialects", df[~df.seen])):
        if len(part):
            lines.append(f"- {name}: WER {score(part)[0]:.2f}%")
    lines.append("")

    m = df.source == "mgb3"
    if m.any():  # MGB-3 has 4 human references per clip (Paper 2 reports the average)
        r4 = refs.loc[df.index[m]]
        hyp = df.hyp[m]
        per_ref = [100 * jiwer.wer([rs[k] if k < len(rs) else rs[0] for rs in r4], list(hyp)) for k in range(4)]
        best = jiwer.process_words(
            [min(rs, key=lambda r: jiwer.wer(r, h)) for rs, h in zip(r4, hyp)], list(hyp)
        )
        best_wer = 100 * (best.substitutions + best.deletions + best.insertions) / max(1, sum(len(r) for r in best.references))
        lines += [
            "## MGB-3 (Egyptian), 4 references",
            "",
            f"- WER per reference: {', '.join(f'{w:.2f}' for w in per_ref)}",
            f"- **Average over the 4 references (Paper 2's 'AV' column): {sum(per_ref) / 4:.2f}%**",
            f"- Closest-reference WER (per clip, approximates multi-reference WER): {best_wer:.2f}%",
            "",
        ]
        summary["mgb3_av_wer"] = sum(per_ref) / 4

    if df.pred_dialect.notna().any():
        seen = df[df.seen]
        acc = 100 * (seen.pred_dialect == seen.dialect).mean()
        summary["dialect_id_acc"] = acc
        lines += ["## Dialect identification (from the predicted dialect tag)", "",
                  f"- Accuracy on seen dialects: **{acc:.1f}%**", "",
                  "Confusion (rows = true, columns = predicted):", "",
                  "```", pd.crosstab(df.dialect, df.pred_dialect.fillna("none")).to_string(), "```", ""]

    lines += ["## By gender", ""] + table(df[df.gender != "unknown"], ["gender"])
    lines += ["## By gender within each source", ""] + table(df[df.gender != "unknown"], ["source", "gender"])
    lines += ["## By age (Common Voice and SADA label age differently)", ""]
    lines += table(df[df.age != "unknown"], ["source", "age"])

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
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(report)


if __name__ == "__main__":
    main()
