# Arabic ASR

We implement the two Arabic ASR approaches analysed in Phase 1 on **one shared pipeline and one shared test set**, so they can be compared fairly:

| | Paper 1 – Özyilmaz et al., INTERSPEECH 2025 | Paper 2 – Djanibekov et al., ACL 2025 |
|---|---|---|
| Model | `openai/whisper-small` (244M), full fine-tuning | ArTST v2 (`MBZUAI/artst_asr_v2`, SpeechT5, ~150M) |
| Input | 80-bin log-Mel spectrogram | raw 16 kHz waveform → conv front end |
| Optimiser | AdamW β=(0.9, 0.99), lr 1e-5 | Adam β=(0.9, 0.98), lr 6e-5, wd 0.01 |
| LR schedule | 500 warm-up steps, linear decay | tri-stage 10/40/50 %, final 0.05× |
| Stopping | eval every 250 steps, early stop (patience 3, val loss) | same |
| Loss | token cross-entropy | token cross-entropy |

What we add on top of both papers: Arabic orthographic normalisation before scoring (Paper 1 had none), **speaker/recording-disjoint** splits (Paper 1 risked leakage), SpecAugment, beam search with n-best + confidence, and a **gender/age bias breakdown** (none of the three Phase 1 papers did one).

## Experiments

| # | Experiment | From | Runs |
|---|---|---|---|
| 0 | Zero-shot on every dialect | both | `whisper_zeroshot`, `artst_zeroshot` |
| 1 | One pooled model, MSA + all dialects | Paper 1 (pooled), Paper 2 (joint) | `whisper_pooled`, `artst_pooled` |
| 2 | MSA fine-tuning first, then dialects vs dialects only | Paper 1, RQ2 | `whisper_msa2dia`, `whisper_dia` |
| 3 | Dialect-ID tokens (`<Egyptian> ...`), model infers the dialect | Paper 2 | `artst_tokens` (optionally `whisper_tokens`) |
| 4 | Unseen dialects: Mauritanian and Yemeni are never trained on | Paper 2 | every evaluation |
| 5 | MGB-3 with 4 references, comparable to Paper 2's table (ArTST v2 33.2, fine-tuned Whisper 39.0 avg WER) | Paper 2 | every evaluation |
| 6 | Bias: WER by dialect, gender and age | ours | every evaluation |
| 7 | Greedy vs beam search | ours | `*_beam5` |

## Files

| File | Brief requirement it covers |
|---|---|
| `normalize.py` | Text preprocessing, diacritics handling |
| `data.py` | Audio loading + 16 kHz resampling, 4 corpora merged into one format, speaker/recording-disjoint splits |
| `train.py` | Model architecture (both papers), training loop, validation, checkpointing, LR scheduling, augmentation, dialect tokens |
| `transcribe.py` | Inference: batch/file transcription, greedy + beam search, n-best + confidence, predicted dialect |
| `evaluate.py` | WER/CER per dialect (seen/unseen), MGB-3 multi-reference, dialect-ID accuracy, gender/age breakdown, error analysis, speed, size |
| `app.py` | Gradio demo: upload or record, model selection, alternatives with confidence, predicted dialect |
| `colab.ipynb` | First run: MSA only (Common Voice), both models, on a free Colab T4 |
| `dialects.ipynb` | Dialect experiments (table above); needs `runs/whisper/best` from `colab.ipynb` for experiment 2 |

## Data

| Source | Variety | Train | Test | Labels |
|---|---|---|---|---|
| Common Voice Arabic (`otozz/MSA_*_set`) | MSA, read speech | 10 h | 3,000 clips | gender, age |
| Casablanca (`UBC-NLP/Casablanca`) | Algerian, Egyptian, Jordanian, Moroccan, Palestinian, Emirati (+ Mauritanian, Yemeni test-only) | its validation split, ~6 h | its test split, 500 clips/dialect | gender |
| SADA (`MohamedRashad/SADA22`) | Saudi: Najdi, Hijazi, Khaliji | 5 h | 1,500 clips | gender, age |
| MGB-3 (`ArabicSpeech/MGB-3`) | Egyptian | all, ~4.5 h | all 2,467 clips, 4 references | – |

About 25 h of training audio in total. `data.py` range-reads only the needed parquet columns and random row groups (SADA alone is 48 GB on the Hub), re-encodes everything to 16 kHz FLAC, drops clips longer than 15 s, and never puts the same speaker (Common Voice) or recording/show (Casablanca, MGB-3) in both training and validation. Common Voice was removed from the Hub by Mozilla, so we use the copy Paper 1's authors published.

## Run it (Colab)

Open `colab.ipynb` (MSA run), then `dialects.ipynb` (dialect experiments) in Colab → Runtime → T4 GPU → run the cells top to bottom. Everything is saved to Drive, so a disconnect only costs the current cell: rerunning the cell resumes training. After training, only `runs/<name>/best` is kept.

Locally (needs a CUDA GPU for training):

```bash
pip install torch torchaudio && pip install -r requirements.txt
python data.py --out data_dialects
python train.py --model whisper --out runs/whisper_pooled
python train.py --model artst --dialect-tokens --out runs/artst_tokens
python evaluate.py --model runs/whisper_pooled/best --out results/whisper_pooled
python app.py --models runs/whisper_pooled/best runs/artst_tokens/best
```

## Time and compute (free Colab T4, rough estimates)

| Step | Time |
|---|---|
| Data prep (once per Drive) | 30–60 min |
| Zero-shot evaluation | 20–30 min per model (~11k test clips) |
| Whisper fine-tune, up to 4,000 steps | 3–5 h |
| ArTST fine-tune, up to 4,000 steps | 2–3 h |
| Evaluation after training | 20–30 min per model |

Spread the training runs over several Colab accounts. If the free GPU quota runs out, lower `--max-steps` and report what you used.

## Limitations (to state honestly)

- We reproduce each paper's method (model + training recipe), not its exact data; both models get the same ~25 h.
- Casablanca has no training split, so we train on its validation split; dialect labels are country-level (coarse).
- MGB-3 "multi-reference" is approximated by per-clip closest reference; the 4-reference average matches Paper 2's AV column.
- ArTST is fine-tuned from the released ASR checkpoint (`artst_asr_v2`, already trained on MGB2), not from the self-supervised pre-trained model, which is only released in fairseq format.
- ArTST's original recipe adds an auxiliary CTC loss (weight 0.75); the Hugging Face model class does not provide it, so we use cross-entropy only.
- No external language model. Clips longer than 15 s are dropped.
- Licences: ArTST CC-BY-NC-4.0, Casablanca CC-BY-NC-ND-4.0, SADA CC-BY-NC-SA-4.0 – research/course use only.

## References

[1] Ö. T. Özyilmaz, M. Coler, M. Valdenegro-Toro, "Overcoming data scarcity in multi-dialectal Arabic ASR via Whisper fine-tuning," Interspeech 2025.
[2] A. Djanibekov et al., "Dialectal coverage and generalization in Arabic speech recognition," ACL 2025.
[3] R. Ardila et al., "Common Voice: A massively-multilingual speech corpus," LREC 2020.
[4] A. Radford et al., "Robust speech recognition via large-scale weak supervision," ICML 2023.
[5] H. O. Toyin et al., "ArTST: Arabic text and speech transformer," ArabicNLP 2023.
[6] B. Talafha et al., "Casablanca: Data and models for multidialectal Arabic speech recognition," EMNLP 2024.
[7] S. Alharbi et al., "SADA: Saudi audio dataset for Arabic," ICASSP 2024.
[8] A. Ali, S. Vogel, S. Renals, "Speech recognition challenge in the wild: Arabic MGB-3," ASRU 2017.
