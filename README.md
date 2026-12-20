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
| 3 | Dialect-ID tokens (`<Egyptian> ...`), model infers the dialect | Paper 2 | `artst_tokens` |
| 4 | Unseen dialects: Mauritanian and Yemeni are never trained on | Paper 2 | every evaluation |
| 5 | MGB-3 with 4 references, comparable to Paper 2's table (ArTST v2 33.2, fine-tuned Whisper 39.0 avg WER) | Paper 2 | every evaluation |
| 6 | Bias: WER by dialect, gender and age | ours | every evaluation |
| 7 | Greedy vs beam search | ours | `*_beam5` |

MSA-only runs (Common Voice): `whisper_zeroshot`, `artst_zeroshot`, `whisper_ft`, `whisper_20` (20% of the data), `artst_ft`.

## Files

| File | Brief requirement it covers |
|---|---|
| `normalize.py` | Text preprocessing, diacritics handling |
| `data.py` | Audio loading + 16 kHz resampling, 4 corpora merged into one format, speaker/recording-disjoint splits |
| `train.py` | Model architecture (both papers), training loop, validation, checkpointing, LR scheduling, augmentation, dialect tokens |
| `transcribe.py` | Inference: batch/file transcription, greedy + beam search, n-best + confidence, predicted dialect |
| `evaluate.py` | WER/CER per dialect (seen/unseen), MGB-3 multi-reference, dialect-ID accuracy, gender/age breakdown, error analysis, speed, size |
| `app.py` | Gradio demo: upload or record, model selection, alternatives with confidence, predicted dialect |
| `msa.ipynb` | MSA-only runs (both models, zero-shot, 20% data, beam search) |
| `dialects.ipynb` | Dialect experiments (table above); `whisper_msa2dia` starts from `msa/runs/whisper/best` |
| `results.ipynb` | All tables, charts and error analysis, from the downloaded results (CPU, under a minute) |
| `figures/` | Charts used below and in the slides |

## Data

| Source | Variety | Train | Test | Labels |
|---|---|---|---|---|
| Common Voice Arabic (`otozz/MSA_*_set`) | MSA, read speech | 10 h | 3,000 clips | gender, age |
| Casablanca (`UBC-NLP/Casablanca`) | Algerian, Egyptian, Jordanian, Moroccan, Palestinian, Emirati (+ Mauritanian, Yemeni test-only) | its validation split, ~6 h | its test split, 500 clips/dialect | gender |
| SADA (`MohamedRashad/SADA22`) | Saudi: Najdi, Hijazi, Khaliji | 5 h | 1,500 clips | gender, age |
| MGB-3 (`ArabicSpeech/MGB-3`) | Egyptian | all, ~4.5 h | all 2,467 clips, 4 references | – |

About 25 h of training audio in total. `data.py` range-reads only the needed parquet columns and random row groups (SADA alone is 48 GB on the Hub), re-encodes everything to 16 kHz FLAC, drops clips longer than 15 s, and never puts the same speaker (Common Voice) or recording/show (Casablanca, MGB-3) in both training and validation. Common Voice was removed from the Hub by Mozilla, so we use the copy Paper 1's authors published.

## Run it

```bash
pip install torch torchaudio && pip install -r requirements.txt
```

Run `msa.ipynb`, then `dialects.ipynb` (needs a CUDA GPU; we used a Kaggle T4). Models go to `msa/runs`, `dialects/runs` and results to `msa/results`, `dialects/results` (git-ignored). `results.ipynb` builds every table and chart below from those results on CPU.

Demo: `python app.py --models dialects/runs/artst_tokens/best dialects/runs/whisper_msa2dia/best`

Rough time on a Kaggle T4: data ~45 min, ArTST 4,000 steps ~80 min, Whisper 4,000 steps ~3 h, ArTST evaluation ~20 min (one clip at a time).

## Results

All WER/CER in %, after normalisation. Full tables and the error analysis are in `results.ipynb`.

### MSA (Common Voice, 3,000 test clips)

| Model | WER | CER |
|---|---|---|
| Whisper zero-shot | 38.92 | 13.81 |
| Whisper fine-tuned | 22.30 | 6.80 |
| Whisper fine-tuned, 20% of the data | 27.51 | 8.62 |
| Whisper fine-tuned, beam 5* | 20.28 | 6.09 |
| ArTST zero-shot | 32.83 | 19.01 |
| ArTST fine-tuned | **16.47** | **5.38** |
| ArTST fine-tuned, beam 5* | **14.55** | **4.74** |

\* first 500 clips.

### Dialects (3,869 test clips, up to 300 per dialect)

| Run | WER all | CER all | MSA | seen dialects | unseen dialects | MGB-3 AV | dialect ID |
|---|---|---|---|---|---|---|---|
| Whisper zero-shot | 73.96 | 37.06 | 33.71 | 74.10 | 82.76 | 58.68 | – |
| ArTST zero-shot | 81.49 | 49.76 | 25.89 | 81.52 | 94.43 | 42.50 | – |
| `artst_pooled` | **53.29** | 22.67 | 12.37 | 50.75 | **75.65** | 30.11 | – |
| `artst_tokens` | 53.31 | 22.38 | **11.97** | **50.64** | 76.44 | **29.49** | 47.6 |
| `whisper_pooled` | 55.98 | 22.82 | 18.39 | 53.68 | 76.39 | 37.81 | – |
| `whisper_dia` | 56.14 | 22.77 | 48.16 | 52.32 | 77.18 | 37.87 | – |
| `whisper_msa2dia` | 55.54 | **22.32** | 39.20 | 52.06 | 76.84 | 36.69 | – |

Unseen = Mauritanian and Yemeni (never trained on). MGB-3 AV = WER averaged over its 4 references (Paper 2's metric). `whisper_dia` and `whisper_msa2dia` were trained without MSA.

![WER per dialect](figures/per_dialect.png)

### Findings

- **ArTST beats Whisper** on MSA (16.5 vs 22.3) and on dialects (53.3 vs 55.5–56.1), with 155M vs 242M parameters.
- **Fine-tuning helps a lot**: about −16 WER on MSA, −18 to −28 on dialects.
- **Dialect tags (Paper 2)** make no difference overall (53.31 vs 53.29). Per dialect they help Jordanian, Emirati, Algerian and MGB-3 by 1–2 points and hurt Hijazi, Khaliji and Palestinian by about as much. Dialect ID is >90% for MSA, Egyptian, Moroccan and Najdi, but Gulf dialects are almost all labelled Najdi.
- **MSA first (Paper 1)** helps Whisper slightly on dialects (52.06 vs 52.32 seen, 36.7 vs 37.9 MGB-3) and limits forgetting MSA (39.2 vs 48.2). Training without MSA makes Whisper worse on MSA than zero-shot (33.7).
- **Unseen dialects stay hard**: ~76% WER vs ~51% for seen dialects.
- **MGB-3** vs Paper 2's table (ArTST v2 33.2, fine-tuned Whisper 39.0): ours 29.5 and 36.7, with different training data.
- **Beam 5** lowers WER by 0.6–2.6 points on the same clips; Whisper gains more than ArTST.
- **Errors**: short clips (<2 s) are hardest (71% WER); the most common errors are inserted or dropped short words (و, ما, يا, لا).
- **Gender**: women's speech is recognised slightly better (56.3 vs 58.1 WER, `artst_tokens`).

## Limitations (to state honestly)

- We reproduce each paper's method (model + training recipe), not its exact data; both models get the same ~25 h.
- Casablanca has no training split, so we train on its validation split; dialect labels are country-level (coarse).
- MGB-3 "multi-reference" is approximated by per-clip closest reference; the 4-reference average matches Paper 2's AV column.
- ArTST is fine-tuned from the released ASR checkpoint (`artst_asr_v2`, already trained on MGB2), not from the self-supervised pre-trained model, which is only released in fairseq format.
- ArTST's original recipe adds an auxiliary CTC loss (weight 0.75); the Hugging Face model class does not provide it, so we use cross-entropy only.
- No external language model. Clips longer than 15 s are dropped.
- MSA runs train for up to 2,000 steps, dialect runs up to 4,000 (free Kaggle GPU quota). Beam search was evaluated on a subset (500 MSA clips, 100 per dialect).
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
