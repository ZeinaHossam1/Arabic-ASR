# Arabic ASR – Phase 2: Implementation

We implement the two Arabic ASR approaches analysed in Phase 1 on **one shared pipeline and one shared test set**, so they can be compared fairly:

| | Paper 1 – Özyilmaz et al., INTERSPEECH 2025 | Paper 2 – Djanibekov et al., ACL 2025 |
|---|---|---|
| Model | `openai/whisper-small` (244M), full fine-tuning | ArTST v2 (`MBZUAI/artst_asr_v2`, SpeechT5, ~150M) |
| Input | 80-bin log-Mel spectrogram | raw 16 kHz waveform → conv front end |
| Optimiser | AdamW β=(0.9, 0.99), lr 1e-5 | Adam β=(0.9, 0.98), lr 6e-5, wd 0.01 |
| LR schedule | 500 warm-up steps, linear decay | tri-stage 10/40/50 %, final 0.05× |
| Stopping | eval every 250 steps, early stop (patience 3, val loss) | same |
| Loss | token cross-entropy | token cross-entropy |

What we add on top of both papers: Arabic orthographic normalisation before scoring (Paper 1 had none), **speaker-disjoint** splits (Paper 1 risked leakage), SpecAugment, beam search with n-best + confidence, and a **gender/age bias breakdown** (none of the three Phase 1 papers did one).

## Files

| File | Brief requirement it covers |
|---|---|
| `normalize.py` | Text preprocessing, diacritics handling |
| `data.py` | Audio loading + 16 kHz resampling, dataset build, speaker-disjoint split |
| `train.py` | Model architecture (both papers), training loop, validation, checkpointing, LR scheduling, augmentation |
| `transcribe.py` | Inference: batch/file transcription, greedy + beam search, n-best + confidence |
| `evaluate.py` | WER/CER, per-gender/age breakdown, error analysis, speed (RTF), parameter count |
| `app.py` | Gradio demo: upload or record, model selection, alternatives with confidence |
| `colab.ipynb` | Runs everything on a free Colab T4, saving to Google Drive |

## Dataset

Common Voice Arabic (MSA, read speech, crowd-sourced, with gender/age metadata). Mozilla removed Common Voice from the Hugging Face Hub, so `data.py` reads the copy Paper 1's authors published (`otozz/MSA_train_set`, `otozz/MSA_test_set`) and fetches only the audio/text/metadata columns.
Default: **12 h** train+validation (validation = held-out speakers) and 3,000 clips from the official, speaker-disjoint test set (only ~35% of Common Voice clips have gender/age labels, so the bias table uses that subset). The brief's minimum is 10 h.

## Run it (Colab)

Open `colab.ipynb` in Colab → Runtime → T4 GPU → run the cells top to bottom. Everything is saved to Drive, so a disconnect only costs the current cell: rerunning the cell resumes training.

Locally (needs a CUDA GPU for training):

```bash
pip install torch torchaudio && pip install -r requirements.txt
python data.py --out data --train-hours 12
python train.py --model whisper --data data --out runs/whisper
python train.py --model artst   --data data --out runs/artst
python evaluate.py --model runs/whisper/best --data data --out results/whisper_ft
python app.py --models runs/whisper/best runs/artst/best
```

## Time and compute needed (free Colab T4, rough estimates)

| Step | Who | Time |
|---|---|---|
| Data prep (`data.py`) | each account once (or share the Drive folder) | 15–25 min |
| Zero-shot baselines | either | ~10 min per model |
| Whisper fine-tune, 2,000 steps | teammate A | 1.5–2.5 h |
| ArTST fine-tune, 2,000 steps | teammate B (second Colab account, in parallel) | 1–1.5 h |
| Evaluation after training | each | ~10–15 min per model |
| Demo (`app.py --share`) + record demo video | teammate C | 30 min |
| Slides | teammate C, while training runs | 3–4 h |

If Colab's free GPU quota runs out, lower `--max-steps` (e.g. 1000) or `--train-hours`, and report what you used.

## Limitations (to state honestly)

- MSA read speech only. Paper 1's dialect sets on the Hub contain only precomputed Whisper features, not audio, so they can't be used with ArTST.
- ArTST is fine-tuned from the released ASR checkpoint (`artst_asr_v2`), not from the self-supervised pre-trained model. That model is only released in fairseq format, and its pre-training cost ~1,350–2,000 A100-hours.
- Tri-stage LR, CE loss only; ArTST's original fairseq recipe also adds an auxiliary CTC loss (weight 0.75), which the HF model class does not provide.
- No external language model.
- ArTST checkpoints are licensed CC-BY-NC-4.0.

## References

[1] Ö. T. Özyilmaz, M. Coler, M. Valdenegro-Toro, "Overcoming data scarcity in multi-dialectal Arabic ASR via Whisper fine-tuning," Interspeech 2025.
[2] A. Djanibekov et al., "Dialectal coverage and generalization in Arabic speech recognition," ACL 2025.
[3] R. Ardila et al., "Common Voice: A massively-multilingual speech corpus," LREC 2020.
[4] A. Radford et al., "Robust speech recognition via large-scale weak supervision," ICML 2023.
[5] H. O. Toyin et al., "ArTST: Arabic text and speech transformer," ArabicNLP 2023.
