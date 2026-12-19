"""Fine-tune either paper's model on the prepared data.

  --model whisper : Paper 1 (Ozyilmaz et al., INTERSPEECH 2025)
                    openai/whisper-small, full fine-tuning, AdamW(0.9, 0.99),
                    lr 1e-5, 500 warm-up steps, linear decay, eval/ckpt every
                    250 steps, early stopping after 3 evals w/o val-loss gain.
  --model artst   : Paper 2 (Djanibekov et al., ACL 2025)
                    ArTST v2 (SpeechT5 encoder-decoder, raw-waveform conv
                    front end), Adam(0.9, 0.98), peak lr 6e-5, tri-stage LR
                    schedule (10% warm-up / 40% hold / 50% decay to 0.05x),
                    weight decay 0.01 -- the settings of ArTST's finetune.sh.

Both use SpecAugment-style time/feature masking (model config) and fp16.
Checkpoints go to --out (put it on Google Drive in Colab); rerunning the same
command resumes from the last checkpoint. When training ends only the best
model is kept (out/best), the intermediate checkpoints are deleted to save Drive.

Options for the papers' experiments:
  --dialect-tokens   Paper 2: prefix every transcript with a dialect tag such as
                     <Egyptian>; at test time the model predicts the tag itself
                     ("dialect inference"), giving dialect ID for free.
  --base PATH        start from another checkpoint, e.g. the MSA-only model
                     (Paper 1's "MSA pre-training, then dialect fine-tuning").
  --exclude MSA      drop dialects from training, e.g. dialect-only fine-tuning.

Usage:
    python train.py --model whisper --out runs/whisper_pooled
    python train.py --model artst   --out runs/artst_tokens --dialect-tokens
    python train.py --model whisper --base runs/whisper/best --exclude MSA --out runs/whisper_msa2dia
"""
import argparse
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on the T4
import shutil
from dataclasses import dataclass

import torch
from datasets import load_from_disk
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

BASE = {"whisper": "openai/whisper-small", "artst": "MBZUAI/artst_asr_v2"}


def load(kind: str, name: str):
    if kind == "whisper":
        proc = WhisperProcessor.from_pretrained(name, language="arabic", task="transcribe")
        model = WhisperForConditionalGeneration.from_pretrained(name)
        model.generation_config.language = "arabic"
        model.generation_config.task = "transcribe"
        model.generation_config.forced_decoder_ids = None
    else:
        proc = SpeechT5Processor.from_pretrained(name)
        model = SpeechT5ForSpeechToText.from_pretrained(name)
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    model.config.use_cache = False
    return proc, model


@dataclass
class Collator:
    """Feature extraction happens here, on the fly, so no multi-GB feature cache is written."""

    proc: object
    kind: str
    decoder_start_token_id: int
    dialect_tokens: bool = False

    def __call__(self, rows):
        fe, tok = self.proc.feature_extractor, self.proc.tokenizer
        audio = [r["audio"]["array"] for r in rows]
        if self.kind == "whisper":  # 80-bin log-Mel spectrogram, padded to 30 s
            batch = fe(audio, sampling_rate=16_000, return_tensors="pt")
        else:  # raw waveform, zero-padded (ArTST's extractor does not normalise)
            batch = fe(audio, sampling_rate=16_000, padding=True, return_attention_mask=True, return_tensors="pt")
        texts = [f"<{r['dialect']}> {r['text']}" if self.dialect_tokens else r["text"] for r in rows]
        labels = tok(texts, padding=True, return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all():  # model re-adds it when shifting
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def tri_stage(optimizer, total_steps, ratios=(0.1, 0.4, 0.5), final_scale=0.05):
    warm, hold = int(ratios[0] * total_steps), int(ratios[1] * total_steps)
    decay = max(1, total_steps - warm - hold)

    def f(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        if step < warm + hold:
            return 1.0
        return math.exp(math.log(final_scale) * min(1.0, (step - warm - hold) / decay))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=BASE, required=True)
    ap.add_argument("--base", help="override base checkpoint")
    ap.add_argument("--data", default="data_dialects")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=2000)
    # effective batch 16 for both; ArTST runs 8 x 2 because 16 raw 15 s waveforms overflow a 15 GB T4
    ap.add_argument("--batch-size", type=int, help="default: whisper 16, artst 8")
    ap.add_argument("--grad-accum", type=int, help="default: whisper 1, artst 2")
    ap.add_argument("--train-fraction", type=float, default=1.0, help="Paper 1 data-size ablation (0.2 = 20%%)")
    ap.add_argument("--eval-steps", type=int, default=250)
    ap.add_argument("--dialect-tokens", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[], help="dialects to leave out of training")
    a = ap.parse_args()

    kind = a.model
    proc, model = load(kind, a.base or BASE[kind])
    ds = load_from_disk(a.data)
    if a.exclude:
        for k in ("train", "validation"):
            ds[k] = ds[k].filter(lambda d: d not in a.exclude, input_columns="dialect")
    if a.dialect_tokens:
        tags = [f"<{d}>" for d in sorted(set(ds["train"]["dialect"]))]
        proc.tokenizer.add_tokens(tags, special_tokens=True)
        model.resize_token_embeddings(len(proc.tokenizer))
        print("dialect tokens:", tags)
    if a.train_fraction < 1:
        ds["train"] = ds["train"].shuffle(seed=42).select(range(int(len(ds["train"]) * a.train_fraction)))

    whisper = kind == "whisper"
    a.batch_size = a.batch_size or (16 if whisper else 8)
    a.grad_accum = a.grad_accum or (1 if whisper else 2)
    args = Seq2SeqTrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        max_steps=a.max_steps,
        learning_rate=1e-5 if whisper else 6e-5,
        warmup_steps=500 if whisper else 0,
        lr_scheduler_type="linear",
        adam_beta1=0.9,
        adam_beta2=0.99 if whisper else 0.98,
        weight_decay=0.0 if whisper else 0.01,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=whisper,
        eval_strategy="steps",
        eval_steps=a.eval_steps,
        save_steps=a.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    optimizers = (None, None)
    if not whisper:
        opt = torch.optim.AdamW(model.parameters(), lr=6e-5, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
        optimizers = (opt, tri_stage(opt, a.max_steps))

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=Collator(proc, kind, model.config.decoder_start_token_id, a.dialect_tokens),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        optimizers=optimizers,
    )
    has_ckpt = os.path.isdir(a.out) and any(d.startswith("checkpoint-") for d in os.listdir(a.out))
    trainer.train(resume_from_checkpoint=has_ckpt or None)
    best = os.path.join(a.out, "best")
    trainer.save_model(best)
    proc.save_pretrained(best)
    for d in os.listdir(a.out):
        if d.startswith("checkpoint-"):
            shutil.rmtree(os.path.join(a.out, d))
    print("saved", best)


if __name__ == "__main__":
    main()
