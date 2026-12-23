"""Inference for both models: greedy or beam search, batch mode, n-best with confidence.

python transcribe.py --model runs/whisper/best --beams 5 audio1.wav audio2.mp3
"""

import argparse
import re

import librosa
import torch
from transformers import (
    AutoConfig,
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

SR = 16_000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ASR:
    def __init__(self, name: str):
        self.kind = (
            "whisper"
            if AutoConfig.from_pretrained(name).model_type == "whisper"
            else "artst"
        )
        if self.kind == "whisper":
            self.proc = WhisperProcessor.from_pretrained(name)
            self.model = WhisperForConditionalGeneration.from_pretrained(name, low_cpu_mem_usage=True)
            self.gen = {"language": "arabic", "task": "transcribe"}
            self.chunk_s = 30
            self.tokens_per_s = 10  # Arabic BPE tokens; real speech is ~3-6/s
        else:
            self.proc = SpeechT5Processor.from_pretrained(name)
            self.model = SpeechT5ForSpeechToText.from_pretrained(name, low_cpu_mem_usage=True)
            self.gen = {}
            self.chunk_s = 15
            self.tokens_per_s = 25  # characters; real speech is ~12-15/s
        self.model.to(DEVICE).eval()
        # dialect tags added by train.py --dialect-tokens, e.g. "<Egyptian>"
        self.tags = [t for t in self.proc.tokenizer.get_added_vocab() if re.fullmatch(r"<[A-Z][A-Za-z]*>", t)]

    @torch.no_grad()
    def __call__(self, audios: list, beams: int = 1, n_best: int = 1):
        """audios: list of 16 kHz float arrays.
        Returns, per audio, a list of n-best (text, confidence, dialect or None)."""
        if self.kind == "artst" and len(audios) > 1:
            # ArTST's conv front end uses GroupNorm over time (feat_extract_norm="group"), so zero
            # padding changes the output of the other clips in a batch: decode one clip at a time.
            return [h for a in audios for h in self([a], beams, n_best)]
        fe = self.proc.feature_extractor
        if self.kind == "whisper":
            inputs = fe(audios, sampling_rate=SR, return_tensors="pt")
        else:
            inputs = fe(
                audios,
                sampling_rate=SR,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
        n_best = min(n_best, beams)
        # Cap output length by audio length: stops runaway repetition ("خمسة ونصف ونصف ونصف ...")
        # that otherwise dominates WER on short clips. Generous: ~2x the fastest real speech rate.
        longest = max(len(a) for a in audios) / SR
        limit = int(longest * self.tokens_per_s) + 10
        self.gen["max_new_tokens" if self.kind == "whisper" else "max_length"] = min(limit, 200 if self.kind == "whisper" else 250)
        out = self.model.generate(
            **inputs.to(DEVICE),
            num_beams=beams,
            num_return_sequences=n_best,
            output_scores=True,
            return_dict_in_generate=True,
            **self.gen,
        )
        texts = self.proc.batch_decode(out.sequences, skip_special_tokens=True)
        if beams > 1:  # length-normalised sequence log-prob -> per-token probability
            conf = out.sequences_scores.exp().tolist()
        else:
            logp = self.model.compute_transition_scores(
                out.sequences, out.scores, normalize_logits=True
            )
            mask = (
                out.sequences[:, -logp.shape[1] :]
                != self.model.generation_config.pad_token_id
            )
            conf = ((logp * mask).sum(1) / mask.sum(1).clamp(min=1)).exp().tolist()
        dialects = [None] * len(texts)
        if self.tags:
            raw = self.proc.batch_decode(out.sequences, skip_special_tokens=False)
            pat = re.compile("|".join(map(re.escape, self.tags)))
            dialects = [m.group(0)[1:-1] if (m := pat.search(r)) else None for r in raw]
        res = list(zip([t.strip() for t in texts], conf, dialects))
        return [res[i * n_best : (i + 1) * n_best] for i in range(len(audios))]

    def file(self, path: str, beams: int = 5, n_best: int = 1):
        """Transcribe a file of any length by cutting it into model-sized chunks."""
        audio, _ = librosa.load(path, sr=SR)
        step = self.chunk_s * SR
        chunks = [audio[i : i + step] for i in range(0, len(audio), step)] or [audio]
        hyps = self(chunks, beams=beams, n_best=n_best)
        if len(chunks) == 1:
            return hyps[0]
        text = " ".join(h[0][0] for h in hyps)
        return [(text, sum(h[0][1] for h in hyps) / len(hyps), hyps[0][0][2])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--n-best", type=int, default=1)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    asr = ASR(a.model)
    for f in a.files:
        for text, c, dialect in asr.file(f, a.beams, a.n_best):
            print(f"{f}\t{c:.3f}\t{dialect or ''}\t{text}")
