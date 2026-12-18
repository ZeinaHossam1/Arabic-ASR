"""Inference for both models: greedy or beam search, batch mode, n-best with confidence.

python transcribe.py --model runs/whisper/best --beams 5 audio1.wav audio2.mp3
"""

import argparse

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
            self.model = WhisperForConditionalGeneration.from_pretrained(name)
            self.gen = {"language": "arabic", "task": "transcribe"}
            self.chunk_s = 30
        else:
            self.proc = SpeechT5Processor.from_pretrained(name)
            self.model = SpeechT5ForSpeechToText.from_pretrained(name)
            self.gen = {"max_length": 250}
            self.chunk_s = 15
        self.model.to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, audios: list, beams: int = 1, n_best: int = 1):
        """audios: list of 16 kHz float arrays. Returns, per audio, a list of (text, confidence)."""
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
        res = list(zip([t.strip() for t in texts], conf))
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
        return [(text, sum(h[0][1] for h in hyps) / len(hyps))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--n-best", type=int, default=1)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    asr = ASR(a.model)
    for f in a.files:
        for text, c in asr.file(f, a.beams, a.n_best):
            print(f"{f}\t{c:.3f}\t{text}")
