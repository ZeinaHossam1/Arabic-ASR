"""Gradio demo: upload or record Arabic speech, pick a model, see transcription, n-best
and (for models trained with --dialect-tokens) the predicted dialect.

    python app.py --models runs/whisper/best runs/artst/best --share
"""
import argparse
import functools

import gradio as gr

from transcribe import ASR

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["openai/whisper-small", "MBZUAI/artst_asr_v2"])
ap.add_argument("--share", action="store_true", help="public link (needed in Colab)")
a = ap.parse_args()


@functools.cache
def get(name):
    return ASR(name)


def run(path, model, beams, n_best):
    if not path:
        return "", "", []
    hyps = get(model).file(path, beams=int(beams), n_best=int(n_best))
    dialect = hyps[0][2] or "(this model does not predict dialect)"
    return hyps[0][0], dialect, [[i + 1, t, round(c, 3)] for i, (t, c, _) in enumerate(hyps)]


demo = gr.Interface(
    fn=run,
    inputs=[
        gr.Audio(sources=["upload", "microphone"], type="filepath", label="Arabic speech"),
        gr.Dropdown(a.models, value=a.models[0], label="Model"),
        gr.Slider(1, 10, value=5, step=1, label="Beam size (1 = greedy)"),
        gr.Slider(1, 5, value=3, step=1, label="Alternatives (n-best)"),
    ],
    outputs=[
        gr.Textbox(label="Transcription", rtl=True),
        gr.Textbox(label="Predicted dialect"),
        gr.Dataframe(headers=["rank", "hypothesis", "confidence"], label="Alternative hypotheses"),
    ],
    title="Arabic ASR: Whisper fine-tuning (Paper 1) vs ArTST (Paper 2)",
)

if __name__ == "__main__":
    demo.launch(share=a.share)
