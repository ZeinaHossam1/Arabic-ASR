"""Public Arabic ASR demo (Streamlit). Reuses the ASR class in transcribe.py."""
import gc
import tempfile
import threading

import librosa
import soundfile as sf
import streamlit as st

from transcribe import ASR, SR

MODELS = {
    "ArTST (pooled)": ("ZeinaHossam27/arabic-asr-artst-pooled", "53.29"),
    "Whisper small (MSA → dialects)": ("ZeinaHossam27/arabic-asr-whisper-msa2dia", "55.54"),
}
MAX_SECONDS = 60

st.set_page_config(page_title="Arabic Speech Recognition", page_icon="🎙️")
st.markdown(
    "<style>textarea{direction:rtl;text-align:right;font-size:1.3rem!important}</style>",
    unsafe_allow_html=True,
)


@st.cache_resource
def holder():
    """One model in memory, shared by all visitors."""
    return {"name": None, "asr": None, "lock": threading.Lock()}


def transcribe(model_id, path, beams, n_best):
    h = holder()
    with h["lock"]:
        if h["name"] != model_id:
            h["name"], h["asr"] = None, None
            gc.collect()  # free the old model before loading the next one
            h["asr"] = ASR(model_id)
            h["name"] = model_id
        return h["asr"].file(path, beams=beams, n_best=n_best)


st.title("🎙️ Arabic Speech Recognition")
st.write("Record or upload Arabic speech, pick a model, and get the text. · سجّل أو ارفع مقطعًا صوتيًا بالعربية")

label = st.radio("Model", list(MODELS), horizontal=True)
model_id, wer = MODELS[label]
st.caption(f"Word error rate on our dialect test set: {wer}% (lower is better).")

record_tab, upload_tab = st.tabs(["Record", "Upload"])
with record_tab:
    recorded = st.audio_input("Record from your microphone")
with upload_tab:
    uploaded = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "ogg", "flac"])
    if uploaded:
        st.audio(uploaded)
audio = uploaded or recorded
if uploaded and recorded:
    st.info("Using the uploaded file. Remove it to use your recording.")

with st.expander("Advanced settings"):
    beams = st.slider("Beam size (higher is slower)", 1, 5, 3)
    n_best = st.slider("Alternatives", 1, 3, 3)

if st.button("Transcribe", type="primary", disabled=audio is None, use_container_width=True):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = f"{tmp}/input.{audio.name.rsplit('.', 1)[-1]}"
            with open(src, "wb") as f:
                f.write(audio.getvalue())
            wave, _ = librosa.load(src, sr=SR, duration=MAX_SECONDS + 1)
            if len(wave) < SR // 4:
                st.warning("The recording is too short.")
                st.stop()
            if len(wave) > MAX_SECONDS * SR:
                st.warning(f"Only the first {MAX_SECONDS} seconds are transcribed.")
            wav = f"{tmp}/clip.wav"
            sf.write(wav, wave[: MAX_SECONDS * SR], SR)
            with st.spinner("Transcribing… the first run can take a few minutes."):
                hyps = transcribe(model_id, wav, beams, min(n_best, beams))
    except Exception as e:
        st.error("Transcription failed. Please try another clip.")
        st.exception(e)
    else:
        text, confidence, dialect = hyps[0]
        st.text_area("Transcription", text, height=150)
        st.metric("Confidence", f"{confidence:.0%}")
        if dialect:
            st.write(f"Predicted dialect: **{dialect}**")
        if len(hyps) > 1:
            st.subheader("Alternatives")
            st.dataframe(
                [{"Text": t, "Confidence": f"{c:.0%}"} for t, c, _ in hyps[1:]],
                use_container_width=True,
                hide_index=True,
            )

st.divider()
st.caption(
    "Research and course demo, non-commercial use only. Built on ArTST (MBZUAI, CC-BY-NC-4.0) and "
    "OpenAI Whisper; trained with Common Voice, Casablanca (CC-BY-NC-ND-4.0), SADA (CC-BY-NC-SA-4.0) "
    "and MGB-3. Audio is processed on the server to produce the text."
)
