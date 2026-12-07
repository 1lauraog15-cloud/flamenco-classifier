import os
import tempfile

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from flamenco import extract_features

_HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(_HERE, "flamenco_classifier_v3.joblib")
CONFIDENCE_THRESHOLD = 0.4

PALO_LABELS = {
    "soleares":  "Soleares",
    "seguiriyas": "Seguiriyas",
    "bulerias":  "Bulerías",
    "alegrias":  "Alegrías",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Flamenco Palo Classifier")
st.markdown(
    "Classifies a flamenco audio recording into one of four palos: "
    "**soleares**, **seguiriyas**, **bulerías**, or **alegrías**. "
    "A Random Forest over 47 audio features (chroma relative to the tonic, F0, "
    "MFCCs, tempo and beat-position features), trained on 40 recordings of the "
    "[cante100](https://zenodo.org/record/1322542) dataset. Research prototype: "
    "most of its accuracy comes from the tempo estimate, which is measured at a "
    "different metrical level for different palos."
)

st.divider()

uploaded = st.file_uploader("Upload an MP3 or WAV file", type=["mp3", "wav"])

if uploaded is not None:
    suffix = ".mp3" if uploaded.name.lower().endswith(".mp3") else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        model_data = load_model()
        pipeline = model_data["pipeline"]
        feature_cols = model_data["feature_cols"]
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        os.unlink(tmp_path)
        st.stop()

    with st.spinner("Extracting audio features (20-40 seconds)..."):
        try:
            feats = extract_features(tmp_path)
        except Exception as exc:
            st.error(f"Feature extraction failed: {exc}")
            os.unlink(tmp_path)
            st.stop()

    os.unlink(tmp_path)

    X = pd.DataFrame([feats])[feature_cols]
    missing = [c for c in feature_cols if pd.isna(X[c].iloc[0])]
    if missing:
        # e.g. no voiced frames for pyin; the model was trained without missing values.
        st.error("Some features could not be computed for this recording "
                 f"({', '.join(missing)}), so no prediction is made.")
        st.stop()

    try:
        proba = pipeline.predict_proba(X)[0]
        classes = pipeline.classes_
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    max_idx = int(np.argmax(proba))
    predicted = classes[max_idx]
    confidence = float(proba[max_idx])

    st.divider()

    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(
            f"**Uncertain prediction** (max confidence: {confidence:.0%}). "
            "The recording may not belong to any of the four target palos, "
            "or the audio quality may be too low for reliable classification."
        )

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader(f"Predicted palo: **{PALO_LABELS.get(predicted, predicted)}**")
    with col2:
        st.metric("Confidence", f"{confidence:.0%}")

    st.markdown("#### Probability by palo")

    sorted_pairs = sorted(zip(classes, proba), key=lambda x: -x[1])
    for cls, prob in sorted_pairs:
        label = PALO_LABELS.get(cls, cls)
        st.markdown(f"**{label}**")
        st.progress(float(prob), text=f"{prob:.0%}")
