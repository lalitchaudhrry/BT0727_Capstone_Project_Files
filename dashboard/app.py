# ===================== PATH FIX (VERY IMPORTANT) =====================
import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

# ===================== IMPORTS =====================
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import cv2
import numpy as np

from scripts.live_features import (
    extract_video_features,
    extract_audio_features
)

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="ML-Only Online Exam Proctoring",
    layout="wide"
)

# ===================== CUSTOM CSS =====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

body {
    background: radial-gradient(circle at top, #1c1f2b, #0e1117);
    color: #eaeaea;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #121826, #0b0f19);
}

.glass {
    background: rgba(255,255,255,0.06);
    border-radius: 18px;
    padding: 25px;
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(14px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.4);
    animation: fadeIn 0.8s ease-in-out;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

.metric {
    background: linear-gradient(145deg, #1b2033, #11162a);
    border-radius: 18px;
    padding: 22px;
    text-align: center;
    transition: all 0.3s ease;
}

.metric:hover {
    transform: translateY(-6px);
    box-shadow: 0 12px 35px rgba(108,119,255,0.35);
}

.metric h1 {
    font-size: 30px;
    margin: 0;
}

.metric p {
    margin: 0;
    color: #aaa;
}

.chart-card {
    background: rgba(255,255,255,0.05);
    border-radius: 20px;
    padding: 30px;
    margin-top: 20px;
    animation: fadeIn 1s ease-in-out;
}
</style>
""", unsafe_allow_html=True)

# ===================== LOAD EVALUATION DATA =====================
video = pd.read_csv("evaluation/video_frame_results.csv")
audio = pd.read_csv("evaluation/audio_chunk_results.csv")

# ===================== SIDEBAR =====================
st.sidebar.markdown("## Navigation")

page = st.sidebar.radio(
    "",
    [
        "Overview",
        "Accuracy Comparison",
        "F1-Score Comparison",
        "Efficiency Analysis",
        "Live Prediction"
    ]
)

models = ["All Models"] + list(video["Model"].unique())
selected_model = st.sidebar.selectbox("Select Model", models)

def filter_df(df):
    if selected_model == "All Models":
        return df
    return df[df["Model"] == selected_model]

video_f = filter_df(video)
audio_f = filter_df(audio)

# ===================== OVERVIEW =====================
if page == "Overview":
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("##  ML-Only Online Exam Proctoring")
    st.markdown("**Capstone Project:** Comparative Study of Classical ML Models")
    st.markdown("**Models:** Logistic Regression, KNN, SVM, Random Forest")
    st.markdown("**Modalities:** Video (Frames) vs Audio (Chunks)")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("###")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown('<div class="metric"><p>Video Models</p><h1>4</h1></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric"><p>Audio Models</p><h1>4</h1></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(
            f'<div class="metric"><p>Avg Accuracy</p><h1>{video_f["Accuracy"].mean()*100:.1f}%</h1></div>',
            unsafe_allow_html=True
        )
    with c4:
        st.markdown(
            f'<div class="metric"><p>Inference Latency</p><h1>{video_f["Time(s)"].mean():.2f}s</h1></div>',
            unsafe_allow_html=True
        )

# ===================== ACCURACY =====================
elif page == "Accuracy Comparison":
    st.markdown('<div class="glass"><h3>Accuracy Comparison</h3></div>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(video_f["Model"], video_f["Accuracy"], label="Video", color="#6C77FF")
    ax.bar(audio_f["Model"], audio_f["Accuracy"], label="Audio", color="#FF9F43", alpha=0.85)
    ax.set_ylabel("Accuracy")
    ax.legend()
    plt.xticks(rotation=15)

    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# ===================== F1 SCORE =====================
elif page == "F1-Score Comparison":
    st.markdown('<div class="glass"><h3>F1-Score Comparison</h3></div>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(video_f["Model"], video_f["F1"], marker="o", linewidth=3, label="Video", color="#6C77FF")
    ax.plot(audio_f["Model"], audio_f["F1"], marker="o", linewidth=3, label="Audio", color="#FF9F43")
    ax.set_ylabel("F1 Score")
    ax.legend()
    ax.grid(alpha=0.25)

    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# ===================== EFFICIENCY =====================
elif page == "Efficiency Analysis":
    st.markdown('<div class="glass"><h3>Efficiency Analysis</h3></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        fig1, ax1 = plt.subplots(figsize=(5,4))
        ax1.bar(video_f["Model"], video_f["Time(s)"], color="#6C77FF")
        ax1.set_title("Inference Time (s)")
        plt.xticks(rotation=15)
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(fig1)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(5,4))
        ax2.bar(video_f["Model"], video_f["Memory(MB)"], color="#FF9F43")
        ax2.set_title("Memory Usage (MB)")
        plt.xticks(rotation=15)
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(fig2)
        st.markdown('</div>', unsafe_allow_html=True)

# ===================== LIVE PREDICTION =====================
elif page == "Live Prediction":
    st.markdown('<div class="glass"><h3>🧪 Live Prediction</h3></div>', unsafe_allow_html=True)

    modality = st.radio("Select Modality", ["Video Frame", "Audio Chunk"])
    model_name = st.selectbox(
        "Select Model",
        ["Logistic Regression", "KNN", "SVM", "Random Forest"]
    )
    st.warning(
        "⚠️ **Important Limitation**: This system uses ML-only handcrafted features. "
        "It cannot detect semantic objects like mobile phones. "
        "Predictions are based on motion, facial stability, and signal patterns only."
    )
    if modality == "Video Frame":
        uploaded = st.file_uploader("Upload Image (.jpg / .png)", type=["jpg", "png"])
        if uploaded:
            img = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), 1)
            st.image(img, use_column_width=True)

            features = extract_video_features(img)
            model = joblib.load(f"models/video_{model_name.replace(' ', '_')}.pkl")
            pred = model.predict(features)[0]

            st.success("🚨 Suspicious Behavior Detected" if pred else "✅ Normal Behavior")

    else:
        uploaded = st.file_uploader("Upload Audio (.wav)", type=["wav"])
        if uploaded:
            with open("temp.wav", "wb") as f:
                f.write(uploaded.read())

            features = extract_audio_features("temp.wav")
            model = joblib.load(f"models/audio_{model_name.replace(' ', '_')}.pkl")
            pred = model.predict(features)[0]

            st.success("🚨 Suspicious Audio Detected" if pred else "✅ Normal Audio")

# ===================== FOOTER =====================
st.markdown("<br><center style='color:#777'>© ML-Only Exam Proctoring Capstone</center>", unsafe_allow_html=True)


# python scripts/plot_accuracy_comparison.py
# python scripts/plot_f1_comparison.py
# python scripts/plot_inference_time.py
# python scripts/plot_memory_usage.py

# source venv/bin/activate
# python scripts/train_video_frame_models.py
# python scripts/train_audio_chunk_models.py
# streamlit run dashboard/app.py