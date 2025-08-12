import streamlit as st
import os
from PIL import Image
import pandas as pd

from preprocessing.clean_data import clean_url
from preprocessing.feature_extraction import URLFeatureExtractor
from models.svm_model import SVMPhishingDetector
from models.cnn_model import CNNPhishingDetector
from models.rnn_model import RNNPhishingDetector
from models.hybrid_model import HybridPhishingDetector
from utils import config as cfg

# === Paths ===
MODEL_DIR = cfg.MODEL_DIR
RESULTS_DIR = cfg.RESULT_DIR
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

# === Load model function ===
@st.cache_resource
def load_model(model_name):
    dummy_urls = ["login-bank-update.com", "secure-auth.repl.co"]  # small dummy data to refit tokenizer

    if model_name == "SVM":
        model = SVMPhishingDetector()
        model.load_model(os.path.join(MODEL_DIR, "svm_model.pkl"))
        vec = URLFeatureExtractor()
        vec.load_vectorizer(VECTORIZER_PATH)
        return model, vec

    elif model_name == "CNN":
        model = CNNPhishingDetector()
        model.load_model(os.path.join(MODEL_DIR, "cnn_model.h5"))
        model.fit_tokenizer(dummy_urls)
        return model, None

    elif model_name == "RNN":
        model = RNNPhishingDetector()
        model.load_model(os.path.join(MODEL_DIR, "rnn_model.h5"))
        model.fit_tokenizer(dummy_urls)
        return model, None

    elif model_name == "Hybrid":
        model = HybridPhishingDetector()
        model.load_model(os.path.join(MODEL_DIR, "hybrid_model.h5"))
        model.fit_tokenizer(dummy_urls)
        return model, None

    else:
        st.error("❌ Model not found.")
        return None, None

# === Sidebar Navigation ===
st.sidebar.title("🔍 Navigation")
view = st.sidebar.radio("Go to:", [
    "🔮 Real-Time Prediction",
    "📈 Model Evaluation"
])

# === Real-Time Prediction Section ===
if view == "🔮 Real-Time Prediction":
    st.title("🔐 Phishing URL Detector")
    st.markdown("Enter a URL to detect whether it is **legitimate** or **phishing** using selected AI models.")

    url_input = st.text_input("🔗 Enter URL:")
    model_option = st.selectbox("🤖 Choose Model:", ["SVM", "CNN", "RNN", "Hybrid"])

    if st.button("🚀 Predict"):
        if not url_input.strip():
            st.warning("⚠️ Please enter a URL.")
        else:
            model, vec_or_token = load_model(model_option)
            clean = clean_url(url_input)

            if model_option == "SVM":
                features = vec_or_token.transform([clean])
                prediction = model.predict(features)[0]
            else:
                features = model.preprocess([clean])
                prob = model.model.predict(features)[0][0]
                prediction = int(prob >= cfg.THRESHOLD)

            if prediction == 1:
                st.error("🚨 This URL is **PHISHING**")
            else:
                st.success("✅ This URL is **LEGITIMATE**")

# === Model Evaluation Section ===
elif view == "📈 Model Evaluation":
    st.title("📊 Model Evaluation Metrics")
    selected_model = st.selectbox("📌 Select Model to View:", ["SVM", "CNN", "RNN", "Hybrid"])

    # === Confusion Matrix ===
    matrix_path = os.path.join(RESULTS_DIR, f"confusion_matrix_{selected_model.lower()}.png")
    st.subheader("🧮 Confusion Matrix")
    if os.path.exists(matrix_path):
        st.image(Image.open(matrix_path))
    else:
        st.warning(f"⚠️ Confusion matrix not found for {selected_model}.")

    # === Classification Report ===
    report_path = os.path.join(RESULTS_DIR, f"classification_report_{selected_model.lower()}.txt")
    st.subheader("📋 Classification Report")
    if os.path.exists(report_path):
        with open(report_path, "r") as file:
            report_text = file.read()
        st.text(report_text)
    else:
        st.warning(f"⚠️ Classification report not found for {selected_model}.")
