import streamlit as st
import pickle
import numpy as np
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Fake News Detection Dashboard",
    page_icon="🧠",
    layout="centered"
)

# ================= LOAD MODEL =================
model = pickle.load(open("models/model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))

# ================= NLTK SETUP =================
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
tokenizer = TreebankWordTokenizer()

# ================= CLEANING =================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\([^)]*\)', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(text):
    text = clean_text(text)
    tokens = tokenizer.tokenize(text)

    tokens = [
        lemmatizer.lemmatize(w)
        for w in tokens
        if w not in stop_words and len(w) > 2
    ]

    return " ".join(tokens)

# ================= SESSION STATE =================
if "input_text" not in st.session_state:
    st.session_state.input_text = ""

def clear_text():
    st.session_state.input_text = ""

# ================= UI =================
st.title("🧠 Fake News Detection System")
st.markdown("### NLP + Machine Learning Dashboard")

st.write("---")

# ================= INPUT =================
text = st.text_area(
    "Enter News Text",
    key="input_text",
    height=200
)

col1, col2 = st.columns(2)

with col1:
    predict_btn = st.button("🔍 Predict")

with col2:
    st.button("🧹 Clear", on_click=clear_text)

# ================= PREDICTION =================
if predict_btn:

    if text.strip() == "":
        st.warning("Please enter text first")

    else:

        # preprocess
        cleaned = preprocess(text)

        # features
        char_count = len(cleaned)
        word_count = len(cleaned.split())

        tfidf_vec = tfidf.transform([cleaned]).toarray()

        features = np.hstack([tfidf_vec, [[char_count, word_count]]])

        # prediction
        pred = model.predict(features)[0]
        proba = model.predict_proba(features)[0]

        fake_prob = proba[0]
        true_prob = proba[1]

        # ================= RESULTS =================
        st.subheader("📊 Prediction Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric("Fake Probability", f"{fake_prob*100:.2f}%")
        col2.metric("True Probability", f"{true_prob*100:.2f}%")
        col3.metric("Prediction", "TRUE" if pred == 1 else "FAKE")

        st.write("---")

        # ================= CONFIDENCE BAR =================
        st.subheader("📈 Confidence Level")
        st.progress(float(true_prob))

        # ================= FINAL RESULT =================
        if pred == 1:
            st.success("🟢 This News is MOST LIKELY TRUE")
        else:
            st.error("🔴 This News is MOST LIKELY FAKE")