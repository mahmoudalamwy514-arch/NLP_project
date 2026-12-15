from pathlib import Path
import re
import pickle

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer
from scipy.sparse import csr_matrix, hstack

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf.pkl"

st.set_page_config(page_title="Fake News Text Classifier", page_icon="📰")
st.title("Fake News Text Classifier")
st.write("Enter a news passage to see how the trained text classifier labels it. This is a learning project, not a fact-checking service.")

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        raise FileNotFoundError("Trained files are missing. Run preprocessing and training first.")
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    with VECTORIZER_PATH.open("rb") as file:
        vectorizer = pickle.load(file)
    return model, vectorizer

@st.cache_resource
def load_nlp_resources():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer(), TreebankWordTokenizer()

try:
    model, tfidf = load_artifacts()
    stop_words, lemmatizer, tokenizer = load_nlp_resources()
except (OSError, ValueError, LookupError, pickle.UnpicklingError) as error:
    st.error(f"Could not load project resources: {error}")
    st.stop()

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = tokenizer.tokenize(text)
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 2
    ]
    return " ".join(tokens)

news_text = st.text_area("News text", height=220, placeholder="Paste a news passage here...")

if st.button("Classify text", type="primary", use_container_width=True):
    if not news_text.strip():
        st.warning("Enter some text before running the classifier.")
    else:
        cleaned_text = preprocess(news_text)
        char_count = len(cleaned_text)
        word_count = len(cleaned_text.split())
        text_features = tfidf.transform([cleaned_text])
        extra_features = csr_matrix([[char_count, word_count]], dtype=float)
        features = hstack([text_features, extra_features], format="csr")

        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        probability_by_class = dict(zip(model.classes_, probabilities))
        fake_probability = float(probability_by_class.get(0, 0.0))
        true_probability = float(probability_by_class.get(1, 0.0))
        predicted_label = "Fake" if prediction == 0 else "True"

        st.subheader("Model output")
        left, right = st.columns(2)
        left.metric("Fake class score", f"{fake_probability * 100:.1f}%")
        right.metric("True class score", f"{true_probability * 100:.1f}%")
        st.info(f"Predicted label: **{predicted_label}**")
        st.caption("These scores reflect the model's learned patterns. They do not establish whether the claims in the text are factually correct.")
