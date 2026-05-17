import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer

nltk.download("stopwords")
nltk.download("wordnet")

# ================= LOAD DATA =================
true_df = pd.read_csv("dataset/True.csv")
fake_df = pd.read_csv("dataset/Fake.csv")

true_df["label"] = 1
fake_df["label"] = 0

df = pd.concat([true_df, fake_df], ignore_index=True)

# ================= CLEANING =================
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

df["text"] = df["title"].astype(str) + " " + df["text"].astype(str)

# ================= NLP TOOLS =================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
tokenizer = TreebankWordTokenizer()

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

# ================= APPLY =================
df["clean_text"] = df["text"].apply(preprocess)

# ================= FEATURE ENGINEERING =================
df["char_count"] = df["clean_text"].apply(len)
df["word_count"] = df["clean_text"].apply(lambda x: len(x.split()))

# ================= SAVE =================
df = df[["clean_text", "char_count", "word_count", "label"]]
df.to_csv("dataset/clean_data.csv", index=False)

print("Preprocessing Done ")