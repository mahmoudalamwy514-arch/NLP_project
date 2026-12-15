import os
import pickle

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA_PATH = "dataset/clean_data.csv"
MODEL_DIR = "models"

df = pd.read_csv(DATA_PATH)
required_columns = {"clean_text", "char_count", "word_count", "label"}
missing = required_columns.difference(df.columns)
if missing:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

X_text = df["clean_text"].fillna("")
X_extra = df[["char_count", "word_count"]].fillna(0)
y = df["label"]

X_train_text, X_test_text, X_train_extra, X_test_extra, y_train, y_test = train_test_split(
    X_text,
    X_extra,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

# Keep TF-IDF sparse to avoid allocating a huge dense matrix.
X_train = hstack([X_train_tfidf, X_train_extra.to_numpy()])
X_test = hstack([X_test_tfidf, X_test_extra.to_numpy()])

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
print(classification_report(y_test, predictions))

os.makedirs(MODEL_DIR, exist_ok=True)
with open(os.path.join(MODEL_DIR, "model.pkl"), "wb") as file:
    pickle.dump(model, file)
with open(os.path.join(MODEL_DIR, "tfidf.pkl"), "wb") as file:
    pickle.dump(tfidf, file)

print("Model and TF-IDF vectorizer saved.")
