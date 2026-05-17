import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import classification_report, accuracy_score

# ================= LOAD =================
df = pd.read_csv("dataset/clean_data.csv")

X_text = df["clean_text"]
X_extra = df[["char_count", "word_count"]]
y = df["label"]

# ================= SPLIT =================
X_train_text, X_test_text, X_train_extra, X_test_extra, y_train, y_test = train_test_split(
    X_text, X_extra, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ================= FEATURE ENGINEERING =================

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))

# text features
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

import numpy as np
X_train_final = np.hstack([X_train_tfidf.toarray(), X_train_extra.values])
X_test_final = np.hstack([X_test_tfidf.toarray(), X_test_extra.values])

# ================= MODEL =================
model = LogisticRegression(max_iter=1000)

print("Training...")
model.fit(X_train_final, y_train)

# ================= EVALUATION =================
y_pred = model.predict(X_test_final)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ================= SAVE =================
os.makedirs("models", exist_ok=True)

pickle.dump(model, open("models/model.pkl", "wb"))
pickle.dump(tfidf, open("models/tfidf.pkl", "wb"))

print("Model Saved ")