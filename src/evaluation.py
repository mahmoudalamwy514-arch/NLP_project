# =========================================================
#  Fake News Detection - Evaluation Pipeline (FINAL)
# =========================================================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_auc_score,
    confusion_matrix
)

import numpy as np

# ================= LOAD DATA =================
print("Loading dataset...")

df = pd.read_csv("dataset/clean_data.csv")

X_text = df["clean_text"]
X_extra = df[["char_count", "word_count"]]
y = df["label"]

# ================= SPLIT =================
X_train_text, X_test_text, X_train_extra, X_test_extra, y_train, y_test = train_test_split(
    X_text,
    X_extra,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ================= LOAD MODEL + TFIDF =================
print("Loading model and vectorizer...")

model = pickle.load(open("models/model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))

print("Loaded successfully ")

# ================= FEATURE TRANSFORM =================
print("Transforming test data...")

X_test_tfidf = tfidf.transform(X_test_text).toarray()

X_test_final = np.hstack([X_test_tfidf, X_test_extra.values])

# ================= PREDICTIONS =================
print("Predicting...")

y_pred = model.predict(X_test_final)
y_prob = model.predict_proba(X_test_final)[:, 1]

# ================= METRICS =================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

# ================= RESULTS =================
print("\n================ FINAL RESULTS ================\n")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

# ================= CLASSIFICATION REPORT =================
print("\n================ CLASSIFICATION REPORT ================\n")
print(classification_report(y_test, y_pred))

# ================= CONFUSION MATRIX =================
print("\n================ CONFUSION MATRIX ================\n")
print(confusion_matrix(y_test, y_pred))

print("\nEvaluation Completed Successfully")