import pickle

import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = "dataset/clean_data.csv"
MODEL_PATH = "models/model.pkl"
VECTORIZER_PATH = "models/tfidf.pkl"

df = pd.read_csv(DATA_PATH)
X_text = df["clean_text"].fillna("")
X_extra = df[["char_count", "word_count"]].fillna(0)
y = df["label"]

_, X_test_text, _, X_test_extra, _, y_test = train_test_split(
    X_text, X_extra, y, test_size=0.2, random_state=42, stratify=y
)

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)
with open(VECTORIZER_PATH, "rb") as file:
    tfidf = pickle.load(file)

X_test = hstack([tfidf.transform(X_test_text), X_test_extra.to_numpy()])
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
print(f"Precision: {precision_score(y_test, predictions):.4f}")
print(f"Recall   : {recall_score(y_test, predictions):.4f}")
print(f"F1 score : {f1_score(y_test, predictions):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, probabilities):.4f}")
print("\nClassification report:")
print(classification_report(y_test, predictions))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))
