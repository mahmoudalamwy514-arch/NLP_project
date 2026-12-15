# Fake News Detection (NLP)

An educational Natural Language Processing project that classifies news text as **Fake** or **True** using text preprocessing, TF-IDF features, additional text-length features, and Logistic Regression.

## Tech Stack

- Python
- Pandas and NumPy
- NLTK
- scikit-learn
- Streamlit

## Repository Structure

```text
NLP_project/
├── app/
│   └── app.py
├── notebook/
│   └── EDA.ipynb
├── src/
│   ├── preprocessing.py
│   ├── training model.py
│   └── evaluation.py
├── dataset/              # Local data; not committed
├── models/               # Generated model files; not committed
└── requirements.txt
```

## Dataset

The preprocessing script expects two CSV files:

```text
dataset/
├── True.csv
└── Fake.csv
```

Each CSV is expected to contain `title` and `text` columns. The files are not included in this repository; provide a dataset you are permitted to use.

## Installation

Use Python 3.10 or newer:

```bash
python -m venv .venv
```

Activate the environment and install dependencies:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the Pipeline

Run each command from the repository root:

```bash
python src/preprocessing.py
python "src/training model.py"
python src/evaluation.py
```

The preprocessing step creates `dataset/clean_data.csv`. Training saves `models/model.pkl` and `models/tfidf.pkl`. Evaluation reports accuracy, precision, recall, F1-score, ROC-AUC, and the confusion matrix.

## Launch the App

After preprocessing and training:

```bash
streamlit run app/app.py
```

Enter a news passage to view the model's predicted class and class probabilities.

## Notes and Limitations

- The dataset and trained model artifacts are excluded from Git and must be generated locally.
- This is a learning project, not a reliable fact-checking service. A text classifier can be wrong and should not be used as the sole basis for judging whether a news story is true.
- Results depend on dataset quality, labeling, and how representative the training data is of real-world news.
