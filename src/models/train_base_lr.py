"""
Trains the TF-IDF vectorizer + Logistic Regression base model.

This logic originally only existed inside notebooks/meta_sentiment_analysis.ipynb
(cells 19-21) -- extracted here as a standalone, re-runnable script so it
can be executed during the Docker build, the same way src/models/meta_model.py
already is. This avoids needing to commit tfidf.pkl/lr_model.pkl as binary
files to git (which HuggingFace Spaces rejects over a plain git push).

Trains on the SST-2 training split with an 80/20 train/val split,
matching the original notebook's parameters exactly:
  - TF-IDF: max_features=5000, ngram_range=(1, 2)
  - LogisticRegression: max_iter=1000, default class_weight (no balancing
    here -- this is a base model feeding into the meta-model, not the
    meta-model itself, so it doesn't need the same calibration treatment)
"""

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.config import ARTIFACTS_DIR, BASE_DATASET_PATH, TFIDF_PATH, LR_MODEL_PATH

os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def _load_training_data():
    """Load SST-2 from Hugging Face Hub, falling back to local base_dataset.csv."""
    try:
        from datasets import load_dataset

        print("Loading SST-2 dataset (nyu-mll/glue)...")
        dataset = load_dataset("nyu-mll/glue", "sst2")
        texts = [x["sentence"] for x in dataset["train"]]
        labels = [x["label"] for x in dataset["train"]]
        return texts, labels
    except Exception as exc:  # noqa: BLE001
        print(f"Hub SST-2 download failed ({exc}); falling back to {BASE_DATASET_PATH}...")
        df = pd.read_csv(BASE_DATASET_PATH).dropna(subset=["text", "true_label"])
        return df["text"].astype(str).tolist(), df["true_label"].astype(int).tolist()


texts, labels = _load_training_data()

X_train, X_val, y_train, y_val = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

print(f"Training on {len(X_train)} samples...")


# ---------------- TF-IDF Vectorizer ----------------

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)


# ---------------- Logistic Regression ----------------

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train_tfidf, y_train)

val_accuracy = lr.score(X_val_tfidf, y_val)

print(f"Validation accuracy: {val_accuracy:.4f}")


# ---------------- Save ----------------

joblib.dump(tfidf, TFIDF_PATH)

joblib.dump(lr, LR_MODEL_PATH)

print(f"Saved TF-IDF vectorizer to {TFIDF_PATH}")

print(f"Saved Logistic Regression model to {LR_MODEL_PATH}")
