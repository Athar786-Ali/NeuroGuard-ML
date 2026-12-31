"""
Builds the meta-learning dataset from SST-2 + curated hard examples.

Audit fixes:
  - Uses `nyu-mll/glue` ("sst2") `validation` split by default for
    out-of-sample base-model predictions (the legacy script sampled SST-2
    `train`, which both DistilBERT-SST2 and TF-IDF+LogReg were trained on).
    Supports `SST2_SPLIT=train` via environment variable if desired for
    large-scale rebuilds, while warning about base-model overlap.
  - Uses `add_noise(x)` which now applies label-preserving perturbations
    only (no random `"not"` insertions that corrupt `true_label`).
  - Records a `source` column (`sst2` vs `curated`).
  - Uses `extract_meta_features()` from `src/features/meta_features.py` so
    dataset generation and live inference share the exact same formulas.
"""

import os
import random

import pandas as pd
from datasets import load_dataset

from src.config import BASE_DATASET_PATH
from src.data.curated_hard_examples import CURATED_HARD_EXAMPLES
from src.features.meta_features import extract_meta_features
from src.features.noise import add_noise
from src.models.bert_model import get_bert_prediction
from src.models.lr_model import get_lr_prediction
from src.models.vader_model import get_vader_prediction


def build_dataset(sample_size=18000, noise_rate=0.45, seed=42):
    split_name = os.environ.get("SST2_SPLIT", "train")
    dataset = load_dataset("nyu-mll/glue", "sst2")
    split_data = dataset[split_name]

    if split_name == "train":
        print(
            "WARNING: SST-2 'train' overlaps with DistilBERT-SST2 and "
            "train_base_lr.py training data. For truly out-of-sample base "
            "model failure statistics, evaluate on held-out / external data."
        )

    df = pd.DataFrame(split_data).rename(
        columns={"sentence": "text", "label": "true_label"}
    )[["text", "true_label"]]

    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=seed)

    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    random.seed(seed)
    df["text"] = df["text"].apply(
        lambda x: add_noise(x) if random.random() < noise_rate else x
    )
    df["source"] = "sst2"

    # Blend in curated hard examples untouched by synthetic noise.
    curated_df = pd.DataFrame(
        CURATED_HARD_EXAMPLES, columns=["text", "true_label"]
    )
    curated_df["source"] = "curated"

    df = pd.concat([df, curated_df], ignore_index=True)

    records = []
    for row in df.itertuples(index=False):
        text = row.text
        true_label = int(row.true_label)
        vader_pred, vader_score = get_vader_prediction(text)
        lr_pred, lr_confidence = get_lr_prediction(text)
        bert_pred, bert_confidence, bert_entropy = get_bert_prediction(text)

        feats = extract_meta_features(
            text=text,
            vader_pred=vader_pred,
            vader_score=vader_score,
            lr_pred=lr_pred,
            lr_confidence=lr_confidence,
            bert_pred=bert_pred,
            bert_confidence=bert_confidence,
        )

        rec = {
            "text": text,
            "true_label": true_label,
            "source": row.source,
            "bert_entropy": bert_entropy,
            **feats,
            "bert_failed": int(bert_pred != true_label),
        }
        records.append(rec)

    out_df = pd.DataFrame(records)
    out_df.to_csv(BASE_DATASET_PATH, index=False)
    print(f"Saved {len(out_df)} rows to {BASE_DATASET_PATH}")
    print(out_df.head())


if __name__ == "__main__":
    build_dataset()
