"""
Inspects true positives (caught failures), false negatives (missed failures),
and false positives on the exact untouched held-out test split using the
validation-tuned decision threshold.
"""

import joblib
import numpy as np

from src.config import BASE_DATASET_PATH, META_MODEL_PATH, META_THRESHOLD_PATH
from src.models.meta_model import (
    build_feature_matrices,
    load_deduplicated_rows,
    make_splits,
)


def show_examples(rows, indices, y, probs, threshold, kind, limit=5):
    preds = (probs >= threshold).astype(int)
    print(f"\n=== {kind} (showing up to {limit}) ===\n")
    shown = 0
    for pos, idx in enumerate(indices):
        actual = int(y[idx])
        pred = int(preds[pos])
        match = (
            (kind.startswith("TRUE POSITIVE") and actual == 1 and pred == 1)
            or (kind.startswith("FALSE NEGATIVE") and actual == 1 and pred == 0)
            or (kind.startswith("FALSE POSITIVE") and actual == 0 and pred == 1)
        )
        if not match:
            continue
        row = rows[idx]
        print("-" * 70)
        print(f"TEXT: {row['text']}")
        print(
            f"true={row['true_label']} bert={row['bert_pred']}({float(row['bert_confidence']):.4f}) "
            f"lr={row['lr_pred']}({float(row['lr_confidence']):.3f}) "
            f"vader={row['vader_pred']}({float(row['vader_score']):+.3f}) | "
            f"meta_prob={probs[pos]:.4f} (thr={threshold:.4f})"
        )
        shown += 1
        if shown >= limit:
            break


def main():
    rows, _ = load_deduplicated_rows(BASE_DATASET_PATH)
    _, _, idx_test, y = make_splits(rows)
    X_new, _ = build_feature_matrices(rows)

    is_curated = np.array([r["_source"] == "curated" for r in rows], dtype=bool)
    has_not = np.array([r["_has_not"] == 1 for r in rows], dtype=bool)
    idx_test_clean = idx_test[((~has_not) | is_curated)[idx_test]]

    meta_model = joblib.load(META_MODEL_PATH)
    threshold = float(joblib.load(META_THRESHOLD_PATH))
    probs = meta_model.predict_proba(X_new[idx_test_clean])[:, 1]

    show_examples(rows, idx_test_clean, y, probs, threshold, "TRUE POSITIVES (Caught Failures)")
    show_examples(rows, idx_test_clean, y, probs, threshold, "FALSE NEGATIVES (Missed Failures)")
    show_examples(rows, idx_test_clean, y, probs, threshold, "FALSE POSITIVES (False Alarms)")


if __name__ == "__main__":
    main()
