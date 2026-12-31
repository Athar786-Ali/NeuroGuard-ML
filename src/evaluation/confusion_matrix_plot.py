"""
Plots the confusion matrix on the exact untouched clean held-out test set
using the validation-tuned threshold (fixes legacy hardcoded Windows path,
different train/test split leakage, and default 0.5 threshold).
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.config import BASE_DATASET_PATH, META_MODEL_PATH, META_THRESHOLD_PATH
from src.models.meta_model import (
    build_feature_matrices,
    load_deduplicated_rows,
    make_splits,
)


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
    y_pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y[idx_test_clean], y_pred, labels=[0, 1])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["No Failure", "Failure"]
    )
    disp.plot()
    plt.title(f"Meta-Model Confusion Matrix (Clean Test, thr={threshold:.3f})")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
