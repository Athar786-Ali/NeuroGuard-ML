"""
Leakage-free evaluation report for the trained NeuroGuard-ML meta-model.

Uses the exact same deduplication, 60/20/20 stratified split, canonical
feature pipeline, and validation-tuned threshold as `src/models/meta_model.py`.
Reports confusion matrix, precision/recall/F1, PR-AUC, ROC-AUC, Brier score,
false-negative/false-positive analysis, and breakdowns by agreement and
DistilBERT confidence.
"""

import joblib
import numpy as np
from sklearn.metrics import classification_report

from src.config import BASE_DATASET_PATH, META_MODEL_PATH, META_THRESHOLD_PATH
from src.models.meta_model import (
    build_feature_matrices,
    compute_agreement_breakdown,
    compute_confidence_breakdown,
    evaluate_predictions,
    load_deduplicated_rows,
    make_splits,
)


def run_report():
    rows, raw_count = load_deduplicated_rows(BASE_DATASET_PATH)
    _, _, idx_test, y = make_splits(rows)
    X_new, _ = build_feature_matrices(rows)

    is_curated = np.array([r["_source"] == "curated" for r in rows], dtype=bool)
    has_not = np.array([r["_has_not"] == 1 for r in rows], dtype=bool)
    clean_mask = (~has_not) | is_curated
    idx_test_clean = idx_test[clean_mask[idx_test]]

    meta_model = joblib.load(META_MODEL_PATH)
    threshold = float(joblib.load(META_THRESHOLD_PATH))

    print(f"Dataset: {raw_count} raw rows -> {len(rows)} unique texts")
    print(f"Loaded threshold (validation-tuned): {threshold:.4f}\n")

    for label, indices in [
        ("CLEAN HELD-OUT TEST SET (non-corrupted)", idx_test_clean),
        ("FULL HELD-OUT TEST SET (includes synthetic 'not')", idx_test),
    ]:
        probs = meta_model.predict_proba(X_new[indices])[:, 1]
        preds = (probs >= threshold).astype(int)
        metrics = evaluate_predictions(y[indices], probs, threshold)
        cm = metrics["confusion_matrix"]

        print("=" * 72)
        print(f"{label} (n={metrics['n']}, failures={metrics['positives']}, rate={metrics['failure_rate']:.4f})")
        print("=" * 72)
        print(f"Confusion Matrix: TN={cm['tn']}  FP={cm['fp']}  FN={cm['fn']}  TP={cm['tp']}")
        print(
            f"Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}  "
            f"F1={metrics['f1']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
            f"ROC-AUC={metrics['roc_auc']:.4f}  Brier={metrics['brier_score']:.4f}"
        )
        print(classification_report(y[indices], preds, target_names=["No Failure", "Failure"], digits=4))

        test_rows = [rows[i] for i in indices]
        print("Breakdown by (VADER, LR) disagreement with DistilBERT:")
        for k, v in compute_agreement_breakdown(test_rows, y[indices], probs, threshold).items():
            print(f"  {k}: n={v['n']:4d}, fails={v['failures']:3d}, caught={v['caught']:3d}, missed={v['missed']:3d}, FP={v['false_alarms']:3d}, recall={v['recall']:.3f}")

        print("Breakdown by DistilBERT confidence bin:")
        for k, v in compute_confidence_breakdown(test_rows, y[indices], probs, threshold).items():
            print(f"  {k:12s}: n={v['n']:4d}, fails={v['failures']:3d}, caught={v['caught']:3d}, missed={v['missed']:3d}, FP={v['false_alarms']:3d}, recall={v['recall']:.3f}")
        print()


if __name__ == "__main__":
    run_report()
