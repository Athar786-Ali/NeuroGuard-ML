"""
Trains the calibrated Random Forest meta-model that predicts whether
DistilBERT-SST2 will misclassify a given input.

Key audit-backed fixes over the original script:
  1. Deduplicates exact texts before splitting so no text leaks across
     train / val / test.
  2. Uses canonical `extract_meta_features()` and `FEATURE_COLUMNS` from
     `src/features/meta_features.py` (exact train-serving parity) and
     persists the feature schema to `artifacts/meta_features.json`.
  3. Excludes SST-2 rows containing standalone `"not"` from *meta-model
     training* (while keeping curated hard examples and keeping
     `base_dataset.csv` untouched on disk). Audit proved 59% of all
     `bert_failed=1` labels in the legacy CSV were caused by synthetic
     `"not"` insertions that flipped ground-truth sentiment without
     flipping `true_label`.
  4. Seeds `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
     for reproducible calibration and tunes the F1 threshold strictly on
     the clean validation split — never touching the held-out test set.
  5. Exports rich, honest metrics comparing baseline vs improved model on
     BOTH the clean non-corrupted held-out test split and the full
     untouched held-out test split (plus PR-AUC, ROC-AUC, Brier score,
     confusion matrix, and error breakdowns).
"""

import csv
import json

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    BASE_DATASET_PATH,
    META_FEATURES_PATH,
    META_MODEL_PATH,
    META_THRESHOLD_PATH,
    METRICS_PATH,
)
from src.features.intensifiers import NEGATIVE_INTENSIFIER_WORDS
from src.features.meta_features import (
    BASELINE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    extract_meta_features,
    feature_dict_to_vector,
    has_word_not,
)

# Number of leading SST-2 rows in legacy `base_dataset.csv` before the
# 125 appended curated hard examples (used when no explicit `source`
# column is present).
LEGACY_SST2_ROW_COUNT = 18000


def load_deduplicated_rows(csv_path=BASE_DATASET_PATH):
    """Load `base_dataset.csv` and deduplicate exact stripped texts."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    seen = set()
    rows = []
    for idx, row in enumerate(raw_rows):
        text_key = row["text"].strip()
        if text_key in seen:
            continue
        seen.add(text_key)
        source = row.get("source")
        if source is None:
            source = "curated" if idx >= LEGACY_SST2_ROW_COUNT else "sst2"
        row["_source"] = source
        row["_has_not"] = int(has_word_not(row["text"]))
        rows.append(row)

    return rows, len(raw_rows)


def make_splits(rows):
    """Deterministic 60/20/20 stratified split shared across scripts."""
    y = np.array([int(r["bert_failed"]) for r in rows], dtype=np.int64)
    indices = np.arange(len(rows))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.4, random_state=42, stratify=y
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return idx_train, idx_val, idx_test, y


def build_feature_matrices(rows):
    """Build both the new canonical matrix and the legacy 11-feature matrix."""
    X_new = np.array(
        [
            feature_dict_to_vector(
                extract_meta_features(
                    text=r["text"],
                    vader_pred=int(r["vader_pred"]),
                    vader_score=float(r["vader_score"]),
                    lr_pred=int(r["lr_pred"]),
                    lr_confidence=float(r["lr_confidence"]),
                    bert_pred=int(r["bert_pred"]),
                    bert_confidence=float(r["bert_confidence"]),
                    neg_intensifier=int(r["has_negative_intensifier"]),
                )
            )
            for r in rows
        ],
        dtype=np.float64,
    )
    X_base = np.array(
        [[float(r[col]) for col in BASELINE_FEATURE_COLUMNS] for r in rows],
        dtype=np.float64,
    )
    return X_new, X_base


def tune_threshold_max_f1(y_val, val_probs):
    """Select decision threshold maximizing F1 strictly on validation data."""
    precision, recall, thresholds = precision_recall_curve(y_val, val_probs)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = int(np.argmax(f1_scores[:-1]))
    return (
        float(thresholds[best_idx]),
        float(precision[best_idx]),
        float(recall[best_idx]),
        float(f1_scores[best_idx]),
    )


def evaluate_predictions(y_true, probs, threshold, include_curve=False):
    """Compute complete classification + ranking + calibration metrics."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1 = float(2 * precision * recall / max(precision + recall, 1e-12))

    result = {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "failure_rate": round(float(y_true.mean()), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    if include_curve:
        p_curve, r_curve, _ = precision_recall_curve(y_true, probs)
        n_points = len(p_curve)
        if n_points > 50:
            sample_idx = np.linspace(0, n_points - 1, 50).astype(int)
        else:
            sample_idx = np.arange(n_points)
        result["pr_curve"] = [
            {
                "precision": round(float(p_curve[i]), 4),
                "recall": round(float(r_curve[i]), 4),
            }
            for i in sample_idx
        ]

    return result


def compute_agreement_breakdown(rows_subset, y_true, probs, threshold):
    """Break down recall & false negatives by (VADER, LR) vs BERT agreement."""
    preds = (probs >= threshold).astype(int)
    buckets = {}
    for vd in (0, 1):
        for ld in (0, 1):
            mask = np.array([
                int(r["vader_bert_disagreement"]) == vd
                and int(r["lr_bert_disagreement"]) == ld
                for r in rows_subset
            ])
            if not mask.any():
                continue
            sy = y_true[mask]
            sp = preds[mask]
            tp = int(((sy == 1) & (sp == 1)).sum())
            fn = int(((sy == 1) & (sp == 0)).sum())
            fp = int(((sy == 0) & (sp == 1)).sum())
            buckets[f"vader_dis={vd}_lr_dis={ld}"] = {
                "n": int(mask.sum()),
                "failures": int(sy.sum()),
                "caught": tp,
                "missed": fn,
                "false_alarms": fp,
                "recall": round(float(tp / max(tp + fn, 1)), 4),
                "mean_prob": round(float(probs[mask].mean()), 4),
            }
    return buckets


def compute_confidence_breakdown(rows_subset, y_true, probs, threshold):
    """Break down recall across DistilBERT confidence bins."""
    preds = (probs >= threshold).astype(int)
    bcs = np.array([float(r["bert_confidence"]) for r in rows_subset])
    bins = [
        ("<=0.95", bcs <= 0.95),
        ("0.95-0.99", (bcs > 0.95) & (bcs <= 0.99)),
        ("0.99-0.999", (bcs > 0.99) & (bcs <= 0.999)),
        (">0.999", bcs > 0.999),
    ]
    out = {}
    for label, mask in bins:
        if not mask.any():
            continue
        sy = y_true[mask]
        sp = preds[mask]
        tp = int(((sy == 1) & (sp == 1)).sum())
        fn = int(((sy == 1) & (sp == 0)).sum())
        fp = int(((sy == 0) & (sp == 1)).sum())
        out[label] = {
            "n": int(mask.sum()),
            "failures": int(sy.sum()),
            "caught": tp,
            "missed": fn,
            "false_alarms": fp,
            "recall": round(float(tp / max(tp + fn, 1)), 4),
        }
    return out


def compute_feature_importances(calibrated_model, columns):
    """Average Gini feature importances across calibrated CV base estimators."""
    importances = np.mean(
        [est.estimator.feature_importances_ for est in calibrated_model.calibrated_classifiers_],
        axis=0,
    )
    ranked = sorted(zip(columns, importances), key=lambda pair: -pair[1])
    return [
        {"feature": name, "importance": round(float(imp), 4)}
        for name, imp in ranked
    ]


def train_and_evaluate():
    rows, raw_row_count = load_deduplicated_rows(BASE_DATASET_PATH)
    idx_train, idx_val, idx_test, y = make_splits(rows)
    X_new, X_base = build_feature_matrices(rows)

    is_curated = np.array([r["_source"] == "curated" for r in rows], dtype=bool)
    has_not = np.array([r["_has_not"] == 1 for r in rows], dtype=bool)
    clean_mask = (~has_not) | is_curated
    bert_conf = np.array([float(r["bert_confidence"]) for r in rows], dtype=np.float64)

    # Clean splits exclude SST-2 rows with synthetic/ambiguous 'not' labels
    idx_train_clean = idx_train[clean_mask[idx_train]]
    idx_val_clean = idx_val[clean_mask[idx_val]]
    idx_test_clean = idx_test[clean_mask[idx_test]]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ---------------- Baseline comparison (legacy 11f, full corrupted train) ----------------
    baseline_model = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
        method="sigmoid",
        cv=cv,
    )
    baseline_model.fit(X_base[idx_train], y[idx_train])
    base_val_probs = baseline_model.predict_proba(X_base[idx_val])[:, 1]
    base_thr, _, _, _ = tune_threshold_max_f1(y[idx_val], base_val_probs)
    base_test_probs_full = baseline_model.predict_proba(X_base[idx_test])[:, 1]
    base_test_probs_clean = baseline_model.predict_proba(X_base[idx_test_clean])[:, 1]

    # ---------------- Improved model (24f canonical, clean train, balanced RF) ----------------
    meta_model = CalibratedClassifierCV(
        RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
        ),
        method="sigmoid",
        cv=cv,
    )
    meta_model.fit(X_new[idx_train_clean], y[idx_train_clean])

    val_probs_clean = meta_model.predict_proba(X_new[idx_val_clean])[:, 1]
    best_threshold, val_p, val_r, val_f1 = tune_threshold_max_f1(
        y[idx_val_clean], val_probs_clean
    )

    print(
        f"Chosen threshold (max F1 on clean validation set): {best_threshold:.4f}\n"
        f"Validation (clean, n={len(idx_val_clean)}) -> "
        f"P={val_p:.3f}, R={val_r:.3f}, F1={val_f1:.3f}"
    )

    test_probs_clean = meta_model.predict_proba(X_new[idx_test_clean])[:, 1]
    test_probs_full = meta_model.predict_proba(X_new[idx_test])[:, 1]

    clean_metrics = evaluate_predictions(
        y[idx_test_clean], test_probs_clean, best_threshold, include_curve=True
    )
    full_metrics = evaluate_predictions(
        y[idx_test], test_probs_full, best_threshold, include_curve=False
    )

    base_clean_metrics = evaluate_predictions(
        y[idx_test_clean], base_test_probs_clean, base_thr, include_curve=False
    )
    base_full_metrics = evaluate_predictions(
        y[idx_test], base_test_probs_full, base_thr, include_curve=False
    )

    # High-confidence (>0.99) non-corrupted test AUC comparison
    hc_mask = bert_conf[idx_test_clean] > 0.99
    new_hcnn_auc = float(roc_auc_score(y[idx_test_clean][hc_mask], test_probs_clean[hc_mask]))
    base_hcnn_auc = float(roc_auc_score(y[idx_test_clean][hc_mask], base_test_probs_clean[hc_mask]))

    print("\n=== HELD-OUT CLEAN TEST SET (non-corrupted, untouched) ===")
    print(
        classification_report(
            y[idx_test_clean],
            (test_probs_clean >= best_threshold).astype(int),
            target_names=["No Failure", "Failure"],
            digits=4,
        )
    )
    print(
        f"Clean Test PR-AUC: {clean_metrics['pr_auc']:.4f} "
        f"(baseline: {base_clean_metrics['pr_auc']:.4f}) | "
        f"ROC-AUC: {clean_metrics['roc_auc']:.4f} "
        f"(baseline: {base_clean_metrics['roc_auc']:.4f}) | "
        f"HC(>0.99) AUC: {new_hcnn_auc:.4f} "
        f"(baseline: {base_hcnn_auc:.4f}) | "
        f"Brier: {clean_metrics['brier_score']:.4f}"
    )

    print("\n=== HELD-OUT FULL TEST SET (includes synthetic 'not' rows) ===")
    print(
        f"Full Test  PR-AUC: {full_metrics['pr_auc']:.4f} "
        f"(baseline: {base_full_metrics['pr_auc']:.4f}) | "
        f"ROC-AUC: {full_metrics['roc_auc']:.4f} "
        f"(baseline: {base_full_metrics['roc_auc']:.4f}) | "
        f"F1: {full_metrics['f1']:.4f} "
        f"(baseline: {base_full_metrics['f1']:.4f})"
    )

    clean_test_rows = [rows[i] for i in idx_test_clean]
    agreement_breakdown = compute_agreement_breakdown(
        clean_test_rows, y[idx_test_clean], test_probs_clean, best_threshold
    )
    confidence_breakdown = compute_confidence_breakdown(
        clean_test_rows, y[idx_test_clean], test_probs_clean, best_threshold
    )
    importances = compute_feature_importances(meta_model, FEATURE_COLUMNS)

    metrics_export = {
        "model_version": "v4-clean-calibrated-rf",
        "eval_split": "clean_held_out_test",
        # Top-level keys preserved for Streamlit/Flask compatibility.
        "threshold": clean_metrics["threshold"],
        "test_set_size": clean_metrics["n"],
        "test_failure_rate": clean_metrics["failure_rate"],
        "precision": clean_metrics["precision"],
        "recall": clean_metrics["recall"],
        "f1": clean_metrics["f1"],
        "pr_auc": clean_metrics["pr_auc"],
        "roc_auc": clean_metrics["roc_auc"],
        "brier_score": clean_metrics["brier_score"],
        "confusion_matrix": clean_metrics["confusion_matrix"],
        "pr_curve": clean_metrics["pr_curve"],
        "high_conf_non_not_roc_auc": round(new_hcnn_auc, 4),
        # Detailed honest comparisons (never hiding legacy/full numbers).
        "clean_test_metrics": clean_metrics,
        "full_test_metrics": full_metrics,
        "baseline_comparison": {
            "description": "Legacy RF(200, max_depth=5), 11 features, trained on full corrupted CSV",
            "threshold": round(base_thr, 4),
            "clean_test": base_clean_metrics,
            "full_test": base_full_metrics,
            "high_conf_non_not_roc_auc": round(base_hcnn_auc, 4),
        },
        "agreement_breakdown": agreement_breakdown,
        "confidence_breakdown": confidence_breakdown,
        "feature_columns": FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_importances": importances,
        "dataset_stats": {
            "raw_rows": int(raw_row_count),
            "deduplicated_rows": int(len(rows)),
            "curated_rows": int(is_curated.sum()),
            "excluded_sst2_not_rows_from_training": int((~clean_mask[idx_train]).sum()),
            "meta_train_rows": int(len(idx_train_clean)),
            "meta_train_failures": int(y[idx_train_clean].sum()),
            "raw_total_failures": int(y.sum()),
            "intensifier_lexicon_size": len(NEGATIVE_INTENSIFIER_WORDS),
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=2)

    with open(META_FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_version": "v4-clean-calibrated-rf",
                "feature_columns": FEATURE_COLUMNS,
                "feature_count": len(FEATURE_COLUMNS),
            },
            f,
            indent=2,
        )

    joblib.dump(meta_model, META_MODEL_PATH)
    joblib.dump(best_threshold, META_THRESHOLD_PATH)

    print(f"\nMetrics exported to {METRICS_PATH}")
    print(f"Feature schema saved to {META_FEATURES_PATH}")
    print(f"Meta-model saved to {META_MODEL_PATH}")
    print(f"Decision threshold saved to {META_THRESHOLD_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
