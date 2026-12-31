"""
Plots Random Forest meta-feature importances averaged across calibrated CV
folds (fixes legacy `meta_model.coef_[0]` crash after switching from
LogisticRegression to CalibratedClassifierCV(RandomForestClassifier)).
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np

from src.config import META_MODEL_PATH
from src.features.meta_features import FEATURE_COLUMNS


def main():
    meta_model = joblib.load(META_MODEL_PATH)

    if hasattr(meta_model, "calibrated_classifiers_"):
        importances = np.mean(
            [
                est.estimator.feature_importances_
                for est in meta_model.calibrated_classifiers_
            ],
            axis=0,
        )
    elif hasattr(meta_model, "feature_importances_"):
        importances = meta_model.feature_importances_
    else:
        raise TypeError(
            f"Unsupported meta-model type for importance plot: {type(meta_model)}"
        )

    order = np.argsort(importances)
    sorted_names = [FEATURE_COLUMNS[i] for i in order]
    sorted_vals = importances[order]

    plt.figure(figsize=(10, 7))
    plt.barh(sorted_names, sorted_vals)
    plt.xlabel("Mean Gini Importance (across calibrated CV folds)")
    plt.ylabel("Feature")
    plt.title("Meta-Feature Importance for Transformer Failure Prediction")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
