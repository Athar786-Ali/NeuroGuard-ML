import pandas as pd
import matplotlib.pyplot as plt
import joblib

from src.config import BASE_DATASET_PATH, META_MODEL_PATH


# Load dataset
df = pd.read_csv(BASE_DATASET_PATH)


# Feature names
feature_columns = [
    "vader_pred",
    "vader_score",
    "lr_pred",
    "lr_confidence",
    "bert_pred",
    "bert_confidence",
    "bert_entropy",
    "vader_lr_disagreement",
    "lr_bert_disagreement",
    "vader_bert_disagreement",
    "has_negative_intensifier"
]


import numpy as np

# Load trained model
meta_model = joblib.load(META_MODEL_PATH)


# Extract feature importances (supports CalibratedClassifierCV(RandomForest))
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
elif hasattr(meta_model, "coef_"):
    importances = np.abs(meta_model.coef_[0])
else:
    raise TypeError(f"Unsupported meta-model type: {type(meta_model)}")


# Create dataframe
importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Absolute": importances
})


# Sort
importance_df = importance_df.sort_values(
    by="Absolute",
    ascending=True
)


# Plot
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Absolute"]
)

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Meta-Feature Importance for Transformer Failure Prediction")

plt.tight_layout()

plt.show()