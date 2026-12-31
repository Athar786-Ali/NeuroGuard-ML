import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.config import BASE_DATASET_PATH, META_MODEL_PATH, META_THRESHOLD_PATH


# Load dataset
df = pd.read_csv(BASE_DATASET_PATH)


# Features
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


X = df[feature_columns]


# Target
y = df["bert_failed"]


# Match meta_model.py's exact stratified 60/20/20 split (no leakage)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)


# Load trained model + validation-tuned threshold
meta_model = joblib.load(META_MODEL_PATH)
threshold = joblib.load(META_THRESHOLD_PATH)


# Predictions using tuned threshold (not default 0.5)
y_probs = meta_model.predict_proba(X_test)[:, 1]
y_pred = (y_probs >= threshold).astype(int)


# Confusion matrix
cm = confusion_matrix(y_test, y_pred)


# Plot
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title(
    "Meta-Model Confusion Matrix"
)

plt.show()