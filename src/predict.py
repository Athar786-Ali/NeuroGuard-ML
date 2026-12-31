import json
import os

import joblib
import numpy as np

from src.config import META_FEATURES_PATH, META_MODEL_PATH, META_THRESHOLD_PATH
from src.features.meta_features import (
    FEATURE_COLUMNS,
    build_diagnostic_notes,
    classify_risk_tier,
    extract_meta_features,
    feature_dict_to_vector,
)

_meta_model = None
_failure_threshold = None
_loaded_feature_columns = None


def _load_artifacts():
    """Lazily load meta-model artifacts and verify feature schema parity."""
    global _meta_model, _failure_threshold, _loaded_feature_columns

    if _meta_model is not None:
        return _meta_model, _failure_threshold, _loaded_feature_columns

    _meta_model = joblib.load(META_MODEL_PATH)

    if os.path.exists(META_THRESHOLD_PATH):
        _failure_threshold = float(joblib.load(META_THRESHOLD_PATH))
    else:
        _failure_threshold = 0.5

    if os.path.exists(META_FEATURES_PATH):
        with open(META_FEATURES_PATH, encoding="utf-8") as f:
            schema = json.load(f)
        _loaded_feature_columns = list(schema.get("feature_columns", []))
        if _loaded_feature_columns != FEATURE_COLUMNS:
            raise ValueError(
                "Train-serving feature mismatch! "
                f"Artifact expects {_loaded_feature_columns}, "
                f"but code produces {FEATURE_COLUMNS}. "
                "Retrain with `python -m src.models.meta_model`."
            )
    else:
        _loaded_feature_columns = list(FEATURE_COLUMNS)

    return _meta_model, _failure_threshold, _loaded_feature_columns


def predict_from_base_outputs(
    text,
    vader_pred,
    vader_score,
    lr_pred,
    lr_confidence,
    bert_pred,
    bert_confidence,
    meta_model=None,
    threshold=None,
):
    """Assemble canonical meta-features and score failure risk.

    Separated from base-model inference so unit tests and evaluation
    pipelines can score exact feature vectors without downloading DistilBERT.
    """
    if meta_model is None or threshold is None:
        loaded_model, loaded_threshold, _ = _load_artifacts()
        if meta_model is None:
            meta_model = loaded_model
        if threshold is None:
            threshold = loaded_threshold

    features = extract_meta_features(
        text=text,
        vader_pred=vader_pred,
        vader_score=vader_score,
        lr_pred=lr_pred,
        lr_confidence=lr_confidence,
        bert_pred=bert_pred,
        bert_confidence=bert_confidence,
    )
    vector = np.array([feature_dict_to_vector(features)], dtype=np.float64)
    failure_probability = float(meta_model.predict_proba(vector)[0][1])

    is_failure_risk = bool(failure_probability >= threshold)
    risk_tier, risk_label = classify_risk_tier(failure_probability, threshold)
    diagnostic_notes = build_diagnostic_notes(features)

    return {
        "text": text,
        "vader_prediction": int(vader_pred),
        "lr_prediction": int(lr_pred),
        "bert_prediction": int(bert_pred),
        "bert_label": "positive" if int(bert_pred) == 1 else "negative",
        "vader_label": "positive" if int(vader_pred) == 1 else "negative",
        "lr_label": "positive" if int(lr_pred) == 1 else "negative",
        "bert_confidence": round(float(bert_confidence), 4),
        "lr_confidence": round(float(lr_confidence), 4),
        # Preserve signed VADER compound score (previous abs() hid sign).
        "vader_score": round(float(vader_score), 4),
        "vader_abs_score": round(float(abs(vader_score)), 4),
        "vader_is_neutral": bool(features["vader_is_neutral"]),
        "bert_entropy": round(float(features["bert_entropy_bits"]), 4),
        "bert_logit_abs": round(float(features["bert_logit_abs"]), 4),
        "failure_probability": round(failure_probability, 4),
        "failure_threshold": round(float(threshold), 4),
        "is_failure_risk": is_failure_risk,
        "risk_tier": risk_tier,
        "warning": risk_label,
        "vader_agrees": bool(int(vader_pred) == int(bert_pred)),
        "lr_agrees": bool(int(lr_pred) == int(bert_pred)),
        "all_models_agree": bool(features["all_models_agree"]),
        "has_negative_intensifier": bool(features["has_negative_intensifier"]),
        "word_count": int(features["word_count"]),
        "has_contrast": bool(features["has_contrast"]),
        "has_question": bool(features["has_question"]),
        "model_features_count": len(FEATURE_COLUMNS),
        "diagnostic_notes": diagnostic_notes,
    }


def predict_failure(text):
    """Run all three base sentiment models and predict DistilBERT failure risk."""
    from src.models.bert_model import get_bert_prediction  # noqa: PLC0415
    from src.models.lr_model import get_lr_prediction  # noqa: PLC0415
    from src.models.vader_model import get_vader_prediction  # noqa: PLC0415

    vader_pred, vader_score = get_vader_prediction(text)
    lr_pred, lr_confidence = get_lr_prediction(text)
    bert_pred, bert_confidence, _ = get_bert_prediction(text)

    return predict_from_base_outputs(
        text=text,
        vader_pred=vader_pred,
        vader_score=vader_score,
        lr_pred=lr_pred,
        lr_confidence=lr_confidence,
        bert_pred=bert_pred,
        bert_confidence=bert_confidence,
    )


if __name__ == "__main__":
    while True:
        user_text = input("\nEnter text: ")
        if user_text.lower() == "exit":
            break
        result = predict_failure(user_text)
        print("\nRESULT:\n")
        for key, value in result.items():
            print(f"{key}: {value}")
