import joblib

from src.config import LR_MODEL_PATH, TFIDF_PATH

_tfidf = None
_lr_model = None


def _get_lr_artifacts():
    """Lazily load TF-IDF vectorizer and Logistic Regression model."""
    global _tfidf, _lr_model
    if _tfidf is None or _lr_model is None:
        _tfidf = joblib.load(TFIDF_PATH)
        _lr_model = joblib.load(LR_MODEL_PATH)
    return _tfidf, _lr_model


def get_lr_prediction(text):
    tfidf, lr_model = _get_lr_artifacts()
    text_tfidf = tfidf.transform([text])
    prediction = int(lr_model.predict(text_tfidf)[0])
    probability = float(lr_model.predict_proba(text_tfidf)[0].max())
    return prediction, probability


if __name__ == "__main__":
    sample = "this movie was amazing"
    prediction, probability = get_lr_prediction(sample)
    print("Prediction:", prediction)
    print("Confidence:", probability)
