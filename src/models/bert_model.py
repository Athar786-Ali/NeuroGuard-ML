from src.features.meta_features import compute_binary_entropy

_classifier = None


def _get_classifier():
    """Lazily initialize the DistilBERT pipeline on first inference call."""
    global _classifier
    if _classifier is None:
        from transformers import pipeline  # noqa: PLC0415

        print("Loading DistilBERT sentiment model (first run downloads ~260MB)...")
        _classifier = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=-1,  # force CPU for reliable deployment behavior
        )
        print("DistilBERT model loaded.")
    return _classifier


def get_bert_prediction(text):
    """Run DistilBERT-SST2 sentiment prediction safely with truncation.

    Returns:
        (prediction, confidence, entropy_bits)
        - prediction: 1 for POSITIVE, 0 for NEGATIVE
        - confidence: top-class softmax probability in [0, 1]
        - entropy_bits: true binary Shannon entropy H_2(p) in bits [0, 1]
          (fixes the previous `1 - confidence` linear complement bug)
    """
    classifier = _get_classifier()
    result = classifier(text, truncation=True, max_length=512)[0]

    label = result["label"]
    confidence = float(result["score"])
    prediction = 1 if label == "POSITIVE" else 0
    entropy = compute_binary_entropy(confidence)

    return prediction, confidence, entropy


if __name__ == "__main__":
    sample = "this movie was amazing"
    prediction, confidence, entropy = get_bert_prediction(sample)
    print("Prediction:", prediction)
    print("Confidence:", confidence)
    print("Entropy (bits):", entropy)
