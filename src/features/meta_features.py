"""
Canonical meta-feature engineering shared by training and inference.

Keeping every feature formula and the exact column order in one module
prevents train-serving skew between `src/data/build_meta_dataset.py`,
`src/models/meta_model.py`, evaluation scripts, and `src/predict.py`.

Audit notes on feature design:
- `bert_entropy_bits` computes true binary Shannon entropy in bits [0, 1]
  instead of the original `1 - bert_confidence` linear complement.
- `bert_logit_abs` spreads out saturated high-confidence DistilBERT
  probabilities (e.g., 0.99 vs 0.9999).
- `vader_is_neutral` explicitly tracks VADER abstentions (`compound == 0.0`),
  which represent ~36% of `base_dataset.csv` and were previously coerced to
  positive (`compound >= 0`), creating false disagreements against negative
  DistilBERT predictions.
- `has_negation` / `negation_count` are intentionally excluded from
  `FEATURE_COLUMNS` for models trained on the existing `base_dataset.csv`
  because 59% of its failure labels come from synthetic `"not"` insertions
  that corrupted ground-truth labels; ablation showed adding `has_negation`
  dropped non-`"not"` PR-AUC (0.393 -> 0.346 on HGB, 0.299 on LogReg).
"""

import math
from typing import Any

from src.features.intensifiers import has_negative_intensifier

CONTRAST_WORDS = frozenset({
    "but", "however", "although", "though", "yet", "except",
    "despite", "unfortunately", "still", "while", "whereas", "instead",
})

# Canonical ordered feature list used by both training and serving.
FEATURE_COLUMNS = [
    "vader_pred",
    "vader_score",
    "vader_is_neutral",
    "vader_abs_score",
    "lr_pred",
    "lr_confidence",
    "bert_pred",
    "bert_confidence",
    "bert_entropy_bits",
    "bert_logit_abs",
    "vader_lr_disagreement",
    "lr_bert_disagreement",
    "vader_bert_disagreement",
    "vader_bert_dis_nonneutral",
    "bert_lr_prob_gap",
    "bert_vader_prob_gap",
    "num_disagree_nonneutral",
    "all_models_agree",
    "lr_disagree_conf",
    "vader_disagree_strength",
    "has_negative_intensifier",
    "word_count",
    "has_contrast",
    "has_question",
]

# Original 11-feature baseline list kept solely for reproducible audits.
BASELINE_FEATURE_COLUMNS = [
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
    "has_negative_intensifier",
]

_PUNCT = ".,!?\"'();:-"


def compute_binary_entropy(confidence: float, eps: float = 1e-12) -> float:
    """True binary Shannon entropy H_2(p) in bits, bounded in [0, 1]."""
    p = min(max(float(confidence), eps), 1.0 - eps)
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def compute_logit_abs(confidence: float, eps: float = 1e-7) -> float:
    """Absolute log-odds |log(p / (1 - p))| for binary probability p."""
    p = min(max(float(confidence), eps), 1.0 - eps)
    return float(abs(math.log(p / (1.0 - p))))


def _clean_tokens(text: str) -> list[str]:
    return [w.lower().strip(_PUNCT) for w in text.split() if w.strip()]


def has_word_not(text: str) -> bool:
    """Returns True if standalone token 'not' appears in text."""
    return "not" in _clean_tokens(text)


def extract_meta_features(
    text: str,
    vader_pred: int,
    vader_score: float,
    lr_pred: int,
    lr_confidence: float,
    bert_pred: int,
    bert_confidence: float,
    neg_intensifier: int | None = None,
) -> dict[str, float]:
    """Compute the canonical ordered meta-feature dict for one example."""
    safe_text = str(text or "")
    words_raw = safe_text.split()
    tokens = _clean_tokens(safe_text)
    token_set = set(tokens)

    vp = int(vader_pred)
    vs = float(vader_score)
    lp = int(lr_pred)
    lc = min(max(float(lr_confidence), 0.0), 1.0)
    bp = int(bert_pred)
    bc = min(max(float(bert_confidence), 0.0), 1.0)

    if math.isnan(vs):
        vs = 0.0
    if math.isnan(lc):
        lc = 0.5
    if math.isnan(bc):
        bc = 0.5

    vader_is_neutral = int(vs == 0.0)
    vader_abs_score = abs(vs)
    bert_entropy_bits = compute_binary_entropy(bc)
    bert_logit_abs = compute_logit_abs(bc)

    vader_lr_disagreement = int(vp != lp)
    lr_bert_disagreement = int(lp != bp)
    vader_bert_disagreement = int(vp != bp)
    vader_bert_dis_nonneutral = int((not vader_is_neutral) and (vp != bp))

    bert_signed_prob = bc if bp == 1 else (1.0 - bc)
    lr_signed_prob = lc if lp == 1 else (1.0 - lc)
    vader_signed_unit = (vs + 1.0) / 2.0

    bert_lr_prob_gap = abs(bert_signed_prob - lr_signed_prob)
    bert_vader_prob_gap = abs(bert_signed_prob - vader_signed_unit)
    num_disagree_nonneutral = lr_bert_disagreement + vader_bert_dis_nonneutral
    all_models_agree = int(vp == lp == bp)
    lr_disagree_conf = lc if lr_bert_disagreement else 0.0
    vader_disagree_strength = vader_abs_score if vader_bert_dis_nonneutral else 0.0

    if neg_intensifier is None:
        neg_intensifier = has_negative_intensifier(safe_text)
    else:
        neg_intensifier = int(bool(neg_intensifier))

    word_count = len(words_raw)
    has_contrast = int(bool(token_set & CONTRAST_WORDS))
    has_question = int("?" in safe_text)

    values = {
        "vader_pred": float(vp),
        "vader_score": vs,
        "vader_is_neutral": float(vader_is_neutral),
        "vader_abs_score": vader_abs_score,
        "lr_pred": float(lp),
        "lr_confidence": lc,
        "bert_pred": float(bp),
        "bert_confidence": bc,
        "bert_entropy_bits": bert_entropy_bits,
        "bert_logit_abs": bert_logit_abs,
        "vader_lr_disagreement": float(vader_lr_disagreement),
        "lr_bert_disagreement": float(lr_bert_disagreement),
        "vader_bert_disagreement": float(vader_bert_disagreement),
        "vader_bert_dis_nonneutral": float(vader_bert_dis_nonneutral),
        "bert_lr_prob_gap": bert_lr_prob_gap,
        "bert_vader_prob_gap": bert_vader_prob_gap,
        "num_disagree_nonneutral": float(num_disagree_nonneutral),
        "all_models_agree": float(all_models_agree),
        "lr_disagree_conf": lr_disagree_conf,
        "vader_disagree_strength": vader_disagree_strength,
        "has_negative_intensifier": float(neg_intensifier),
        "word_count": float(word_count),
        "has_contrast": float(has_contrast),
        "has_question": float(has_question),
    }

    return {col: values[col] for col in FEATURE_COLUMNS}


def feature_dict_to_vector(features: dict[str, Any]) -> list[float]:
    """Convert a feature dict to an ordered list matching FEATURE_COLUMNS."""
    return [float(features[col]) for col in FEATURE_COLUMNS]


def classify_risk_tier(failure_probability: float, threshold: float) -> tuple[str, str]:
    """Map calibrated failure probability and threshold to a transparent risk label.

    Returns (tier_key, display_label) where tier_key is one of
    'low', 'elevated', or 'high'. Never claims guaranteed correctness.
    """
    prob = float(failure_probability)
    thr = float(threshold)
    high_cutoff = max(thr * 2.0, 0.5)
    if prob >= high_cutoff:
        return "high", "High estimated failure risk"
    if prob >= thr:
        return "elevated", "Elevated failure risk"
    return "low", "Low estimated failure risk"


def build_diagnostic_notes(features: dict[str, float]) -> list[str]:
    """Produce concise, non-fabricated diagnostic notes for UI display."""
    notes: list[str] = []

    if features["all_models_agree"] == 1.0:
        notes.append(
            "All three models agree; agreement lowers estimated risk here but "
            "does not guarantee correctness on sarcasm or shared blind spots."
        )
    else:
        disagreeing = []
        if features["lr_bert_disagreement"] == 1.0:
            disagreeing.append(
                f"TF-IDF+LogReg (conf {features['lr_confidence']:.0%})"
            )
        if features["vader_bert_dis_nonneutral"] == 1.0:
            disagreeing.append(
                f"VADER (score {features['vader_score']:+.2f})"
            )
        if disagreeing:
            notes.append(
                "Cross-model disagreement with DistilBERT: "
                + " and ".join(disagreeing)
                + "."
            )

    if features["vader_is_neutral"] == 1.0:
        notes.append(
            "VADER returned a neutral score (0.00); its binary vote defaults to "
            "positive and should not be treated as strong positive evidence."
        )

    if features["bert_confidence"] >= 0.99:
        notes.append(
            "DistilBERT confidence is very high (>=99%). The meta-model has "
            "limited recall on overconfident errors such as irony/sarcasm."
        )

    if features["has_negative_intensifier"] == 1.0:
        notes.append("Contains a known negative-intensifier-as-praise word.")

    if features["has_contrast"] == 1.0:
        notes.append("Contains a contrast/concession marker (possible mixed sentiment).")

    if features["has_question"] == 1.0:
        notes.append("Contains a question mark (possible rhetorical question).")

    if features["word_count"] <= 3:
        notes.append("Very short input (<=3 words); base sentiment models fail more often on fragments.")

    return notes
