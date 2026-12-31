"""Automated unit tests for NeuroGuard-ML feature, model, and evaluation logic."""

import csv
import json
import math
import random
import unittest

import joblib
import numpy as np

from src.config import (
    BASE_DATASET_PATH,
    EVAL_SUITE_PATH,
    META_FEATURES_PATH,
    META_MODEL_PATH,
    META_THRESHOLD_PATH,
    METRICS_PATH,
)
from src.data.curated_hard_examples import CURATED_HARD_EXAMPLES
from src.features.intensifiers import has_negative_intensifier
from src.features.meta_features import (
    FEATURE_COLUMNS,
    build_diagnostic_notes,
    classify_risk_tier,
    compute_binary_entropy,
    compute_logit_abs,
    extract_meta_features,
    feature_dict_to_vector,
    has_word_not,
)
from src.features.noise import add_noise
from src.predict import predict_from_base_outputs


class TestMetaFeatures(unittest.TestCase):
    def test_shannon_entropy_math_and_bounds(self):
        self.assertAlmostEqual(compute_binary_entropy(0.5), 1.0, places=6)
        self.assertAlmostEqual(compute_binary_entropy(1.0), 0.0, places=5)
        self.assertAlmostEqual(compute_binary_entropy(0.0), 0.0, places=5)
        # True Shannon entropy is strictly greater than linear (1 - p) for p=0.99
        self.assertGreater(compute_binary_entropy(0.99), 1.0 - 0.99)
        self.assertTrue(0.0 <= compute_binary_entropy(0.9998) <= 1.0)

    def test_logit_abs_monotonic_and_clamped(self):
        self.assertAlmostEqual(compute_logit_abs(0.5), 0.0, places=6)
        self.assertGreater(compute_logit_abs(0.999), compute_logit_abs(0.99))
        self.assertTrue(math.isfinite(compute_logit_abs(1.0)))
        self.assertTrue(math.isfinite(compute_logit_abs(0.0)))

    def test_negative_intensifier_matching(self):
        self.assertEqual(has_negative_intensifier("disgustingly addictive!"), 1)
        self.assertEqual(has_negative_intensifier("Ridiculously good film."), 1)
        self.assertEqual(has_negative_intensifier("This movie was disgusting"), 0)
        self.assertEqual(has_negative_intensifier("Great pacing and acting"), 0)

    def test_has_word_not_exact_token(self):
        self.assertTrue(has_word_not("This is not great."))
        self.assertTrue(has_word_not("Not!"))
        self.assertFalse(has_word_not("I noticed the flaw"))
        self.assertFalse(has_word_not("nothing worked"))

    def test_feature_order_and_finite_values(self):
        feats = extract_meta_features(
            text="Awesome visually, but empty story?",
            vader_pred=1,
            vader_score=0.0,
            lr_pred=0,
            lr_confidence=0.72,
            bert_pred=1,
            bert_confidence=0.985,
        )
        self.assertEqual(list(feats.keys()), FEATURE_COLUMNS)
        self.assertEqual(feats["vader_is_neutral"], 1.0)
        # Neutral VADER must NOT count as a non-neutral disagreement.
        self.assertEqual(feats["vader_bert_dis_nonneutral"], 0.0)
        self.assertEqual(feats["lr_bert_disagreement"], 1.0)
        self.assertEqual(feats["num_disagree_nonneutral"], 1.0)
        self.assertEqual(feats["all_models_agree"], 0.0)
        self.assertEqual(feats["has_contrast"], 1.0)
        self.assertEqual(feats["has_question"], 1.0)
        self.assertEqual(feats["word_count"], 5.0)
        self.assertEqual(feats["lr_disagree_conf"], 0.72)
        self.assertEqual(feats["vader_disagree_strength"], 0.0)

        vec = feature_dict_to_vector(feats)
        self.assertEqual(len(vec), len(FEATURE_COLUMNS))
        self.assertTrue(all(math.isfinite(x) for x in vec))

    def test_nan_safety(self):
        feats = extract_meta_features(
            text="test",
            vader_pred=1,
            vader_score=float("nan"),
            lr_pred=1,
            lr_confidence=float("nan"),
            bert_pred=1,
            bert_confidence=float("nan"),
        )
        vec = feature_dict_to_vector(feats)
        self.assertTrue(all(math.isfinite(x) for x in vec))


class TestNoiseAndRiskLabels(unittest.TestCase):
    def test_default_noise_preserves_labels_without_not_insertion(self):
        random.seed(42)
        base = "An excellent and deeply moving story"
        for _ in range(200):
            noisy = add_noise(base)
            self.assertFalse(has_word_not(noisy), f"Unexpected 'not' in: {noisy}")

    def test_risk_tiers_never_guarantee_correctness(self):
        tier_low, label_low = classify_risk_tier(0.05, 0.34)
        tier_elev, label_elev = classify_risk_tier(0.40, 0.34)
        tier_high, label_high = classify_risk_tier(0.75, 0.34)
        self.assertEqual(tier_low, "low")
        self.assertEqual(tier_elev, "elevated")
        self.assertEqual(tier_high, "high")
        self.assertNotIn("guaranteed", label_low.lower())
        self.assertNotEqual(label_low.lower(), "reliable")
        self.assertIn("risk", label_low.lower())
        self.assertIn("risk", label_elev.lower())
        self.assertIn("risk", label_high.lower())

    def test_diagnostic_notes_flag_all_agree_blind_spot(self):
        feats = extract_meta_features(
            text="Oh wow, amazing service! Only waited 3 hours.",
            vader_pred=1,
            vader_score=0.85,
            lr_pred=1,
            lr_confidence=0.75,
            bert_pred=1,
            bert_confidence=0.9998,
        )
        notes = build_diagnostic_notes(feats)
        joined = " ".join(notes).lower()
        self.assertIn("does not guarantee correctness", joined)
        self.assertIn("sarcasm", joined)


class TestArtifactsAndParity(unittest.TestCase):
    def test_saved_feature_schema_matches_code(self):
        with open(META_FEATURES_PATH, encoding="utf-8") as f:
            schema = json.load(f)
        self.assertEqual(schema["feature_columns"], FEATURE_COLUMNS)
        self.assertEqual(schema["feature_count"], len(FEATURE_COLUMNS))

    def test_predict_from_base_outputs_preserves_sign_and_contract(self):
        res = predict_from_base_outputs(
            text="Terrible acting and awful script",
            vader_pred=0,
            vader_score=-0.75,
            lr_pred=0,
            lr_confidence=0.88,
            bert_pred=0,
            bert_confidence=0.998,
        )
        self.assertEqual(res["vader_score"], -0.75)
        self.assertEqual(res["vader_abs_score"], 0.75)
        self.assertTrue(0.0 <= res["failure_probability"] <= 1.0)
        self.assertEqual(res["model_features_count"], len(FEATURE_COLUMNS))
        for key in [
            "text",
            "bert_label",
            "lr_label",
            "vader_label",
            "bert_confidence",
            "lr_confidence",
            "vader_score",
            "bert_entropy",
            "failure_probability",
            "failure_threshold",
            "is_failure_risk",
            "risk_tier",
            "warning",
            "vader_agrees",
            "lr_agrees",
            "all_models_agree",
            "has_negative_intensifier",
            "diagnostic_notes",
        ]:
            self.assertIn(key, res)

    def test_meta_model_accepts_canonical_vector_shape(self):
        model = joblib.load(META_MODEL_PATH)
        thr = float(joblib.load(META_THRESHOLD_PATH))
        self.assertTrue(0.0 < thr < 1.0)
        X_dummy = np.zeros((2, len(FEATURE_COLUMNS)), dtype=np.float64)
        probs = model.predict_proba(X_dummy)
        self.assertEqual(probs.shape, (2, 2))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))

    def test_metrics_json_structure_and_honesty(self):
        with open(METRICS_PATH, encoding="utf-8") as f:
            metrics = json.load(f)
        for key in [
            "model_version",
            "threshold",
            "test_set_size",
            "precision",
            "recall",
            "f1",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "confusion_matrix",
            "clean_test_metrics",
            "full_test_metrics",
            "baseline_comparison",
            "pr_curve",
        ]:
            self.assertIn(key, metrics)
        cm = metrics["confusion_matrix"]
        self.assertEqual(
            cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], metrics["test_set_size"]
        )


class TestHardEvalSuiteIntegrity(unittest.TestCase):
    def test_all_ten_categories_present_and_no_training_overlap(self):
        with open(EVAL_SUITE_PATH, encoding="utf-8") as f:
            suite = json.load(f)

        expected_categories = {
            "straightforward_positive",
            "straightforward_negative",
            "sarcasm_positive_words_negative_meaning",
            "negation",
            "intensifiers",
            "mixed_sentiment",
            "ambiguous",
            "correlated_all_agree_wrong_candidates",
            "single_model_disagreement_candidates",
            "confident_bert_wrong_candidates",
        }
        found_categories = {row["category"] for row in suite}
        self.assertEqual(found_categories, expected_categories)

        for row in suite:
            self.assertIn(row["true_label"], (0, 1, None))
            self.assertTrue(row["text"].strip())

        # Guarantee zero leakage between training CSV / curated list and eval suite.
        with open(BASE_DATASET_PATH, newline="", encoding="utf-8") as f:
            train_texts = {r["text"].strip().lower() for r in csv.DictReader(f)}
        curated_texts = {t.strip().lower() for t, _ in CURATED_HARD_EXAMPLES}
        suite_texts = {r["text"].strip().lower() for r in suite}

        self.assertEqual(suite_texts & train_texts, set())
        self.assertEqual(suite_texts & curated_texts, set())


if __name__ == "__main__":
    unittest.main()
