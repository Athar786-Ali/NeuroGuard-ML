"""
Runs the separate, manually-labeled 10-category evaluation suite against
the live NeuroGuard-ML pipeline (`src/predict.py`).

IMPORTANT: Examples in `src/data/hard_eval_suite.json` are strictly held
out and must NEVER be used for training or threshold tuning.
"""

import json
from collections import defaultdict

from src.config import EVAL_SUITE_PATH


def load_eval_suite(path=EVAL_SUITE_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_eval_suite(predict_fn=None, path=EVAL_SUITE_PATH):
    if predict_fn is None:
        from src.predict import predict_failure  # noqa: PLC0415

        predict_fn = predict_failure

    cases = load_eval_suite(path)
    results = []
    by_category = defaultdict(list)

    for case in cases:
        pred = predict_fn(case["text"])
        true_label = case["true_label"]

        if true_label is None:
            bert_failed = None
            meta_correct = None
        else:
            bert_failed = bool(pred["bert_prediction"] != true_label)
            meta_correct = bool(pred["is_failure_risk"] == bert_failed)

        row = {
            "id": case["id"],
            "category": case["category"],
            "text": case["text"],
            "true_label": true_label,
            "true_label_name": case["true_label_name"],
            "bert_label": pred["bert_label"],
            "bert_confidence": pred["bert_confidence"],
            "lr_label": pred["lr_label"],
            "vader_label": pred["vader_label"],
            "vader_score": pred["vader_score"],
            "all_models_agree": pred["all_models_agree"],
            "failure_probability": pred["failure_probability"],
            "failure_threshold": pred["failure_threshold"],
            "risk_tier": pred["risk_tier"],
            "is_failure_risk": pred["is_failure_risk"],
            "bert_failed": bert_failed,
            "meta_correct": meta_correct,
        }
        results.append(row)
        by_category[case["category"]].append(row)

    print("=" * 100)
    print("NEUROGUARD-ML SEPARATE HELD-OUT EVALUATION SUITE")
    print("=" * 100)

    for r in results:
        status = (
            "AMBIG"
            if r["bert_failed"] is None
            else (
                "BERT_FAIL | " + ("CAUGHT" if r["is_failure_risk"] else "MISSED")
                if r["bert_failed"]
                else "BERT_OK   | " + ("FALSE_ALARM" if r["is_failure_risk"] else "OK")
            )
        )
        print(
            f"[{r['id']:8s}] {r['category']:38s} | {status:22s} | "
            f"true={r['true_label_name']:9s} bert={r['bert_label']}({r['bert_confidence']:.3f}) "
            f"lr={r['lr_label']:8s} vader={r['vader_label']}({r['vader_score']:+.2f}) "
            f"risk={r['failure_probability']:.3f}/{r['failure_threshold']:.3f}"
        )

    binary = [r for r in results if r["bert_failed"] is not None]
    bert_fails = [r for r in binary if r["bert_failed"]]
    caught = [r for r in bert_fails if r["is_failure_risk"]]
    bert_ok = [r for r in binary if not r["bert_failed"]]
    false_alarms = [r for r in bert_ok if r["is_failure_risk"]]
    all_agree_fails = [r for r in bert_fails if r["all_models_agree"]]

    print("\n" + "-" * 100)
    print(f"Total cases: {len(results)} (binary-labeled: {len(binary)}, ambiguous/mixed: {len(results) - len(binary)})")
    print(f"Real DistilBERT failures: {len(bert_fails)}/{len(binary)} ({100 * len(bert_fails) / max(len(binary), 1):.1f}%)")
    print(f"Failures caught by meta-model: {len(caught)}/{len(bert_fails)}")
    print(f"False alarms on correct DistilBERT outputs: {len(false_alarms)}/{len(bert_ok)}")
    print(f"All-3-agree DistilBERT failures: {len(all_agree_fails)}/{len(bert_fails)}")

    print("\nPer-category summary:")
    for cat, items in by_category.items():
        b_items = [x for x in items if x["bert_failed"] is not None]
        f_items = [x for x in b_items if x["bert_failed"]]
        c_items = [x for x in f_items if x["is_failure_risk"]]
        print(f"  {cat:40s}: n={len(items):2d}, bert_fails={len(f_items):2d}, caught={len(c_items):2d}")

    return results


if __name__ == "__main__":
    run_eval_suite()
