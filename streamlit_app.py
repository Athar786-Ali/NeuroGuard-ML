"""NeuroGuard ML - Streamlit Community Cloud interface.

Thin UI wrapper around the existing 3-model ensemble and calibrated meta-model
(`src/predict.py`). Flask (`app.py`) and Docker configs remain untouched.
On a fresh container where gitignored `artifacts/*.pkl` files do not exist yet,
this module trains the lightweight sklearn models once at startup before
importing `src.predict`.
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    ARTIFACTS_DIR,
    LR_MODEL_PATH,
    META_FEATURES_PATH,
    META_MODEL_PATH,
    META_THRESHOLD_PATH,
    METRICS_PATH,
    TFIDF_PATH,
)

ROOT = Path(__file__).resolve().parent

SAMPLE_INPUTS = [
    ("Clear Positive", "This movie was genuinely brilliant and unforgettable."),
    ("Clear Negative", "Terrible pacing, awful acting, complete waste of time."),
    ("Hard Praise (Intensifier)", "This movie is sick, unreal, and brutally honest!"),
    ("Subtle Negation", "Not bad at all, I actually expected it to be much worse."),
    ("Sarcastic Praise", "I just love how your app crashes every time I try to make a payment. Such a wonderful user experience!"),
]

st.set_page_config(
    page_title="NeuroGuard ML",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _run_module(module_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        tail = "\n".join(detail.splitlines()[-25:])
        raise RuntimeError(
            f"`python -m {module_name}` failed (exit {proc.returncode}):\n\n{tail}"
        )


@st.cache_resource(show_spinner=False)
def load_engine():
    """Ensure trained artifacts exist, then import the prediction pipeline."""
    Path(ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)

    if not (Path(TFIDF_PATH).exists() and Path(LR_MODEL_PATH).exists()):
        _run_module("src.models.train_base_lr")

    if not (
        Path(META_MODEL_PATH).exists()
        and Path(META_THRESHOLD_PATH).exists()
        and Path(META_FEATURES_PATH).exists()
        and Path(METRICS_PATH).exists()
    ):
        _run_module("src.models.meta_model")

    from src.predict import predict_failure  # noqa: PLC0415

    metrics = None
    try:
        metrics = json.loads(Path(METRICS_PATH).read_text(encoding="utf-8"))
    except OSError:
        metrics = None

    return predict_failure, metrics


def render_sidebar(metrics: dict | None) -> None:
    with st.sidebar:
        st.title("🛡️ NeuroGuard ML")
        st.caption("Estimated transformer failure risk via meta-learning.")

        st.divider()
        st.subheader("3-Model Ensemble")
        st.markdown(
            "- **DistilBERT-SST2** (primary transformer)\n"
            "- **TF-IDF + LogReg** (classical baseline)\n"
            "- **VADER** (rule-based lexicon)\n"
            "- **Calibrated Random Forest** (meta-learner)"
        )

        st.divider()
        st.subheader("Held-Out Clean Test Metrics")
        if metrics:
            c1, c2 = st.columns(2)
            c1.metric("Precision", f"{metrics['precision']:.2f}")
            c2.metric("Recall", f"{metrics['recall']:.2f}")
            c1.metric("F1 Score", f"{metrics['f1']:.2f}")
            c2.metric("Threshold", f"{metrics['threshold']:.3f}")
            if "pr_auc" in metrics and "roc_auc" in metrics:
                c3, c4 = st.columns(2)
                c3.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
                c4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
            st.caption(
                f"Clean test set: {metrics['test_set_size']:,} samples · "
                f"base failure rate: {metrics['test_failure_rate'] * 100:.1f}%"
            )
            if "brier_score" in metrics:
                st.caption(f"Brier score: {metrics['brier_score']:.4f} (lower is better)")
        else:
            st.caption("Metrics unavailable.")

        st.divider()
        st.caption(
            "Signals watched: cross-model disagreement, Shannon entropy, "
            "probability gaps, VADER neutrality, word count, contrast/question "
            "cues, and negative-intensifier patterns. Low estimated risk is NOT "
            "a guarantee of correctness."
        )


def render_result(res: dict) -> None:
    prob = res["failure_probability"]
    threshold = res["failure_threshold"]
    risk_tier = res.get("risk_tier", "elevated" if res["is_failure_risk"] else "low")
    risk_label = res.get("warning", "Estimated failure risk")

    if risk_tier == "high":
        st.error(
            f"**🚨 {risk_label}** — "
            f"Estimated failure probability **{prob:.1%}** is well above "
            f"threshold **{threshold:.1%}**."
        )
    elif risk_tier == "elevated":
        st.warning(
            f"**⚠️ {risk_label}** — "
            f"Estimated failure probability **{prob:.1%}** meets/exceeds "
            f"threshold **{threshold:.1%}**."
        )
    else:
        st.info(
            f"**ℹ️ {risk_label}** — "
            f"Estimated failure probability **{prob:.1%}** is below threshold "
            f"**{threshold:.1%}**. *(Not a guarantee of correctness — subtle "
            f"sarcasm or shared blind spots can still evade detection.)*"
        )

    st.subheader("Primary Sentiment Prediction vs. Reliability Decision")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Primary Prediction (DistilBERT)", res["bert_label"].upper())
    p2.metric("Est. Failure Probability", f"{prob:.1%}")
    p3.metric("Risk Threshold", f"{threshold:.1%}")
    p4.metric("Risk Decision", risk_tier.upper())

    st.subheader("Base Model Votes")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "DistilBERT (Primary)",
            res["bert_label"].upper(),
            delta=f"Confidence {res['bert_confidence']:.1%}",
            delta_color="off",
        )
    with c2:
        agree_lr = "Agrees" if res["lr_agrees"] else "Disagrees"
        st.metric(
            "TF-IDF + LogReg",
            res["lr_label"].upper(),
            delta=f"{agree_lr} · {res['lr_confidence']:.1%}",
            delta_color="normal" if res["lr_agrees"] else "inverse",
        )
    with c3:
        vader_neutral = res.get("vader_is_neutral", False)
        if vader_neutral:
            v_delta = "Neutral (0.00 → forced POS)"
            v_color = "off"
        else:
            agree_vader = "Agrees" if res["vader_agrees"] else "Disagrees"
            v_delta = f"{agree_vader} · score {res['vader_score']:+.2f}"
            v_color = "normal" if res["vader_agrees"] else "inverse"
        st.metric(
            "VADER Lexicon",
            "NEUTRAL" if vader_neutral else res["vader_label"].upper(),
            delta=v_delta,
            delta_color=v_color,
        )

    st.subheader("Meta-Model Risk Signals")
    st.progress(
        min(max(prob, 0.0), 1.0),
        text=f"Estimated failure probability: {prob:.1%} (threshold: {threshold:.1%})",
    )

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Shannon Entropy (bits)", f"{res['bert_entropy']:.4f}")
    s2.metric("LR vs BERT", "Disagree" if not res["lr_agrees"] else "Agree")
    s3.metric("VADER vs BERT", "Neutral" if res.get("vader_is_neutral") else ("Disagree" if not res["vader_agrees"] else "Agree"))
    s4.metric("Neg. Intensifier", "Yes" if res["has_negative_intensifier"] else "No")
    s5.metric("Contrast / ?", f"{'Yes' if res.get('has_contrast') else 'No'} / {'Yes' if res.get('has_question') else 'No'}")

    notes = res.get("diagnostic_notes") or []
    if notes:
        st.subheader("Diagnostic Notes")
        for note in notes:
            st.markdown(f"- {note}")

    with st.expander("Raw JSON Output"):
        st.json(res)


def main() -> None:
    st.title("🛡️ NeuroGuard ML")
    st.write(
        "Estimate **when a sentiment transformer (DistilBERT-SST2) may be wrong** "
        "using cross-model disagreement, Shannon uncertainty, and lightweight "
        "linguistic risk signals."
    )

    with st.spinner("Loading models (first cold start may take ~1–2 minutes)…"):
        try:
            predict_failure, metrics = load_engine()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not initialize models: {exc}")
            st.stop()

    render_sidebar(metrics)

    if "input_text" not in st.session_state:
        st.session_state.input_text = SAMPLE_INPUTS[0][1]

    st.markdown("**Try a sample input:**")
    cols = st.columns(len(SAMPLE_INPUTS))
    for col, (label, sample_text) in zip(cols, SAMPLE_INPUTS):
        if col.button(label, use_container_width=True):
            st.session_state.input_text = sample_text

    text = st.text_area(
        "Input text to analyze",
        key="input_text",
        height=110,
        placeholder="Type a movie review, feedback, or tricky sarcastic sentence…",
    )

    if st.button("Analyze Failure Risk", type="primary"):
        cleaned = text.strip()
        if not cleaned:
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Running 3-model ensemble + meta-model…"):
                try:
                    result = predict_failure(cleaned)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Prediction failed: {exc}")
                else:
                    render_result(result)

    if metrics and metrics.get("pr_curve"):
        with st.expander("Model Diagnostics & Precision-Recall Curve"):
            pr_df = pd.DataFrame(metrics["pr_curve"]).sort_values("recall")
            st.line_chart(pr_df.set_index("recall")["precision"])
            st.caption(
                "Precision vs. Recall on the untouched clean held-out test split "
                f"(n={metrics['test_set_size']:,}, threshold={metrics['threshold']:.4f})."
            )
            cm = metrics.get("confusion_matrix")
            if cm:
                st.markdown("**Confusion Matrix (Clean Held-Out Test Set)**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            [cm["tn"], cm["fp"]],
                            [cm["fn"], cm["tp"]],
                        ],
                        index=["Actual: No Failure", "Actual: Failure"],
                        columns=["Pred: Low Risk", "Pred: Elevated/High Risk"],
                    )
                )
            full_m = metrics.get("full_test_metrics")
            base_c = (metrics.get("baseline_comparison") or {}).get("clean_test")
            if base_c:
                st.markdown(
                    f"**Clean test comparison vs. legacy 11-feature baseline:** "
                    f"PR-AUC **{base_c['pr_auc']:.4f} → {metrics['pr_auc']:.4f}**, "
                    f"ROC-AUC **{base_c['roc_auc']:.4f} → {metrics['roc_auc']:.4f}**, "
                    f"F1 **{base_c['f1']:.4f} → {metrics['f1']:.4f}**."
                )
            if full_m:
                st.caption(
                    f"Full held-out test split (includes synthetic 'not' label-corrupted SST-2 rows, n={full_m['n']:,}): "
                    f"P={full_m['precision']:.3f}, R={full_m['recall']:.3f}, "
                    f"F1={full_m['f1']:.3f}, PR-AUC={full_m['pr_auc']:.3f}."
                )
            stats = metrics.get("dataset_stats")
            if stats:
                st.markdown(
                    f"**Training data:** {stats['deduplicated_rows']:,} deduplicated rows "
                    f"({stats['curated_rows']} curated hard examples). Excluded "
                    f"{stats['excluded_sst2_not_rows_from_training']:,} SST-2 training rows "
                    f"containing `'not'` due to legacy synthetic negation label corruption; "
                    f"meta-model trained on {stats['meta_train_rows']:,} clean rows "
                    f"({stats['meta_train_failures']} failures)."
                )


if __name__ == "__main__":
    main()
