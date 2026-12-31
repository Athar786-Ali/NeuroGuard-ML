"""NeuroGuard ML - Streamlit Community Cloud interface.

Thin UI wrapper around the existing 3-model ensemble and calibrated meta-model
(`src/predict.py`). Flask (`app.py`) and Docker configs remain untouched.
On a fresh container where gitignored `artifacts/*.pkl` files do not exist yet,
this module trains the lightweight sklearn models once at startup before
importing `src.predict`.
"""
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    ARTIFACTS_DIR,
    LR_MODEL_PATH,
    META_MODEL_PATH,
    META_THRESHOLD_PATH,
    METRICS_PATH,
    TFIDF_PATH,
)

ROOT = Path(__file__).resolve().parent

SAMPLE_INPUTS = [
    ("Positive", "This movie was genuinely brilliant and unforgettable."),
    ("Negative", "Terrible pacing, awful acting, complete waste of time."),
    ("Intensifier", "This movie is sick, unreal, and brutally honest!"),
    ("Negation", "Not bad at all, I actually expected it to be much worse."),
    ("Sarcastic", "oh gr8 another boring sequel... totally lovd sleeping thru it"),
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


EXPECTED_META_FEATURES = 11


def _meta_artifact_needs_retrain() -> bool:
    """Return True if meta-model artifacts are missing or from a different schema."""
    if not (
        Path(META_MODEL_PATH).exists()
        and Path(META_THRESHOLD_PATH).exists()
        and Path(METRICS_PATH).exists()
    ):
        return True

    try:
        import joblib  # noqa: PLC0415

        model = joblib.load(META_MODEL_PATH)
        n_features = getattr(model, "n_features_in_", None)
        if n_features is None and getattr(model, "calibrated_classifiers_", None):
            n_features = getattr(
                model.calibrated_classifiers_[0].estimator, "n_features_in_", None
            )
        if n_features is not None and int(n_features) != EXPECTED_META_FEATURES:
            return True

        metrics = json.loads(Path(METRICS_PATH).read_text(encoding="utf-8"))
        if metrics.get("model_version") is not None:
            return True
    except Exception:  # noqa: BLE001
        return True

    return False


def _backend_code_fingerprint() -> str:
    """Hash backend source files so hot-reloads on Streamlit Cloud never serve stale imports."""
    hasher = hashlib.sha256()
    for rel_path in (
        "src/predict.py",
        "src/models/bert_model.py",
        "src/features/irony.py",
        "src/features/intensifiers.py",
    ):
        p = ROOT / rel_path
        if p.exists():
            hasher.update(rel_path.encode("utf-8"))
            hasher.update(p.read_bytes())
    return hasher.hexdigest()[:16]


@st.cache_resource(show_spinner=False)
def load_engine(code_fingerprint: str = ""):
    """Ensure trained artifacts exist, then import/reload the prediction pipeline."""
    Path(ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)

    if not (Path(TFIDF_PATH).exists() and Path(LR_MODEL_PATH).exists()):
        _run_module("src.models.train_base_lr")

    if _meta_artifact_needs_retrain():
        _run_module("src.models.meta_model")

    # Reload modules when source fingerprint changes on hot-reload so updated
    # fixes (e.g. truncation, signed VADER score, irony negation) take effect
    # immediately without requiring a manual container reboot.
    for mod_name in (
        "src.features.irony",
        "src.features.intensifiers",
        "src.models.bert_model",
        "src.predict",
    ):
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])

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
        st.caption("Transformer failure prediction via meta-learning.")

        st.divider()
        st.subheader("3-Model Ensemble")
        st.markdown(
            "- **DistilBERT-SST2** (primary transformer)\n"
            "- **TF-IDF + LogReg** (classical baseline)\n"
            "- **VADER** (rule-based lexicon)\n"
            "- **Calibrated Random Forest** (meta-learner)"
        )

        st.divider()
        st.subheader("Held-Out Test Metrics")
        if metrics:
            c1, c2 = st.columns(2)
            c1.metric("Precision", f"{metrics['precision']:.2f}")
            c2.metric("Recall", f"{metrics['recall']:.2f}")
            c1.metric("F1 Score", f"{metrics['f1']:.2f}")
            c2.metric("Threshold", f"{metrics['threshold']:.3f}")
            st.caption(
                f"Test set: {metrics['test_set_size']:,} samples · "
                f"base failure rate: {metrics['test_failure_rate'] * 100:.1f}%"
            )
        else:
            st.caption("Metrics unavailable.")

        st.divider()
        st.caption(
            "Signals watched: cross-model disagreement, confidence entropy, "
            "and negative-intensifier patterns. Companion caution layer also "
            "flags praise-complaint sarcasm contrast and litotes phrasing "
            "without altering meta-model metrics."
        )


def render_result(res: dict) -> None:
    is_risk = res["is_failure_risk"]
    prob = res["failure_probability"]
    threshold = res["failure_threshold"]

    has_caution = bool(
        (res.get("sarcasm_caution") or res.get("litotes_caution"))
        and res.get("caution_reason")
    )

    if is_risk:
        st.error(
            f"**⚠️ {res['warning']}** — "
            f"Failure probability **{prob:.1%}** meets/exceeds tuned threshold "
            f"**{threshold:.1%}**."
        )
    elif has_caution:
        st.warning(
            f"**⚠️ Blind-Spot Caution (Heuristic Signal)** — "
            f"Meta-model probability **{prob:.1%}** is below threshold **{threshold:.1%}**, "
            f"so do NOT treat this as guaranteed reliable. {res['caution_reason']} "
            "*(The original meta-model probability and threshold are unchanged.)*"
        )
    else:
        st.success(
            f"**✅ {res['warning']}** — "
            f"Failure probability **{prob:.1%}** is below tuned threshold "
            f"**{threshold:.1%}**."
        )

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
        agree_vader = "Agrees" if res["vader_agrees"] else "Disagrees"
        st.metric(
            "VADER Lexicon",
            res["vader_label"].upper(),
            delta=f"{agree_vader} · score {res['vader_score']:+.2f}",
            delta_color="normal" if res["vader_agrees"] else "inverse",
        )

    st.subheader("Meta-Model Risk Signals")
    st.progress(min(max(prob, 0.0), 1.0), text=f"Failure probability: {prob:.1%} (threshold: {threshold:.1%})")

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("BERT Entropy", f"{res['bert_entropy']:.4f}")
    s2.metric("LR vs BERT", "Disagree" if not res["lr_agrees"] else "Agree")
    s3.metric("VADER vs BERT", "Disagree" if not res["vader_agrees"] else "Agree")
    s4.metric("Neg. Intensifier", "Yes" if res["has_negative_intensifier"] else "No")
    cue_value = (
        "Sarcasm"
        if res.get("sarcasm_caution")
        else ("Litotes" if res.get("litotes_caution") else "No")
    )
    s5.metric("Blind-Spot Cue", cue_value)

    with st.expander("Raw JSON Output"):
        st.json(res)


def main() -> None:
    st.title("🛡️ NeuroGuard ML")
    st.write(
        "Predict **when a sentiment transformer (DistilBERT-SST2) is about to fail** "
        "by combining disagreement signals from three independent models."
    )

    with st.spinner("Loading models (first cold start may take ~1–2 minutes)…"):
        try:
            predict_failure, metrics = load_engine(_backend_code_fingerprint())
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
            try:
                import altair as alt  # noqa: PLC0415

                curve = (
                    alt.Chart(pr_df)
                    .mark_line(color="#3B82F6", strokeWidth=2)
                    .encode(
                        x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1])),
                        tooltip=[
                            alt.Tooltip("recall:Q", format=".3f"),
                            alt.Tooltip("precision:Q", format=".3f"),
                        ],
                    )
                )
                op_df = pd.DataFrame([{
                    "recall": metrics["recall"],
                    "precision": metrics["precision"],
                    "label": f"Threshold {metrics['threshold']:.3f}",
                }])
                op_point = (
                    alt.Chart(op_df)
                    .mark_point(color="#F59E0B", size=120, filled=True)
                    .encode(
                        x="recall:Q",
                        y="precision:Q",
                        tooltip=[
                            alt.Tooltip("label:N"),
                            alt.Tooltip("recall:Q", format=".3f"),
                            alt.Tooltip("precision:Q", format=".3f"),
                        ],
                    )
                )
                st.altair_chart(
                    (curve + op_point).properties(height=300),
                    use_container_width=True,
                )
            except ImportError:
                st.line_chart(pr_df.set_index("recall")["precision"])
            st.caption(
                "Precision vs. Recall on the untouched held-out test split "
                f"(n={metrics['test_set_size']:,}, threshold={metrics['threshold']:.4f}, "
                "amber dot = operating point)."
            )
            st.markdown(
                "**Training data:** SST-2 sentiment dataset (18,125 training samples, "
                "979 real DistilBERT failures) with 45% adversarial noise injection "
                "(typos, casing, punctuation) and 125 curated hard negation/sarcasm examples."
            )


if __name__ == "__main__":
    main()
