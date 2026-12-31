<div align="center">

# 🛡️ NeuroGuard ML

### Meta-Learning Diagnostics & Transformer Failure Prediction Engine

*Predict when a sentiment transformer is about to fail — before blind trust causes production damage.*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-neuroguard--ml.streamlit.app-3B82F6?style=for-the-badge&logo=streamlit&logoColor=white)](https://neuroguard-ml.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-DistilBERT--SST2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)

![Precision](https://img.shields.io/badge/Clean%20Precision-0.551-16A34A?style=flat-square)
![Recall](https://img.shields.io/badge/Clean%20Recall-0.442-2563EB?style=flat-square)
![F1](https://img.shields.io/badge/Clean%20F1-0.490-7C3AED?style=flat-square)
![PR-AUC](https://img.shields.io/badge/PR--AUC-0.465-0F766E?style=flat-square)
![Threshold](https://img.shields.io/badge/Tuned%20Threshold-0.338-475569?style=flat-square)

**[Try the Live App](https://neuroguard-ml.streamlit.app/)** · **[Architecture](#architecture)** · **[Results](#calibrated-random-forest-meta-model)** · **[Run Locally](#local-setup)** · **[Docker](#docker)**

</div>

---

## Live Demo

- **Interactive Web App:** [https://neuroguard-ml.streamlit.app/](https://neuroguard-ml.streamlit.app/)
- **Source Repository:** [https://github.com/Athar786-Ali/NeuroGuard-ML](https://github.com/Athar786-Ali/NeuroGuard-ML)

> Note: On Streamlit Cloud's free tier, the app may sleep after inactivity and take a few seconds to wake up. On a fresh container boot, it trains the lightweight TF-IDF/LogReg and meta-model artifacts automatically and downloads DistilBERT weights once.

### Sample Inputs to Try

| Scenario | Prompt |
|---|---|
| Clear Positive | *"This movie was genuinely brilliant and unforgettable."* |
| Clear Negative | *"Terrible pacing, awful acting, complete waste of time."* |
| Intensifier-as-Praise | *"This movie is sick, unreal, and brutally honest!"* |
| Subtle Negation | *"Not bad at all, I actually expected it to be much worse."* |
| Noisy / Sarcastic | *"oh gr8 another boring sequel... totally lovd sleeping thru it"* |

---

## Problem Statement

DistilBERT fine-tuned on SST-2 achieves ~95% accuracy on sentiment classification. That sounds excellent — until you realize it means **1 in 20 predictions is wrong**, and worse, the model is often **>95% confident on those wrong predictions**.

| Metric | Value |
|---|---|
| Base model accuracy | ~95% |
| Base model failure rate | ~1 in 20 |
| Confidence on wrong predictions | Often >95% |

A model that fails silently with high confidence is dangerous in any production pipeline. NeuroGuard ML does not try to replace the base model — it learns to **predict when the base model is about to be wrong**, using signals the base model cannot see.

---

## Architecture

NeuroGuard ML uses a **3-Model Ensemble** feeding into a calibrated meta-learner:

```mermaid
flowchart TD
    T[Input Text] --> V[VADER Lexicon Scorer]
    T --> L[TF-IDF + Logistic Regression]
    T --> B[DistilBERT-SST2]

    V --> F["Feature Assembly (24 Canonical Meta-Features)"]
    L --> F
    B --> F

    F --> M["Calibrated Random Forest (300 trees, depth 6, balanced)"]
    M --> P["Est. Failure Probability"]
    P -->|"≥ 0.675"| H["🚨 High Estimated Failure Risk"]
    P -->|"0.338 – 0.675"| E["⚠️ Elevated Failure Risk"]
    P -->|"< 0.338"| R["ℹ️ Low Estimated Failure Risk (not a guarantee)"]
```

### Data Flow

![NeuroGuard ML Data Flow Pipeline](data-flow.png)

### Web Interface

![NeuroGuard ML Interface](landing-page.png)

### Failure Case Detection

![Failure Case Example](failure-case.png)

---

## Meta-Features (24 Canonical Features)

All features are computed by a single shared module (`src/features/meta_features.py`) used identically during training, evaluation, and live inference, with schema validation persisted in `artifacts/meta_features.json`.

| Group | Features |
|---|---|
| Base model predictions & scores | `vader_pred`, `vader_score` (signed), `vader_is_neutral`, `vader_abs_score`, `lr_pred`, `lr_confidence`, `bert_pred`, `bert_confidence` |
| Calibrated uncertainty | `bert_entropy_bits` (true binary Shannon entropy in `[0, 1]`), `bert_logit_abs` (`\|log(p / (1 - p))\|`) |
| Cross-model disagreement | `vader_lr_disagreement`, `lr_bert_disagreement`, `vader_bert_disagreement`, `vader_bert_dis_nonneutral`, `bert_lr_prob_gap`, `bert_vader_prob_gap`, `num_disagree_nonneutral`, `all_models_agree`, `lr_disagree_conf`, `vader_disagree_strength` |
| Lightweight linguistic signals | `has_negative_intensifier` (19-word lexicon), `word_count`, `has_contrast`, `has_question` |

> **Why `has_negation` is excluded:** In the legacy `base_dataset.csv`, 59% of failure labels came from random synthetic `"not"` insertions that flipped true sentiment without flipping `true_label`. Ablations showed adding `has_negation` inflated raw validation AP via a spurious shortcut while *lowering* non-`"not"` AP.

Cross-model disagreement and confidence signals help flag likely transformer failures, but **model agreement does not guarantee correctness** on shared blind spots such as ironic sarcasm.

---

## Training Data Pipeline

| Source | Count | Notes |
|---|---|---|
| SST-2 sampled | 18,000 | 45% adversarial noise injection (typos, casing, punctuation) |
| Curated hard examples | 125 | Negation, sarcasm-adjacent intensifiers, mixed sentiment |
| **Total** | **18,125** | |

**Real BERT failures in training data:** 979 (5.4%)

### Curated Hard Example Patterns

| Pattern | Example | True Label |
|---|---|---|
| Negation | *"not the worst film I've seen this year"* | positive |
| Intensifier-as-praise | *"disgustingly addictive"* | positive |
| Mixed sentiment | *"flawed in execution, brilliant in ambition"* | positive |
| Faint praise | *"exceeded my admittedly low expectations"* | positive |

---

## Calibrated Random Forest Meta-Model (`v4-clean-calibrated-rf`)

The meta-model is a **Calibrated Random Forest** (300 trees, `max_depth=6`, `min_samples_leaf=8`, `class_weight="balanced"`, Platt/sigmoid scaling via seeded 5-fold `StratifiedKFold`) with a **validation-tuned decision threshold of 0.3377**.

### Clean-Label Audit Fix

During auditing, we discovered that legacy `add_noise()` randomly inserted `"not"` into ~9% of SST-2 rows without flipping `true_label`, causing **59.2% (580/979)** of all `bert_failed=1` labels in `base_dataset.csv` to be corrupted negation artifacts. `v4-clean-calibrated-rf` fixes `add_noise()` for future rebuilds, deduplicates texts before splitting, and excludes corrupted SST-2 `"not"` rows from meta-model training (keeping all 125 curated hard examples and leaving `base_dataset.csv` intact for reproducibility).

### Honest Before-vs-After Comparison (Same Untouched Held-Out Split)

| Split / Metric | Legacy Baseline (`RF-5, 11f, full train`, `thr=0.1315`) | **v4 (`RF-6 bal, 24f, clean train`, `thr=0.3377`)** |
|---|---:|---:|
| **Clean Test (`n=3,190`, 86 fails, 2.70%)** | | |
| PR-AUC (AP) | 0.4296 | **0.4653** |
| ROC-AUC | 0.9352 | **0.9483** |
| High-Conf (`>0.99`) Non-`"not"` ROC-AUC | 0.7906 | **0.8448** |
| Brier Score (lower is better) | 0.0199 | **0.0187** |
| Precision | 0.3897 | **0.5507** |
| Recall | 0.6163 | 0.4419 |
| F1 Score | 0.4775 | **0.4903** |
| **Full Test (`n=3,623`, 196 fails incl. synth `"not"`)** | | |
| PR-AUC (AP) | 0.4468 | 0.3792 |
| ROC-AUC | 0.9178 | 0.8608 |
| F1 Score | 0.4843 | 0.3368 |

*On the clean held-out test set, confusion matrix is `TN=3,073, FP=31, FN=48, TP=38`. Drop on the full test split is expected because v4 no longer exploits corrupted synthetic `"not"` labels.*

### Metrics at a Glance

| Metric | Value |
|---|---|
| Raw / deduplicated dataset rows | 18,125 / 18,113 |
| Curated hard examples | 125 |
| Clean meta-train rows / failures | 9,659 / 253 |
| Negative-intensifier lexicon size | 19 words |
| Clean held-out test set size | 3,190 (2.7% base failure rate) |
| Clean test precision / recall / F1 | **0.551 / 0.442 / 0.490** |
| Clean test PR-AUC / ROC-AUC / Brier | **0.465 / 0.948 / 0.0187** |
| Decision threshold | **0.3377** (clean-validation tuned) |
| Base model | DistilBERT-SST2 (66M params) |
| Meta-model | Calibrated RandomForest (300 trees, depth 6, balanced) |
| Canonical meta-features | 24 (`src/features/meta_features.py`) |

### Known Limitations

- **Overconfident failures (`bert_confidence > 0.99`):** Recall is still low (0% above `0.99` on clean SST-2 test) because `base_dataset.csv` is built from SST-2 `train`, where DistilBERT fails only `0.11%` of the time above `0.999` confidence and contains zero ironic sarcasm examples.
- **Sarcasm & shared blind spots:** When DistilBERT, LogReg, and VADER all misread sarcastic praise as positive, the meta-model outputs low estimated risk (now surfaced with explicit non-guarantee wording and diagnostic notes). Genuine sarcasm detection requires out-of-sample, human-labeled sarcasm/irony training data or an irony-aware text signal.

### Verification & Evaluation Commands

```bash
python -m unittest discover -s tests -v    # 14 automated tests
python -m src.evaluation.metrics           # full leakage-free report
python -m src.evaluation.failure_cases     # TP / FN / FP inspection
python -m src.evaluation.hard_eval_suite   # separate 38-case, 10-category suite
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| Live UI (Cloud) | Streamlit (`streamlit_app.py`) |
| Standalone Web UI | Flask (`>=3.0.3`), Gunicorn (`>=22.0.0`), HTML/CSS/JS |
| Transformer Base Model | DistilBERT-SST2 (66M params) via HuggingFace `transformers` + CPU PyTorch |
| Lexicon Model | `vaderSentiment` |
| Classical Baseline & Meta-Learner | TF-IDF + Logistic Regression, Calibrated Random Forest (`scikit-learn`) |
| Runtime & Packaging | Python 3.11+, Docker, `datasets` (with local CSV fallback) |

---

## Local Setup

**Requirements:** Python 3.11+, ~2 GB free disk for CPU PyTorch & DistilBERT weights

```bash
git clone https://github.com/Athar786-Ali/NeuroGuard-ML.git
cd NeuroGuard-ML

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Option 1 — Run the Streamlit App (matches live demo)

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Missing `artifacts/` files are trained automatically on first startup (uses `nyu-mll/glue` SST-2, with automatic fallback to `src/data/processed/base_dataset.csv`).

### Option 2 — Run the Flask App

```bash
python -m src.models.train_base_lr
python -m src.models.meta_model
python app.py
```

Open `http://localhost:10000`. The first run downloads DistilBERT weights (~260 MB).

### Retrain the Full Meta-Dataset (Optional)

```bash
pip install -r requirements-dev.txt
python -m src.data.build_meta_dataset   # rebuilds the 18k-sample dataset
python -m src.models.meta_model         # retrains meta-model & exports metrics.json
```

---

## Docker

```bash
docker build -t neuroguard-ml .
docker run -p 7860:7860 neuroguard-ml
```

Open `http://localhost:7860`. The Docker build installs CPU-only PyTorch, pre-downloads DistilBERT, and trains both the TF-IDF/LogReg baseline and calibrated meta-model during the image build.

---

## Project Structure

```text
NeuroGuard-ML/
├── .streamlit/config.toml            # Dark theme & safe error config
├── streamlit_app.py                  # Deployed Streamlit Cloud UI
├── app.py                            # Flask web server entry point
├── Dockerfile                        # Container build (port 7860)
├── Procfile                          # Gunicorn process config
├── runtime.txt                       # Python 3.11 pin
├── requirements.txt                  # Runtime dependencies (CPU-only PyTorch)
├── requirements-dev.txt              # Training & evaluation dependencies
├── src/
│   ├── config.py                     # Central path config (auto-creates artifacts/)
│   ├── predict.py                    # 3-model ensemble + meta-model inference
│   ├── features/                     # Noise, intensifier lexicon, meta-features
│   ├── data/
│   │   ├── build_meta_dataset.py     # Dataset generation pipeline
│   │   ├── curated_hard_examples.py  # Hand-crafted failure patterns
│   │   └── processed/base_dataset.csv
│   ├── models/
│   │   ├── bert_model.py             # DistilBERT-SST2 wrapper
│   │   ├── lr_model.py               # TF-IDF + LogReg inference
│   │   ├── vader_model.py            # VADER lexicon scorer
│   │   ├── train_base_lr.py          # SST-2 trainer (with local CSV fallback)
│   │   └── meta_model.py             # Calibrated Random Forest trainer
│   ├── evaluation/                   # Calibration, failure cases, confusion matrix
│   └── utils/helpers.py
├── static/                           # Flask UI CSS & JS
└── templates/                        # Flask HTML templates
```

---

## Author

**Md Athar Ali**

- GitHub: [https://github.com/Athar786-Ali](https://github.com/Athar786-Ali)
- Live App: [https://neuroguard-ml.streamlit.app/](https://neuroguard-ml.streamlit.app/)

---

*NeuroGuard ML — because a model that doesn't know when it's wrong is a model you can't trust.*
