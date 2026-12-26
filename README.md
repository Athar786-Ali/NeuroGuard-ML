<div align="center">

# 🛡️ NeuroGuard ML

### Meta-Learning Diagnostics & Transformer Failure Prediction Engine

*Predict when a sentiment transformer is about to fail — before blind trust causes production damage.*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-neuroguard--ml.streamlit.app-3B82F6?style=for-the-badge&logo=streamlit&logoColor=white)](https://neuroguard-ml.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-DistilBERT--SST2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)

![Precision](https://img.shields.io/badge/Precision-0.583%20(3.6%C3%97%20vs%20v1)-16A34A?style=flat-square)
![Recall](https://img.shields.io/badge/Recall-0.568-2563EB?style=flat-square)
![F1](https://img.shields.io/badge/F1%20Score-0.575-7C3AED?style=flat-square)
![Threshold](https://img.shields.io/badge/Tuned%20Threshold-0.107-0F766E?style=flat-square)
![Training Samples](https://img.shields.io/badge/Samples-18%2C125-475569?style=flat-square)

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

    V --> F["Feature Assembly (11 Meta-Features)"]
    L --> F
    B --> F

    F --> M["Calibrated Random Forest (200 trees, depth 5)"]
    M --> P["Failure Probability"]
    P -->|"≥ 0.107"| W["⚠️ Transformer May Fail"]
    P -->|"< 0.107"| R["✅ Prediction Appears Reliable"]
```

### Data Flow

![NeuroGuard ML Data Flow Pipeline](data-flow.png)

### Web Interface

![NeuroGuard ML Interface](landing-page.png)

### Failure Case Detection

![Failure Case Example](failure-case.png)

---

## Meta-Features (11 Total)

| # | Feature | Type |
|---|---|---|
| 1 | VADER prediction | binary |
| 2 | VADER compound score | float |
| 3 | LogReg prediction | binary |
| 4 | LogReg confidence | float |
| 5 | BERT prediction | binary |
| 6 | BERT confidence | float |
| 7 | BERT entropy | float |
| 8 | VADER ↔ LogReg disagreement | binary |
| 9 | LogReg ↔ BERT disagreement | binary |
| 10 | VADER ↔ BERT disagreement | binary |
| 11 | Negative-intensifier lexicon flag | binary |

Cross-model disagreement and confidence calibration signals strongly correlate with impending transformer failures — especially around negation, sarcasm-adjacent phrasing, and negative-sounding intensifiers used as praise.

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

## Calibrated Random Forest Meta-Model

The meta-model is a **Calibrated Random Forest** (200 trees, `max_depth=5`, Platt/sigmoid scaling via 5-fold CV) with a **validation-tuned decision threshold of 0.107**.

### Model Iteration History

| Version | Approach | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| v1 (baseline) | LogReg + `class_weight=balanced`, 5k samples | 0.16 | 0.87 | 0.27 |
| v2 | Calibrated RandomForest, threshold tuning | 0.58 | 0.57 | 0.58 |
| **v3 (current)** | **+ 18k samples, intensifier lexicon feature** | **0.583** | **0.568** | **0.575** |

**Key result:** Precision improved from **0.16 → 0.583** (**3.6× gain**). v1 flagged ~20% of all inputs as failures when the true failure rate was ~4%, meaning 84% of its warnings were false alarms. v2/v3 sharply reduced false alarms while keeping useful failure recall.

### Metrics at a Glance

| Metric | Value |
|---|---|
| Training samples | 18,125 |
| Real BERT failures in training data | 979 (5.4%) |
| Curated hard examples | 125 |
| Negative-intensifier lexicon size | 19 words |
| Test set size | 1,000 |
| Test set precision | **0.583** |
| Test set recall | **0.568** |
| Test set F1 | **0.575** |
| Decision threshold | **0.107** (validation-tuned) |
| Base model | DistilBERT-SST2 (66M params) |
| Meta-model | Calibrated RandomForest (200 trees, depth 5) |
| Meta-features | 11 |
| Adversarial noise injection rate | 45% |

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
