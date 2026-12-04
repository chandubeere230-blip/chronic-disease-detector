# Explainable Hybrid Machine Learning Framework for Early Prediction of Chronic Disease Risk

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)
[![Explainable AI](https://img.shields.io/badge/XAI-SHAP%20%2B%20LIME-orange.svg)](https://github.com/slundberg/shap)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-TabPFN-yellow)](https://huggingface.co)

An interpretable clinical decision-support system designed for early risk estimation and stratification of major chronic diseases (**Type 2 Diabetes**, **Cardiovascular Disease**, and **Chronic Kidney Disease**). The framework fuses pretrained tabular foundation models from the **Hugging Face ecosystem (TabPFN)** with calibrated gradient boosters (**XGBoost**, **LightGBM**, **CatBoost**), backed by dual Explainable AI (**SHAP** and **LIME**) attributions.

---

## 🌟 Key Features

1. **Pretrained AI Foundation (Hugging Face / TabPFN)**:
   - Employs in-context tabular foundation models capable of zero/few-shot estimation without training neural networks from scratch.
2. **Hybrid Ensemble Architecture**:
   - Soft-voting meta-learning combining TabPFN with Platt-calibrated XGBoost, LightGBM, and CatBoost models.
3. **Calibrated Clinical Risk Stratification**:
   - 🟢 **Low Risk ($P < 0.30$)**: Standard periodic screening.
   - 🟡 **Moderate Risk ($0.30 \le P < 0.70$)**: Targeted preventive lifestyle modifications & 3-month review.
   - 🔴 **High Risk ($P \ge 0.70$)**: Immediate diagnostic workup & physician consultation.
4. **Dual Explainability (XAI)**:
   - **SHAP (SHapley Additive Explanations)**: Exact game-theoretic baseline shifts and visual waterfall plots.
   - **LIME (Local Interpretable Model-Agnostic Explanations)**: Local linear surrogates yielding transparent decision boundaries (e.g. `Fasting Glucose > 126 mg/dL: +0.28`).
5. **Actionable Preventive Guidance**:
   - Synthesizes physiological anomalies into personalized clinical actions (DASH diet, glycemic control, renal filtration follow-up).
6. **Streamlit Clinical Web Dashboard**:
   - Interactive intake form, pre-loaded clinical presets, dynamic risk gauges, XAI visual tabs, and one-click PDF / Markdown report export.

---

## 🏗️ Project Architecture

```
Chronic_Disease_Detector/
├── app.py                         # Interactive Streamlit clinical dashboard
├── config.py                      # Clinical reference ranges, thresholds, paths
├── Dockerfile                     # Container image definition (Python 3.10-slim)
├── docker-compose.yml             # Multi-environment container orchestration
├── .dockerignore                  # Excludes local caches & non-runtime files
├── .gitignore                     # Git ignore rules
├── requirements.txt               # Python 3.10 dependencies
├── README.md                      # Documentation
│
├── data/
│   ├── raw/                       # Diabetes, Cardiovascular, and Kidney datasets
│   └── sample_patients.json       # Pre-configured clinical demo patient profiles
│
├── src/
│   ├── preprocessing/
│   │   ├── data_loader.py         # Automated dataset acquisition & calibration
│   │   └── pipeline.py            # Missing value imputation, robust scaling
│   ├── models/
│   │   ├── hf_loader.py           # Hugging Face TabPFN pretrained wrapper
│   │   ├── ensemble.py            # Hybrid soft-voting meta-classifier
│   │   ├── train_and_evaluate.py  # Benchmark training & metrics serialization
│   │   └── predictor.py           # Multi-disease inference & XAI orchestrator
│   ├── explainability/
│   │   ├── shap_explainer.py      # SHAP tree waterfall & attribution extractor
│   │   ├── lime_explainer.py      # LIME tabular surrogate explainer
│   │   └── clinical_narrator.py   # Translation of mathematical weights to clinical guidance
│   └── utils/
│       └── report_generator.py    # PDF and Markdown report builder
│
├── saved_models/                  # Serialized pipelines, scalers, and models
│   ├── diabetes_hybrid.joblib
│   ├── cardiovascular_hybrid.joblib
│   ├── kidney_hybrid.joblib
│   └── evaluation_metrics.json
│
└── tests/
    └── test_inference.py          # Integration test suite
```

---

## 🚀 Quick Start Guide

### Option A: Run with Docker (Recommended — Any Environment)

Running with Docker ensures identical behavior across Windows, macOS, Linux, and cloud VMs without local Python or OS policy conflicts.

#### 1. Using Docker Compose
```bash
git clone https://github.com/chandubeere230-blip/chronic-disease-detector.git
cd chronic-disease-detector
docker compose up -d --build
```
Open your browser at **http://localhost:8501**.

To stop or view logs:
```bash
docker compose logs -f
docker compose down
```

#### 2. Using Docker CLI Directly
```bash
docker build -t chronic-disease-detector:latest .
docker run -d --name chronic_disease_detector -p 8501:8501 --restart unless-stopped chronic-disease-detector:latest
```
*(If a container with the same name already exists, remove it first with `docker rm -f chronic_disease_detector`.)*

#### 3. Move Image to Another Machine (Offline / Portable Transfer)
```bash
# Export image to a portable archive
docker save -o chronic_disease_detector.tar chronic-disease-detector:latest

# Load and run on another machine with Docker installed
docker load -i chronic_disease_detector.tar
docker run -d -p 8501:8501 chronic-disease-detector:latest
```

---

### Option B: Run Locally with Python

#### 1. Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

#### 2. Retrain or Evaluate Models (Optional)
```powershell
python -m src.models.train_and_evaluate
```

#### 3. Launch the Streamlit Clinical Web Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open your browser at **http://localhost:8501**.

---

## 📊 Cross-Validated Benchmark Results

| Chronic Condition | ROC-AUC | Accuracy | F1-Score | Brier Calibration Score |
| :--- | :---: | :---: | :---: | :---: |
| **Type 2 Diabetes** | **0.8941** | **0.9610** | **0.9801** | **0.0321** |
| **Cardiovascular Disease** | **0.7429** | **0.7377** | **0.8333** | **0.1773** |
| **Chronic Kidney Disease** | **0.9617** | **0.9250** | **0.9100** | **0.0411** |

---

## ⚕️ Clinical Disclaimer
This system is intended for research, preventive healthcare screening, and clinical decision-support only. It does not replace professional medical judgment, laboratory testing, or definitive clinical diagnosis.

