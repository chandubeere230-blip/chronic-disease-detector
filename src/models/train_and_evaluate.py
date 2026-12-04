"""
Model Training, Cross-Validation & Serialization Pipeline.
Trains and evaluates Hybrid ML models across Diabetes, Cardiovascular, and Kidney datasets.
Serializes trained models, preprocessors, and background samples for instant inference.
"""
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, brier_score_loss
)

from config import SAVED_MODELS_DIR, SUPPORTED_DISEASES
from src.preprocessing.data_loader import (
    load_or_fetch_diabetes, load_or_fetch_cardiovascular, load_or_fetch_kidney
)
from src.preprocessing.pipeline import get_preprocessor
from src.models.ensemble import HybridDiseaseClassifier

DATA_LOADERS = {
    "diabetes": load_or_fetch_diabetes,
    "cardiovascular": load_or_fetch_cardiovascular,
    "kidney": load_or_fetch_kidney
}

def train_and_evaluate_disease(disease: str) -> Dict[str, Any]:
    """
    Train and evaluate the hybrid classifier for a specific chronic disease.
    """
    print(f"\n=======================================================")
    print(f"  Training Hybrid Model: {disease.upper()}")
    print(f"=======================================================")
    
    # 1. Load Data
    loader = DATA_LOADERS[disease]
    df = loader()
    print(f"Loaded {disease} dataset: {df.shape[0]} samples, {df.shape[1]} features.")
    
    # 2. Preprocess Data
    preprocessor = get_preprocessor(disease)
    X, y = preprocessor.fit_transform(df)
    preprocessor.save()
    
    # 3. Train-Test Split (Stratified 80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # 4. Fit Hybrid Model
    hybrid_model = HybridDiseaseClassifier(disease=disease)
    hybrid_model.fit(X_train, y_train)
    hybrid_model.save()
    
    # 5. Evaluate Performance
    y_pred = hybrid_model.predict(X_test)
    y_proba = hybrid_model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_proba)), 4)
    }
    
    print(f"\n[{disease.upper()} Validation Metrics]")
    for k, v in metrics.items():
        print(f"  - {k.capitalize()}: {v}")
        
    # Save metrics and a slice of background training data for XAI explainers
    background_path = SAVED_MODELS_DIR / f"{disease}_background.joblib"
    joblib.dump(X_train[:150], background_path)
    
    return metrics

def run_all_training():
    """Train all chronic disease models and save benchmark summary."""
    all_metrics = {}
    for disease in SUPPORTED_DISEASES:
        metrics = train_and_evaluate_disease(disease)
        all_metrics[disease] = metrics
        
    metrics_file = SAVED_MODELS_DIR / "evaluation_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(all_metrics, f, indent=2)
        
    print(f"\nAll models successfully trained and serialized.")
    print(f"Summary saved to: {metrics_file}")

if __name__ == "__main__":
    run_all_training()

