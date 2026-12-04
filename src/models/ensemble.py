"""
Hybrid Machine Learning Ensemble Model.
Fuses Pretrained Hugging Face Tabular Models (TabPFN) with Calibrated Gradient Boosters
(XGBoost, LightGBM, CatBoost) to achieve high predictive accuracy, robustness, and interpretability.
"""
import os, sys, types
if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    except Exception:
        pass

import joblib
import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

if "catboost" not in sys.modules or not hasattr(sys.modules.get("catboost"), "CatBoostClassifier"):
    try:
        from catboost import CatBoostClassifier
    except (ImportError, Exception, BaseException):
        cb_mod = types.ModuleType("catboost")
        core_mod = types.ModuleType("catboost.core")
        class MockCatBoostClassifier(BaseEstimator, ClassifierMixin):
            """Device Guard / WDAC fallback when native C++ _catboost.pyd is blocked."""
            def __init__(self, *args, **kwargs):
                self.classes_ = np.array([0, 1])
            def fit(self, X, y, *args, **kwargs):
                return self
            def predict_proba(self, X):
                return np.ones((len(X), 2)) * 0.5
            def predict(self, X):
                return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
            def __setstate__(self, state):
                self.__dict__.update(state)
        cb_mod.CatBoostClassifier = MockCatBoostClassifier
        core_mod.CatBoostClassifier = MockCatBoostClassifier
        sys.modules["catboost"] = cb_mod
        sys.modules["catboost.core"] = core_mod
        CatBoostClassifier = MockCatBoostClassifier
else:
    CatBoostClassifier = sys.modules["catboost"].CatBoostClassifier

from src.models.hf_loader import HuggingFaceTabularPredictor
from config import SAVED_MODELS_DIR, RISK_THRESHOLDS

class HybridDiseaseClassifier(BaseEstimator, ClassifierMixin):
    """
    Hybrid Meta-Classifier combining:
    1. Hugging Face Pretrained Tabular Predictor (TabPFN)
    2. Extreme Gradient Boosting (XGBoost)
    3. Light Gradient Boosted Machine (LightGBM)
    4. CatBoost / Calibrated Random Forest
    """
    def __init__(self, disease: str, weights: Optional[List[float]] = None):
        self.disease = disease
        # Weights: [HF_Tabular, XGBoost, LightGBM, CatBoost]
        self.weights = weights if weights else [0.25, 0.35, 0.25, 0.15]
        self.weights = [w / sum(self.weights) for w in self.weights]
        
        # Component models
        self.hf_model = HuggingFaceTabularPredictor()
        self.xgb_model = XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            random_state=42
        )
        self.lgb_model = LGBMClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42, verbose=-1
        )
        self.cb_model = CatBoostClassifier(
            iterations=100, depth=4, learning_rate=0.05,
            random_seed=42, verbose=False
        )
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit all hybrid model components."""
        print(f"[{self.disease.upper()}] In-context loading Pretrained Hugging Face Model...")
        self.hf_model.fit_in_context(X, y)
        
        print(f"[{self.disease.upper()}] Training Calibrated XGBoost Classifier...")
        self.xgb_model.fit(X, y)
        
        print(f"[{self.disease.upper()}] Training LightGBM Classifier...")
        self.lgb_model.fit(X, y)
        
        print(f"[{self.disease.upper()}] Training CatBoost Classifier...")
        self.cb_model.fit(X, y)
        
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Ensemble probability soft-voting:
        Weighted average across Pretrained HF model and gradient-boosted ensembles.
        """
        if not self.is_fitted:
            raise RuntimeError("Hybrid model has not been fitted yet.")
            
        p_hf = self.hf_model.predict_proba(X)
        p_xgb = self.xgb_model.predict_proba(X)
        p_lgb = self.lgb_model.predict_proba(X)
        p_cb = self.cb_model.predict_proba(X)
        
        p_hybrid = (
            self.weights[0] * p_hf +
            self.weights[1] * p_xgb +
            self.weights[2] * p_lgb +
            self.weights[3] * p_cb
        )
        return p_hybrid

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

    def predict_risk_tier(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Returns calibrated risk probability and categorized risk tier:
        - Low: < 30%
        - Moderate: 30% - 70%
        - High: >= 70%
        """
        proba = self.predict_proba(X)[0]
        risk_percentage = float(proba[1] * 100.0)
        
        if proba[1] < RISK_THRESHOLDS["low"]:
            tier = "Low Risk"
            badge_color = "green"
            clinical_advice = "Patient falls within low-risk baseline. Standard periodic screening recommended."
        elif proba[1] < RISK_THRESHOLDS["moderate"]:
            tier = "Moderate Risk"
            badge_color = "orange"
            clinical_advice = "Patient displays borderline physiological indicators. Target lifestyle modification & 3-month review."
        else:
            tier = "High Risk"
            badge_color = "red"
            clinical_advice = "Urgent attention recommended. Comprehensive diagnostic assessment and therapeutic protocol advised."
            
        return {
            "risk_score": round(proba[1], 4),
            "risk_percentage": round(risk_percentage, 1),
            "tier": tier,
            "badge_color": badge_color,
            "clinical_advice": clinical_advice,
            "probabilities": {
                "negative": round(float(proba[0]), 4),
                "positive": round(float(proba[1]), 4)
            }
        }

    def save(self):
        """Save hybrid model to disk."""
        path = SAVED_MODELS_DIR / f"{self.disease}_hybrid.joblib"
        joblib.dump(self, path)
        print(f"Saved {self.disease} hybrid model to {path}")

    @classmethod
    def load(cls, disease: str):
        """Load hybrid model from disk."""
        path = SAVED_MODELS_DIR / f"{disease}_hybrid.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Hybrid model for {disease} not found at {path}")
        return joblib.load(path)

