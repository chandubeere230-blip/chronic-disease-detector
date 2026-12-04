"""
Clinical Preprocessing and Feature Engineering Pipelines.
Applies missing value imputation, robust feature scaling, and categorical encoding.
Persists reusable transformation pipelines for inference and explainability.
"""
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, List
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from config import SAVED_MODELS_DIR

class ClinicalPreprocessor:
    def __init__(self, disease: str, target_col: str, feature_names: List[str]):
        self.disease = disease
        self.target_col = target_col
        self.feature_names = feature_names
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Fit preprocessor on dataframe and return (X_scaled, y)."""
        df_clean = df.copy()
        
        # Verify columns exist, fill any missing columns with median or 0
        for col in self.feature_names:
            if col not in df_clean.columns:
                df_clean[col] = 0.0
                
        X_raw = df_clean[self.feature_names].values
        y = df_clean[self.target_col].values if self.target_col in df_clean.columns else None
        
        # Impute missing values
        X_imputed = self.imputer.fit_transform(X_raw)
        # Scale features
        X_scaled = self.scaler.fit_transform(X_imputed)
        
        self.is_fitted = True
        return X_scaled, y

    def transform(self, df_or_dict) -> np.ndarray:
        """Transform single patient dict or dataframe into model-ready array."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted yet.")
            
        if isinstance(df_or_dict, dict):
            df_in = pd.DataFrame([df_or_dict])
        else:
            df_in = df_or_dict.copy()
            
        for col in self.feature_names:
            if col not in df_in.columns:
                df_in[col] = 0.0
                
        X_raw = df_in[self.feature_names].values
        X_imputed = self.imputer.transform(X_raw)
        X_scaled = self.scaler.transform(X_imputed)
        return X_scaled

    def save(self):
        """Save fitted preprocessor to disk."""
        out_path = SAVED_MODELS_DIR / f"{self.disease}_preprocessor.joblib"
        joblib.dump(self, out_path)
        print(f"Saved {self.disease} preprocessor to {out_path}")

    @classmethod
    def load(cls, disease: str):
        """Load preprocessor from disk."""
        path = SAVED_MODELS_DIR / f"{disease}_preprocessor.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Preprocessor for {disease} not found at {path}")
        return joblib.load(path)

# Disease Feature Specifications
DISEASE_FEATURES = {
    "diabetes": {
        "features": [
            "pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"
        ],
        "target": "outcome"
    },
    "cardiovascular": {
        "features": [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"
        ],
        "target": "target"
    },
    "kidney": {
        "features": [
            "age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod",
            "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad",
            "appet", "pe", "ane"
        ],
        "target": "target"
    }
}

def get_preprocessor(disease: str) -> ClinicalPreprocessor:
    """Instantiate a preprocessor for given disease."""
    if disease not in DISEASE_FEATURES:
        raise ValueError(f"Unknown disease: {disease}. Choose from {list(DISEASE_FEATURES.keys())}")
    spec = DISEASE_FEATURES[disease]
    return ClinicalPreprocessor(disease, target_col=spec["target"], feature_names=spec["features"])

