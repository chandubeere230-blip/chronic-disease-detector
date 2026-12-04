"""
Unified Multi-Disease Clinical Risk Predictor & Explainability Orchestrator.
Coordinates preprocessing, hybrid inference, risk stratification, SHAP attribution,
and LIME local rules into a seamless clinical evaluation pipeline.
"""
import joblib
import numpy as np
from typing import Dict, Any, Optional

from config import SAVED_MODELS_DIR
from src.preprocessing.pipeline import ClinicalPreprocessor, DISEASE_FEATURES
from src.models.ensemble import HybridDiseaseClassifier
from src.explainability.shap_explainer import ClinicalShapExplainer
from src.explainability.lime_explainer import ClinicalLimeExplainer
from src.explainability.clinical_narrator import generate_clinical_summary

class ChronicDiseasePredictorEngine:
    def __init__(self, disease: str):
        self.disease = disease
        self.feature_spec = DISEASE_FEATURES[disease]
        self.feature_names = self.feature_spec["features"]
        
        # Load artifacts
        self.preprocessor = ClinicalPreprocessor.load(disease)
        self.hybrid_model = HybridDiseaseClassifier.load(disease)
        
        # Load background data for explainers
        bg_path = SAVED_MODELS_DIR / f"{disease}_background.joblib"
        self.X_background = joblib.load(bg_path) if bg_path.exists() else np.zeros((10, len(self.feature_names)))
        
        # Initialize XAI Explainers
        self.shap_explainer = ClinicalShapExplainer(
            hybrid_model=self.hybrid_model,
            feature_names=self.feature_names,
            X_background=self.X_background
        )
        self.lime_explainer = ClinicalLimeExplainer(
            predict_fn=self.hybrid_model.predict_proba,
            feature_names=self.feature_names,
            X_train=self.X_background
        )

    def evaluate_patient(self, patient_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute end-to-end evaluation:
        1. Preprocess patient clinical vector
        2. Calculate hybrid risk score and clinical tier
        3. Extract SHAP attributions and waterfall object
        4. Extract LIME local decision rules
        5. Synthesize clinical narrative and preventive recommendations
        """
        # 1. Preprocess
        X_scaled = self.preprocessor.transform(patient_dict)
        
        # 2. Risk Prediction
        risk_info = self.hybrid_model.predict_risk_tier(X_scaled)
        
        # 3. SHAP Analysis
        shap_res = self.shap_explainer.explain_instance(X_scaled, patient_raw_dict=patient_dict)
        
        # 4. LIME Analysis
        lime_res = self.lime_explainer.explain_instance(X_scaled)
        
        # 5. Clinical Narrative
        summary = generate_clinical_summary(
            disease=self.disease,
            risk_info=risk_info,
            shap_data=shap_res,
            lime_data=lime_res
        )
        
        return {
            "disease": self.disease,
            "patient_data": patient_dict,
            "risk_info": risk_info,
            "shap_analysis": shap_res,
            "lime_analysis": lime_res,
            "clinical_summary": summary,
            "explainer_instances": {
                "shap_explainer": self.shap_explainer,
                "lime_explainer": self.lime_explainer,
                "shap_obj": shap_res["shap_explanation_obj"],
                "lime_obj": lime_res["raw_lime_obj"]
            }
        }
