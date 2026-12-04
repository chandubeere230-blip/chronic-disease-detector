"""
SHAP (SHapley Additive Explanations) Module.
Provides game-theoretic local and global feature attribution for the Hybrid ML models.
Generates waterfall plots, force data, and rank-ordered clinical impact values.
"""
import os, sys, types
if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    except Exception:
        pass

# Ensure numba shim is in place if WDAC blocks numba native DLL
if "numba" not in sys.modules:
    try:
        import numba
    except (ImportError, Exception, BaseException):
        numba_mod = types.ModuleType("numba")
        numba_typed = types.ModuleType("numba.typed")
        numba_core = types.ModuleType("numba.core")
        numba_types = types.ModuleType("numba.core.types")
        def dummy_njit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]):
                return args[0]
            def dec(fn):
                return fn
            return dec
        numba_mod.njit = dummy_njit
        numba_mod.jit = dummy_njit
        numba_mod.prange = range
        numba_mod.typed = numba_typed
        numba_mod.__path__ = []
        sys.modules["numba"] = numba_mod
        sys.modules["numba.typed"] = numba_typed
        sys.modules["numba.core"] = numba_core
        sys.modules["numba.core.types"] = numba_types

import config
import shap
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple, Optional
from src.models.ensemble import HybridDiseaseClassifier

class ClinicalShapExplainer:
    def __init__(self, hybrid_model: HybridDiseaseClassifier, feature_names: List[str], X_background: np.ndarray):
        self.hybrid_model = hybrid_model
        self.feature_names = feature_names
        self.X_background = X_background
        
        # Use TreeExplainer on LightGBM component for fast, exact Tree SHAP values without XGBoost 3.x string parsing bugs
        try:
            self.explainer = shap.TreeExplainer(
                self.hybrid_model.lgb_model,
                data=self.X_background[:100]
            )
        except Exception as e:
            print(f"Falling back to surrogate TreeExplainer: {e}")
            self.explainer = shap.TreeExplainer(
                self.hybrid_model.xgb_model,
                data=self.X_background[:100]
            )

    def explain_instance(self, x_patient: np.ndarray, patient_raw_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Compute SHAP values for a single patient sample.
        x_patient shape: (1, n_features) or (n_features,)
        patient_raw_dict: original unscaled patient measurements
        """
        x_in = x_patient.reshape(1, -1)
        shap_values = self.explainer(x_in)
        
        # Extract values for the positive risk class
        if len(shap_values.values.shape) == 3:
            # Multi-class or binary shape (1, n_features, 2)
            vals = shap_values.values[0, :, 1]
            base_val = shap_values.base_values[0, 1]
        else:
            vals = shap_values.values[0]
            base_val = shap_values.base_values[0]
            
        # Pair feature names with their SHAP impact
        attributions = []
        for name, val, scaled_val in zip(self.feature_names, vals, x_in[0]):
            display_val = patient_raw_dict.get(name, scaled_val) if patient_raw_dict else scaled_val
            attributions.append({
                "feature": name,
                "shap_value": float(val),
                "patient_value": display_val,
                "scaled_value": float(scaled_val),
                "direction": "Increases Risk" if val > 0 else "Decreases Risk"
            })
            
        # Sort by absolute impact
        attributions_sorted = sorted(attributions, key=lambda x: abs(x["shap_value"]), reverse=True)
        
        return {
            "base_value": float(base_val),
            "attributions": attributions_sorted,
            "shap_explanation_obj": shap_values[0]
        }

    def generate_waterfall_plot(self, shap_obj, max_display: int = 8):
        """
        Generates and returns a Matplotlib figure for the SHAP waterfall plot.
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.waterfall(shap_obj, max_display=max_display, show=False)
        plt.tight_layout()
        return fig
