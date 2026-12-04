"""
LIME (Local Interpretable Model-Agnostic Explanations) Module.
Builds local sparse surrogate linear models to explain patient risk predictions.
Generates human-readable decision boundary rules and impact bar charts.
"""
import config
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List
from lime.lime_tabular import LimeTabularExplainer

class ClinicalLimeExplainer:
    def __init__(self, predict_fn, feature_names: List[str], X_train: np.ndarray, class_names: List[str] = None):
        self.predict_fn = predict_fn
        self.feature_names = feature_names
        self.class_names = class_names if class_names else ["Low Risk", "High Risk"]
        
        self.explainer = LimeTabularExplainer(
            training_data=X_train,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
            random_state=42
        )

    def explain_instance(self, x_patient: np.ndarray, num_features: int = 8) -> Dict[str, Any]:
        """
        Explain a single patient prediction.
        x_patient shape: (n_features,) or (1, n_features)
        """
        x_flat = x_patient.flatten()
        exp = self.explainer.explain_instance(
            data_row=x_flat,
            predict_fn=self.predict_fn,
            num_features=num_features,
            labels=(1,)  # Explain the high-risk positive class
        )
        
        # Extract rules and scores for the positive risk class
        rule_list = exp.as_list(label=1)
        rules_structured = []
        for rule, weight in rule_list:
            rules_structured.append({
                "rule": rule,
                "weight": float(weight),
                "direction": "Increases Risk" if weight > 0 else "Protective / Decreases Risk"
            })
            
        return {
            "rules": rules_structured,
            "raw_lime_obj": exp
        }

    def generate_bar_plot(self, lime_exp_obj, num_features: int = 8):
        """
        Generates a clean horizontal bar chart of the LIME decision rules.
        """
        rule_list = lime_exp_obj.as_list(label=1)[:num_features]
        # Reverse to show most important at top
        rule_list.reverse()
        
        rules = [r[0] for r in rule_list]
        weights = [r[1] for r in rule_list]
        colors = ["#e74c3c" if w > 0 else "#2ecc71" for w in weights]
        
        fig, ax = plt.subplots(figsize=(8, 5))
        y_pos = np.arange(len(rules))
        ax.barh(y_pos, weights, color=colors, align="center", alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(rules, fontsize=9)
        ax.set_xlabel("Local Surrogate Weight (Risk Impact)", fontsize=10)
        ax.set_title("LIME: Local Clinical Decision Rules", fontsize=11, fontweight="bold")
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        plt.tight_layout()
        return fig
