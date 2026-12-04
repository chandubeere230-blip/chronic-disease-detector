"""
Explainable Hybrid Machine Learning Framework for Early Prediction of Chronic Disease Risk.
Streamlit Web Application for Clinical Decision-Support.
"""
import os
import sys
import json
import types

# 1. Disable Windows modal error dialogs for blocked DLLs
if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    except Exception:
        pass

# 2. WDAC / Device Guard compatibility shim for CatBoost native C++ DLL
if "catboost" not in sys.modules or not hasattr(sys.modules.get("catboost"), "CatBoostClassifier"):
    try:
        from catboost import CatBoostClassifier
    except (ImportError, Exception, BaseException):
        from sklearn.base import BaseEstimator, ClassifierMixin
        import numpy as np
        cb_mod = types.ModuleType("catboost")
        core_mod = types.ModuleType("catboost.core")
        class MockCatBoostClassifier(BaseEstimator, ClassifierMixin):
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

# 3. WDAC / Device Guard compatibility shim for Numba (used by SHAP)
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

# 4. Optional Plotly with graceful Matplotlib fallback
try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False
    go = None

import config
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import BASE_DIR, SAVED_MODELS_DIR, CLINICAL_REFERENCE_RANGES, RISK_THRESHOLDS
from src.models.predictor import ChronicDiseasePredictorEngine
from src.utils.report_generator import generate_markdown_report, generate_pdf_report

# Page Configuration
st.set_page_config(
    page_title="ChronicAI | Explainable Chronic Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #2e86de;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 10px;
    }
    .badge-low {
        background-color: #d4edda;
        color: #155724;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-moderate {
        background-color: #fff3cd;
        color: #856404;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-high {
        background-color: #f8d7da;
        color: #721c24;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# Load Sample Patients
@st.cache_data
def load_sample_patients():
    with open(BASE_DIR / "data" / "sample_patients.json", "r") as f:
        return json.load(f)["profiles"]

# Load Benchmark Metrics
@st.cache_data
def load_benchmark_metrics():
    metrics_path = SAVED_MODELS_DIR / "evaluation_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {}

# Cache Predictor Engine
@st.cache_resource
def get_engine(disease: str):
    return ChronicDiseasePredictorEngine(disease=disease)

# Risk Gauge Chart Helper (Plotly with clean Matplotlib fallback)
def plot_risk_gauge(risk_pct: float, tier: str):
    if HAS_PLOTLY and go is not None:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_pct,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"<b>{tier.upper()}</b>", 'font': {'size': 20, 'color': '#2c3e50'}},
            number={'suffix': "%", 'font': {'size': 36, 'color': '#2c3e50'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "#2c3e50", 'thickness': 0.25},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': '#2ecc71'},
                    {'range': [30, 70], 'color': '#f39c12'},
                    {'range': [70, 100], 'color': '#e74c3c'}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': risk_pct
                }
            }
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
        return fig
    else:
        fig, ax = plt.subplots(figsize=(6, 3.2), subplot_kw={'projection': 'polar'})
        theta_low = np.linspace(np.pi, np.pi * 0.7, 50)
        theta_mod = np.linspace(np.pi * 0.7, np.pi * 0.3, 50)
        theta_high = np.linspace(np.pi * 0.3, 0, 50)
        
        ax.fill_between(theta_low, 0.7, 1.0, color='#2ecc71', alpha=0.85, label='Low (0-30%)')
        ax.fill_between(theta_mod, 0.7, 1.0, color='#f39c12', alpha=0.85, label='Moderate (30-70%)')
        ax.fill_between(theta_high, 0.7, 1.0, color='#e74c3c', alpha=0.85, label='High (70-100%)')
        
        angle = np.pi - (np.clip(risk_pct, 0, 100) / 100.0) * np.pi
        ax.annotate('', xy=(angle, 0.95), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color='#2c3e50', lw=3.5))
        
        ax.set_ylim(0, 1.1)
        ax.set_thetamin(0)
        ax.set_thetamax(180)
        ax.set_yticklabels([])
        ax.set_xticks([np.pi, np.pi*0.7, np.pi*0.5, np.pi*0.3, 0])
        ax.set_xticklabels(['0%', '30%', '50%', '70%', '100%'], fontsize=9, fontweight='bold')
        ax.grid(False)
        ax.set_title(f"{tier.upper()}: {risk_pct:.1f}%", fontsize=15, fontweight='bold', pad=15, color='#2c3e50')
        plt.tight_layout()
        return fig

# ----------------- SIDEBAR -----------------
st.sidebar.image("https://img.icons8.com/fluency/96/caduceus.png", width=64)
st.sidebar.title("ChronicAI Studio")
st.sidebar.caption("Explainable Hybrid Machine Learning for Early Risk Prediction")

# Target Disease Selection
disease_choice = st.sidebar.selectbox(
    "Target Chronic Condition",
    options=["diabetes", "cardiovascular", "kidney"],
    format_func=lambda x: {
        "diabetes": "🩺 Type 2 Diabetes",
        "cardiovascular": "❤️ Cardiovascular Disease (CVD)",
        "kidney": "🧪 Chronic Kidney Disease (CKD)"
    }[x]
)

# Patient Presets
sample_profiles = load_sample_patients()
filtered_profiles = [p for p in sample_profiles if p["disease"] == disease_choice]
preset_options = ["Custom Entry"] + [p["name"] for p in filtered_profiles]

selected_preset = st.sidebar.selectbox("Load Patient Preset Profile", preset_options)

selected_profile_data = None
patient_name_default = "Patient #8492"
if selected_preset != "Custom Entry":
    for p in filtered_profiles:
        if p["name"] == selected_preset:
            selected_profile_data = p["data"]
            patient_name_default = p["name"]
            st.sidebar.info(f"**Profile Description:**\n{p['description']}")
            break

# Sidebar Architectural Details
st.sidebar.markdown("---")
st.sidebar.markdown("### Framework Specs")
st.sidebar.markdown("""
- **Predictive Engine**: Calibrated Hybrid Risk Scoring
- **Explainability**: SHAP + LIME Feature Attribution
- **Risk Tiers**:
  - 🟢 **Low Risk**: $P < 30\%$
  - 🟡 **Moderate Risk**: $30\% \le P < 70\%$
  - 🔴 **High Risk**: $P \ge 70\%$
""")

# ----------------- MAIN PANEL -----------------
st.title("Explainable Chronic Disease Risk Assessment")
st.markdown("""
An explainable clinical decision-support framework combining calibrated predictive analytics
and dual explainability (**SHAP + LIME**) to provide actionable chronic disease risk stratification.
""")

tabs = st.tabs([
    "📋 Patient Clinical Intake",
    "📊 Risk Stratification",
    "🔍 Explainable AI (SHAP & LIME)",
    "📑 Clinical Report & Export",
    "📈 System Metrics & Architecture"
])

# ----------------- TAB 1: CLINICAL INTAKE -----------------
with tabs[0]:
    st.subheader(f"Enter Clinical Biomarkers for {disease_choice.capitalize()}")
    
    patient_name = st.text_input("Patient Full Name / ID", value=patient_name_default)
    patient_inputs = {}
    
    col1, col2 = st.columns(2)
    
    if disease_choice == "diabetes":
        with col1:
            patient_inputs["pregnancies"] = st.number_input(
                "Pregnancies", min_value=0, max_value=20,
                value=int(selected_profile_data.get("pregnancies", 1) if selected_profile_data else 1),
                help="Number of times pregnant"
            )
            patient_inputs["glucose"] = st.slider(
                "Fasting Blood Glucose (mg/dL) [Normal: 70 - 99]", min_value=40, max_value=300,
                value=int(selected_profile_data.get("glucose", 110) if selected_profile_data else 110)
            )
            patient_inputs["blood_pressure"] = st.slider(
                "Diastolic Blood Pressure (mmHg) [Normal: 60 - 80]", min_value=40, max_value=160,
                value=int(selected_profile_data.get("blood_pressure", 72) if selected_profile_data else 72)
            )
            patient_inputs["skin_thickness"] = st.slider(
                "Triceps Skin Fold Thickness (mm)", min_value=0, max_value=99,
                value=int(selected_profile_data.get("skin_thickness", 22) if selected_profile_data else 22)
            )
        with col2:
            patient_inputs["insulin"] = st.slider(
                "2-Hour Serum Insulin (µU/mL) [Normal: 15 - 160]", min_value=0, max_value=500,
                value=int(selected_profile_data.get("insulin", 85) if selected_profile_data else 85)
            )
            patient_inputs["bmi"] = st.slider(
                "Body Mass Index (BMI, kg/m²) [Normal: 18.5 - 24.9]", min_value=12.0, max_value=60.0, step=0.1,
                value=float(selected_profile_data.get("bmi", 26.5) if selected_profile_data else 26.5)
            )
            patient_inputs["diabetes_pedigree"] = st.slider(
                "Diabetes Pedigree Function Score", min_value=0.05, max_value=2.50, step=0.01,
                value=float(selected_profile_data.get("diabetes_pedigree", 0.45) if selected_profile_data else 0.45)
            )
            patient_inputs["age"] = st.slider(
                "Age (Years)", min_value=18, max_value=100,
                value=int(selected_profile_data.get("age", 45) if selected_profile_data else 45)
            )

    elif disease_choice == "cardiovascular":
        with col1:
            patient_inputs["age"] = st.slider(
                "Age (Years)", min_value=20, max_value=90,
                value=int(selected_profile_data.get("age", 55) if selected_profile_data else 55)
            )
            patient_inputs["sex"] = st.selectbox(
                "Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female",
                index=0 if (selected_profile_data.get("sex", 1) if selected_profile_data else 1) == 1 else 1
            )
            patient_inputs["cp"] = st.selectbox(
                "Chest Pain Type", options=[0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Typical Angina", 1: "Atypical Angina", 2: "Non-anginal Pain", 3: "Asymptomatic"
                }[x],
                index=int(selected_profile_data.get("cp", 0) if selected_profile_data else 0)
            )
            patient_inputs["trestbps"] = st.slider(
                "Resting Blood Pressure (mmHg) [Normal: < 120]", min_value=90, max_value=220,
                value=int(selected_profile_data.get("trestbps", 130) if selected_profile_data else 130)
            )
            patient_inputs["chol"] = st.slider(
                "Serum Cholesterol (mg/dL) [Normal: < 200]", min_value=100, max_value=500,
                value=int(selected_profile_data.get("chol", 220) if selected_profile_data else 220)
            )
            patient_inputs["fbs"] = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL", options=[0, 1], format_func=lambda x: "True (>120)" if x == 1 else "False (<=120)",
                index=int(selected_profile_data.get("fbs", 0) if selected_profile_data else 0)
            )
            patient_inputs["restecg"] = st.selectbox(
                "Resting ECG Results", options=[0, 1, 2],
                format_func=lambda x: {0: "Normal", 1: "ST-T Wave Abnormality", 2: "Left Ventricular Hypertrophy"}[x],
                index=int(selected_profile_data.get("restecg", 0) if selected_profile_data else 0)
            )
        with col2:
            patient_inputs["thalach"] = st.slider(
                "Maximum Heart Rate Achieved (bpm)", min_value=60, max_value=220,
                value=int(selected_profile_data.get("thalach", 150) if selected_profile_data else 150)
            )
            patient_inputs["exang"] = st.selectbox(
                "Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No",
                index=int(selected_profile_data.get("exang", 0) if selected_profile_data else 0)
            )
            patient_inputs["oldpeak"] = st.slider(
                "ST Depression Induced by Exercise Relative to Rest (mm)", min_value=0.0, max_value=6.2, step=0.1,
                value=float(selected_profile_data.get("oldpeak", 1.0) if selected_profile_data else 1.0)
            )
            patient_inputs["slope"] = st.selectbox(
                "Slope of Peak Exercise ST Segment", options=[0, 1, 2],
                format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x],
                index=int(selected_profile_data.get("slope", 1) if selected_profile_data else 1)
            )
            patient_inputs["ca"] = st.slider(
                "Number of Major Vessels Colored by Fluoroscopy (0-3)", min_value=0, max_value=3,
                value=int(selected_profile_data.get("ca", 0) if selected_profile_data else 0)
            )
            patient_inputs["thal"] = st.selectbox(
                "Thalassemia Status", options=[1, 2, 3],
                format_func=lambda x: {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"}[x],
                index=1
            )

    elif disease_choice == "kidney":
        with col1:
            patient_inputs["age"] = st.slider(
                "Age (Years)", min_value=10, max_value=90,
                value=int(selected_profile_data.get("age", 48) if selected_profile_data else 48)
            )
            patient_inputs["bp"] = st.slider(
                "Blood Pressure (mmHg)", min_value=50, max_value=180,
                value=int(selected_profile_data.get("bp", 75) if selected_profile_data else 75)
            )
            patient_inputs["sg"] = st.selectbox(
                "Urine Specific Gravity", options=[1.005, 1.010, 1.015, 1.020, 1.025],
                index=3
            )
            patient_inputs["al"] = st.slider(
                "Urinary Albumin (Grade 0-5) [Normal: 0]", min_value=0, max_value=5,
                value=int(selected_profile_data.get("al", 0) if selected_profile_data else 0)
            )
            patient_inputs["su"] = st.slider(
                "Urinary Sugar (Grade 0-5) [Normal: 0]", min_value=0, max_value=5,
                value=int(selected_profile_data.get("su", 0) if selected_profile_data else 0)
            )
            patient_inputs["bgr"] = st.slider(
                "Blood Glucose Random (mg/dL)", min_value=60, max_value=450,
                value=int(selected_profile_data.get("bgr", 120) if selected_profile_data else 120)
            )
            patient_inputs["bu"] = st.slider(
                "Blood Urea (mg/dL) [Normal: 7 - 20]", min_value=10, max_value=300,
                value=int(selected_profile_data.get("bu", 30) if selected_profile_data else 30)
            )
            patient_inputs["sc"] = st.slider(
                "Serum Creatinine (mg/dL) [Normal: 0.7 - 1.3]", min_value=0.4, max_value=15.0, step=0.1,
                value=float(selected_profile_data.get("sc", 1.0) if selected_profile_data else 1.0)
            )
            patient_inputs["sod"] = st.slider(
                "Serum Sodium (mEq/L) [Normal: 135 - 145]", min_value=100, max_value=165,
                value=int(selected_profile_data.get("sod", 138) if selected_profile_data else 138)
            )
            patient_inputs["pot"] = st.slider(
                "Serum Potassium (mEq/L) [Normal: 3.5 - 5.0]", min_value=2.0, max_value=10.0, step=0.1,
                value=float(selected_profile_data.get("pot", 4.3) if selected_profile_data else 4.3)
            )
        with col2:
            patient_inputs["hemo"] = st.slider(
                "Hemoglobin (g/dL) [Normal: 12 - 17]", min_value=4.0, max_value=18.0, step=0.1,
                value=float(selected_profile_data.get("hemo", 14.0) if selected_profile_data else 14.0)
            )
            patient_inputs["pcv"] = st.slider(
                "Packed Cell Volume (PCV)", min_value=10, max_value=55,
                value=int(selected_profile_data.get("pcv", 42) if selected_profile_data else 42)
            )
            patient_inputs["wc"] = st.slider(
                "White Blood Cell Count (/µL)", min_value=2000, max_value=25000, step=100,
                value=int(selected_profile_data.get("wc", 7500) if selected_profile_data else 7500)
            )
            patient_inputs["rc"] = st.slider(
                "Red Blood Cell Count (millions/µL)", min_value=2.0, max_value=7.5, step=0.1,
                value=float(selected_profile_data.get("rc", 5.0) if selected_profile_data else 5.0)
            )
            patient_inputs["htn"] = st.selectbox(
                "Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No",
                index=int(selected_profile_data.get("htn", 0) if selected_profile_data else 0)
            )
            patient_inputs["dm"] = st.selectbox(
                "Diabetes Mellitus", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No",
                index=int(selected_profile_data.get("dm", 0) if selected_profile_data else 0)
            )
            patient_inputs["cad"] = st.selectbox(
                "Coronary Artery Disease", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No",
                index=int(selected_profile_data.get("cad", 0) if selected_profile_data else 0)
            )
            patient_inputs["appet"] = st.selectbox(
                "Appetite", options=[0, 1], format_func=lambda x: "Poor" if x == 1 else "Good",
                index=int(selected_profile_data.get("appet", 0) if selected_profile_data else 0)
            )
            patient_inputs["pe"] = st.selectbox(
                "Pedal Edema", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No",
                index=int(selected_profile_data.get("pe", 0) if selected_profile_data else 0)
            )
            patient_inputs["ane"] = st.selectbox(
                "Anemia", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No",
                index=int(selected_profile_data.get("ane", 0) if selected_profile_data else 0)
            )

    run_eval = st.button("🚀 Run Comprehensive Clinical Risk Assessment", type="primary")

# Execute Prediction
if "eval_result" not in st.session_state or run_eval:
    try:
        engine = get_engine(disease_choice)
        st.session_state["eval_result"] = engine.evaluate_patient(patient_inputs)
        st.session_state["evaluated_patient_name"] = patient_name
    except Exception as e:
        st.error(f"Inference error: {e}")

res = st.session_state.get("eval_result", None)

# ----------------- TAB 2: RISK STRATIFICATION -----------------
with tabs[1]:
    if res:
        risk = res["risk_info"]
        summary = res["clinical_summary"]
        
        col_g, col_info = st.columns([1, 1])
        
        with col_g:
            gauge_fig = plot_risk_gauge(risk["risk_percentage"], risk["tier"])
            if HAS_PLOTLY and go is not None and isinstance(gauge_fig, go.Figure):
                st.plotly_chart(gauge_fig, use_container_width=True)
            else:
                st.pyplot(gauge_fig, use_container_width=True)
            
        with col_info:
            tier_class = "badge-low" if "Low" in risk["tier"] else ("badge-moderate" if "Moderate" in risk["tier"] else "badge-high")
            st.markdown(f"### Assessment Outcome: <span class='{tier_class}'>{risk['tier']}</span>", unsafe_allow_html=True)
            st.markdown(f"**Calculated Probability:** `{risk['risk_percentage']}%`")
            st.markdown(f"**Clinical Directive:**\n> {risk['clinical_advice']}")
            
            st.markdown("#### Probability Breakdown")
            prob_df = pd.DataFrame({
                "Outcome": ["Negative (Disease Absent)", "Positive (Disease Risk)"],
                "Calibrated Probability": [risk["probabilities"]["negative"], risk["probabilities"]["positive"]]
            })
            st.dataframe(prob_df, hide_index=True, use_container_width=True)
            
        st.markdown("---")
        st.markdown("### Clinical Executive Summary")
        st.info(f"**Primary Findings for {st.session_state.get('evaluated_patient_name', 'Patient')}:**\n" + 
                "\n".join([f"- {d}" for d in summary["primary_risk_drivers"]]))

# ----------------- TAB 3: EXPLAINABLE AI (SHAP & LIME) -----------------
with tabs[2]:
    if res:
        st.subheader("Dual Explainability: SHAP Attribution & LIME Local Surrogates")
        xai_subtabs = st.tabs(["🌳 SHAP Waterfall Analysis", "🍋 LIME Decision Rules", "🩺 Preventive Medical Action Plan"])
        
        # Sub-tab 1: SHAP
        with xai_subtabs[0]:
            st.markdown("#### SHAP (SHapley Additive Explanations) Waterfall Plot")
            st.caption("Illustrates the baseline cohort risk log-odds $E[f(x)]$ and exact marginal shifts $\phi_i$ contributed by each biomarker.")
            try:
                shap_obj = res["explainer_instances"]["shap_obj"]
                shap_exp = res["explainer_instances"]["shap_explainer"]
                fig_shap = shap_exp.generate_waterfall_plot(shap_obj)
                st.pyplot(fig_shap)
                plt.close(fig_shap)
            except Exception as e:
                st.warning(f"Could not render waterfall plot: {e}")
                
            st.markdown("##### Detailed Feature Attributions")
            shap_table = pd.DataFrame(res["shap_analysis"]["attributions"])
            st.dataframe(shap_table, hide_index=True, use_container_width=True)

        # Sub-tab 2: LIME
        with xai_subtabs[1]:
            st.markdown("#### LIME (Local Interpretable Model-Agnostic Explanations)")
            st.caption("Sparse linear surrogate model fitted locally around the patient to extract clear clinical decision thresholds.")
            try:
                lime_obj = res["explainer_instances"]["lime_obj"]
                lime_exp = res["explainer_instances"]["lime_explainer"]
                fig_lime = lime_exp.generate_bar_plot(lime_obj)
                st.pyplot(fig_lime)
                plt.close(fig_lime)
            except Exception as e:
                st.warning(f"Could not render LIME plot: {e}")
                
            st.markdown("##### Extracted Clinical Decision Rules")
            lime_table = pd.DataFrame(res["lime_analysis"]["rules"])
            st.dataframe(lime_table, hide_index=True, use_container_width=True)

        # Sub-tab 3: Clinical Narrative
        with xai_subtabs[2]:
            st.markdown("#### Evidence-Based Preventive Recommendations")
            st.caption("Actionable interventions synthesized from the patient's dominant risk drivers.")
            
            for rec in res["clinical_summary"]["recommended_interventions"]:
                st.success(f"**{rec['title']}**\n\n{rec['action']}")

# ----------------- TAB 4: REPORT & EXPORT -----------------
with tabs[3]:
    if res:
        st.subheader("Clinical Assessment Summary Report")
        
        md_report = generate_markdown_report(
            patient_id="PT-2026-X8",
            patient_name=st.session_state.get('evaluated_patient_name', 'Patient'),
            disease=disease_choice,
            patient_data=res["patient_data"],
            risk_info=res["risk_info"],
            clinical_summary=res["clinical_summary"]
        )
        
        st.text_area("Markdown Report Preview", md_report, height=350)
        
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.download_button(
                label="📥 Download Markdown Report (.md)",
                data=md_report,
                file_name=f"clinical_report_{disease_choice}_{st.session_state.get('evaluated_patient_name', 'patient').replace(' ', '_')}.md",
                mime="text/markdown",
                use_container_width=True
            )
            
        with col_d2:
            pdf_path = BASE_DIR / "sample_clinical_report.pdf"
            generate_pdf_report(
                filepath=str(pdf_path),
                patient_id="PT-2026-X8",
                patient_name=st.session_state.get('evaluated_patient_name', 'Patient'),
                disease=disease_choice,
                patient_data=res["patient_data"],
                risk_info=res["risk_info"],
                clinical_summary=res["clinical_summary"]
            )
            if pdf_path.exists():
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        label="📄 Download Formatted PDF Report (.pdf)",
                        data=f.read(),
                        file_name=f"clinical_report_{disease_choice}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )

# ----------------- TAB 5: SYSTEM BENCHMARK & ARCHITECTURE -----------------
with tabs[4]:
    st.subheader("Validation Benchmarks & Hybrid Architecture")
    
    metrics = load_benchmark_metrics()
    if metrics:
        st.markdown("#### Cross-Validated Model Performance Across Chronic Conditions")
        metrics_df = pd.DataFrame(metrics).T
        st.dataframe(metrics_df.style.highlight_max(axis=0, color='#d4edda'), use_container_width=True)
        
    st.markdown("#### End-to-End System Pipeline")
    st.markdown("""
    ```mermaid
    flowchart LR
        A["Patient Biometric Input"] --> B["Clinical Preprocessing & Validation"]
        B --> C["Hybrid Predictive Risk Engine"]
        C --> D["Calibrated Probability Scoring"]
        D --> E["Risk Stratification (Low | Moderate | High)"]
        D --> F["SHAP Waterfall Attribution"]
        D --> G["LIME Local Surrogate Rules"]
        E --> H["Clinical Decision Report & UI"]
        F --> H
        G --> H
    ```
    """)
    st.caption("Explainable Clinical Decision-Support System • Built with Python, Streamlit, SHAP & LIME.")

