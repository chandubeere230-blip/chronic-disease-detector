"""
Clinical Narrative Generator.
Translates mathematical SHAP and LIME attributions into actionable clinical insights
and personalized preventive medical guidance for healthcare decision-support.
"""
from typing import Dict, Any, List
from config import CLINICAL_REFERENCE_RANGES

# Disease-specific preventive medical guidelines
RECOMMENDATIONS_DB = {
    "glucose": {
        "title": "Glycemic Control & Metabolic Intervention",
        "action": "Initiate dietary carbohydrate monitoring (Mediterranean / low glycemic index diet). Schedule fasting plasma glucose and HbA1c test within 60 days. Screen for insulin resistance."
    },
    "bmi": {
        "title": "Weight & Metabolic Optimization",
        "action": "Target a 5-10% gradual body weight reduction through structured aerobic and resistance exercise (150 min/week). Consult a clinical nutritionist."
    },
    "blood_pressure": {
        "title": "Hypertension & Vascular Management",
        "action": "Implement Dietary Approaches to Stop Hypertension (DASH diet) with sodium restriction (< 2,000 mg/day). Conduct home blood pressure tracking twice daily for 2 weeks."
    },
    "cholesterol": {
        "title": "Lipid & Atherosclerosis Risk Reduction",
        "action": "Order a complete fasting lipid panel (LDL-C, HDL-C, Triglycerides, ApoB). Consider statin therapy evaluation if LDL-C exceeds target threshold. Emphasize dietary soluble fiber."
    },
    "serum_creatinine": {
        "title": "Renal Function & Filtration Preservation",
        "action": "Urgent calculation of estimated Glomerular Filtration Rate (eGFR). Avoid nephrotoxic agents (NSAIDs). Order spot urine albumin-to-creatinine ratio (uACR) and nephrology consult."
    },
    "albumin": {
        "title": "Proteinuria / Microalbuminuria Follow-up",
        "action": "Repeat early morning urine protein assessment. Evaluate for ACE-inhibitor or ARB renoprotective therapy to reduce intraglomerular pressure."
    },
    "oldpeak": {
        "title": "Myocardial Ischemia Evaluation",
        "action": "Observed significant exercise-induced ST-segment depression indicates possible coronary ischemia. Cardiology referral for formal stress echocardiography or coronary CT angiography."
    },
    "exang": {
        "title": "Exercise-Induced Angina Protocol",
        "action": "Prescribe anti-anginal medications as clinically indicated. Advise against unmonitored strenuous physical exertion pending full cardiac evaluation."
    }
}

def generate_clinical_summary(
    disease: str,
    risk_info: Dict[str, Any],
    shap_data: Dict[str, Any],
    lime_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Synthesize model predictions and XAI outputs into a clinical decision narrative.
    """
    tier = risk_info["tier"]
    score_pct = risk_info["risk_percentage"]
    
    # Extract top positive contributors (risk drivers)
    risk_drivers = [a for a in shap_data["attributions"] if a["shap_value"] > 0][:3]
    # Extract top protective factors
    protective_factors = [a for a in shap_data["attributions"] if a["shap_value"] < 0][:2]
    
    # Build clinical narrative points
    driver_bullets = []
    for item in risk_drivers:
        feat = item["feature"]
        val = item["patient_value"]
        ref = CLINICAL_REFERENCE_RANGES.get(feat, {})
        ref_text = f" (Normal: {ref.get('normal', 'N/A')} {ref.get('unit', '')})" if ref else ""
        driver_bullets.append(
            f"**{ref.get('label', feat.capitalize())}**: Patient value `{val}`{ref_text} significantly increased risk (+{item['shap_value']:.3f} log-odds)."
        )
        
    protective_bullets = []
    for item in protective_factors:
        feat = item["feature"]
        val = item["patient_value"]
        ref = CLINICAL_REFERENCE_RANGES.get(feat, {})
        ref_text = f" ({ref.get('unit', '')})" if ref else ""
        protective_bullets.append(
            f"**{ref.get('label', feat.capitalize())}**: Value `{val}`{ref_text} provided a protective buffering effect ({item['shap_value']:.3f} log-odds)."
        )

    # Synthesize actionable recommendations based on top risk drivers
    actions = []
    for item in risk_drivers:
        feat = item["feature"]
        if feat in RECOMMENDATIONS_DB:
            actions.append(RECOMMENDATIONS_DB[feat])
            
    # Default lifestyle recommendation if specific ones don't match
    if not actions:
        actions.append({
            "title": "General Cardiovascular & Metabolic Prevention",
            "action": "Maintain balanced Mediterranean diet, regular physical exercise, smoking cessation, and annual biometric screening."
        })

    return {
        "headline": f"{tier.upper()} ({score_pct}% Estimated Probability for {disease.capitalize()})",
        "clinical_advice": risk_info["clinical_advice"],
        "primary_risk_drivers": driver_bullets,
        "protective_factors": protective_bullets,
        "recommended_interventions": actions
    }

