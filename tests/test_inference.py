"""
Integration test for the Chronic Disease Prediction & Explainability Engine.
"""
import json
from config import BASE_DIR
from src.models.predictor import ChronicDiseasePredictorEngine

def test_engine():
    with open(BASE_DIR / "data" / "sample_patients.json", "r") as f:
        profiles = json.load(f)["profiles"]
        
    print(f"Loaded {len(profiles)} sample clinical profiles.")
    
    for profile in profiles[:3]:
        p_id = profile["id"]
        p_name = profile["name"]
        disease = profile["disease"]
        p_data = profile["data"]
        
        print(f"\n==========================================")
        print(f"Testing Patient: {p_name} ({disease.upper()})")
        print(f"==========================================")
        
        engine = ChronicDiseasePredictorEngine(disease=disease)
        result = engine.evaluate_patient(p_data)
        
        risk = result["risk_info"]
        print(f"Result: {risk['tier']} ({risk['risk_percentage']}%)")
        print(f"Advice: {risk['clinical_advice']}")
        
        shap_top = result["shap_analysis"]["attributions"][:2]
        print("Top SHAP Features:")
        for s in shap_top:
            print(f"  - {s['feature']}: {s['shap_value']:.3f} ({s['direction']})")
            
        lime_rules = result["lime_analysis"]["rules"][:2]
        print("Top LIME Rules:")
        for r in lime_rules:
            print(f"  - Rule: {r['rule']} (weight: {r['weight']:.3f})")
            
        print("Clinical Summary Drivers:")
        for d in result["clinical_summary"]["primary_risk_drivers"]:
            print(f"  - {d}")

if __name__ == "__main__":
    test_engine()

