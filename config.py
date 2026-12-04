"""
Configuration settings, clinical normal ranges, and file paths
for the Explainable Hybrid Chronic Disease Risk Framework.
"""
from pathlib import Path
import os

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
CACHE_DIR = BASE_DIR / ".cache"

# Configure Workspace-Local Cache Directories to prevent global permission issues
os.environ["SKB_DATA_DIRECTORY"] = str(CACHE_DIR / "skrub_data")
os.environ["MPLCONFIGDIR"] = str(CACHE_DIR / "matplotlib")
os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")

# Ensure directories exist
for d in [
    RAW_DATA_DIR, PROCESSED_DATA_DIR, SAVED_MODELS_DIR,
    CACHE_DIR / "skrub_data", CACHE_DIR / "matplotlib",
    CACHE_DIR / "huggingface", CACHE_DIR / "torch"
]:
    d.mkdir(parents=True, exist_ok=True)

# Risk Stratification Thresholds
RISK_THRESHOLDS = {
    "low": 0.30,      # Prob < 0.30 -> Low Risk
    "moderate": 0.70, # 0.30 <= Prob < 0.70 -> Moderate Risk
    "high": 1.00      # Prob >= 0.70 -> High Risk
}

# Supported Diseases
SUPPORTED_DISEASES = ["diabetes", "cardiovascular", "kidney"]

# Clinical Normal Reference Ranges for User Input Guidance
CLINICAL_REFERENCE_RANGES = {
    # General & Lifestyle
    "age": {"min": 18, "max": 100, "default": 45, "unit": "years", "label": "Age"},
    "bmi": {"min": 10.0, "max": 60.0, "default": 26.5, "unit": "kg/m²", "normal": "18.5 - 24.9", "label": "Body Mass Index (BMI)"},
    
    # Diabetes specific
    "glucose": {"min": 50, "max": 350, "default": 105, "unit": "mg/dL", "normal": "70 - 99", "label": "Fasting Glucose"},
    "blood_pressure": {"min": 60, "max": 200, "default": 120, "unit": "mmHg", "normal": "< 120", "label": "Resting Blood Pressure (Systolic)"},
    "insulin": {"min": 0, "max": 600, "default": 85, "unit": "µU/mL", "normal": "15 - 160", "label": "Serum Insulin (2-hour)"},
    "pregnancies": {"min": 0, "max": 17, "default": 1, "unit": "", "label": "Number of Pregnancies"},
    "skin_thickness": {"min": 0, "max": 99, "default": 23, "unit": "mm", "normal": "10 - 50", "label": "Triceps Skinfold Thickness"},
    "diabetes_pedigree": {"min": 0.05, "max": 2.50, "default": 0.45, "unit": "", "label": "Diabetes Pedigree Score"},
    
    # Cardiovascular specific
    "cholesterol": {"min": 100, "max": 500, "default": 210, "unit": "mg/dL", "normal": "< 200", "label": "Serum Total Cholesterol"},
    "max_heart_rate": {"min": 60, "max": 220, "default": 150, "unit": "bpm", "normal": "60 - 100 at rest", "label": "Maximum Heart Rate Achieved"},
    "st_depression": {"min": 0.0, "max": 6.2, "default": 1.0, "unit": "mm", "normal": "< 1.0", "label": "ST Depression (Exercise Relative to Rest)"},
    
    # Chronic Kidney Disease specific
    "serum_creatinine": {"min": 0.3, "max": 15.0, "default": 1.1, "unit": "mg/dL", "normal": "0.7 - 1.3", "label": "Serum Creatinine"},
    "blood_urea": {"min": 10, "max": 250, "default": 35, "unit": "mg/dL", "normal": "7 - 20", "label": "Blood Urea"},
    "hemoglobin": {"min": 4.0, "max": 18.0, "default": 13.5, "unit": "g/dL", "normal": "13.5 - 17.5 (M) / 12.0 - 15.5 (F)", "label": "Hemoglobin"},
    "albumin": {"min": 0, "max": 5, "default": 0, "unit": "grade (0-5)", "normal": "0 (Negative)", "label": "Urinary Albumin Level"},
    "specific_gravity": {"min": 1.005, "max": 1.030, "default": 1.020, "unit": "", "normal": "1.015 - 1.025", "label": "Urine Specific Gravity"}
}
