"""
Configuration for Ayurvedic Herb Recommender Pipeline.
All paths, hyperparameters, and feature/target definitions.
"""
from pathlib import Path

# ──────────────────────────────────────────────
#  Directory Setup
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
SRC_DIR = BASE_DIR / "src"

for d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, ARTIFACTS_DIR,
          MODELS_DIR, REPORTS_DIR, REPORTS_FIGURES_DIR, NOTEBOOKS_DIR, SRC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
#  Data File Paths
# ──────────────────────────────────────────────
RAW_DATA_PATH = RAW_DATA_DIR / "ayurvedic_final_corrected.csv"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "ayurvedic_fixed.csv"
FEATURE_DATA_PATH = PROCESSED_DATA_DIR / "ayurvedic_feature_engineered.csv"

# ──────────────────────────────────────────────
#  Artifact Paths
# ──────────────────────────────────────────────
LABEL_ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
CLASS_MAPPING_PATH = ARTIFACTS_DIR / "class_mapping.csv"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.json"

# ──────────────────────────────────────────────
#  Model Paths
# ──────────────────────────────────────────────
RF_MODEL_PATH = MODELS_DIR / "random_forest_best.pkl"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_best.pkl"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
MODEL_SUMMARY_PATH = MODELS_DIR / "model_summary.json"
KFOLD_RESULTS_PATH = MODELS_DIR / "kfold_results.json"

# ──────────────────────────────────────────────
#  Report Paths
# ──────────────────────────────────────────────
EVAL_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"
CONFUSION_MATRIX_PATH = REPORTS_FIGURES_DIR / "confusion_matrix.png"
SHAP_SUMMARY_PATH = REPORTS_FIGURES_DIR / "shap_summary.png"
SHAP_BAR_PATH = REPORTS_FIGURES_DIR / "shap_bar.png"
SHAP_WATERFALL_PATH = REPORTS_FIGURES_DIR / "shap_waterfall.png"
SHAP_VALUES_PATH = ARTIFACTS_DIR / "shap_importance.csv"

# ──────────────────────────────────────────────
#  Pipeline Hyperparameters
# ──────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COL = "Recommend Herbs"

# K-Fold Cross Validation
N_SPLITS = 10

# Hyperparameter Tuning
N_ITER = 30

# SHAP
SHAP_SAMPLE_SIZE = 100  # rows used for SHAP computation (speed)

# ──────────────────────────────────────────────
#  Symptom Definitions (40 binary columns)
# ──────────────────────────────────────────────
SYMPTOM_CATEGORIES = {
    "Digestive": [
        "bloating", "constipation", "diarrhea", "nausea",
        "acidity", "loss_of_appetite", "indigestion"
    ],
    "Mental & Neurological": [
        "anxiety", "stress", "insomnia", "depression",
        "brain_fog", "irritability"
    ],
    "Pain & Inflammation": [
        "headache", "joint_pain", "muscle_pain", "back_pain",
        "inflammation", "menstrual_cramps"
    ],
    "Respiratory": [
        "cough", "cold", "sore_throat", "nasal_congestion",
        "breathing_difficulty"
    ],
    "Skin & Hair": [
        "acne", "dry_skin", "hair_loss", "skin_rash",
        "dark_circles"
    ],
    "General / Metabolic": [
        "fatigue", "fever", "weight_gain", "low_immunity",
        "high_blood_sugar", "high_blood_pressure",
        "weak_digestion", "dehydration", "body_odor",
        "excessive_sweating"
    ],
}

# Flat list of all symptom columns
SYMPTOM_COLUMNS = []
for symptoms in SYMPTOM_CATEGORIES.values():
    SYMPTOM_COLUMNS.extend(symptoms)

# ──────────────────────────────────────────────
#  Herb / Remedy Definitions (20 remedies)
# ──────────────────────────────────────────────
HERB_REMEDIES = [
    "Ashwagandha", "Tulsi", "Triphala", "Brahmi", "Turmeric",
    "Neem", "Amla", "Shatavari", "Guduchi", "Arjuna",
    "Licorice", "Ginger", "Peppermint", "Fenugreek", "Moringa",
    "Bhringraj", "Punarnava", "Haritaki", "Shankhpushpi", "Vasaka",
]

# Symptom -> Herb mapping (primary & secondary symptoms per herb)
HERB_SYMPTOM_PROFILES = {
    "Ashwagandha":   ["stress", "anxiety", "insomnia", "fatigue", "brain_fog", "muscle_pain"],
    "Tulsi":         ["cold", "cough", "sore_throat", "fever", "low_immunity", "stress"],
    "Triphala":      ["constipation", "bloating", "indigestion", "weak_digestion", "acne", "weight_gain"],
    "Brahmi":        ["brain_fog", "anxiety", "insomnia", "depression", "irritability", "headache"],
    "Turmeric":      ["inflammation", "joint_pain", "acne", "skin_rash", "high_blood_sugar", "low_immunity"],
    "Neem":          ["acne", "skin_rash", "fever", "high_blood_sugar", "body_odor", "low_immunity"],
    "Amla":          ["hair_loss", "low_immunity", "acidity", "dry_skin", "dark_circles", "fatigue"],
    "Shatavari":     ["acidity", "dehydration", "menstrual_cramps", "fatigue", "stress", "dry_skin"],
    "Guduchi":       ["low_immunity", "fever", "high_blood_sugar", "skin_rash", "fatigue", "inflammation"],
    "Arjuna":        ["high_blood_pressure", "fatigue", "anxiety", "stress", "inflammation", "muscle_pain"],
    "Licorice":      ["sore_throat", "cough", "acidity", "cold", "nasal_congestion", "fatigue"],
    "Ginger":        ["nausea", "bloating", "indigestion", "cold", "muscle_pain", "loss_of_appetite"],
    "Peppermint":    ["headache", "nausea", "bloating", "indigestion", "irritability", "excessive_sweating"],
    "Fenugreek":     ["high_blood_sugar", "loss_of_appetite", "weight_gain", "hair_loss", "inflammation", "joint_pain"],
    "Moringa":       ["fatigue", "low_immunity", "weight_gain", "high_blood_pressure", "inflammation", "weak_digestion"],
    "Bhringraj":     ["hair_loss", "dark_circles", "insomnia", "headache", "dry_skin", "stress"],
    "Punarnava":     ["dehydration", "weight_gain", "joint_pain", "inflammation", "high_blood_pressure", "back_pain"],
    "Haritaki":      ["constipation", "bloating", "weak_digestion", "cough", "skin_rash", "low_immunity"],
    "Shankhpushpi":  ["anxiety", "insomnia", "depression", "brain_fog", "stress", "irritability"],
    "Vasaka":        ["cough", "breathing_difficulty", "nasal_congestion", "cold", "sore_throat", "fever"],
}

# Number of synthetic samples to generate
SYNTHETIC_SAMPLES = 2000
