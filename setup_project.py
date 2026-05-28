"""
Project Setup Script for Ayurvedic Herb Recommender
Uses pathlib and shutil to create folder structure, config, source files,
and move data files into their proper locations.
"""
from pathlib import Path
import shutil

# ── Project Root ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
ML_DIR = ROOT.parent  # c:\Users\Hp\OneDrive\Desktop\ML

print("=" * 60)
print("  Ayurvedic Herb Recommender — Project Setup")
print("=" * 60)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 1: Create Folder Structure
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
folders = [
    ROOT / "data" / "raw",
    ROOT / "data" / "processed",
    ROOT / "data" / "artifacts",
    ROOT / "notebooks",
    ROOT / "models",
    ROOT / "reports",
    ROOT / "src",
]

print("\n📁 Creating folders...")
for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)
    print(f"  ✅ {folder.relative_to(ROOT)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 2: Create config.py
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
config_content = '''\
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
TARGET_COL = "remedy"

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
'''

config_path = ROOT / "config.py"
config_path.write_text(config_content, encoding="utf-8")
print(f"\n📝 Created config.py")
print(f"  ✅ {config_path.relative_to(ROOT)}")
print(f"     → RANDOM_STATE=42, TEST_SIZE=0.2, N_SPLITS=10, N_ITER=30")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 3: Create src/__init__.py
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
init_path = ROOT / "src" / "__init__.py"
if not init_path.exists():
    init_path.write_text('"""Ayurvedic Herb Recommender source package."""\n', encoding="utf-8")
    print(f"\n📝 Created src/__init__.py")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 4: Create src/preprocess.py with placeholder functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
preprocess_content = '''\
"""
Preprocessing pipeline for the Ayurvedic Herb Recommender.
Handles data loading, cleaning, near-duplicate fixing, encoding, and scaling.
"""
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import json

import config


# ──────────────────────────────────────────────
#  Data Loading
# ──────────────────────────────────────────────
def load_data(file_path=None):
    """
    Load the raw dataset from CSV.

    Args:
        file_path: Path to CSV file. Defaults to config.RAW_DATA_PATH.

    Returns:
        pd.DataFrame: The loaded dataset.
    """
    # TODO: Implement data loading logic
    pass


# ──────────────────────────────────────────────
#  Near-Duplicate Fixing
# ──────────────────────────────────────────────
def fix_near_duplicates(df):
    """
    Detect and fix near-duplicate rows in the dataset.

    Near-duplicates are rows that differ by only 1-2 symptom columns
    but share the same remedy. These are consolidated to reduce noise.

    Args:
        df: pd.DataFrame with symptom columns and target.

    Returns:
        pd.DataFrame: Cleaned DataFrame with near-duplicates resolved.
    """
    # TODO: Implement near-duplicate detection and resolution
    pass


# ──────────────────────────────────────────────
#  Target Encoding
# ──────────────────────────────────────────────
def encode_target(df):
    """
    Encode the target (remedy) column using LabelEncoder.

    Saves the fitted LabelEncoder to config.LABEL_ENCODER_PATH
    and a class mapping CSV to config.CLASS_MAPPING_PATH.

    Args:
        df: pd.DataFrame containing the target column.

    Returns:
        tuple: (encoded DataFrame, fitted LabelEncoder)
    """
    # TODO: Implement label encoding for the target column
    pass


# ──────────────────────────────────────────────
#  Feature Scaling
# ──────────────────────────────────────────────
def scale_features(df, feature_cols=None):
    """
    Scale numeric feature columns using StandardScaler.

    Saves the fitted scaler to config.SCALER_PATH.

    Args:
        df: pd.DataFrame with features to scale.
        feature_cols: List of column names to scale.
                      Defaults to all columns except the target.

    Returns:
        tuple: (scaled DataFrame, fitted StandardScaler)
    """
    # TODO: Implement feature scaling logic
    pass


# ──────────────────────────────────────────────
#  Full Pipeline
# ──────────────────────────────────────────────
def preprocess_pipeline(raw_data_path=None):
    """
    Run the full preprocessing pipeline:
    1. load_data()
    2. fix_near_duplicates()
    3. encode_target()
    4. scale_features()

    Args:
        raw_data_path: Optional path to raw CSV.

    Returns:
        tuple: (processed DataFrame, LabelEncoder, StandardScaler, feature_cols)
    """
    # TODO: Chain all preprocessing steps together
    pass


if __name__ == "__main__":
    preprocess_pipeline()
'''

preprocess_path = ROOT / "src" / "preprocess.py"
preprocess_path.write_text(preprocess_content, encoding="utf-8")
print(f"\n📝 Created src/preprocess.py")
print(f"  ✅ Placeholder functions: load_data(), fix_near_duplicates(), encode_target(), scale_features()")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 5: Create src/train.py with placeholder functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
train_content = '''\
"""
Model training and evaluation for the Ayurvedic Herb Recommender.
Supports Random Forest and XGBoost with K-Fold cross-validation
and hyperparameter tuning.
"""
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
    RandomizedSearchCV,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from xgboost import XGBClassifier

import config


# ──────────────────────────────────────────────
#  Model Definitions
# ──────────────────────────────────────────────
def get_rf_model():
    """
    Create and return a Random Forest classifier with default hyperparameters.

    Returns:
        RandomForestClassifier instance configured with config.RANDOM_STATE.
    """
    # TODO: Implement Random Forest model creation
    pass


def get_xgb_model():
    """
    Create and return an XGBoost classifier with default hyperparameters.

    Returns:
        XGBClassifier instance configured with config.RANDOM_STATE.
    """
    # TODO: Implement XGBoost model creation
    pass


# ──────────────────────────────────────────────
#  Cross-Validation
# ──────────────────────────────────────────────
def run_cv(X, y, model=None, model_type="rf"):
    """
    Run Stratified K-Fold cross-validation on the given model.

    Uses config.N_SPLITS folds and config.RANDOM_STATE for reproducibility.

    Args:
        X: Feature matrix (pd.DataFrame or np.ndarray).
        y: Target vector.
        model: Pre-built model instance. If None, created from model_type.
        model_type: "rf" or "xgb" (used only if model is None).

    Returns:
        dict: fold_scores, mean_accuracy, std_accuracy, n_splits.
    """
    # TODO: Implement K-Fold cross-validation
    pass


# ──────────────────────────────────────────────
#  Hyperparameter Tuning
# ──────────────────────────────────────────────
def tune_hyperparams(X, y, model_type="rf"):
    """
    Perform RandomizedSearchCV hyperparameter tuning.

    Uses config.N_ITER iterations and config.N_SPLITS CV folds.

    Args:
        X: Feature matrix.
        y: Target vector.
        model_type: "rf" or "xgb".

    Returns:
        tuple: (best_model, best_params, best_score)
    """
    # TODO: Implement hyperparameter tuning with RandomizedSearchCV
    pass


# ──────────────────────────────────────────────
#  Full Training Pipeline
# ──────────────────────────────────────────────
def train_pipeline():
    """
    Full training pipeline:
    1. Load processed data
    2. Train RF and XGB models
    3. Run cross-validation
    4. Tune hyperparameters
    5. Evaluate and save best model

    Returns:
        tuple: (best_model, summary_dict)
    """
    # TODO: Chain all training steps together
    pass


if __name__ == "__main__":
    train_pipeline()
'''

train_path = ROOT / "src" / "train.py"
train_path.write_text(train_content, encoding="utf-8")
print(f"\n📝 Created src/train.py")
print(f"  ✅ Placeholder functions: get_rf_model(), get_xgb_model(), run_cv(), tune_hyperparams()")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 6: Create src/predict.py with placeholder functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
predict_content = '''\
"""
Prediction module for the Ayurvedic Herb Recommender.
Loads a trained model and artifacts, accepts symptom inputs, and returns remedies.
"""
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import json
import joblib

import config


# ──────────────────────────────────────────────
#  Model Loading
# ──────────────────────────────────────────────
def load_model(filepath=None):
    """
    Load a trained model from disk.

    Args:
        filepath: Path to the .pkl model file.
                  Defaults to config.BEST_MODEL_PATH.

    Returns:
        Trained model object.
    """
    # TODO: Implement model loading with joblib
    pass


# ──────────────────────────────────────────────
#  Prediction
# ──────────────────────────────────────────────
def predict_herbs(symptom_dict, model=None):
    """
    Predict the best herb remedy from a dictionary of symptom values.

    Builds a feature vector from the symptom dict, scales it using
    the saved scaler, and returns the model prediction with probabilities.

    Args:
        symptom_dict: dict mapping symptom names to 0/1 values.
                      e.g. {"stress": 1, "anxiety": 1, "insomnia": 1}
        model: Pre-loaded model. If None, loaded from disk.

    Returns:
        dict: predicted_remedy, confidence, all_probabilities.
    """
    # TODO: Implement symptom-based prediction
    pass


# ──────────────────────────────────────────────
#  Decode Prediction
# ──────────────────────────────────────────────
def decode_prediction(encoded_label):
    """
    Decode a numeric prediction back to the original herb/remedy name.

    Uses the saved LabelEncoder from config.LABEL_ENCODER_PATH.

    Args:
        encoded_label: int or array of ints (encoded class indices).

    Returns:
        str or list[str]: Decoded remedy name(s).
    """
    # TODO: Implement label decoding using saved LabelEncoder
    pass


if __name__ == "__main__":
    # Example usage
    test_symptoms = {
        "stress": 1,
        "anxiety": 1,
        "insomnia": 1,
        "fatigue": 1,
    }
    result = predict_herbs(test_symptoms)
    print(f"Prediction result: {result}")
'''

predict_path = ROOT / "src" / "predict.py"
predict_path.write_text(predict_content, encoding="utf-8")
print(f"\n📝 Created src/predict.py")
print(f"  ✅ Placeholder functions: load_model(), predict_herbs(), decode_prediction()")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 7: Move ayurvedic_final_corrected.csv → data/raw/
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📦 Moving data files...")

src_csv = ML_DIR / "ayurvedic_final_corrected.csv"
dst_csv = ROOT / "data" / "raw" / "ayurvedic_final_corrected.csv"
if src_csv.exists():
    shutil.move(str(src_csv), str(dst_csv))
    print(f"  ✅ Moved ayurvedic_final_corrected.csv → data/raw/")
elif dst_csv.exists():
    print(f"  ℹ️  ayurvedic_final_corrected.csv already in data/raw/")
else:
    print(f"  ⚠️  ayurvedic_final_corrected.csv not found in ML root")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 8: Move/verify processed CSVs → data/processed/
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
for csv_name in ["ayurvedic_fixed.csv", "ayurvedic_feature_engineered.csv"]:
    src = ML_DIR / csv_name
    dst = ROOT / "data" / "processed" / csv_name
    if src.exists():
        shutil.move(str(src), str(dst))
        print(f"  ✅ Moved {csv_name} → data/processed/")
    elif dst.exists():
        print(f"  ℹ️  {csv_name} already in data/processed/")
    else:
        print(f"  ⚠️  {csv_name} not found (will be generated by pipeline)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 9: Move all .ipynb files → notebooks/
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n📓 Moving notebook files...")
notebooks_moved = 0
for ipynb in ML_DIR.glob("*.ipynb"):
    dst = ROOT / "notebooks" / ipynb.name
    if not dst.exists():
        shutil.move(str(ipynb), str(dst))
        print(f"  ✅ Moved {ipynb.name} → notebooks/")
        notebooks_moved += 1
    else:
        print(f"  ℹ️  {ipynb.name} already in notebooks/")

if notebooks_moved == 0:
    existing = list((ROOT / "notebooks").glob("*.ipynb"))
    if existing:
        print(f"  ℹ️  {len(existing)} notebook(s) already in notebooks/")
    else:
        print(f"  ⚠️  No .ipynb files found to move")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 10: Move artifacts → data/artifacts/
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n🔧 Checking artifacts...")
# Check for a top-level artifacts/ folder in ML root
top_artifacts = ML_DIR / "artifacts"
artifact_files = ["label_encoder.pkl", "class_mapping.csv"]

for artifact in artifact_files:
    src = top_artifacts / artifact
    dst = ROOT / "data" / "artifacts" / artifact
    if src.exists():
        shutil.move(str(src), str(dst))
        print(f"  ✅ Moved {artifact} → data/artifacts/")
    elif dst.exists():
        print(f"  ℹ️  {artifact} already in data/artifacts/")
    else:
        print(f"  ⚠️  {artifact} not found (will be generated by pipeline)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STEP 11: Print Full Directory Tree
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "=" * 60)
print("  📂 Final Directory Tree")
print("=" * 60)


def print_tree(directory: Path, prefix: str = "", skip_dirs: set = None):
    """Recursively print a directory tree, skipping hidden/cache dirs."""
    if skip_dirs is None:
        skip_dirs = {"__pycache__", ".vscode", ".git", ".idea", "node_modules"}

    entries = sorted(directory.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
    entries = [e for e in entries if e.name not in skip_dirs]

    for i, entry in enumerate(entries):
        is_last = i == len(entries) - 1
        connector = "└── " if is_last else "├── "
        if entry.is_dir():
            print(f"{prefix}{connector}📁 {entry.name}/")
            extension = "    " if is_last else "│   "
            print_tree(entry, prefix + extension, skip_dirs)
        else:
            size_kb = entry.stat().st_size / 1024
            if size_kb > 1024:
                size_str = f"{size_kb / 1024:.1f} MB"
            elif size_kb > 1:
                size_str = f"{size_kb:.1f} KB"
            else:
                size_str = f"{entry.stat().st_size} B"
            print(f"{prefix}{connector}📄 {entry.name}  ({size_str})")


print(f"\n{ROOT.name}/")
print_tree(ROOT)

print("\n" + "=" * 60)
print("  ✅ Project setup complete!")
print("=" * 60)
