"""
Synthetic Data Generator for Ayurvedic Herb Recommender.

Generates a realistic dataset with 40 binary symptom columns and a target
column mapping to ~20 Ayurvedic herb remedies. Each herb is associated
with a realistic symptom profile, and noise is added for realism.
"""
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import config
from src.utils import setup_logging

logger = setup_logging()


def generate_synthetic_data(
    n_samples: int = None,
    random_state: int = None,
) -> pd.DataFrame:
    """
    Generate a synthetic Ayurvedic herb recommendation dataset.

    For each sample:
      1. A herb remedy is chosen (roughly uniform).
      2. Its primary symptoms are activated with high probability (0.7-0.9).
      3. Random secondary symptoms are activated with lower probability (0.05-0.15).
      4. This creates a learnable but noisy signal.

    Returns:
        pd.DataFrame with symptom columns + 'remedy' target column.
    """
    n_samples = n_samples or config.SYNTHETIC_SAMPLES
    random_state = random_state or config.RANDOM_STATE
    rng = np.random.RandomState(random_state)

    symptom_cols = config.SYMPTOM_COLUMNS
    herb_profiles = config.HERB_SYMPTOM_PROFILES
    herbs = list(herb_profiles.keys())

    rows = []
    labels = []

    samples_per_herb = n_samples // len(herbs)
    remainder = n_samples % len(herbs)

    for idx, herb in enumerate(herbs):
        count = samples_per_herb + (1 if idx < remainder else 0)
        primary_symptoms = herb_profiles[herb]

        for _ in range(count):
            row = {}
            for symptom in symptom_cols:
                if symptom in primary_symptoms:
                    # Primary symptoms: high activation probability
                    # First 3 symptoms have highest probability
                    rank = primary_symptoms.index(symptom)
                    prob = 0.85 - (rank * 0.05)  # 0.85, 0.80, 0.75, 0.70, 0.65, 0.60
                    prob = max(prob, 0.55)
                    row[symptom] = rng.binomial(1, prob)
                else:
                    # Non-primary symptoms: low noise
                    row[symptom] = rng.binomial(1, 0.08)

            rows.append(row)
            labels.append(herb)

    df = pd.DataFrame(rows, columns=symptom_cols)
    df[config.TARGET_COL] = labels

    # Shuffle the dataset
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    logger.info(f"Generated {len(df)} samples with {len(symptom_cols)} symptom features")
    logger.info(f"Target distribution:\n{df[config.TARGET_COL].value_counts().to_string()}")

    return df


def save_dataset(df: pd.DataFrame, filepath: Path = None):
    """Save the generated dataset to CSV."""
    filepath = filepath or config.RAW_DATA_PATH
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    logger.info(f"Dataset saved to {filepath}")


def run_data_generation():
    """Generate and save the synthetic dataset."""
    logger.info("=" * 60)
    logger.info("STEP: Generating Synthetic Dataset")
    logger.info("=" * 60)
    df = generate_synthetic_data()
    save_dataset(df)
    return df


if __name__ == "__main__":
    run_data_generation()
