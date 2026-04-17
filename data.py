"""
data.py — Synthetic data generation for the health monitoring system.

Generates patient health data with deterministic BP formulas + Gaussian noise.
Returns RAW BP values — scaling is handled externally by BPScaler.
"""

import logging
import numpy as np
import pandas as pd

from config import (
    FEATURE_RANGES,
    FEATURE_NAMES,
    SYSTOLIC_COEFFICIENTS,
    SYSTOLIC_NOISE_STD,
    DIASTOLIC_COEFFICIENTS,
    DIASTOLIC_NOISE_STD,
    RISK_THRESHOLDS,
    DEFAULT_NUM_SAMPLES,
    RANDOM_SEED,
    DATASET_PATH,
)

logger = logging.getLogger("health_monitor")


def generate_features(n_samples: int = DEFAULT_NUM_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate random patient features within the specified ranges.

    Args:
        n_samples: Number of patient samples to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns for each feature.
    """
    rng = np.random.RandomState(seed)
    data = {}

    for feature, (low, high) in FEATURE_RANGES.items():
        data[feature] = rng.uniform(low, high, n_samples)

    return pd.DataFrame(data)


def compute_raw_systolic_bp(features: pd.DataFrame, seed: int = RANDOM_SEED) -> np.ndarray:
    """
    Compute raw Systolic Blood Pressure using the deterministic formula + Gaussian noise.

    SBP_raw = 90 + 0.5*age + 1.2*bmi + 0.3*heart_rate + 0.8*sodium
              - 2.0*potassium + 1.5*stress_level - 1.0*activity_level + noise(0, 5)

    Returns unscaled values (~226-327). Scale with BPScaler for clinical values.
    """
    rng = np.random.RandomState(seed)
    coeffs = SYSTOLIC_COEFFICIENTS

    sbp = np.full(len(features), coeffs["intercept"])
    for feature_name in FEATURE_NAMES:
        sbp = sbp + coeffs[feature_name] * features[feature_name].values

    noise = rng.normal(0, SYSTOLIC_NOISE_STD, len(features))
    sbp = sbp + noise

    return sbp


def compute_raw_diastolic_bp(features: pd.DataFrame, seed: int = RANDOM_SEED) -> np.ndarray:
    """
    Compute raw Diastolic Blood Pressure using the deterministic formula + Gaussian noise.

    DBP_raw = 60 + 0.3*age + 0.8*bmi + 0.2*heart_rate + 0.5*sodium
              - 1.5*potassium + 1.0*stress_level - 0.8*activity_level + noise(0, 3)

    Returns unscaled values (~148-206). Scale with BPScaler for clinical values.
    """
    rng = np.random.RandomState(seed + 1)  # Different seed from systolic
    coeffs = DIASTOLIC_COEFFICIENTS

    dbp = np.full(len(features), coeffs["intercept"])
    for feature_name in FEATURE_NAMES:
        dbp = dbp + coeffs[feature_name] * features[feature_name].values

    noise = rng.normal(0, DIASTOLIC_NOISE_STD, len(features))
    dbp = dbp + noise

    return dbp


def classify_risk(sbp: float, dbp: float) -> str:
    """
    Classify hypertension risk based on SCALED blood pressure values.

    MUST be called with scaled BP only — never with raw BP.

    | Category             | Condition                 |
    |----------------------|---------------------------|
    | Normal               | SBP < 120 AND DBP < 80   |
    | Elevated             | SBP 120-129 AND DBP < 80 |
    | Hypertension Stage 1 | SBP 130-139 OR DBP 80-89 |
    | Hypertension Stage 2 | SBP >= 140 OR DBP >= 90   |
    """
    t = RISK_THRESHOLDS

    if sbp >= t["stage2_sbp_min"] or dbp >= t["stage2_dbp_min"]:
        return "Hypertension Stage 2"
    elif sbp >= t["stage1_sbp_min"] or dbp >= t["stage1_dbp_min"]:
        return "Hypertension Stage 1"
    elif sbp >= t["elevated_sbp_min"] and dbp < t["normal_dbp_max"]:
        return "Elevated"
    else:
        return "Normal"


def classify_risk_array(sbp_array: np.ndarray, dbp_array: np.ndarray) -> np.ndarray:
    """
    Vectorized risk classification for arrays of SCALED BP values.
    """
    return np.array([
        classify_risk(float(sbp), float(dbp))
        for sbp, dbp in zip(sbp_array, dbp_array)
    ])


def generate_dataset(n_samples: int = DEFAULT_NUM_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic health dataset with features and RAW BP values.

    Output columns:
        age, bmi, heart_rate, sodium, potassium, stress_level, activity_level,
        raw_systolic_bp, raw_diastolic_bp

    NOTE: No scaling. No risk_category. Scaling and classification happen
    downstream via BPScaler and classify_risk().

    Args:
        n_samples: Number of samples to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with features and raw BP columns.
    """
    features = generate_features(n_samples, seed)

    raw_sbp = compute_raw_systolic_bp(features, seed)
    raw_dbp = compute_raw_diastolic_bp(features, seed)

    df = features.copy()
    df["raw_systolic_bp"] = raw_sbp
    df["raw_diastolic_bp"] = raw_dbp

    logger.info(
        "Generated dataset: %d samples, raw SBP [%.1f, %.1f], raw DBP [%.1f, %.1f]",
        n_samples, raw_sbp.min(), raw_sbp.max(), raw_dbp.min(), raw_dbp.max(),
    )

    return df


def print_bp_distribution(df: pd.DataFrame):
    """
    Print BP distribution statistics and class balance for validation.

    Expects a DataFrame with 'systolic_bp', 'diastolic_bp', and 'risk_category' columns
    (i.e., after scaling and classification have been applied).
    """
    print("\n  BP Distribution Summary:")
    print("  " + "-" * 50)
    print(f"  Systolic  BP -- Min: {df['systolic_bp'].min():.1f}, "
          f"Max: {df['systolic_bp'].max():.1f}, "
          f"Mean: {df['systolic_bp'].mean():.1f}, "
          f"Std: {df['systolic_bp'].std():.1f}")
    print(f"  Diastolic BP -- Min: {df['diastolic_bp'].min():.1f}, "
          f"Max: {df['diastolic_bp'].max():.1f}, "
          f"Mean: {df['diastolic_bp'].mean():.1f}, "
          f"Std: {df['diastolic_bp'].std():.1f}")

    if "risk_category" in df.columns:
        print("\n  Risk Category Distribution:")
        print("  " + "-" * 50)
        counts = df["risk_category"].value_counts()
        total = len(df)
        for cat, count in counts.items():
            pct = count / total * 100
            bar = "#" * int(pct / 2)
            print(f"  {cat:<25s}: {count:>5d} ({pct:>5.1f}%) {bar}")

        n_categories = len(counts)
        print(f"\n  Risk categories present: {n_categories}/4")
        if n_categories >= 3:
            print("  [OK] Multi-class dataset validated.")
        else:
            print("  [WARNING] Insufficient class diversity!")


def save_dataset(df: pd.DataFrame, path: str = DATASET_PATH) -> str:
    """Save dataset to CSV file."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load dataset from CSV file."""
    return pd.read_csv(path)
