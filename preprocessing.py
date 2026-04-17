"""
preprocessing.py — Data preparation and splitting for the health monitoring system.

Handles splitting BEFORE scaling to prevent data leakage.
StandardScaler for features is applied INSIDE the sklearn Pipeline (see models.py).
"""

import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import FEATURE_NAMES, TEST_SIZE, RANDOM_SEED

logger = logging.getLogger("health_monitor")


def prepare_raw_data(df: pd.DataFrame) -> tuple:
    """
    Extract features and raw BP arrays from the generated dataset.

    Args:
        df: Dataset from generate_dataset() with raw_systolic_bp, raw_diastolic_bp columns.

    Returns:
        Tuple of (X, raw_sbp, raw_dbp) where:
            X: Feature matrix (DataFrame)
            raw_sbp: Raw systolic BP values (ndarray)
            raw_dbp: Raw diastolic BP values (ndarray)
    """
    X = df[FEATURE_NAMES].copy()
    raw_sbp = df["raw_systolic_bp"].values.copy()
    raw_dbp = df["raw_diastolic_bp"].values.copy()

    return X, raw_sbp, raw_dbp


def split_all(X, raw_sbp, raw_dbp, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED) -> tuple:
    """
    Split features and raw BP into train/test sets, keeping all arrays aligned.

    This split happens BEFORE scaling — critical for preventing data leakage.

    Args:
        X: Feature matrix.
        raw_sbp: Raw systolic BP values.
        raw_dbp: Raw diastolic BP values.
        test_size: Fraction of data for test set.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, raw_sbp_train, raw_sbp_test,
                  raw_dbp_train, raw_dbp_test).
    """
    # Stack BP targets for aligned splitting
    indices = np.arange(len(X))
    idx_train, idx_test = train_test_split(
        indices, test_size=test_size, random_state=seed,
    )

    X_train = X.iloc[idx_train].reset_index(drop=True)
    X_test = X.iloc[idx_test].reset_index(drop=True)
    raw_sbp_train = raw_sbp[idx_train]
    raw_sbp_test = raw_sbp[idx_test]
    raw_dbp_train = raw_dbp[idx_train]
    raw_dbp_test = raw_dbp[idx_test]

    logger.info(
        "Data split: train=%d, test=%d (test_size=%.2f)",
        len(X_train), len(X_test), test_size,
    )

    return (X_train, X_test, raw_sbp_train, raw_sbp_test,
            raw_dbp_train, raw_dbp_test)


# --- Legacy compatibility ---

def prepare_data(df: pd.DataFrame):
    """
    Legacy interface: prepare feature matrix and target arrays.

    For backward compatibility with code that expects (X, y_risk, y_sbp, y_dbp).
    Requires df to have 'systolic_bp', 'diastolic_bp', 'risk_category' columns
    (i.e., after scaling has been applied).
    """
    X = df[FEATURE_NAMES].copy()
    y_risk = df["risk_category"].copy()
    y_sbp = df["systolic_bp"].copy()
    y_dbp = df["diastolic_bp"].copy()
    return X, y_risk, y_sbp, y_dbp


def split_data(X, y, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED):
    """
    Legacy interface: split data into training and test sets (80/20).

    Supports stratified splitting for categorical targets.
    """
    stratify = y if _is_categorical(y) else None
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)


def _is_categorical(y) -> bool:
    """Check if the target variable is categorical (for stratified splitting)."""
    if isinstance(y, pd.Series):
        return y.dtype == object or y.dtype.name == "category"
    if isinstance(y, np.ndarray):
        return y.dtype == object
    return False


def get_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate summary statistics for the feature columns."""
    return df[FEATURE_NAMES].describe()
