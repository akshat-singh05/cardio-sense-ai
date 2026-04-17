"""
tests/test_data.py — Tests for data generation module.

Tests cover:
  - Feature generation within specified ranges
  - Raw BP formula computation
  - Dataset output has raw columns only (no scaling, no risk)
  - Reproducibility
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import FEATURE_RANGES, FEATURE_NAMES
from data import (
    generate_features,
    compute_raw_systolic_bp,
    compute_raw_diastolic_bp,
    classify_risk,
    classify_risk_array,
    generate_dataset,
)


class TestGenerateFeatures:
    """Tests for feature generation."""

    def test_correct_shape(self):
        df = generate_features(n_samples=100, seed=42)
        assert df.shape == (100, 7)

    def test_correct_columns(self):
        df = generate_features(n_samples=10, seed=42)
        assert list(df.columns) == FEATURE_NAMES

    def test_feature_ranges(self):
        df = generate_features(n_samples=1000, seed=42)
        for feature, (low, high) in FEATURE_RANGES.items():
            assert df[feature].min() >= low, f"{feature} below minimum"
            assert df[feature].max() <= high, f"{feature} above maximum"

    def test_reproducibility(self):
        df1 = generate_features(n_samples=50, seed=123)
        df2 = generate_features(n_samples=50, seed=123)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds(self):
        df1 = generate_features(n_samples=50, seed=1)
        df2 = generate_features(n_samples=50, seed=2)
        assert not df1.equals(df2)


class TestRawBPFormula:
    """Tests for raw BP computation."""

    def test_raw_systolic_shape(self):
        features = generate_features(n_samples=100, seed=42)
        sbp = compute_raw_systolic_bp(features, seed=42)
        assert len(sbp) == 100

    def test_raw_diastolic_shape(self):
        features = generate_features(n_samples=100, seed=42)
        dbp = compute_raw_diastolic_bp(features, seed=42)
        assert len(dbp) == 100

    def test_raw_systolic_known_input(self):
        """Test raw SBP formula with known values."""
        patient = pd.DataFrame({
            "age": [50.0], "bmi": [25.0], "heart_rate": [70.0],
            "sodium": [135.0], "potassium": [4.0],
            "stress_level": [5.0], "activity_level": [5.0],
        })
        # Expected: 90+25+30+21+108-8+7.5-5 = 268.5
        sbp = compute_raw_systolic_bp(patient, seed=42)
        assert abs(sbp[0] - 268.5) < 20

    def test_raw_diastolic_known_input(self):
        """Test raw DBP formula with known values."""
        patient = pd.DataFrame({
            "age": [50.0], "bmi": [25.0], "heart_rate": [70.0],
            "sodium": [135.0], "potassium": [4.0],
            "stress_level": [5.0], "activity_level": [5.0],
        })
        # Expected: 60+15+20+14+67.5-6+5-4 = 171.5
        dbp = compute_raw_diastolic_bp(patient, seed=42)
        assert abs(dbp[0] - 171.5) < 15

    def test_raw_bp_reproducibility(self):
        features = generate_features(n_samples=50, seed=42)
        sbp1 = compute_raw_systolic_bp(features, seed=42)
        sbp2 = compute_raw_systolic_bp(features, seed=42)
        np.testing.assert_array_equal(sbp1, sbp2)

    def test_raw_sbp_greater_than_dbp(self):
        """Raw SBP should generally be greater than raw DBP."""
        features = generate_features(n_samples=500, seed=42)
        sbp = compute_raw_systolic_bp(features, seed=42)
        dbp = compute_raw_diastolic_bp(features, seed=42)
        ratio = np.mean(sbp > dbp)
        assert ratio > 0.95


class TestGenerateDataset:
    """Tests for full dataset generation — must return RAW columns only."""

    def test_dataset_has_raw_columns(self):
        """Dataset should have raw_systolic_bp and raw_diastolic_bp."""
        df = generate_dataset(n_samples=100, seed=42)
        assert "raw_systolic_bp" in df.columns
        assert "raw_diastolic_bp" in df.columns

    def test_dataset_no_scaled_columns(self):
        """Dataset should NOT have scaled systolic_bp or diastolic_bp."""
        df = generate_dataset(n_samples=100, seed=42)
        assert "systolic_bp" not in df.columns
        assert "diastolic_bp" not in df.columns

    def test_dataset_no_risk_column(self):
        """Dataset should NOT have risk_category (added after scaling)."""
        df = generate_dataset(n_samples=100, seed=42)
        assert "risk_category" not in df.columns

    def test_dataset_correct_column_count(self):
        """Should have 7 features + 2 raw BP = 9 columns."""
        df = generate_dataset(n_samples=100, seed=42)
        assert df.shape[1] == 9

    def test_no_null_values(self):
        df = generate_dataset(n_samples=100, seed=42)
        assert df.isnull().sum().sum() == 0

    def test_dataset_shape(self):
        df = generate_dataset(n_samples=200, seed=42)
        assert len(df) == 200


class TestClassifyRisk:
    """Tests for risk classification (operates on SCALED values)."""

    def test_normal(self):
        assert classify_risk(110, 70) == "Normal"

    def test_elevated(self):
        assert classify_risk(125, 75) == "Elevated"

    def test_stage1(self):
        assert classify_risk(135, 85) == "Hypertension Stage 1"

    def test_stage2(self):
        assert classify_risk(150, 95) == "Hypertension Stage 2"

    def test_classify_risk_array(self):
        sbp = np.array([110, 125, 135, 150])
        dbp = np.array([70, 75, 85, 95])
        result = classify_risk_array(sbp, dbp)
        assert len(result) == 4
        assert result[0] == "Normal"
        assert result[3] == "Hypertension Stage 2"
