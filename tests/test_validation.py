"""
tests/test_validation.py — Tests for input validation and risk classification boundaries.
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import FEATURE_RANGES, FEATURE_NAMES
from data import classify_risk
from utils import validate_input


class TestRiskClassification:
    """Tests for risk classification at boundary values."""

    # Normal: SBP < 120 AND DBP < 80
    def test_normal_low(self):
        assert classify_risk(100, 60) == "Normal"

    def test_normal_boundary(self):
        assert classify_risk(119, 79) == "Normal"

    # Elevated: SBP 120-129 AND DBP < 80
    def test_elevated_lower(self):
        assert classify_risk(120, 70) == "Elevated"

    def test_elevated_upper(self):
        assert classify_risk(129, 79) == "Elevated"

    def test_elevated_high_dbp(self):
        assert classify_risk(125, 85) == "Hypertension Stage 1"

    # Stage 1: SBP 130-139 OR DBP 80-89
    def test_stage1_sbp(self):
        assert classify_risk(130, 70) == "Hypertension Stage 1"

    def test_stage1_dbp(self):
        assert classify_risk(115, 80) == "Hypertension Stage 1"

    def test_stage1_both(self):
        assert classify_risk(135, 85) == "Hypertension Stage 1"

    # Stage 2: SBP >= 140 OR DBP >= 90
    def test_stage2_sbp(self):
        assert classify_risk(140, 70) == "Hypertension Stage 2"

    def test_stage2_dbp(self):
        assert classify_risk(115, 90) == "Hypertension Stage 2"

    def test_stage2_both(self):
        assert classify_risk(160, 100) == "Hypertension Stage 2"

    def test_stage2_priority(self):
        assert classify_risk(145, 85) == "Hypertension Stage 2"


class TestInputValidation:
    """Tests for strict input validation."""

    def test_valid_input(self):
        features = {
            "age": 45, "bmi": 25.0, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is True
        assert len(errors) == 0

    def test_missing_feature(self):
        features = {"age": 45, "bmi": 25.0}
        is_valid, errors = validate_input(features)
        assert is_valid is False

    def test_out_of_range_low(self):
        features = {
            "age": 10, "bmi": 25.0, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is False

    def test_out_of_range_high(self):
        features = {
            "age": 100, "bmi": 25.0, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is False

    def test_non_numeric_value(self):
        features = {
            "age": "invalid", "bmi": 25.0, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is False

    def test_none_value_rejected(self):
        features = {
            "age": None, "bmi": 25.0, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is False

    def test_nan_value_rejected(self):
        features = {
            "age": float("nan"), "bmi": 25.0, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is False

    def test_unknown_feature_rejected(self):
        features = {
            "age": 45, "bmi": 25.0, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
            "unknown_field": 99,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is False

    def test_boundary_min_valid(self):
        features = {
            "age": 20, "bmi": 15.0, "heart_rate": 50,
            "sodium": 120, "potassium": 3.0,
            "stress_level": 1, "activity_level": 1,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is True

    def test_boundary_max_valid(self):
        features = {
            "age": 80, "bmi": 40.0, "heart_rate": 120,
            "sodium": 150, "potassium": 5.5,
            "stress_level": 10, "activity_level": 10,
        }
        is_valid, errors = validate_input(features)
        assert is_valid is True
