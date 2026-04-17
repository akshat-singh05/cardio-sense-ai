"""
tests/test_models.py — Tests for classification, regression, and prediction pipeline.

Tests cover:
  - 6 classifiers train and predict
  - 4 regressors with MultiOutputRegressor
  - Regression output shape (n, 2)
  - Best classifier selected by macro F1
  - Best regressor selected by RMSE
  - predict_full_pipeline returns all required keys
  - Prediction reproducibility
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import FEATURE_NAMES, RISK_CATEGORIES, MODEL_NAMES, REGRESSION_MODEL_NAMES
from data import generate_dataset, classify_risk_array
from preprocessing import prepare_raw_data, split_all
from scaling import BPScaler
from models import (
    get_models, train_all_models, select_best_model,
    get_regression_models, train_regression_models,
    select_best_regressor, evaluate_models,
)
from utils import predict_full_pipeline, format_prediction


@pytest.fixture(scope="module")
def pipeline_data():
    """Generate the full pipeline data fixture (leak-free)."""
    df = generate_dataset(n_samples=3000, seed=42)
    X, raw_sbp, raw_dbp = prepare_raw_data(df)
    (X_train, X_test, raw_sbp_train, raw_sbp_test,
     raw_dbp_train, raw_dbp_test) = split_all(X, raw_sbp, raw_dbp)

    scaler = BPScaler()
    scaler.fit(raw_sbp_train, raw_dbp_train)

    scaled_sbp_train, scaled_dbp_train = scaler.transform(raw_sbp_train, raw_dbp_train)
    scaled_sbp_test, scaled_dbp_test = scaler.transform(raw_sbp_test, raw_dbp_test)

    y_risk_train = classify_risk_array(scaled_sbp_train, scaled_dbp_train)
    y_risk_test = classify_risk_array(scaled_sbp_test, scaled_dbp_test)

    return {
        "X_train": X_train, "X_test": X_test,
        "raw_sbp_train": raw_sbp_train, "raw_sbp_test": raw_sbp_test,
        "raw_dbp_train": raw_dbp_train, "raw_dbp_test": raw_dbp_test,
        "y_risk_train": y_risk_train, "y_risk_test": y_risk_test,
        "scaler": scaler,
    }


@pytest.fixture(scope="module")
def trained_classifiers(pipeline_data):
    return train_all_models(pipeline_data["X_train"], pipeline_data["y_risk_train"])


@pytest.fixture(scope="module")
def trained_regressors(pipeline_data):
    return train_regression_models(
        pipeline_data["X_train"],
        pipeline_data["raw_sbp_train"],
        pipeline_data["raw_dbp_train"],
    )


# =============================================================================
# Classification Tests
# =============================================================================

class TestClassifierDefinitions:
    def test_six_classifiers_defined(self):
        models = get_models()
        assert len(models) == 6

    def test_model_names_match(self):
        models = get_models()
        for name in MODEL_NAMES:
            assert name in models

    def test_pipeline_has_scaler_and_classifier(self):
        models = get_models()
        for name, pipeline in models.items():
            assert "scaler" in pipeline.named_steps
            assert "classifier" in pipeline.named_steps


class TestClassifierTraining:
    def test_all_six_train(self, trained_classifiers):
        assert len(trained_classifiers) == 6

    def test_predictions_valid_categories(self, trained_classifiers, pipeline_data):
        X_test = pipeline_data["X_test"]
        for name, model in trained_classifiers.items():
            preds = set(model.predict(X_test))
            assert preds.issubset(set(RISK_CATEGORIES)), f"{name} invalid categories"

    def test_accuracy_above_random(self, trained_classifiers, pipeline_data):
        X_test = pipeline_data["X_test"]
        y_test = pipeline_data["y_risk_test"]
        results = evaluate_models(trained_classifiers, X_test, y_test)
        for name, acc in results.items():
            assert acc > 0.25, f"{name} accuracy {acc} worse than random"

    def test_best_classifier_by_macro_f1(self, trained_classifiers, pipeline_data):
        X_test = pipeline_data["X_test"]
        y_test = pipeline_data["y_risk_test"]
        best_name, best_model, scores = select_best_model(
            trained_classifiers, X_test, y_test,
        )
        best_f1 = scores[best_name]["macro_f1"]
        for name, s in scores.items():
            assert s["macro_f1"] <= best_f1 + 1e-9


# =============================================================================
# Regression Tests
# =============================================================================

class TestRegressorDefinitions:
    def test_four_regressors_defined(self):
        models = get_regression_models()
        assert len(models) == 4

    def test_regressor_names_match(self):
        models = get_regression_models()
        for name in REGRESSION_MODEL_NAMES:
            assert name in models

    def test_pipeline_has_multioutput(self):
        models = get_regression_models()
        for name, pipeline in models.items():
            assert "regressor" in pipeline.named_steps


class TestRegressorTraining:
    def test_all_four_train(self, trained_regressors):
        assert len(trained_regressors) == 4

    def test_regression_output_shape(self, trained_regressors, pipeline_data):
        """Each regressor should output shape (n_samples, 2)."""
        X_test = pipeline_data["X_test"]
        for name, model in trained_regressors.items():
            preds = model.predict(X_test)
            assert preds.shape == (len(X_test), 2), \
                f"{name} output shape {preds.shape}, expected ({len(X_test)}, 2)"

    def test_regression_to_classification(self, trained_regressors, pipeline_data):
        """Regression -> scaler -> classify_risk should give valid categories."""
        X_test = pipeline_data["X_test"]
        scaler = pipeline_data["scaler"]
        model = list(trained_regressors.values())[0]

        preds = model.predict(X_test)
        scaled_sbp, scaled_dbp = scaler.transform(preds[:, 0], preds[:, 1])
        risk = classify_risk_array(scaled_sbp, scaled_dbp)

        valid = set(RISK_CATEGORIES)
        assert set(risk).issubset(valid)

    def test_best_regressor_by_rmse(self, trained_regressors, pipeline_data):
        X_test = pipeline_data["X_test"]
        best_name, best_model, scores = select_best_regressor(
            trained_regressors, X_test,
            pipeline_data["raw_sbp_test"], pipeline_data["raw_dbp_test"],
        )
        best_rmse = scores[best_name]["combined_rmse"]
        for name, s in scores.items():
            assert s["combined_rmse"] >= best_rmse - 1e-9


# =============================================================================
# Full Pipeline Tests
# =============================================================================

class TestFullPipeline:
    def test_predict_full_pipeline_keys(self, trained_regressors, pipeline_data):
        """predict_full_pipeline should return all v2.3 enriched keys."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }
        pred = predict_full_pipeline(features, regressor, scaler)

        assert "systolic_bp" in pred
        assert "diastolic_bp" in pred
        assert "risk_category" in pred
        assert "confidence_score" in pred
        assert "uncertainty" in pred
        assert "top_contributors" in pred
        assert "explanation" in pred
        assert "warnings" in pred

    def test_no_probabilities_key(self, trained_regressors, pipeline_data):
        """v2.2 output should NOT have 'probabilities' key."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }
        pred = predict_full_pipeline(features, regressor, scaler)
        assert "probabilities" not in pred

    def test_confidence_score_valid_range(self, trained_regressors, pipeline_data):
        """Confidence score must be between 0 and 1."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }
        pred = predict_full_pipeline(features, regressor, scaler)
        assert 0.0 <= pred["confidence_score"] <= 1.0

    def test_uncertainty_has_ranges(self, trained_regressors, pipeline_data):
        """Uncertainty dict must have sbp_range, dbp_range, errors."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }
        pred = predict_full_pipeline(features, regressor, scaler)
        unc = pred["uncertainty"]

        assert "sbp_range" in unc
        assert "dbp_range" in unc
        assert len(unc["sbp_range"]) == 2
        assert unc["sbp_range"][0] < pred["systolic_bp"] < unc["sbp_range"][1]

    def test_top_contributors_present(self, trained_regressors, pipeline_data):
        """Feature contributions should be returned (up to 3) with pct."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }
        pred = predict_full_pipeline(features, regressor, scaler)
        contribs = pred["top_contributors"]

        assert isinstance(contribs, list)
        assert len(contribs) <= 3
        if contribs:
            assert "feature" in contribs[0]
            assert "sbp_contribution" in contribs[0]
            assert "pct_contribution" in contribs[0]

    def test_extreme_inputs_generate_warnings(self, trained_regressors, pipeline_data):
        """Extreme but valid inputs should produce warnings."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        extreme = {
            "age": 78, "bmi": 39, "heart_rate": 115,
            "sodium": 148, "potassium": 3.1,
            "stress_level": 10, "activity_level": 1,
        }
        pred = predict_full_pipeline(extreme, regressor, scaler)
        assert len(pred["warnings"]) > 0

    def test_normal_inputs_no_warnings(self, trained_regressors, pipeline_data):
        """Moderate inputs should produce no warnings."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        normal = {
            "age": 40, "bmi": 25, "heart_rate": 72,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 5, "activity_level": 5,
        }
        pred = predict_full_pipeline(normal, regressor, scaler)
        assert len(pred["warnings"]) == 0

    def test_bp_in_realistic_range(self, trained_regressors, pipeline_data):
        """Predicted BP should be in clinically realistic range."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }
        pred = predict_full_pipeline(features, regressor, scaler)

        assert 90 <= pred["systolic_bp"] <= 180
        assert 60 <= pred["diastolic_bp"] <= 120

    def test_prediction_reproducibility(self, trained_regressors, pipeline_data):
        """Same input should produce identical output."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 55, "bmi": 30, "heart_rate": 85,
            "sodium": 142, "potassium": 4.0,
            "stress_level": 7, "activity_level": 3,
        }

        pred1 = predict_full_pipeline(features, regressor, scaler)
        pred2 = predict_full_pipeline(features, regressor, scaler)

        assert pred1["systolic_bp"] == pred2["systolic_bp"]
        assert pred1["diastolic_bp"] == pred2["diastolic_bp"]
        assert pred1["risk_category"] == pred2["risk_category"]

    def test_different_inputs_differ(self, trained_regressors, pipeline_data):
        """Different patient inputs should produce different predictions."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        healthy = {"age": 25, "bmi": 22, "heart_rate": 60, "sodium": 125,
                   "potassium": 4.5, "stress_level": 2, "activity_level": 8}
        unhealthy = {"age": 75, "bmi": 38, "heart_rate": 110, "sodium": 148,
                     "potassium": 3.2, "stress_level": 9, "activity_level": 2}

        pred1 = predict_full_pipeline(healthy, regressor, scaler)
        pred2 = predict_full_pipeline(unhealthy, regressor, scaler)

        assert pred2["systolic_bp"] > pred1["systolic_bp"]

    def test_metadata_provides_rmse_uncertainty(self, trained_regressors, pipeline_data):
        """When metadata with RMSE is provided, uncertainty base uses those values."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }

        metadata = {
            "training_metrics": {
                "best_regressor_sbp_rmse": 4.5,
                "best_regressor_dbp_rmse": 2.8,
            },
        }
        pred = predict_full_pipeline(features, regressor, scaler, metadata)
        assert pred["uncertainty"]["base_sbp_rmse"] == 4.5
        assert pred["uncertainty"]["base_dbp_rmse"] == 2.8

    def test_explanation_has_structure(self, trained_regressors, pipeline_data):
        """Explanation must have text, risk_explanation, contributing_factors, drift, disclaimer."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        features = {
            "age": 45, "bmi": 28, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        }
        pred = predict_full_pipeline(features, regressor, scaler)
        expl = pred["explanation"]
        assert "text" in expl
        assert "risk_explanation" in expl
        assert "contributing_factors" in expl
        assert "drift" in expl
        assert "disclaimer" in expl
        assert "not causal" in expl["disclaimer"].lower()
        assert expl["risk_explanation"]["category"] == pred["risk_category"]

    def test_ood_inputs_increase_uncertainty(self, trained_regressors, pipeline_data):
        """OOD inputs should have scale_factor > 1."""
        regressor = list(trained_regressors.values())[0]
        scaler = pipeline_data["scaler"]

        extreme = {
            "age": 80, "bmi": 40, "heart_rate": 120,
            "sodium": 150, "potassium": 3.0,
            "stress_level": 10, "activity_level": 1,
        }
        pred = predict_full_pipeline(extreme, regressor, scaler)
        assert pred["uncertainty"]["scale_factor"] > 1.0
        assert pred["explanation"]["drift"]["is_ood"] is True


class TestPredictionFormat:
    def test_format_has_required_keys(self):
        expl = {"text": "", "risk_explanation": {}, "contributing_factors": [], "drift": {}}
        pred = format_prediction(120.5, 80.3, "Normal", 0.8,
                                 {"sbp_range": [115.5, 125.5], "dbp_range": [77.3, 83.3],
                                  "sbp_error": 5.0, "dbp_error": 3.0},
                                 [], [], expl)
        expected_keys = {"systolic_bp", "diastolic_bp", "risk_category",
                         "confidence_score", "uncertainty", "top_contributors",
                         "explanation", "warnings"}
        assert set(pred.keys()) == expected_keys

    def test_format_truncates_contributors_to_three(self):
        contribs = [
            {"feature": f"f{i}", "value": i, "sbp_contribution": i,
             "dbp_contribution": i, "total_impact": i}
            for i in range(7)
        ]
        expl = {"text": "", "risk_explanation": {}, "contributing_factors": [], "drift": {}}
        pred = format_prediction(120.5, 80.3, "Normal", 0.8,
                                 {"sbp_range": [115.5, 125.5], "dbp_range": [77.3, 83.3],
                                  "sbp_error": 5.0, "dbp_error": 3.0},
                                 contribs, [], expl)
        assert len(pred["top_contributors"]) == 3


