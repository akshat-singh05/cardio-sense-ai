"""
bp_prediction_model.py — LEGACY MONOLITHIC FILE

This file contains ALL logic for the health monitoring system in a single place.
It mirrors the modular architecture (config.py, data.py, scaling.py, models.py, etc.)
and is preserved for specification compliance.

Architecture v2.0:
    Features -> Regression -> Raw BP -> BPScaler -> Scaled BP -> Risk Classification

Sections:
    1. Configuration & Constants
    2. BPScaler (inline)
    3. Data Generation
    4. Preprocessing
    5. Model Definitions & Training
    6. Evaluation
    7. Prediction Engine (predict_full_pipeline)
    8. Simulation Engine
    9. Main Execution
"""

import os
import time
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
)


# =============================================================================
# SECTION 1: Configuration & Constants  (-> config.py)
# =============================================================================

RANDOM_SEED = 42
DEFAULT_NUM_SAMPLES = 3000
TEST_SIZE = 0.2

FEATURE_RANGES = {
    "age": (20, 80),
    "bmi": (15.0, 40.0),
    "heart_rate": (50, 120),
    "sodium": (120, 150),
    "potassium": (3.0, 5.5),
    "stress_level": (1, 10),
    "activity_level": (1, 10),
}

FEATURE_NAMES = list(FEATURE_RANGES.keys())

SYSTOLIC_COEFFICIENTS = {
    "intercept": 90.0, "age": 0.5, "bmi": 1.2, "heart_rate": 0.3,
    "sodium": 0.8, "potassium": -2.0, "stress_level": 1.5, "activity_level": -1.0,
}
SYSTOLIC_NOISE_STD = 5.0

DIASTOLIC_COEFFICIENTS = {
    "intercept": 60.0, "age": 0.3, "bmi": 0.8, "heart_rate": 0.2,
    "sodium": 0.5, "potassium": -1.5, "stress_level": 1.0, "activity_level": -0.8,
}
DIASTOLIC_NOISE_STD = 3.0

SYSTOLIC_TARGET_MIN = 90.0
SYSTOLIC_TARGET_MAX = 180.0
DIASTOLIC_TARGET_MIN = 60.0
DIASTOLIC_TARGET_MAX = 120.0

RISK_CATEGORIES = ["Normal", "Elevated", "Hypertension Stage 1", "Hypertension Stage 2"]

RISK_THRESHOLDS = {
    "normal_sbp_max": 120, "normal_dbp_max": 80,
    "elevated_sbp_min": 120, "elevated_sbp_max": 130,
    "stage1_sbp_min": 130, "stage1_sbp_max": 140,
    "stage1_dbp_min": 80, "stage1_dbp_max": 90,
    "stage2_sbp_min": 140, "stage2_dbp_min": 90,
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
for d in [DATA_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

logger = logging.getLogger("health_monitor")


# =============================================================================
# SECTION 2: BPScaler (inline)  (-> scaling.py)
# =============================================================================

class BPScaler:
    """Min-max scaler for blood pressure, fitted on training data only."""

    def __init__(self, sbp_target=(SYSTOLIC_TARGET_MIN, SYSTOLIC_TARGET_MAX),
                 dbp_target=(DIASTOLIC_TARGET_MIN, DIASTOLIC_TARGET_MAX)):
        self.sbp_target = sbp_target
        self.dbp_target = dbp_target
        self.sbp_min_ = self.sbp_max_ = None
        self.dbp_min_ = self.dbp_max_ = None
        self.is_fitted_ = False

    def fit(self, raw_sbp, raw_dbp):
        raw_sbp = np.asarray(raw_sbp, dtype=np.float64).ravel()
        raw_dbp = np.asarray(raw_dbp, dtype=np.float64).ravel()
        self.sbp_min_, self.sbp_max_ = float(raw_sbp.min()), float(raw_sbp.max())
        self.dbp_min_, self.dbp_max_ = float(raw_dbp.min()), float(raw_dbp.max())
        self.is_fitted_ = True
        return self

    def transform(self, raw_sbp, raw_dbp):
        if not self.is_fitted_:
            raise RuntimeError("BPScaler not fitted.")
        raw_sbp = np.asarray(raw_sbp, dtype=np.float64).ravel()
        raw_dbp = np.asarray(raw_dbp, dtype=np.float64).ravel()
        scaled_sbp = self._scale(raw_sbp, self.sbp_min_, self.sbp_max_, *self.sbp_target)
        scaled_dbp = self._scale(raw_dbp, self.dbp_min_, self.dbp_max_, *self.dbp_target)
        return scaled_sbp, scaled_dbp

    def inverse_transform(self, scaled_sbp, scaled_dbp):
        if not self.is_fitted_:
            raise RuntimeError("BPScaler not fitted.")
        scaled_sbp = np.asarray(scaled_sbp, dtype=np.float64).ravel()
        scaled_dbp = np.asarray(scaled_dbp, dtype=np.float64).ravel()
        raw_sbp = self._inv(scaled_sbp, self.sbp_min_, self.sbp_max_, *self.sbp_target)
        raw_dbp = self._inv(scaled_dbp, self.dbp_min_, self.dbp_max_, *self.dbp_target)
        return raw_sbp, raw_dbp

    @staticmethod
    def _scale(v, rmin, rmax, tmin, tmax):
        if rmax - rmin < 1e-9:
            return np.full_like(v, (tmin + tmax) / 2.0)
        return np.clip((v - rmin) / (rmax - rmin) * (tmax - tmin) + tmin, tmin, tmax)

    @staticmethod
    def _inv(v, rmin, rmax, tmin, tmax):
        if tmax - tmin < 1e-9:
            return np.full_like(v, (rmin + rmax) / 2.0)
        return (v - tmin) / (tmax - tmin) * (rmax - rmin) + rmin

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


# =============================================================================
# SECTION 3: Data Generation  (-> data.py)
# =============================================================================

def generate_features(n_samples=DEFAULT_NUM_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.RandomState(seed)
    data = {f: rng.uniform(lo, hi, n_samples) for f, (lo, hi) in FEATURE_RANGES.items()}
    return pd.DataFrame(data)


def compute_raw_systolic_bp(features, seed=RANDOM_SEED):
    rng = np.random.RandomState(seed)
    c = SYSTOLIC_COEFFICIENTS
    sbp = np.full(len(features), c["intercept"])
    for f in FEATURE_NAMES:
        sbp = sbp + c[f] * features[f].values
    return sbp + rng.normal(0, SYSTOLIC_NOISE_STD, len(features))


def compute_raw_diastolic_bp(features, seed=RANDOM_SEED):
    rng = np.random.RandomState(seed + 1)
    c = DIASTOLIC_COEFFICIENTS
    dbp = np.full(len(features), c["intercept"])
    for f in FEATURE_NAMES:
        dbp = dbp + c[f] * features[f].values
    return dbp + rng.normal(0, DIASTOLIC_NOISE_STD, len(features))


def classify_risk(sbp, dbp):
    t = RISK_THRESHOLDS
    if sbp >= t["stage2_sbp_min"] or dbp >= t["stage2_dbp_min"]:
        return "Hypertension Stage 2"
    elif sbp >= t["stage1_sbp_min"] or dbp >= t["stage1_dbp_min"]:
        return "Hypertension Stage 1"
    elif sbp >= t["elevated_sbp_min"] and dbp < t["normal_dbp_max"]:
        return "Elevated"
    return "Normal"


def classify_risk_array(sbp_arr, dbp_arr):
    return np.array([classify_risk(float(s), float(d)) for s, d in zip(sbp_arr, dbp_arr)])


def generate_dataset(n_samples=DEFAULT_NUM_SAMPLES, seed=RANDOM_SEED):
    features = generate_features(n_samples, seed)
    df = features.copy()
    df["raw_systolic_bp"] = compute_raw_systolic_bp(features, seed)
    df["raw_diastolic_bp"] = compute_raw_diastolic_bp(features, seed)
    return df


# =============================================================================
# SECTION 4: Preprocessing  (-> preprocessing.py)
# =============================================================================

def split_all(X, raw_sbp, raw_dbp, test_size=TEST_SIZE, seed=RANDOM_SEED):
    idx = np.arange(len(X))
    idx_train, idx_test = train_test_split(idx, test_size=test_size, random_state=seed)
    return (
        X.iloc[idx_train].reset_index(drop=True),
        X.iloc[idx_test].reset_index(drop=True),
        raw_sbp[idx_train], raw_sbp[idx_test],
        raw_dbp[idx_train], raw_dbp[idx_test],
    )


# =============================================================================
# SECTION 5: Model Definitions & Training  (-> models.py)
# =============================================================================

def get_classifiers(seed=RANDOM_SEED):
    return {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(random_state=seed, max_iter=1000))]),
        "Random Forest": Pipeline([("scaler", StandardScaler()), ("classifier", RandomForestClassifier(n_estimators=100, random_state=seed))]),
        "Gradient Boosting": Pipeline([("scaler", StandardScaler()), ("classifier", GradientBoostingClassifier(n_estimators=100, random_state=seed))]),
        "Support Vector Machine": Pipeline([("scaler", StandardScaler()), ("classifier", SVC(kernel="rbf", probability=True, random_state=seed))]),
        "K-Nearest Neighbors": Pipeline([("scaler", StandardScaler()), ("classifier", KNeighborsClassifier(n_neighbors=5))]),
        "Decision Tree": Pipeline([("scaler", StandardScaler()), ("classifier", DecisionTreeClassifier(random_state=seed))]),
    }


def get_regressors(seed=RANDOM_SEED):
    return {
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("regressor", MultiOutputRegressor(LinearRegression()))]),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("regressor", MultiOutputRegressor(Ridge(alpha=1.0, random_state=seed)))]),
        "Random Forest Regressor": Pipeline([("scaler", StandardScaler()), ("regressor", MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=seed)))]),
        "Gradient Boosting Regressor": Pipeline([("scaler", StandardScaler()), ("regressor", MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=seed)))]),
    }


def train_classifiers(X_train, y_train, seed=RANDOM_SEED):
    models = get_classifiers(seed)
    for name, p in models.items():
        p.fit(X_train, y_train)
    return models


def train_regressors(X_train, raw_sbp_train, raw_dbp_train, seed=RANDOM_SEED):
    models = get_regressors(seed)
    y = np.column_stack([raw_sbp_train, raw_dbp_train])
    for name, p in models.items():
        p.fit(X_train, y)
    return models


def select_best_classifier(models, X_test, y_test):
    scores = {}
    for name, m in models.items():
        y_pred = m.predict(X_test)
        scores[name] = {"accuracy": accuracy_score(y_test, y_pred),
                        "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0)}
    best = max(scores, key=lambda k: scores[k]["macro_f1"])
    return best, models[best], scores


def select_best_regressor(models, X_test, raw_sbp_test, raw_dbp_test):
    y_test = np.column_stack([raw_sbp_test, raw_dbp_test])
    scores = {}
    for name, m in models.items():
        y_pred = m.predict(X_test)
        sbp_rmse = np.sqrt(mean_squared_error(y_test[:, 0], y_pred[:, 0]))
        dbp_rmse = np.sqrt(mean_squared_error(y_test[:, 1], y_pred[:, 1]))
        scores[name] = {"combined_rmse": (sbp_rmse + dbp_rmse) / 2}
    best = min(scores, key=lambda k: scores[k]["combined_rmse"])
    return best, models[best], scores


# =============================================================================
# SECTION 6: Evaluation  (-> evaluation.py)
# =============================================================================

def print_classification_report_fn(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    print(f"\n{'=' * 60}")
    print(f"  Classification Report -- {model_name}")
    print(f"{'=' * 60}")
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Macro F1:  {f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))


def plot_confusion_matrix_fn(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    labels = sorted(set(y_test) | set(y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix -- {model_name}")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# SECTION 7: Prediction Engine  (-> utils.py)
# =============================================================================

def predict_full_pipeline(features, regressor, scaler, metadata=None):
    """Central prediction engine — regression-only, interpretable output."""
    row = {name: [float(features[name])] for name in FEATURE_NAMES}
    feature_df = pd.DataFrame(row)

    raw_bp = regressor.predict(feature_df)
    raw_sbp, raw_dbp = raw_bp[0, 0], raw_bp[0, 1]

    scaled_sbp, scaled_dbp = scaler.transform(np.array([raw_sbp]), np.array([raw_dbp]))
    sbp, dbp = float(scaled_sbp[0]), float(scaled_dbp[0])

    risk = classify_risk(sbp, dbp)

    # Confidence: distance from nearest boundary
    boundaries_sbp = [120, 130, 140]
    boundaries_dbp = [80, 90]
    min_dist = min(min(abs(sbp - b) for b in boundaries_sbp),
                   min(abs(dbp - b) for b in boundaries_dbp))
    confidence = round(min(1.0, min_dist / 15.0), 3)

    # Uncertainty from metadata RMSE
    sbp_err = 5.0
    dbp_err = 3.0
    if metadata and "training_metrics" in metadata:
        tm = metadata["training_metrics"]
        sbp_err = tm.get("best_regressor_sbp_rmse", sbp_err)
        dbp_err = tm.get("best_regressor_dbp_rmse", dbp_err)

    return {
        "systolic_bp": round(sbp, 1),
        "diastolic_bp": round(dbp, 1),
        "risk_category": risk,
        "confidence_score": confidence,
        "uncertainty": {
            "sbp_range": [round(sbp - sbp_err, 1), round(sbp + sbp_err, 1)],
            "dbp_range": [round(dbp - dbp_err, 1), round(dbp + dbp_err, 1)],
            "sbp_error": round(sbp_err, 2),
            "dbp_error": round(dbp_err, 2),
            "base_sbp_rmse": round(sbp_err, 2),
            "base_dbp_rmse": round(dbp_err, 2),
            "scale_factor": 1.0,
        },
        "top_contributors": [],
        "explanation": {
            "text": f"Risk: {risk}",
            "risk_explanation": {"category": risk, "reason": "", "factors": []},
            "contributing_factors": [],
            "drift": {"is_ood": False, "extremeness": 0.0},
        },
        "warnings": [],
    }


# =============================================================================
# SECTION 8: Simulation Engine  (-> simulation.py)
# =============================================================================

class StatefulPatient:
    """Patient with gradually evolving features."""

    def __init__(self, initial_features=None, seed=None):
        self.rng = np.random.RandomState(seed)
        if initial_features:
            self.features = {k: float(v) for k, v in initial_features.items()}
        else:
            self.features = {
                f: round(self.rng.uniform(lo, hi), 2)
                for f, (lo, hi) in FEATURE_RANGES.items()
            }
        self.step_count = 0

    def step(self):
        self.step_count += 1
        s = self.features["stress_level"]
        self.features["stress_level"] = s + self.rng.normal(0, 0.8) + 0.1 * (5.5 - s)
        a = self.features["activity_level"]
        self.features["activity_level"] = a + self.rng.normal(0, 0.6) + 0.1 * (5.5 - a)
        self.features["heart_rate"] = 70 + (self.features["stress_level"] - 5) * 3 + (self.features["activity_level"] - 5) * 2 + self.rng.normal(0, 2)
        self.features["bmi"] += self.rng.normal(0, 0.05)
        for f, (lo, hi) in FEATURE_RANGES.items():
            self.features[f] = max(lo, min(hi, self.features[f]))
        return {k: round(v, 2) for k, v in self.features.items()}


# =============================================================================
# SECTION 9: Main Execution
# =============================================================================

def main():
    """Full pipeline: generate -> split -> scale -> train -> evaluate -> save."""
    print("\n" + "=" * 60)
    print("  LEGACY MONOLITHIC PIPELINE (bp_prediction_model.py)")
    print("=" * 60)

    # Generate raw data
    df = generate_dataset(n_samples=DEFAULT_NUM_SAMPLES, seed=RANDOM_SEED)
    X = df[FEATURE_NAMES]
    raw_sbp = df["raw_systolic_bp"].values
    raw_dbp = df["raw_diastolic_bp"].values

    # Split BEFORE scaling
    X_train, X_test, sbp_tr, sbp_te, dbp_tr, dbp_te = split_all(X, raw_sbp, raw_dbp)

    # Fit scaler on TRAINING only
    scaler = BPScaler()
    scaler.fit(sbp_tr, dbp_tr)

    # Scale and classify
    sc_sbp_tr, sc_dbp_tr = scaler.transform(sbp_tr, dbp_tr)
    sc_sbp_te, sc_dbp_te = scaler.transform(sbp_te, dbp_te)
    y_risk_tr = classify_risk_array(sc_sbp_tr, sc_dbp_tr)
    y_risk_te = classify_risk_array(sc_sbp_te, sc_dbp_te)

    # Train classifiers
    classifiers = train_classifiers(X_train, y_risk_tr)
    best_clf_name, best_clf, clf_scores = select_best_classifier(classifiers, X_test, y_risk_te)
    print(f"  Best Classifier: {best_clf_name}")

    # Train regressors
    regressors = train_regressors(X_train, sbp_tr, dbp_tr)
    best_reg_name, best_reg, reg_scores = select_best_regressor(regressors, X_test, sbp_te, dbp_te)
    print(f"  Best Regressor:  {best_reg_name}")

    # Save
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "best_classifier.joblib"))
    joblib.dump(best_reg, os.path.join(MODELS_DIR, "best_regressor.joblib"))
    scaler.save(os.path.join(MODELS_DIR, "bp_scaler.joblib"))
    joblib.dump({
        "classifier_name": best_clf_name,
        "regressor_name": best_reg_name,
    }, os.path.join(MODELS_DIR, "model_metadata.joblib"))

    # Demo prediction
    demo = {"age": 55, "bmi": 30, "heart_rate": 85, "sodium": 142,
            "potassium": 4.0, "stress_level": 7, "activity_level": 3}
    pred = predict_full_pipeline(demo, best_reg, scaler)
    print(f"\n  Demo prediction: {json.dumps(pred, indent=2)}")

    # Evaluate
    print_classification_report_fn(best_clf, X_test, y_risk_te, best_clf_name)

    print("\n  [OK] Legacy pipeline complete.")


if __name__ == "__main__":
    main()
