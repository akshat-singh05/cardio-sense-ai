"""
config.py — Constants, parameters, and configuration for the health monitoring system.
"""

import os

# =============================================================================
# System Identity
# =============================================================================
SYSTEM_NAME = "CardioSense AI"
SYSTEM_VERSION = "2.3.1"
SYSTEM_TAGLINE = "Interpretable Blood Pressure Prediction & Risk Assessment"

# =============================================================================
# Random Seed (for reproducibility)
# =============================================================================
RANDOM_SEED = 42

# =============================================================================
# Dataset Parameters
# =============================================================================
DEFAULT_NUM_SAMPLES = 3000
TEST_SIZE = 0.2

# =============================================================================
# Feature Ranges
# =============================================================================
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

# =============================================================================
# Blood Pressure Formula Coefficients
# =============================================================================

# Systolic BP: SBP = 90 + 0.5*age + 1.2*bmi + 0.3*heart_rate + 0.8*sodium
#              - 2.0*potassium + 1.5*stress_level - 1.0*activity_level + noise(0, 5)
SYSTOLIC_COEFFICIENTS = {
    "intercept": 90.0,
    "age": 0.5,
    "bmi": 1.2,
    "heart_rate": 0.3,
    "sodium": 0.8,
    "potassium": -2.0,
    "stress_level": 1.5,
    "activity_level": -1.0,
}
SYSTOLIC_NOISE_STD = 5.0

# Diastolic BP: DBP = 60 + 0.3*age + 0.8*bmi + 0.2*heart_rate + 0.5*sodium
#               - 1.5*potassium + 1.0*stress_level - 0.8*activity_level + noise(0, 3)
DIASTOLIC_COEFFICIENTS = {
    "intercept": 60.0,
    "age": 0.3,
    "bmi": 0.8,
    "heart_rate": 0.2,
    "sodium": 0.5,
    "potassium": -1.5,
    "stress_level": 1.0,
    "activity_level": -0.8,
}
DIASTOLIC_NOISE_STD = 3.0

# =============================================================================
# BP Scaling — Map raw formula output to realistic clinical ranges
# =============================================================================
# Raw formula produces SBP ~226-327, DBP ~148-206 due to large additive terms.
# We apply min-max rescaling to map these to clinically realistic ranges.
SYSTOLIC_TARGET_MIN = 90.0
SYSTOLIC_TARGET_MAX = 180.0
DIASTOLIC_TARGET_MIN = 60.0
DIASTOLIC_TARGET_MAX = 120.0

# =============================================================================
# Risk Classification Thresholds
# =============================================================================
# Normal:               SBP < 120 AND DBP < 80
# Elevated:             SBP 120-129 AND DBP < 80
# Hypertension Stage 1: SBP 130-139 OR DBP 80-89
# Hypertension Stage 2: SBP >= 140 OR DBP >= 90

RISK_CATEGORIES = ["Normal", "Elevated", "Hypertension Stage 1", "Hypertension Stage 2"]

RISK_THRESHOLDS = {
    "normal_sbp_max": 120,
    "normal_dbp_max": 80,
    "elevated_sbp_min": 120,
    "elevated_sbp_max": 130,
    "stage1_sbp_min": 130,
    "stage1_sbp_max": 140,
    "stage1_dbp_min": 80,
    "stage1_dbp_max": 90,
    "stage2_sbp_min": 140,
    "stage2_dbp_min": 90,
}

# =============================================================================
# Confidence Score Weights
# =============================================================================
# The composite confidence score is a weighted average of three components.
#
# 1. BOUNDARY_DISTANCE (40%): How far the predicted BP is from the nearest
#    risk threshold boundary. A prediction deep inside a category (e.g.
#    SBP=155, far from the Stage2 boundary at 140) has high confidence.
#    Near-boundary predictions (SBP=131) have low confidence because a
#    small change could shift the category.
#
# 2. UNCERTAINTY_WIDTH (30%): Based on the prediction's error bar width.
#    Narrower uncertainty ranges (from lower RMSE or non-OOD inputs) mean
#    the model is more sure of its point estimate.
#
# 3. EXTREMENESS (30%): How centered the input features are relative to
#    training distribution. Centered inputs resemble the training data more,
#    so the model's predictions are more trustworthy. Extreme inputs are
#    extrapolations.
CONFIDENCE_WEIGHT_BOUNDARY = 0.40
CONFIDENCE_WEIGHT_UNCERTAINTY = 0.30
CONFIDENCE_WEIGHT_EXTREMENESS = 0.30

# Normalization: 15 mmHg from boundary = maximum boundary confidence
CONFIDENCE_BOUNDARY_NORM = 15.0
# Normalization: avg uncertainty width where confidence is highest / lowest
CONFIDENCE_UNCERTAINTY_GOOD = 6.0   # <= 6 mmHg avg width = full confidence
CONFIDENCE_UNCERTAINTY_BAD = 20.0   # >= 20 mmHg avg width = zero confidence

# =============================================================================
# Drift / OOD Detection Thresholds
# =============================================================================
# Extremeness score (0-1): average normalized distance from feature midpoints.
# A score of 0 means all features are at their midpoint; 1 means all at edges.
#
# OOD is triggered when:
#   - extremeness > OOD_EXTREMENESS_THRESHOLD (overall input is unusual), OR
#   - count of edge-features >= OOD_EXTREME_FEATURE_COUNT (many features near edges)
OOD_EXTREMENESS_THRESHOLD = 0.60
OOD_EXTREME_FEATURE_COUNT = 4
# Fraction of each feature range considered "edge" (10% from each boundary)
OOD_EDGE_FRACTION = 0.10

# =============================================================================
# Simulation Configuration
# =============================================================================
SIMULATION_DEFAULT_STEPS = 20
SIMULATION_DELAY_SECONDS = 1.0

# Damping factor for simulation feature updates (0 < damping <= 1).
# A value of 1.0 means no damping (raw deltas applied).
# Lower values smooth out changes to prevent runaway behavior.
# Recommended: 0.7 for realistic gradual evolution.
SIMULATION_DAMPING = 0.7

# BP feedback nudge magnitudes
SIMULATION_BP_FEEDBACK = {
    "high_stress_nudge": 0.2,      # stress increase when BP is high
    "high_activity_nudge": -0.15,  # activity decrease when BP is high
    "low_stress_nudge": -0.15,     # stress decrease when BP is normal
    "low_activity_nudge": 0.1,     # activity increase when BP is normal
}

# =============================================================================
# File Paths
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

DATASET_PATH = os.path.join(DATA_DIR, "synthetic_health_data.csv")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")  # Legacy alias
BEST_CLASSIFIER_PATH = os.path.join(MODELS_DIR, "best_classifier.joblib")
BEST_REGRESSOR_PATH = os.path.join(MODELS_DIR, "best_regressor.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "bp_scaler.joblib")
MODEL_METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.joblib")

# Ensure directories exist
for directory in [DATA_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# =============================================================================
# API Configuration
# =============================================================================
API_HOST = "0.0.0.0"
API_PORT = 5000
API_DEBUG = True

# =============================================================================
# Model Names
# =============================================================================
MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
    "Support Vector Machine",
    "K-Nearest Neighbors",
    "Decision Tree",
]

REGRESSION_MODEL_NAMES = [
    "Linear Regression",
    "Ridge",
    "Random Forest Regressor",
    "Gradient Boosting Regressor",
]
