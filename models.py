"""
models.py — Model definitions, training, evaluation, and persistence.

Classification: 6 models (StandardScaler -> Classifier)
Regression: 4 models (StandardScaler -> MultiOutputRegressor)
"""

import logging
import os
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

from config import (
    RANDOM_SEED,
    BEST_CLASSIFIER_PATH,
    BEST_REGRESSOR_PATH,
    SCALER_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
)

logger = logging.getLogger("health_monitor")


# =============================================================================
# Classification Models (6)
# =============================================================================

def get_models(seed: int = RANDOM_SEED) -> dict:
    """
    Create all 6 classification model pipelines (StandardScaler -> Classifier).

    Returns:
        Dictionary mapping model name to sklearn Pipeline.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=seed, max_iter=1000)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=seed)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GradientBoostingClassifier(n_estimators=100, random_state=seed)),
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", probability=True, random_state=seed)),
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", DecisionTreeClassifier(random_state=seed)),
        ]),
    }


def train_all_models(X_train, y_train, seed: int = RANDOM_SEED) -> dict:
    """
    Train all 6 classification models.

    Args:
        X_train: Training features.
        y_train: Training risk category labels.
        seed: Random seed.

    Returns:
        Dictionary mapping model name to fitted Pipeline.
    """
    models = get_models(seed)
    trained = {}

    for name, pipeline in models.items():
        logger.info("Training classifier: %s", name)
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline
        logger.info("[OK] %s trained.", name)

    return trained


def evaluate_models(trained_models: dict, X_test, y_test) -> dict:
    """
    Evaluate all classifiers and return accuracy scores.

    Returns:
        Dict mapping model name to accuracy.
    """
    results = {}
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        results[name] = accuracy_score(y_test, y_pred)
    return results


def select_best_model(trained_models: dict, X_test, y_test) -> tuple:
    """
    Select the best classifier based on macro F1 score.

    Returns:
        Tuple of (best_name, best_model, scores_dict).
        scores_dict maps name -> {accuracy, macro_f1}.
    """
    scores = {}
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        scores[name] = {"accuracy": acc, "macro_f1": macro_f1}

    print("\n  Classifier Comparison (sorted by macro F1):")
    print("  " + "-" * 55)
    for name, s in sorted(scores.items(), key=lambda x: x[1]["macro_f1"], reverse=True):
        print(f"  {name:<30s} Acc: {s['accuracy']:.4f}  F1: {s['macro_f1']:.4f}")
    print("  " + "-" * 55)

    best_name = max(scores, key=lambda k: scores[k]["macro_f1"])
    best_model = trained_models[best_name]
    best_f1 = scores[best_name]["macro_f1"]

    print(f"\n  ** Best Classifier: {best_name} (Macro F1: {best_f1:.4f})")

    return best_name, best_model, scores


# =============================================================================
# Regression Models (4) — MultiOutputRegressor
# =============================================================================

def get_regression_models(seed: int = RANDOM_SEED) -> dict:
    """
    Create 4 regression pipelines (StandardScaler -> MultiOutputRegressor).

    Each model predicts [raw_sbp, raw_dbp] jointly.

    Returns:
        Dictionary mapping model name to sklearn Pipeline.
    """
    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", MultiOutputRegressor(LinearRegression())),
        ]),
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", MultiOutputRegressor(Ridge(alpha=1.0, random_state=seed))),
        ]),
        "Random Forest Regressor": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", MultiOutputRegressor(
                RandomForestRegressor(n_estimators=100, random_state=seed),
            )),
        ]),
        "Gradient Boosting Regressor": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", MultiOutputRegressor(
                GradientBoostingRegressor(n_estimators=100, random_state=seed),
            )),
        ]),
    }


def train_regression_models(X_train, raw_sbp_train, raw_dbp_train,
                            seed: int = RANDOM_SEED) -> dict:
    """
    Train all 4 regression models on RAW BP targets.

    Each model predicts both SBP and DBP jointly via MultiOutputRegressor.

    Args:
        X_train: Training features.
        raw_sbp_train: Raw systolic BP training targets.
        raw_dbp_train: Raw diastolic BP training targets.
        seed: Random seed.

    Returns:
        Dictionary mapping model name to fitted Pipeline.
    """
    models = get_regression_models(seed)
    trained = {}

    # Stack targets: shape (n_samples, 2) -> [sbp, dbp]
    y_train_bp = np.column_stack([raw_sbp_train, raw_dbp_train])

    for name, pipeline in models.items():
        logger.info("Training regressor: %s", name)
        pipeline.fit(X_train, y_train_bp)
        trained[name] = pipeline
        logger.info("[OK] %s trained.", name)

    return trained


def evaluate_regression_models(trained_regressors: dict, X_test,
                               raw_sbp_test, raw_dbp_test) -> dict:
    """
    Evaluate all regressors and return MAE + RMSE.

    Returns:
        Dict mapping name -> {sbp_mae, sbp_rmse, dbp_mae, dbp_rmse, combined_rmse}.
    """
    y_test_bp = np.column_stack([raw_sbp_test, raw_dbp_test])
    results = {}

    for name, model in trained_regressors.items():
        y_pred = model.predict(X_test)
        sbp_mae = mean_absolute_error(y_test_bp[:, 0], y_pred[:, 0])
        sbp_rmse = np.sqrt(mean_squared_error(y_test_bp[:, 0], y_pred[:, 0]))
        dbp_mae = mean_absolute_error(y_test_bp[:, 1], y_pred[:, 1])
        dbp_rmse = np.sqrt(mean_squared_error(y_test_bp[:, 1], y_pred[:, 1]))
        combined_rmse = (sbp_rmse + dbp_rmse) / 2.0

        results[name] = {
            "sbp_mae": sbp_mae,
            "sbp_rmse": sbp_rmse,
            "dbp_mae": dbp_mae,
            "dbp_rmse": dbp_rmse,
            "combined_rmse": combined_rmse,
        }

    return results


def select_best_regressor(trained_regressors: dict, X_test,
                          raw_sbp_test, raw_dbp_test) -> tuple:
    """
    Select best regressor by lowest combined RMSE (average of SBP + DBP RMSE).

    Returns:
        Tuple of (best_name, best_model, scores_dict).
    """
    scores = evaluate_regression_models(
        trained_regressors, X_test, raw_sbp_test, raw_dbp_test,
    )

    print("\n  Regressor Comparison (sorted by combined RMSE):")
    print("  " + "-" * 70)
    for name, s in sorted(scores.items(), key=lambda x: x[1]["combined_rmse"]):
        print(
            f"  {name:<30s} SBP MAE: {s['sbp_mae']:.2f}  "
            f"DBP MAE: {s['dbp_mae']:.2f}  RMSE: {s['combined_rmse']:.2f}"
        )
    print("  " + "-" * 70)

    best_name = min(scores, key=lambda k: scores[k]["combined_rmse"])
    best_model = trained_regressors[best_name]
    best_rmse = scores[best_name]["combined_rmse"]

    print(f"\n  ** Best Regressor: {best_name} (Combined RMSE: {best_rmse:.2f})")

    return best_name, best_model, scores


# =============================================================================
# Persistence
# =============================================================================

def save_models(classifier, classifier_name, regressor, regressor_name,
                scaler, metadata_extra: dict = None):
    """
    Save classifier, regressor, scaler, and enriched metadata to disk.

    Artifacts saved:
        models/best_classifier.joblib   (for evaluation only)
        models/best_regressor.joblib    (main prediction path)
        models/bp_scaler.joblib         (main prediction path)
        models/model_metadata.joblib    (enriched metadata)
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    joblib.dump(classifier, BEST_CLASSIFIER_PATH)
    joblib.dump(regressor, BEST_REGRESSOR_PATH)
    scaler.save(SCALER_PATH)

    # Build enriched metadata
    from config import FEATURE_NAMES, SYSTEM_NAME, SYSTEM_VERSION
    metadata = {
        # System identity and version (for compatibility checks)
        "system_name": SYSTEM_NAME,
        "system_version": SYSTEM_VERSION,
        # Model identity
        "classifier_name": classifier_name,
        "regressor_name": regressor_name,
        # Feature order (critical for prediction consistency)
        "feature_order": FEATURE_NAMES,
        # Model type info
        "regressor_type": type(regressor).__name__,
        "classifier_type": type(classifier).__name__,
        # Scaling summary
        "scaling": {
            "sbp_train_min": scaler.sbp_min_,
            "sbp_train_max": scaler.sbp_max_,
            "sbp_target": list(scaler.sbp_target),
            "dbp_train_min": scaler.dbp_min_,
            "dbp_train_max": scaler.dbp_max_,
            "dbp_target": list(scaler.dbp_target),
        },
        # Pipeline info
        "prediction_path": "regression -> raw_bp -> scaler -> scaled_bp -> classify_risk",
        "classifier_role": "evaluation_comparison_only",
    }
    if metadata_extra:
        metadata.update(metadata_extra)
    joblib.dump(metadata, MODEL_METADATA_PATH)

    logger.info("Saved: classifier=%s, regressor=%s, scaler=%s",
                BEST_CLASSIFIER_PATH, BEST_REGRESSOR_PATH, SCALER_PATH)
    print(f"  Regressor saved to {BEST_REGRESSOR_PATH} (main prediction)")
    print(f"  Scaler saved to {SCALER_PATH} (main prediction)")
    print(f"  Classifier saved to {BEST_CLASSIFIER_PATH} (evaluation only)")


def load_all_models() -> tuple:
    """
    Load regressor, scaler, classifier, and metadata from disk.

    Returns:
        Tuple of (regressor, scaler, classifier, metadata_dict).
        regressor + scaler are the main prediction path.
        classifier is for evaluation comparison only.
    """
    from scaling import BPScaler

    if not os.path.exists(BEST_REGRESSOR_PATH):
        raise FileNotFoundError(
            f"No regressor at {BEST_REGRESSOR_PATH}. Run training first."
        )

    regressor = joblib.load(BEST_REGRESSOR_PATH)
    scaler = BPScaler.load(SCALER_PATH)

    # Classifier is optional (evaluation only)
    classifier = None
    if os.path.exists(BEST_CLASSIFIER_PATH):
        classifier = joblib.load(BEST_CLASSIFIER_PATH)

    metadata = {}
    if os.path.exists(MODEL_METADATA_PATH):
        metadata = joblib.load(MODEL_METADATA_PATH)

    logger.info(
        "Loaded: regressor=%s, classifier=%s",
        metadata.get("regressor_name", "?"),
        metadata.get("classifier_name", "? (eval only)"),
    )

    return regressor, scaler, classifier, metadata


# --- Legacy compatibility ---

def load_model(path=None, metadata_path=None):
    """Legacy loader: returns (model, metadata) for backward compatibility."""
    from config import BEST_MODEL_PATH
    if path is None:
        path = BEST_MODEL_PATH
    if metadata_path is None:
        metadata_path = MODEL_METADATA_PATH

    # Try new path first, fall back to legacy
    if not os.path.exists(path) and os.path.exists(BEST_CLASSIFIER_PATH):
        path = BEST_CLASSIFIER_PATH

    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found at {path}. Run training first.")

    model = joblib.load(path)
    metadata = {}
    if os.path.exists(metadata_path):
        metadata = joblib.load(metadata_path)
        # Map new metadata key to legacy
        if "classifier_name" in metadata and "model_name" not in metadata:
            metadata["model_name"] = metadata["classifier_name"]

    return model, metadata


def save_model(model, model_name: str, path=None, metadata_path=None):
    """Legacy saver: saves a single model for backward compatibility."""
    from config import BEST_MODEL_PATH
    if path is None:
        path = BEST_MODEL_PATH
    if metadata_path is None:
        metadata_path = MODEL_METADATA_PATH

    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    joblib.dump({"model_name": model_name}, metadata_path)
