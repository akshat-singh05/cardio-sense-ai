"""
utils.py — Central prediction engine and helper functions.

The predict_full_pipeline() function is the SINGLE entry point for ALL
predictions across CLI, API, simulation, and UI. No other prediction
functions should exist.

v2.3.1 — Configurable confidence, explicit OOD thresholds, version
         validation, contribution disclaimer, system naming.
"""

import logging
import numpy as np
import pandas as pd

from config import (
    FEATURE_RANGES, FEATURE_NAMES, RISK_CATEGORIES, RISK_THRESHOLDS,
    SYSTEM_NAME, SYSTEM_VERSION,
    CONFIDENCE_WEIGHT_BOUNDARY, CONFIDENCE_WEIGHT_UNCERTAINTY,
    CONFIDENCE_WEIGHT_EXTREMENESS, CONFIDENCE_BOUNDARY_NORM,
    CONFIDENCE_UNCERTAINTY_GOOD, CONFIDENCE_UNCERTAINTY_BAD,
    OOD_EXTREMENESS_THRESHOLD, OOD_EXTREME_FEATURE_COUNT, OOD_EDGE_FRACTION,
)

logger = logging.getLogger("health_monitor")

# Disclaimer appended to contribution explanations
CONTRIBUTION_DISCLAIMER = (
    "Note: Feature contributions reflect statistical associations learned "
    "by the model, not causal relationships. They indicate which inputs "
    "most influenced this specific prediction, not clinical causation."
)


def setup_logging(level=logging.INFO) -> logging.Logger:
    """
    Configure and return a logger for the health monitoring system.
    """
    root_logger = logging.getLogger("health_monitor")
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s -- %(name)s -- %(levelname)s -- %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(level)
    return root_logger


def validate_input(features: dict) -> tuple:
    """
    Validate that patient input features are within the expected ranges.

    Strict validation: rejects missing features, unknown keys, non-numeric
    values, NaN, None, and out-of-range values.

    Args:
        features: Dictionary mapping feature names to values.

    Returns:
        Tuple of (is_valid: bool, errors: list[str]).
    """
    errors = []

    # Check all required features are present
    for feature in FEATURE_NAMES:
        if feature not in features:
            errors.append(f"Missing required feature: '{feature}'")

    # Check for unknown features
    for feature in features:
        if feature not in FEATURE_RANGES:
            errors.append(f"Unknown feature: '{feature}'")

    # Check values
    for feature, value in features.items():
        if feature not in FEATURE_RANGES:
            continue

        # Reject None
        if value is None:
            errors.append(f"Feature '{feature}' is None")
            continue

        low, high = FEATURE_RANGES[feature]
        try:
            val = float(value)
        except (ValueError, TypeError):
            errors.append(f"Feature '{feature}' must be numeric, got: {value}")
            continue

        # Reject NaN
        if np.isnan(val):
            errors.append(f"Feature '{feature}' is NaN")
            continue

        if val < low or val > high:
            errors.append(f"Feature '{feature}' value {val} is outside range [{low}, {high}]")

    is_valid = len(errors) == 0
    return is_valid, errors


def features_dict_to_dataframe(features: dict) -> pd.DataFrame:
    """
    Convert a single patient feature dictionary to a DataFrame row for prediction.

    Enforces feature order from FEATURE_NAMES (consistent with metadata).

    Args:
        features: Dictionary mapping feature names to values.

    Returns:
        Single-row DataFrame with feature columns in correct order.
    """
    row = {name: [float(features[name])] for name in FEATURE_NAMES}
    return pd.DataFrame(row)


# =============================================================================
# Drift Detection & Input Extremeness
# =============================================================================

# Compute midpoints and spans for each feature range
_FEATURE_MIDPOINTS = {}
_FEATURE_SPANS = {}
for _f, (_lo, _hi) in FEATURE_RANGES.items():
    _FEATURE_MIDPOINTS[_f] = (_lo + _hi) / 2.0
    _FEATURE_SPANS[_f] = _hi - _lo

# Features that increase BP when at extremes
_HIGH_RISK_FEATURES = {"age", "bmi", "heart_rate", "sodium", "stress_level"}
# Features that increase BP when low
_PROTECTIVE_FEATURES = {"potassium", "activity_level"}


def compute_extremeness_score(features: dict) -> float:
    """
    Compute how extreme the input is overall (0 = centered, 1 = all at extremes).

    Uses the average normalized distance from the midpoint of each range.
    """
    distances = []
    for fname in FEATURE_NAMES:
        if fname not in features:
            continue
        fval = float(features[fname])
        mid = _FEATURE_MIDPOINTS[fname]
        span = _FEATURE_SPANS[fname]
        # Normalized distance: 0 at midpoint, 1 at edges
        dist = abs(fval - mid) / (span / 2.0)
        distances.append(min(dist, 1.0))

    return round(sum(distances) / max(len(distances), 1), 3)


def detect_drift(features: dict) -> dict:
    """
    Detect out-of-distribution inputs by measuring extremeness.

    Returns:
        Dict with:
            is_ood: bool (True if input is far from training center)
            extremeness: float (0-1 overall extremeness)
            extreme_features: list of feature names at extremes
    """
    extremeness = compute_extremeness_score(features)
    extreme_features = []

    for fname in FEATURE_NAMES:
        if fname not in features:
            continue
        fval = float(features[fname])
        lo, hi = FEATURE_RANGES[fname]
        span = hi - lo
        if fval < lo + span * OOD_EDGE_FRACTION or fval > hi - span * OOD_EDGE_FRACTION:
            extreme_features.append(fname)

    is_ood = (extremeness > OOD_EXTREMENESS_THRESHOLD or
              len(extreme_features) >= OOD_EXTREME_FEATURE_COUNT)

    return {
        "is_ood": is_ood,
        "extremeness": extremeness,
        "extreme_features": extreme_features,
        "ood_reason": (
            f"extremeness={extremeness:.2f} > {OOD_EXTREMENESS_THRESHOLD}"
            if extremeness > OOD_EXTREMENESS_THRESHOLD
            else f"{len(extreme_features)} features at edges >= {OOD_EXTREME_FEATURE_COUNT}"
        ) if is_ood else None,
    }


def check_extreme_inputs(features: dict, drift_info: dict) -> list:
    """
    Flag extreme but valid inputs as warnings.

    Returns a list of warning strings. Empty if no extremes detected.
    """
    warnings = []
    extreme_high_risk = []

    for fname in FEATURE_NAMES:
        if fname not in features:
            continue
        fval = float(features[fname])
        lo, hi = FEATURE_RANGES[fname]
        span = hi - lo
        low_thresh = lo + span * OOD_EDGE_FRACTION
        high_thresh = hi - span * OOD_EDGE_FRACTION

        if fname in _HIGH_RISK_FEATURES and fval > high_thresh:
            extreme_high_risk.append(f"{fname}={fval:.1f} (high)")
        elif fname in _PROTECTIVE_FEATURES and fval < low_thresh:
            extreme_high_risk.append(f"{fname}={fval:.1f} (low)")

    if len(extreme_high_risk) >= 3:
        warnings.append(
            f"HIGH-RISK SCENARIO: {len(extreme_high_risk)} features at extremes: "
            + ", ".join(extreme_high_risk)
        )
    elif len(extreme_high_risk) >= 2:
        warnings.append(
            f"Elevated risk: {len(extreme_high_risk)} features at extremes: "
            + ", ".join(extreme_high_risk)
        )

    if drift_info["is_ood"]:
        warnings.append(
            f"OUT-OF-DISTRIBUTION: input extremeness={drift_info['extremeness']:.2f} "
            f"({len(drift_info['extreme_features'])} features near range boundaries). "
            "Prediction confidence reduced, uncertainty widened."
        )

    return warnings


# =============================================================================
# Composite Confidence Score
# =============================================================================

def compute_confidence_score(sbp: float, dbp: float, uncertainty: dict,
                             drift_info: dict) -> float:
    """
    Composite confidence score (0-1) combining:
        1. Distance from risk thresholds (weight: CONFIDENCE_WEIGHT_BOUNDARY)
        2. Uncertainty range width      (weight: CONFIDENCE_WEIGHT_UNCERTAINTY)
        3. Input extremeness            (weight: CONFIDENCE_WEIGHT_EXTREMENESS)

    All weights and normalization constants are defined in config.py.
    """
    # Component 1: Distance from nearest boundary (0-1)
    boundaries_sbp = [120, 130, 140]
    boundaries_dbp = [80, 90]
    sbp_dist = min(abs(sbp - b) for b in boundaries_sbp)
    dbp_dist = min(abs(dbp - b) for b in boundaries_dbp)
    min_dist = min(sbp_dist, dbp_dist)
    distance_conf = min(1.0, min_dist / CONFIDENCE_BOUNDARY_NORM)

    # Component 2: Uncertainty width — narrower = more confident
    sbp_width = uncertainty["sbp_range"][1] - uncertainty["sbp_range"][0]
    dbp_width = uncertainty["dbp_range"][1] - uncertainty["dbp_range"][0]
    avg_width = (sbp_width + dbp_width) / 2.0
    unc_range = CONFIDENCE_UNCERTAINTY_BAD - CONFIDENCE_UNCERTAINTY_GOOD
    uncertainty_conf = max(0.0, min(1.0,
        1.0 - (avg_width - CONFIDENCE_UNCERTAINTY_GOOD) / unc_range))

    # Component 3: Input extremeness — centered = more confident
    extremeness_conf = 1.0 - drift_info["extremeness"]

    # Weighted composite (weights from config.py)
    composite = (CONFIDENCE_WEIGHT_BOUNDARY * distance_conf +
                 CONFIDENCE_WEIGHT_UNCERTAINTY * uncertainty_conf +
                 CONFIDENCE_WEIGHT_EXTREMENESS * extremeness_conf)

    return round(max(0.0, min(1.0, composite)), 3)


# =============================================================================
# Adaptive Uncertainty
# =============================================================================

def compute_uncertainty(sbp: float, dbp: float, metadata: dict,
                        drift_info: dict) -> dict:
    """
    Compute adaptive uncertainty ranges.

    Base: RMSE from validation (stored in metadata).
    Scaling: wider for extreme/OOD inputs.
    """
    sbp_err = 5.0  # default fallback
    dbp_err = 3.0  # default fallback
    if metadata and "training_metrics" in metadata:
        tm = metadata["training_metrics"]
        sbp_err = tm.get("best_regressor_sbp_rmse", sbp_err)
        dbp_err = tm.get("best_regressor_dbp_rmse", dbp_err)

    # Scale uncertainty with extremeness: OOD inputs get wider ranges
    scale_factor = 1.0
    if drift_info["is_ood"]:
        scale_factor = 1.0 + drift_info["extremeness"]  # up to 2x
    elif drift_info["extremeness"] > 0.4:
        scale_factor = 1.0 + (drift_info["extremeness"] - 0.4)  # moderate bump

    sbp_err_scaled = sbp_err * scale_factor
    dbp_err_scaled = dbp_err * scale_factor

    return {
        "sbp_range": [round(sbp - sbp_err_scaled, 1), round(sbp + sbp_err_scaled, 1)],
        "dbp_range": [round(dbp - dbp_err_scaled, 1), round(dbp + dbp_err_scaled, 1)],
        "sbp_error": round(sbp_err_scaled, 2),
        "dbp_error": round(dbp_err_scaled, 2),
        "base_sbp_rmse": round(sbp_err, 2),
        "base_dbp_rmse": round(dbp_err, 2),
        "scale_factor": round(scale_factor, 2),
    }


# =============================================================================
# Feature Contributions (normalized percentages)
# =============================================================================

def compute_feature_contributions(features: dict, regressor) -> list:
    """
    Compute per-feature contribution to the BP prediction.

    Returns contributions with **percentage** for cross-feature comparability.
    """
    inner = regressor.named_steps.get("regressor", None)
    scaler_step = regressor.named_steps.get("scaler", None)

    if inner is None or not hasattr(inner, "estimators_"):
        return []

    sbp_est = inner.estimators_[0]
    dbp_est = inner.estimators_[1]

    # Get scaled feature values (same as what the model sees)
    feature_df = pd.DataFrame(
        [[float(features[f]) for f in FEATURE_NAMES]], columns=FEATURE_NAMES,
    )
    if scaler_step is not None:
        feature_arr_scaled = scaler_step.transform(feature_df)
    else:
        feature_arr_scaled = feature_df.values

    contributions = []
    has_coef = hasattr(sbp_est, "coef_")
    has_imp = hasattr(sbp_est, "feature_importances_")

    for i, fname in enumerate(FEATURE_NAMES):
        fval = float(features[fname])
        scaled_val = feature_arr_scaled[0, i]

        if has_coef:
            sbp_c = float(sbp_est.coef_[i] * scaled_val)
            dbp_c = float(dbp_est.coef_[i] * scaled_val)
        elif has_imp:
            sbp_c = float(sbp_est.feature_importances_[i] * abs(scaled_val))
            dbp_c = float(dbp_est.feature_importances_[i] * abs(scaled_val))
        else:
            sbp_c = 0.0
            dbp_c = 0.0

        contributions.append({
            "feature": fname,
            "value": round(fval, 2),
            "sbp_contribution": round(sbp_c, 2),
            "dbp_contribution": round(dbp_c, 2),
            "total_impact": round(abs(sbp_c) + abs(dbp_c), 2),
        })

    # Compute percentage contribution
    total_all = sum(c["total_impact"] for c in contributions)
    if total_all > 0:
        for c in contributions:
            c["pct_contribution"] = round(c["total_impact"] / total_all * 100, 1)
    else:
        for c in contributions:
            c["pct_contribution"] = 0.0

    # Sort by total impact descending
    contributions.sort(key=lambda x: x["total_impact"], reverse=True)
    return contributions


# =============================================================================
# Risk Explanation
# =============================================================================

def explain_risk_category(sbp: float, dbp: float, category: str) -> dict:
    """
    Explain WHY a specific risk category was assigned.

    Returns:
        Dict with human-readable text and structured factors.
    """
    factors = []
    text_parts = []

    if category == "Normal":
        factors.append({"check": "SBP < 120", "value": f"SBP={sbp:.1f}", "met": sbp < 120})
        factors.append({"check": "DBP < 80", "value": f"DBP={dbp:.1f}", "met": dbp < 80})
        text_parts.append(f"SBP ({sbp:.1f}) is below 120 AND DBP ({dbp:.1f}) is below 80")
    elif category == "Elevated":
        factors.append({"check": "120 <= SBP < 130", "value": f"SBP={sbp:.1f}", "met": 120 <= sbp < 130})
        factors.append({"check": "DBP < 80", "value": f"DBP={dbp:.1f}", "met": dbp < 80})
        text_parts.append(f"SBP ({sbp:.1f}) is between 120-129 AND DBP ({dbp:.1f}) is below 80")
    elif category == "Hypertension Stage 1":
        sbp_trigger = 130 <= sbp < 140
        dbp_trigger = 80 <= dbp < 90
        factors.append({"check": "130 <= SBP < 140", "value": f"SBP={sbp:.1f}", "met": sbp_trigger})
        factors.append({"check": "80 <= DBP < 90", "value": f"DBP={dbp:.1f}", "met": dbp_trigger})
        triggers = []
        if sbp_trigger:
            triggers.append(f"SBP ({sbp:.1f}) is between 130-139")
        if dbp_trigger:
            triggers.append(f"DBP ({dbp:.1f}) is between 80-89")
        text_parts.append(" OR ".join(triggers) if triggers else "threshold match")
    elif category == "Hypertension Stage 2":
        sbp_trigger = sbp >= 140
        dbp_trigger = dbp >= 90
        factors.append({"check": "SBP >= 140", "value": f"SBP={sbp:.1f}", "met": sbp_trigger})
        factors.append({"check": "DBP >= 90", "value": f"DBP={dbp:.1f}", "met": dbp_trigger})
        triggers = []
        if sbp_trigger:
            triggers.append(f"SBP ({sbp:.1f}) >= 140")
        if dbp_trigger:
            triggers.append(f"DBP ({dbp:.1f}) >= 90")
        text_parts.append(" AND ".join(triggers) if triggers else "threshold match")

    return {
        "category": category,
        "reason": "; ".join(text_parts),
        "factors": factors,
    }


# =============================================================================
# Structured Explanation Builder
# =============================================================================

def build_explanation(risk_explain: dict, contributions: list,
                      drift_info: dict) -> dict:
    """
    Build a structured explanation combining risk reasoning and feature impacts.

    Returns both human-readable text and structured data.
    Includes contribution disclaimer (non-causal).
    """
    # Human-readable summary
    text_parts = [f"Risk: {risk_explain['reason']}."]

    if contributions:
        top = contributions[0]
        direction = "increases" if top["sbp_contribution"] > 0 else "decreases"
        text_parts.append(
            f"Top factor: {top['feature']}={top['value']} "
            f"{direction} BP ({top['pct_contribution']:.0f}% of total impact)."
        )

    if drift_info["is_ood"]:
        text_parts.append(
            f"Warning: Input is out-of-distribution ({drift_info.get('ood_reason', 'extreme inputs')}); "
            "prediction may be less reliable."
        )

    return {
        "text": " ".join(text_parts),
        "risk_explanation": risk_explain,
        "contributing_factors": [
            {
                "feature": c["feature"],
                "value": c["value"],
                "impact_pct": c["pct_contribution"],
                "direction": "increases BP" if c["sbp_contribution"] > 0 else "decreases BP",
            }
            for c in contributions[:5]
        ],
        "drift": {
            "is_ood": drift_info["is_ood"],
            "extremeness": drift_info["extremeness"],
        },
        "disclaimer": CONTRIBUTION_DISCLAIMER,
    }


# =============================================================================
# Prediction Output Formatter
# =============================================================================

def format_prediction(systolic_bp: float, diastolic_bp: float, risk_category: str,
                      confidence: float, uncertainty: dict,
                      contributions: list, warnings: list,
                      explanation: dict) -> dict:
    """
    Format a prediction into the standard output JSON structure.

    v2.3: Composite confidence, normalized contributions with pct,
    adaptive uncertainty, structured explanation, risk explanation.
    """
    return {
        "systolic_bp": round(float(systolic_bp), 1),
        "diastolic_bp": round(float(diastolic_bp), 1),
        "risk_category": risk_category,
        "confidence_score": confidence,
        "uncertainty": uncertainty,
        "top_contributors": contributions[:3],
        "explanation": explanation,
        "warnings": warnings,
    }


# =============================================================================
# Central Prediction Engine
# =============================================================================

def predict_full_pipeline(features: dict, regressor, scaler,
                          metadata: dict = None) -> dict:
    """
    Central prediction engine — THE single entry point for ALL predictions.

    Pipeline (regression-only, interpretable):
        1. Validate feature order against metadata
        2. Drift detection (OOD check)
        3. Regressor predicts raw BP
        4. BPScaler transforms raw -> scaled BP
        5. classify_risk() determines risk from scaled BP
        6. Compute adaptive uncertainty (RMSE * drift scale)
        7. Compute composite confidence score
        8. Compute normalized feature contributions
        9. Build structured explanation
        10. Return enriched output

    Used by: CLI, API, simulation, UI. No other prediction path exists.
    """
    from data import classify_risk

    # 0. Version validation: warn if model was trained on a different version
    if metadata and "system_version" in metadata:
        model_version = metadata["system_version"]
        if model_version != SYSTEM_VERSION:
            logger.warning(
                "Model version mismatch: model trained with v%s, "
                "current system is v%s. Predictions may differ.",
                model_version, SYSTEM_VERSION,
            )

    # 1. Enforce feature order from metadata
    if metadata and "feature_order" in metadata:
        expected = metadata["feature_order"]
        for f in expected:
            if f not in features:
                raise ValueError(f"Missing feature '{f}' required by model metadata")

    # 2. Drift detection
    drift_info = detect_drift(features)

    # 3. Input sanity warnings
    warnings = check_extreme_inputs(features, drift_info)

    # 4. Convert features to DataFrame
    feature_df = features_dict_to_dataframe(features)

    # 5. Regression: predict raw BP
    raw_bp_pred = regressor.predict(feature_df)
    raw_sbp = raw_bp_pred[0, 0]
    raw_dbp = raw_bp_pred[0, 1]

    # 6. Scale: raw BP -> clinical range
    scaled_sbp_arr, scaled_dbp_arr = scaler.transform(
        np.array([raw_sbp]), np.array([raw_dbp]),
    )
    scaled_sbp = float(scaled_sbp_arr[0])
    scaled_dbp = float(scaled_dbp_arr[0])

    # 7. Classify risk from SCALED BP
    risk_from_bp = classify_risk(scaled_sbp, scaled_dbp)

    # 8. Adaptive uncertainty
    uncertainty = compute_uncertainty(scaled_sbp, scaled_dbp, metadata, drift_info)

    # 9. Composite confidence
    confidence = compute_confidence_score(scaled_sbp, scaled_dbp,
                                          uncertainty, drift_info)

    # 10. Normalized feature contributions
    contributions = compute_feature_contributions(features, regressor)

    # 11. Structured explanation
    risk_explain = explain_risk_category(scaled_sbp, scaled_dbp, risk_from_bp)
    explanation = build_explanation(risk_explain, contributions, drift_info)

    # 12. Return enriched output
    return format_prediction(
        scaled_sbp, scaled_dbp, risk_from_bp,
        confidence, uncertainty, contributions, warnings, explanation,
    )


# =============================================================================
# Pretty Printer
# =============================================================================

def print_prediction(prediction: dict):
    """Pretty-print an enriched prediction dictionary to console."""
    print("\n+------------------------------------------------------+")
    print(f"|          {SYSTEM_NAME} -- PREDICTION                |")
    print("+------------------------------------------------------+")
    sbp = prediction["systolic_bp"]
    dbp = prediction["diastolic_bp"]
    unc = prediction.get("uncertainty", {})
    sbp_r = unc.get("sbp_range", [sbp, sbp])
    dbp_r = unc.get("dbp_range", [dbp, dbp])

    print(f"|  Systolic BP:  {sbp:>6.1f} mmHg  ({sbp_r[0]:.1f} - {sbp_r[1]:.1f})     |")
    print(f"|  Diastolic BP: {dbp:>6.1f} mmHg  ({dbp_r[0]:.1f} - {dbp_r[1]:.1f})     |")
    print(f"|  Risk Category: {prediction['risk_category']:<36s}|")
    conf = prediction.get("confidence_score", 0)
    conf_bar = "#" * int(conf * 20)
    print(f"|  Confidence:   {conf:>5.1%}  {conf_bar:<20s}     |")
    print("+------------------------------------------------------+")

    # Risk explanation
    explanation = prediction.get("explanation", {})
    risk_reason = explanation.get("risk_explanation", {}).get("reason", "")
    if risk_reason:
        print("|  Why this risk?                                      |")
        print(f"|    {risk_reason[:50]:<50s}|")
        print("+------------------------------------------------------+")

    # Feature contributions with percentages
    contribs = prediction.get("top_contributors", [])
    if contribs:
        print("|  Top Contributing Factors:                           |")
        for c in contribs:
            direction = "+" if c["sbp_contribution"] > 0 else "-"
            pct = c.get("pct_contribution", 0)
            print(f"|    {direction} {c['feature']:<14s} = {c['value']:>6.1f}"
                  f"  ({pct:>4.1f}%)"
                  f"  SBP: {c['sbp_contribution']:>+6.1f}    |")
        print("+------------------------------------------------------+")

    # Warnings
    warns = prediction.get("warnings", [])
    if warns:
        print("|  [!] WARNINGS:                                       |")
        for w in warns:
            print(f"|    {w[:50]:<50s}|")
        print("+------------------------------------------------------+")

    # Disclaimer
    print(f"\n  {CONTRIBUTION_DISCLAIMER}")

