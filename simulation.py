"""
simulation.py — Stateful patient simulation engine.

Simulates a single patient whose features evolve gradually over time steps.
Uses predict_full_pipeline() for all predictions.

BP Feedback Loop:
    High BP -> +stress, -activity (patient becomes more sedentary under stress)
    Low BP  -> -stress, +activity (healthy patient maintains active lifestyle)

v2.3.1: Damping factor prevents runaway behavior. Configurable BP feedback.
"""

import logging
import numpy as np
import pandas as pd

from config import (
    FEATURE_RANGES, FEATURE_NAMES,
    SIMULATION_DAMPING, SIMULATION_BP_FEEDBACK,
    SYSTEM_NAME, SYSTEM_VERSION,
)

logger = logging.getLogger("health_monitor")


def generate_random_patient(seed: int = None) -> dict:
    """
    Generate a single random patient with health features within valid ranges.

    Args:
        seed: Optional random seed for reproducibility.

    Returns:
        Dictionary mapping feature names to generated values.
    """
    rng = np.random.RandomState(seed)
    return {
        feature: round(rng.uniform(low, high), 2)
        for feature, (low, high) in FEATURE_RANGES.items()
    }


class StatefulPatient:
    """
    A patient whose features evolve gradually over time steps.

    Feature evolution rules:
        - age: constant (doesn't change within a simulation session)
        - bmi: very slow random drift (+/- 0.05 per step)
        - heart_rate: correlated with current stress and activity levels
        - sodium: constant
        - potassium: constant
        - stress_level: random walk with mean reversion + BP feedback
        - activity_level: random walk with mean reversion + BP feedback

    BP Feedback Loop (applied after prediction, magnitudes from config):
        High BP (SBP >= 140 or DBP >= 90):
            stress   += high_stress_nudge
            activity += high_activity_nudge
        Low BP (SBP < 120 and DBP < 80):
            stress   += low_stress_nudge
            activity += low_activity_nudge

    Damping: All deltas are multiplied by SIMULATION_DAMPING (from config)
    to prevent runaway behavior. Default 0.7.

    All values are clamped to valid FEATURE_RANGES.
    """

    def __init__(self, initial_features: dict = None, seed: int = None):
        """
        Args:
            initial_features: Starting feature values. If None, generates random.
            seed: Random seed for reproducibility of evolution.
        """
        self.rng = np.random.RandomState(seed)
        self.damping = SIMULATION_DAMPING

        if initial_features is not None:
            self.features = {k: float(v) for k, v in initial_features.items()}
        else:
            self.features = generate_random_patient(seed)

        self.step_count = 0
        self.history = [self.features.copy()]
        # Track last predicted BP for feedback loop
        self._last_sbp = None
        self._last_dbp = None

    def step(self) -> dict:
        """
        Evolve features for one time step and return current state.

        Returns:
            Dictionary of (rounded) feature values after evolution.
        """
        self.step_count += 1

        # --- BP feedback loop: prior BP influences current stress/activity ---
        bp_stress_nudge = 0.0
        bp_activity_nudge = 0.0
        if self._last_sbp is not None:
            if self._last_sbp >= 140 or self._last_dbp >= 90:
                # High BP -> patient becomes more stressed, less active
                bp_stress_nudge = SIMULATION_BP_FEEDBACK["high_stress_nudge"]
                bp_activity_nudge = SIMULATION_BP_FEEDBACK["high_activity_nudge"]
            elif self._last_sbp < 120 and self._last_dbp < 80:
                # Normal BP -> patient relaxes, stays active
                bp_stress_nudge = SIMULATION_BP_FEEDBACK["low_stress_nudge"]
                bp_activity_nudge = SIMULATION_BP_FEEDBACK["low_activity_nudge"]

        # --- Stress: random walk with mean reversion + BP feedback ---
        stress = self.features["stress_level"]
        stress_delta = self.rng.normal(0, 0.8) + 0.1 * (5.5 - stress) + bp_stress_nudge
        self.features["stress_level"] = stress + stress_delta * self.damping

        # --- Activity: random walk with mean reversion + BP feedback ---
        activity = self.features["activity_level"]
        activity_delta = self.rng.normal(0, 0.6) + 0.1 * (5.5 - activity) + bp_activity_nudge
        self.features["activity_level"] = activity + activity_delta * self.damping

        # --- Heart rate: influenced by stress (+) and activity (+, with recovery) ---
        base_hr = 70.0
        stress_effect = (self.features["stress_level"] - 5.0) * 3.0
        activity_effect = (self.features["activity_level"] - 5.0) * 2.0
        hr_noise = self.rng.normal(0, 2.0)
        self.features["heart_rate"] = base_hr + stress_effect + activity_effect + hr_noise

        # --- BMI: very slow drift ---
        bmi_delta = self.rng.normal(0, 0.05)
        self.features["bmi"] = self.features["bmi"] + bmi_delta

        # --- Age, sodium, potassium: constant ---
        # (no change)

        # Clamp all values to valid ranges
        self._clamp_to_ranges()

        # Round for display
        rounded = {k: round(v, 2) for k, v in self.features.items()}
        self.history.append(rounded.copy())

        return rounded

    def apply_bp_feedback(self, sbp: float, dbp: float):
        """
        Store predicted BP for the feedback loop in the next step.

        Called after predict_full_pipeline() returns.
        """
        self._last_sbp = sbp
        self._last_dbp = dbp

    def _clamp_to_ranges(self):
        """Clamp all features to their valid ranges."""
        for feature, (low, high) in FEATURE_RANGES.items():
            self.features[feature] = max(low, min(high, self.features[feature]))

    def get_history_dataframe(self) -> pd.DataFrame:
        """Return history of all feature snapshots as a DataFrame."""
        return pd.DataFrame(self.history)


def run_patient_progression(regressor, scaler, n_steps: int = 20,
                            seed: int = None, initial_features: dict = None,
                            metadata: dict = None,
                            classifier=None, verbose: bool = True) -> list:
    """
    Run a stateful patient simulation: one patient evolving over time.

    Uses predict_full_pipeline() for all predictions.
    Includes BP feedback loop and step-by-step explanations.

    Args:
        regressor: Trained regression pipeline.
        scaler: Fitted BPScaler.
        n_steps: Number of time steps.
        seed: Random seed for patient evolution.
        initial_features: Optional starting features.
        metadata: Optional model metadata (for uncertainty).
        classifier: Optional classifier (for probability comparison only).
        verbose: Print output each step.

    Returns:
        List of result dicts (step, features, prediction, explanation).
    """
    from utils import predict_full_pipeline

    patient = StatefulPatient(initial_features=initial_features, seed=seed)
    results = []
    prev_features = None
    prev_sbp = None

    if verbose:
        print("\n" + "=" * 60)
        print(f"  {SYSTEM_NAME} -- Patient Progression Simulation")
        print("=" * 60)
        print(f"  Simulating {n_steps} time steps for a single patient...")
        print(f"  BP Feedback: enabled | Damping: {SIMULATION_DAMPING}")
        print("=" * 60)

    for step_num in range(1, n_steps + 1):
        features = patient.step()

        # Predict using the central engine (with metadata for uncertainty)
        prediction = predict_full_pipeline(features, regressor, scaler, metadata)

        # Apply BP feedback for next step
        patient.apply_bp_feedback(prediction["systolic_bp"], prediction["diastolic_bp"])

        # Build step explanation (feature deltas + why BP changed)
        explanation = _explain_step(features, prev_features, prediction, prev_sbp)

        result = {
            "step": step_num,
            **{k: features[k] for k in FEATURE_NAMES},
            "systolic_bp": prediction["systolic_bp"],
            "diastolic_bp": prediction["diastolic_bp"],
            "risk_category": prediction["risk_category"],
            "confidence_score": prediction.get("confidence_score", 0),
            "explanation": explanation,
        }
        results.append(result)

        if verbose:
            feedback = ""
            if prediction["systolic_bp"] >= 140 or prediction["diastolic_bp"] >= 90:
                feedback = " [+stress -activity]"
            elif prediction["systolic_bp"] < 120 and prediction["diastolic_bp"] < 80:
                feedback = " [-stress +activity]"

            print(f"\n--- Step {step_num}/{n_steps} ---")
            print("  Patient State:")
            print(f"    stress_level   : {features['stress_level']:>6.2f}  "
                  f"activity_level: {features['activity_level']:>6.2f}  "
                  f"heart_rate: {features['heart_rate']:>6.2f}")
            print(f"    -> SBP: {prediction['systolic_bp']:.1f} mmHg  "
                  f"DBP: {prediction['diastolic_bp']:.1f} mmHg  "
                  f"Risk: {prediction['risk_category']}{feedback}")
            print(f"    Why: {explanation}")

        prev_features = features.copy()
        prev_sbp = prediction["systolic_bp"]

    if verbose:
        print("\n" + "=" * 60)
        print("  SIMULATION COMPLETE")
        print("=" * 60)
        _print_progression_summary(results)

    return results


def _explain_step(features: dict, prev_features: dict,
                  prediction: dict, prev_sbp: float) -> str:
    """
    Build a human-readable explanation of why BP changed this step.

    Compares feature deltas and identifies primary drivers.
    """
    if prev_features is None:
        return "Initial measurement"

    # Find features that changed the most
    deltas = []
    for f in ["stress_level", "activity_level", "heart_rate", "bmi"]:
        if f in features and f in prev_features:
            delta = features[f] - prev_features[f]
            if abs(delta) > 0.05:
                direction = "increased" if delta > 0 else "decreased"
                deltas.append((f, delta, direction))

    # Sort by absolute delta
    deltas.sort(key=lambda x: abs(x[1]), reverse=True)

    if not deltas:
        return "No significant feature changes"

    # Build explanation from top 2 changes
    parts = []
    for f, delta, direction in deltas[:2]:
        parts.append(f"{f} {direction} by {abs(delta):.2f}")

    # Add BP direction
    if prev_sbp is not None:
        sbp_delta = prediction["systolic_bp"] - prev_sbp
        if abs(sbp_delta) > 0.5:
            bp_dir = "raised" if sbp_delta > 0 else "lowered"
            parts.append(f"BP {bp_dir} by {abs(sbp_delta):.1f}")

    return "; ".join(parts)


def _print_progression_summary(results: list):
    """Print summary of patient progression with trend narrative."""
    if not results:
        return

    sbp_values = [r["systolic_bp"] for r in results]
    dbp_values = [r["diastolic_bp"] for r in results]
    categories = [r["risk_category"] for r in results]
    stress_values = [r["stress_level"] for r in results]
    activity_values = [r["activity_level"] for r in results]

    print(f"\n  Patient Progression Summary ({len(results)} steps):")
    print("  " + "-" * 55)
    print(f"  Systolic  BP -- Min: {min(sbp_values):.1f}, Max: {max(sbp_values):.1f}, "
          f"Mean: {np.mean(sbp_values):.1f}")
    print(f"  Diastolic BP -- Min: {min(dbp_values):.1f}, Max: {max(dbp_values):.1f}, "
          f"Mean: {np.mean(dbp_values):.1f}")
    print(f"  Stress       -- Min: {min(stress_values):.1f}, Max: {max(stress_values):.1f}, "
          f"Mean: {np.mean(stress_values):.1f}")
    print(f"  Activity     -- Min: {min(activity_values):.1f}, Max: {max(activity_values):.1f}, "
          f"Mean: {np.mean(activity_values):.1f}")

    print("\n  Risk Category Transitions:")
    unique, counts = np.unique(categories, return_counts=True)
    for cat, count in zip(unique, counts):
        pct = count / len(results) * 100
        print(f"    {cat:<25s}: {count:>3d} steps ({pct:.1f}%)")

    # Trend narrative
    first_sbp = sbp_values[0]
    last_sbp = sbp_values[-1]
    trend = "stable" if abs(last_sbp - first_sbp) < 2 else (
        "upward" if last_sbp > first_sbp else "downward"
    )
    print(f"\n  Trend: BP moved {trend} ({first_sbp:.1f} -> {last_sbp:.1f} mmHg SBP)")
    if trend == "upward":
        print("  Narrative: Patient's BP trended upward, likely due to "
              "rising stress and/or reduced activity. Monitor closely.")
    elif trend == "downward":
        print("  Narrative: Patient's BP improved, possibly from "
              "lower stress and increased activity.")
    else:
        print("  Narrative: Patient's BP remained stable over the simulation period.")


def run_simulation_batch(regressor, scaler, n_patients: int = 100,
                         n_steps: int = 10, metadata: dict = None) -> pd.DataFrame:
    """
    Run batch simulation: multiple patients, each evolving over time.

    Args:
        regressor: Trained regression pipeline.
        scaler: Fitted BPScaler.
        n_patients: Number of patients to simulate.
        n_steps: Steps per patient.
        metadata: Optional model metadata.

    Returns:
        DataFrame with all results.
    """
    all_results = []
    for i in range(n_patients):
        results = run_patient_progression(
            regressor, scaler,
            n_steps=n_steps, seed=i, metadata=metadata, verbose=False,
        )
        for r in results:
            r["patient_id"] = i
        all_results.extend(results)
    return pd.DataFrame(all_results)
