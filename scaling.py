"""
scaling.py — Blood Pressure Scaler for the health monitoring system.

Provides BPScaler class that performs min-max scaling of raw BP values
to clinically realistic ranges. Fitted on training data ONLY to prevent
data leakage.
"""

import logging
import numpy as np
import joblib

from config import (
    SYSTOLIC_TARGET_MIN,
    SYSTOLIC_TARGET_MAX,
    DIASTOLIC_TARGET_MIN,
    DIASTOLIC_TARGET_MAX,
)

logger = logging.getLogger("health_monitor")


class BPScaler:
    """
    Min-max scaler for blood pressure values.

    Learns min/max from TRAINING raw BP arrays, then maps raw values
    to clinically realistic target ranges.

    Stores separate learned parameters for SBP and DBP.

    Usage:
        scaler = BPScaler()
        scaler.fit(train_raw_sbp, train_raw_dbp)
        scaled_sbp, scaled_dbp = scaler.transform(raw_sbp, raw_dbp)
        raw_sbp, raw_dbp = scaler.inverse_transform(scaled_sbp, scaled_dbp)
        scaler.save("bp_scaler.joblib")
        scaler = BPScaler.load("bp_scaler.joblib")
    """

    def __init__(
        self,
        sbp_target: tuple = (SYSTOLIC_TARGET_MIN, SYSTOLIC_TARGET_MAX),
        dbp_target: tuple = (DIASTOLIC_TARGET_MIN, DIASTOLIC_TARGET_MAX),
    ):
        """
        Args:
            sbp_target: (min, max) target range for systolic BP.
            dbp_target: (min, max) target range for diastolic BP.
        """
        self.sbp_target = sbp_target
        self.dbp_target = dbp_target

        # Learned during fit() — separate for SBP and DBP
        self.sbp_min_ = None
        self.sbp_max_ = None
        self.dbp_min_ = None
        self.dbp_max_ = None
        self.is_fitted_ = False

    def fit(self, raw_sbp: np.ndarray, raw_dbp: np.ndarray) -> "BPScaler":
        """
        Learn min/max from TRAINING raw BP arrays.

        Must be called with training data only — never the full dataset.

        Args:
            raw_sbp: Array of raw systolic BP values from training set.
            raw_dbp: Array of raw diastolic BP values from training set.

        Returns:
            self (for chaining).
        """
        raw_sbp = np.asarray(raw_sbp, dtype=np.float64).ravel()
        raw_dbp = np.asarray(raw_dbp, dtype=np.float64).ravel()

        self.sbp_min_ = float(raw_sbp.min())
        self.sbp_max_ = float(raw_sbp.max())
        self.dbp_min_ = float(raw_dbp.min())
        self.dbp_max_ = float(raw_dbp.max())
        self.is_fitted_ = True

        logger.info(
            "BPScaler fitted: SBP [%.1f, %.1f] -> [%.0f, %.0f], "
            "DBP [%.1f, %.1f] -> [%.0f, %.0f]",
            self.sbp_min_, self.sbp_max_, *self.sbp_target,
            self.dbp_min_, self.dbp_max_, *self.dbp_target,
        )
        return self

    def transform(self, raw_sbp: np.ndarray, raw_dbp: np.ndarray) -> tuple:
        """
        Scale raw BP values to clinically realistic ranges using learned parameters.

        Supports both single values and arrays.

        Args:
            raw_sbp: Raw systolic BP value(s).
            raw_dbp: Raw diastolic BP value(s).

        Returns:
            Tuple of (scaled_sbp, scaled_dbp) as numpy arrays.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if not self.is_fitted_:
            raise RuntimeError("BPScaler has not been fitted. Call fit() first.")

        raw_sbp = np.asarray(raw_sbp, dtype=np.float64).ravel()
        raw_dbp = np.asarray(raw_dbp, dtype=np.float64).ravel()

        scaled_sbp = self._scale(
            raw_sbp, self.sbp_min_, self.sbp_max_,
            self.sbp_target[0], self.sbp_target[1],
        )
        scaled_dbp = self._scale(
            raw_dbp, self.dbp_min_, self.dbp_max_,
            self.dbp_target[0], self.dbp_target[1],
        )

        return scaled_sbp, scaled_dbp

    def inverse_transform(self, scaled_sbp: np.ndarray, scaled_dbp: np.ndarray) -> tuple:
        """
        Reverse scaling: map scaled BP back to raw values.

        Args:
            scaled_sbp: Scaled systolic BP value(s).
            scaled_dbp: Scaled diastolic BP value(s).

        Returns:
            Tuple of (raw_sbp, raw_dbp) as numpy arrays.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if not self.is_fitted_:
            raise RuntimeError("BPScaler has not been fitted. Call fit() first.")

        scaled_sbp = np.asarray(scaled_sbp, dtype=np.float64).ravel()
        scaled_dbp = np.asarray(scaled_dbp, dtype=np.float64).ravel()

        raw_sbp = self._inverse_scale(
            scaled_sbp, self.sbp_min_, self.sbp_max_,
            self.sbp_target[0], self.sbp_target[1],
        )
        raw_dbp = self._inverse_scale(
            scaled_dbp, self.dbp_min_, self.dbp_max_,
            self.dbp_target[0], self.dbp_target[1],
        )

        return raw_sbp, raw_dbp

    @staticmethod
    def _scale(values, raw_min, raw_max, target_min, target_max):
        """Apply min-max scaling with clamping."""
        raw_range = raw_max - raw_min
        if raw_range < 1e-9:
            return np.full_like(values, (target_min + target_max) / 2.0)

        normalized = (values - raw_min) / raw_range
        scaled = normalized * (target_max - target_min) + target_min

        # Clamp to target range
        return np.clip(scaled, target_min, target_max)

    @staticmethod
    def _inverse_scale(values, raw_min, raw_max, target_min, target_max):
        """Reverse min-max scaling."""
        target_range = target_max - target_min
        if target_range < 1e-9:
            return np.full_like(values, (raw_min + raw_max) / 2.0)

        normalized = (values - target_min) / target_range
        raw = normalized * (raw_max - raw_min) + raw_min
        return raw

    def save(self, path: str):
        """Persist scaler to disk using joblib."""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        logger.info("BPScaler saved to %s", path)

    @staticmethod
    def load(path: str) -> "BPScaler":
        """Load a fitted scaler from disk."""
        import os
        if not os.path.exists(path):
            raise FileNotFoundError(f"No scaler found at {path}. Run training first.")
        scaler = joblib.load(path)
        if not isinstance(scaler, BPScaler):
            raise TypeError(f"Expected BPScaler, got {type(scaler).__name__}")
        logger.info("BPScaler loaded from %s", path)
        return scaler

    def __repr__(self):
        if self.is_fitted_:
            return (
                f"BPScaler(fitted=True, "
                f"sbp=[{self.sbp_min_:.1f},{self.sbp_max_:.1f}]->"
                f"[{self.sbp_target[0]:.0f},{self.sbp_target[1]:.0f}], "
                f"dbp=[{self.dbp_min_:.1f},{self.dbp_max_:.1f}]->"
                f"[{self.dbp_target[0]:.0f},{self.dbp_target[1]:.0f}])"
            )
        return "BPScaler(fitted=False)"
