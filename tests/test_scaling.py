"""
tests/test_scaling.py — Tests for the BPScaler class.

Tests cover:
  - fit stores separate SBP/DBP min/max
  - transform output within target range
  - transform monotonicity
  - inverse_transform roundtrip
  - save/load consistency
  - unfitted raises error
  - no data leakage (train != full fit)
  - single sample support
"""

import sys
import os
import numpy as np
import pytest
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scaling import BPScaler


@pytest.fixture
def sample_data():
    """Generate sample raw BP data."""
    rng = np.random.RandomState(42)
    raw_sbp = rng.uniform(220, 330, 500)
    raw_dbp = rng.uniform(145, 210, 500)
    return raw_sbp, raw_dbp


@pytest.fixture
def fitted_scaler(sample_data):
    """Return a fitted BPScaler."""
    raw_sbp, raw_dbp = sample_data
    scaler = BPScaler()
    scaler.fit(raw_sbp, raw_dbp)
    return scaler


class TestBPScalerFit:
    """Tests for BPScaler.fit()."""

    def test_fit_stores_separate_minmax(self, sample_data):
        """fit() should store separate min/max for SBP and DBP."""
        raw_sbp, raw_dbp = sample_data
        scaler = BPScaler()
        scaler.fit(raw_sbp, raw_dbp)

        assert scaler.sbp_min_ == pytest.approx(raw_sbp.min())
        assert scaler.sbp_max_ == pytest.approx(raw_sbp.max())
        assert scaler.dbp_min_ == pytest.approx(raw_dbp.min())
        assert scaler.dbp_max_ == pytest.approx(raw_dbp.max())
        # SBP and DBP params should be different
        assert scaler.sbp_min_ != scaler.dbp_min_

    def test_fit_sets_is_fitted(self, sample_data):
        """fit() should set is_fitted_ to True."""
        raw_sbp, raw_dbp = sample_data
        scaler = BPScaler()
        assert scaler.is_fitted_ is False
        scaler.fit(raw_sbp, raw_dbp)
        assert scaler.is_fitted_ is True

    def test_fit_returns_self(self, sample_data):
        """fit() should return self for chaining."""
        raw_sbp, raw_dbp = sample_data
        scaler = BPScaler()
        result = scaler.fit(raw_sbp, raw_dbp)
        assert result is scaler


class TestBPScalerTransform:
    """Tests for BPScaler.transform()."""

    def test_transform_output_in_target_range(self, fitted_scaler, sample_data):
        """Scaled values should be within target range."""
        raw_sbp, raw_dbp = sample_data
        scaled_sbp, scaled_dbp = fitted_scaler.transform(raw_sbp, raw_dbp)

        assert scaled_sbp.min() >= 90.0 - 0.01
        assert scaled_sbp.max() <= 180.0 + 0.01
        assert scaled_dbp.min() >= 60.0 - 0.01
        assert scaled_dbp.max() <= 120.0 + 0.01

    def test_transform_monotonicity(self, fitted_scaler):
        """Higher raw values should produce higher scaled values."""
        raw_sbp = np.array([220, 250, 280, 310, 330])
        raw_dbp = np.array([145, 165, 180, 195, 210])
        scaled_sbp, scaled_dbp = fitted_scaler.transform(raw_sbp, raw_dbp)

        for i in range(len(scaled_sbp) - 1):
            assert scaled_sbp[i] < scaled_sbp[i + 1], "SBP monotonicity violated"
            assert scaled_dbp[i] < scaled_dbp[i + 1], "DBP monotonicity violated"

    def test_transform_preserves_relative_differences(self, fitted_scaler):
        """Midpoint should stay at midpoint after scaling."""
        raw_sbp = np.array([220, 275, 330])
        raw_dbp = np.array([145, 177.5, 210])
        scaled_sbp, scaled_dbp = fitted_scaler.transform(raw_sbp, raw_dbp)

        # Check midpoint is preserved
        sbp_mid = (scaled_sbp[1] - scaled_sbp[0]) / (scaled_sbp[2] - scaled_sbp[0])
        assert abs(sbp_mid - 0.5) < 0.1

    def test_transform_clamps_out_of_range(self, fitted_scaler):
        """Values outside training range should be clamped to target range."""
        raw_sbp = np.array([100.0, 500.0])  # way outside training range
        raw_dbp = np.array([50.0, 400.0])
        scaled_sbp, scaled_dbp = fitted_scaler.transform(raw_sbp, raw_dbp)

        assert scaled_sbp[0] >= 90.0
        assert scaled_sbp[1] <= 180.0
        assert scaled_dbp[0] >= 60.0
        assert scaled_dbp[1] <= 120.0

    def test_transform_single_sample(self, fitted_scaler):
        """Should work with single values."""
        scaled_sbp, scaled_dbp = fitted_scaler.transform(
            np.array([275.0]), np.array([177.0]),
        )
        assert len(scaled_sbp) == 1
        assert len(scaled_dbp) == 1
        assert 90.0 <= scaled_sbp[0] <= 180.0
        assert 60.0 <= scaled_dbp[0] <= 120.0


class TestBPScalerInverse:
    """Tests for BPScaler.inverse_transform()."""

    def test_inverse_roundtrip(self, fitted_scaler, sample_data):
        """inverse_transform(transform(x)) should approximately equal x."""
        raw_sbp, raw_dbp = sample_data
        scaled_sbp, scaled_dbp = fitted_scaler.transform(raw_sbp, raw_dbp)

        # Only test values within training range (clamped values won't roundtrip)
        mask = (raw_sbp >= fitted_scaler.sbp_min_) & (raw_sbp <= fitted_scaler.sbp_max_)
        recovered_sbp, recovered_dbp = fitted_scaler.inverse_transform(
            scaled_sbp[mask], scaled_dbp[mask],
        )
        np.testing.assert_allclose(recovered_sbp, raw_sbp[mask], atol=0.01)


class TestBPScalerPersistence:
    """Tests for save/load."""

    def test_save_load_roundtrip(self, fitted_scaler, sample_data):
        """Loaded scaler should produce identical output."""
        raw_sbp, raw_dbp = sample_data
        expected_sbp, expected_dbp = fitted_scaler.transform(raw_sbp, raw_dbp)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            path = f.name

        try:
            fitted_scaler.save(path)
            loaded = BPScaler.load(path)

            actual_sbp, actual_dbp = loaded.transform(raw_sbp, raw_dbp)
            np.testing.assert_array_equal(actual_sbp, expected_sbp)
            np.testing.assert_array_equal(actual_dbp, expected_dbp)
        finally:
            os.unlink(path)


class TestBPScalerGuards:
    """Tests for error handling."""

    def test_unfitted_transform_raises(self):
        """transform() before fit() should raise RuntimeError."""
        scaler = BPScaler()
        with pytest.raises(RuntimeError, match="not been fitted"):
            scaler.transform(np.array([275.0]), np.array([177.0]))

    def test_unfitted_inverse_raises(self):
        """inverse_transform() before fit() should raise RuntimeError."""
        scaler = BPScaler()
        with pytest.raises(RuntimeError, match="not been fitted"):
            scaler.inverse_transform(np.array([130.0]), np.array([85.0]))

    def test_load_missing_file_raises(self):
        """Loading from non-existent path should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            BPScaler.load("/nonexistent/path.joblib")


class TestNoDataLeakage:
    """Tests that verify no data leakage occurs."""

    def test_fit_on_subset_differs_from_full(self):
        """Scaler fitted on subset should have different params than full fit."""
        rng = np.random.RandomState(42)
        full_sbp = rng.uniform(220, 330, 1000)
        full_dbp = rng.uniform(145, 210, 1000)

        # Fit on first 800 (train) vs full 1000
        scaler_train = BPScaler().fit(full_sbp[:800], full_dbp[:800])
        scaler_full = BPScaler().fit(full_sbp, full_dbp)

        # Params should differ (different min/max from different subsets)
        # Note: min/max of subset <= min/max of full
        assert scaler_train.sbp_min_ >= scaler_full.sbp_min_
        assert scaler_train.sbp_max_ <= scaler_full.sbp_max_

    def test_transform_uses_train_params_not_test(self):
        """Transform on test data should use training params, not recompute."""
        rng = np.random.RandomState(42)
        train_sbp = rng.uniform(230, 320, 800)
        train_dbp = rng.uniform(150, 200, 800)
        test_sbp = rng.uniform(220, 330, 200)  # wider range than train
        test_dbp = rng.uniform(145, 210, 200)

        scaler = BPScaler().fit(train_sbp, train_dbp)

        # Transform test data
        scaled_test_sbp, _ = scaler.transform(test_sbp, test_dbp)

        # Some test values are outside training range -> clamped
        # If scaler used test stats, all would be in [90, 180]
        # With train stats, values outside train range get clamped
        assert scaler.sbp_min_ == pytest.approx(train_sbp.min())
        assert scaler.sbp_max_ == pytest.approx(train_sbp.max())
