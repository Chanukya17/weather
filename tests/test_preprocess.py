"""
tests/test_preprocess.py
========================
Unit tests for src/features/preprocess.py.

Covers
------
- Interpolation removes all NaNs
- Cyclical feature values are in [-1, 1]
- Chronological split has correct sizes and NO temporal overlap
- Scaler is fitted on train only (val/test ranges can exceed [0,1])
- Sliding-window shapes are correct
- No data leakage between train/val/test windows
- Edge-case: data too short raises ValueError
"""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.preprocess import (
    add_cyclical_features,
    apply_scaler,
    build_sequences,
    chronological_split,
    fit_and_save_scaler,
    interpolate_missing,
    load_raw,
    run_pipeline,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(n_hours: int = 500, seed: int = 42) -> pd.DataFrame:
    """Return a synthetic hourly DataFrame with the expected columns."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n_hours, freq="h")
    return pd.DataFrame(
        {
            "temperature_2m":        rng.uniform(15, 35, n_hours),
            "relative_humidity_2m":  rng.integers(30, 100, n_hours).astype(float),
            "surface_pressure":      rng.uniform(900, 920, n_hours),
            "wind_speed_10m":        rng.uniform(0, 10, n_hours),
            "precipitation":         rng.uniform(0, 5,  n_hours),
            "cloud_cover":           rng.integers(0, 100, n_hours).astype(float),
        },
        index=idx,
    )


@pytest.fixture()
def clean_df() -> pd.DataFrame:
    return _make_df(500)


@pytest.fixture()
def df_with_nans() -> pd.DataFrame:
    df = _make_df(500)
    # Inject isolated NaNs (should be easy to interpolate)
    df.iloc[10, 0] = np.nan
    df.iloc[100, 2] = np.nan
    df.iloc[200, 4] = np.nan
    return df


@pytest.fixture()
def df_with_cyclical(clean_df) -> pd.DataFrame:
    return add_cyclical_features(clean_df.copy())


# ---------------------------------------------------------------------------
# 1. Interpolation
# ---------------------------------------------------------------------------

class TestInterpolateMissing:
    def test_no_nans_after_interpolation(self, df_with_nans):
        result = interpolate_missing(df_with_nans)
        assert result.isnull().sum().sum() == 0

    def test_shape_preserved(self, df_with_nans):
        result = interpolate_missing(df_with_nans)
        assert result.shape == df_with_nans.shape

    def test_clean_df_unchanged_shape(self, clean_df):
        result = interpolate_missing(clean_df.copy())
        assert result.shape == clean_df.shape
        assert result.isnull().sum().sum() == 0


# ---------------------------------------------------------------------------
# 2. Cyclical features
# ---------------------------------------------------------------------------

class TestCyclicalFeatures:
    def test_four_new_columns_added(self, clean_df):
        result = add_cyclical_features(clean_df.copy())
        for col in ("hour_sin", "hour_cos", "doy_sin", "doy_cos"):
            assert col in result.columns, f"Missing cyclical column: {col}"

    def test_values_in_valid_range(self, df_with_cyclical):
        for col in ("hour_sin", "hour_cos", "doy_sin", "doy_cos"):
            vals = df_with_cyclical[col]
            assert vals.between(-1.0, 1.0).all(), (
                f"{col} has values outside [-1, 1]: min={vals.min():.4f} max={vals.max():.4f}"
            )

    def test_hour_periodicity(self, df_with_cyclical):
        """sin(hour=0) == sin(hour=24) modulo floating-point."""
        # hour 0 → sin=0; for a 24-h period, sin(2π·0/24)=0
        midnight_rows = df_with_cyclical[df_with_cyclical.index.hour == 0]
        assert np.allclose(midnight_rows["hour_sin"].values, 0.0, atol=1e-10)
        assert np.allclose(midnight_rows["hour_cos"].values, 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Chronological split
# ---------------------------------------------------------------------------

class TestChronologicalSplit:
    def test_sizes_sum_to_original(self, df_with_cyclical):
        tr, va, te = chronological_split(df_with_cyclical)
        assert len(tr) + len(va) + len(te) == len(df_with_cyclical)

    def test_approximate_ratios(self, df_with_cyclical):
        tr, va, te = chronological_split(df_with_cyclical, ratios=(0.70, 0.15, 0.15))
        n = len(df_with_cyclical)
        assert abs(len(tr) / n - 0.70) < 0.02
        assert abs(len(va) / n - 0.15) < 0.02
        assert abs(len(te) / n - 0.15) < 0.02

    def test_no_temporal_overlap(self, df_with_cyclical):
        """The last timestamp of train < first of val < first of test."""
        tr, va, te = chronological_split(df_with_cyclical)
        assert tr.index[-1] < va.index[0], "Train/val overlap detected"
        assert va.index[-1] < te.index[0], "Val/test overlap detected"

    def test_chronological_order_preserved(self, df_with_cyclical):
        tr, va, te = chronological_split(df_with_cyclical)
        for split_name, split in [("train", tr), ("val", va), ("test", te)]:
            assert split.index.is_monotonic_increasing, (
                f"{split_name} split is not monotonically increasing"
            )

    def test_bad_ratios_raise(self, df_with_cyclical):
        with pytest.raises(ValueError):
            chronological_split(df_with_cyclical, ratios=(0.5, 0.3, 0.3))


# ---------------------------------------------------------------------------
# 4. Scaler — fit on train only
# ---------------------------------------------------------------------------

class TestScaler:
    def _splits_and_scaler(self, df):
        df = add_cyclical_features(df.copy())
        tr, va, te = chronological_split(df)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            scaler_path = Path(f.name)
        scaler = fit_and_save_scaler(tr, scaler_path)
        return scaler, tr, va, te, scaler_path

    def test_train_scaled_in_01(self, clean_df):
        scaler, tr, va, te, _ = self._splits_and_scaler(clean_df)
        train_scaled = apply_scaler(tr, scaler)
        assert train_scaled.min() >= -1e-9, "Train min below 0"
        assert train_scaled.max() <= 1 + 1e-9, "Train max above 1"

    def test_scaler_persisted(self, clean_df):
        scaler, tr, va, te, path = self._splits_and_scaler(clean_df)
        assert path.exists(), "Scaler pkl file not created"
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        # Same data_min_ after round-trip
        np.testing.assert_array_almost_equal(scaler.data_min_, loaded.data_min_)

    def test_scaler_not_fitted_on_val(self, clean_df):
        """Val/test may contain values outside [0,1] — that is expected and correct."""
        rng = np.random.default_rng(0)
        # Give val a column that's always higher than train by injecting a spike
        df = clean_df.copy()
        # Raise the last 30% of rows far above the first 70%
        cutoff = int(len(df) * 0.70)
        df.iloc[cutoff:, 0] += 1000.0  # temperature spike outside train range

        df = add_cyclical_features(df)
        tr, va, te = chronological_split(df)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = Path(f.name)
        scaler = fit_and_save_scaler(tr, path)
        val_scaled = apply_scaler(va, scaler)
        # The spiked column will exceed 1.0 — confirming scaler was NOT refitted on val
        assert val_scaled[:, 0].max() > 1.0, (
            "Val column should exceed 1.0 when val values are out of train range"
        )


# ---------------------------------------------------------------------------
# 5. Sliding-window shapes
# ---------------------------------------------------------------------------

class TestBuildSequences:
    def _make_arr(self, n=300, n_feat=10):
        return np.random.default_rng(7).random((n, n_feat))

    def _col_names(self, n_feat=10):
        base = [
            "temperature_2m", "relative_humidity_2m", "surface_pressure",
            "wind_speed_10m", "precipitation", "cloud_cover",
        ]
        extra = [f"extra_{i}" for i in range(n_feat - len(base))]
        return base + extra

    def test_X_shape(self):
        arr = self._make_arr(300, 10)
        X, y = build_sequences(arr, self._col_names(10), ["temperature_2m"], 72, 24)
        expected_N = 300 - 72 - 24 + 1
        assert X.shape == (expected_N, 72, 10), f"X shape mismatch: {X.shape}"

    def test_y_shape_single_target(self):
        arr = self._make_arr(300, 10)
        X, y = build_sequences(arr, self._col_names(10), ["temperature_2m"], 72, 24)
        expected_N = 300 - 72 - 24 + 1
        assert y.shape == (expected_N, 24, 1), f"y shape mismatch: {y.shape}"

    def test_y_shape_multi_target(self):
        arr = self._make_arr(300, 10)
        targets = ["temperature_2m", "precipitation"]
        X, y = build_sequences(arr, self._col_names(10), targets, 72, 24)
        expected_N = 300 - 72 - 24 + 1
        assert y.shape == (expected_N, 24, 2), f"y shape mismatch: {y.shape}"

    def test_configurable_window_sizes(self):
        arr = self._make_arr(500, 10)
        X, y = build_sequences(arr, self._col_names(10), ["temperature_2m"], 48, 12)
        expected_N = 500 - 48 - 12 + 1
        assert X.shape[0] == expected_N
        assert X.shape[1] == 48
        assert y.shape[1] == 12

    def test_too_short_raises(self):
        arr = self._make_arr(50, 10)
        with pytest.raises(ValueError, match="too short"):
            build_sequences(arr, self._col_names(10), ["temperature_2m"], 72, 24)


# ---------------------------------------------------------------------------
# 6. No data leakage between splits
# ---------------------------------------------------------------------------

class TestNoDataLeakage:
    """
    Verify that the last X-window of train and the first X-window of val
    do NOT share any rows of the underlying scaled data.

    Strategy: use an integer sequence as the data values so we can track
    exactly which rows ended up in which window.
    """

    def test_train_val_windows_do_not_overlap(self):
        input_steps  = 10
        output_steps = 5
        total_window = input_steps + output_steps
        n            = 100
        n_feat       = 6

        # Use unique integer row ids as data so we can track origin
        data = np.tile(np.arange(n).reshape(-1, 1), (1, n_feat)).astype(float)
        col_names = [
            "temperature_2m", "relative_humidity_2m", "surface_pressure",
            "wind_speed_10m", "precipitation", "cloud_cover",
        ]

        # Manual 70/15/15 split on raw arrays
        n_train = int(n * 0.70)
        n_val   = int(n * 0.15)
        train_arr = data[:n_train]
        val_arr   = data[n_train : n_train + n_val]

        X_tr, y_tr = build_sequences(train_arr, col_names, ["temperature_2m"],
                                     input_steps, output_steps)
        X_va, y_va = build_sequences(val_arr,   col_names, ["temperature_2m"],
                                     input_steps, output_steps)

        # The row-id of the last train window's last input step
        last_train_row_id = int(X_tr[-1, -1, 0])
        # The row-id of the first val window's first step
        first_val_row_id  = int(X_va[0, 0, 0])

        # They should NOT overlap: first val window must start at n_train
        assert first_val_row_id == n_train, (
            f"Val windows start at row {first_val_row_id}, expected {n_train}"
        )
        assert last_train_row_id < n_train, (
            "Last train window row bleeds into val territory"
        )

    def test_val_test_windows_do_not_overlap(self):
        input_steps  = 10
        output_steps = 5
        n            = 100
        n_feat       = 6

        data = np.tile(np.arange(n).reshape(-1, 1), (1, n_feat)).astype(float)
        col_names = [
            "temperature_2m", "relative_humidity_2m", "surface_pressure",
            "wind_speed_10m", "precipitation", "cloud_cover",
        ]

        n_train = int(n * 0.70)
        n_val   = int(n * 0.15)
        val_arr  = data[n_train : n_train + n_val]
        test_arr = data[n_train + n_val :]

        X_va, _ = build_sequences(val_arr,  col_names, ["temperature_2m"], input_steps, output_steps)
        X_te, _ = build_sequences(test_arr, col_names, ["temperature_2m"], input_steps, output_steps)

        last_val_row_id   = int(X_va[-1, -1, 0])
        first_test_row_id = int(X_te[0, 0, 0])

        assert first_test_row_id == n_train + n_val, (
            f"Test windows start at row {first_test_row_id}, expected {n_train + n_val}"
        )
        assert last_val_row_id < n_train + n_val, (
            "Last val window row bleeds into test territory"
        )


# ---------------------------------------------------------------------------
# 7. End-to-end pipeline smoke test (uses real CSV if present)
# ---------------------------------------------------------------------------

class TestRunPipeline:
    def test_pipeline_with_synthetic_data(self, tmp_path):
        """Write a synthetic CSV, run the full pipeline, check shapes."""
        df = _make_df(n_hours=500)
        csv_path = tmp_path / "weather_hourly.csv"
        df.to_csv(csv_path, index_label="timestamp")

        scaler_path = tmp_path / "scaler.pkl"

        X_tr, y_tr, X_va, y_va, X_te, y_te = run_pipeline(
            input_csv=csv_path,
            scaler_path=scaler_path,
            input_steps=24,
            output_steps=6,
            target_cols=["temperature_2m"],
            split_ratios=(0.70, 0.15, 0.15),
        )

        n_features = 10  # 6 raw + 4 cyclical

        # --- shape checks ---
        assert X_tr.ndim == 3 and X_tr.shape[1] == 24 and X_tr.shape[2] == n_features
        assert y_tr.ndim == 3 and y_tr.shape[1] == 6  and y_tr.shape[2] == 1
        assert X_va.shape[1:] == X_tr.shape[1:]
        assert X_te.shape[1:] == X_tr.shape[1:]

        # --- scaler persisted ---
        assert scaler_path.exists()

        # --- no NaNs in outputs ---
        for arr in (X_tr, y_tr, X_va, y_va, X_te, y_te):
            assert not np.isnan(arr).any(), "NaN found in pipeline output"
