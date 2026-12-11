"""
src/features/preprocess.py
==========================
Full preprocessing pipeline for the hourly weather dataset.

Pipeline steps
--------------
1. Load raw CSV (DatetimeIndex expected).
2. Time-based interpolation for any missing values.
3. Add cyclical encodings: (sin/cos) of hour-of-day and day-of-year.
4. Chronological 70 / 15 / 15 split (no shuffling).
5. Fit MinMaxScaler on the training split only → saved to models/scaler.pkl.
6. Build overlapping sliding-window sequences:
       X shape: (N, input_steps,  n_features)
       y shape: (N, output_steps, n_target_cols)   [temperature_2m only by default]

Usage (module)
--------------
    from src.features.preprocess import run_pipeline
    X_tr, y_tr, X_va, y_va, X_te, y_te = run_pipeline()

Usage (CLI)
-----------
    python -m src.features.preprocess
    python -m src.features.preprocess --input data/raw/weather_hourly.csv \\
        --input-steps 72 --output-steps 24 \\
        --scaler-path models/scaler.pkl
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("preprocess")

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_INPUT_CSV = Path("data/raw/weather_hourly.csv")
DEFAULT_SCALER_PATH = Path("models/scaler.pkl")
DEFAULT_INPUT_STEPS = 72    # hours of history → model input
DEFAULT_OUTPUT_STEPS = 24   # hours ahead    → model target
DEFAULT_TARGET_COLS: list[str] = ["temperature_2m"]

FEATURE_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "precipitation",
    "cloud_cover",
]

SPLIT_RATIOS = (0.70, 0.15, 0.15)   # train / val / test


# ---------------------------------------------------------------------------
# Step 1 — Load
# ---------------------------------------------------------------------------

def load_raw(path: Path | str = DEFAULT_INPUT_CSV) -> pd.DataFrame:
    """Load the raw CSV produced by fetch_data.py.

    Returns
    -------
    pd.DataFrame
        DatetimeIndex, columns = FEATURE_COLS, sorted ascending.
    """
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    df = df[FEATURE_COLS].sort_index()
    log.info("Loaded %d rows from %s", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Step 2 — Missing-value handling
# ---------------------------------------------------------------------------

def interpolate_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps with time-based linear interpolation, then ffill/bfill edges.

    Parameters
    ----------
    df : pd.DataFrame with DatetimeIndex

    Returns
    -------
    pd.DataFrame, same shape, no NaNs.
    """
    before = df.isnull().sum().sum()
    if before:
        log.warning("Missing values before interpolation: %d cells", before)

    df = df.interpolate(method="time", limit_direction="both")
    # Catch any remaining edge NaNs
    df = df.ffill().bfill()

    after = df.isnull().sum().sum()
    if after:
        raise RuntimeError(f"Interpolation left {after} NaN cells — check data gaps.")
    if before:
        log.info("Interpolated %d missing cells — none remaining.", before)
    else:
        log.info("No missing values found.")
    return df


# ---------------------------------------------------------------------------
# Step 3 — Cyclical features
# ---------------------------------------------------------------------------

def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append sin/cos encodings of hour-of-day and day-of-year.

    New columns
    -----------
    hour_sin, hour_cos          period = 24 h
    doy_sin,  doy_cos           period = 365.25 days
    """
    idx = df.index

    hour = idx.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    doy = idx.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    log.info("Added cyclical features: hour_sin/cos, doy_sin/cos → %d columns total", len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Step 4 — Chronological split
# ---------------------------------------------------------------------------

def chronological_split(
    df: pd.DataFrame,
    ratios: tuple[float, float, float] = SPLIT_RATIOS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split df into (train, val, test) chronologically — no shuffling.

    Parameters
    ----------
    df     : Full DataFrame, sorted by time.
    ratios : (train_frac, val_frac, test_frac) summing to 1.

    Returns
    -------
    train_df, val_df, test_df  — non-overlapping, covering df entirely.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios)}")

    n = len(df)
    n_train = int(n * ratios[0])
    n_val   = int(n * ratios[1])

    train = df.iloc[:n_train]
    val   = df.iloc[n_train : n_train + n_val]
    test  = df.iloc[n_train + n_val :]

    log.info(
        "Split: train=%d (%.1f%%)  val=%d (%.1f%%)  test=%d (%.1f%%)",
        len(train), 100 * len(train) / n,
        len(val),   100 * len(val)   / n,
        len(test),  100 * len(test)  / n,
    )
    log.info("  train: %s → %s", train.index[0], train.index[-1])
    log.info("  val  : %s → %s", val.index[0],   val.index[-1])
    log.info("  test : %s → %s", test.index[0],  test.index[-1])

    return train, val, test


# ---------------------------------------------------------------------------
# Step 5 — Scaling
# ---------------------------------------------------------------------------

def fit_and_save_scaler(
    train_df: pd.DataFrame,
    scaler_path: Path | str = DEFAULT_SCALER_PATH,
) -> MinMaxScaler:
    """Fit MinMaxScaler on the training split ONLY and persist it.

    Parameters
    ----------
    train_df    : Training-split DataFrame (all feature + cyclical columns).
    scaler_path : Where to write models/scaler.pkl.

    Returns
    -------
    Fitted MinMaxScaler.
    """
    scaler = MinMaxScaler()
    scaler.fit(train_df.values)

    out = Path(scaler_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(scaler, f)

    log.info("Scaler fitted on %d training rows → saved to %s", len(train_df), out.resolve())
    return scaler


def apply_scaler(
    df: pd.DataFrame,
    scaler: MinMaxScaler,
) -> np.ndarray:
    """Transform a DataFrame using an already-fitted scaler.

    Returns
    -------
    np.ndarray of shape (len(df), n_features)
    """
    return scaler.transform(df.values)


def load_scaler(scaler_path: Path | str = DEFAULT_SCALER_PATH) -> MinMaxScaler:
    """Load a previously saved scaler from disk."""
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    log.info("Loaded scaler from %s", scaler_path)
    return scaler


# ---------------------------------------------------------------------------
# Step 6 — Sliding-window sequences
# ---------------------------------------------------------------------------

def build_sequences(
    data: np.ndarray,
    all_col_names: Sequence[str],
    target_cols: Sequence[str] = DEFAULT_TARGET_COLS,
    input_steps: int = DEFAULT_INPUT_STEPS,
    output_steps: int = DEFAULT_OUTPUT_STEPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Create overlapping sliding-window input/output pairs.

    For each valid window position i:
        X[i] = data[i : i+input_steps,  :]          all features
        y[i] = data[i+input_steps : i+input_steps+output_steps, target_indices]

    Parameters
    ----------
    data          : Scaled 2-D array, shape (T, n_features).
    all_col_names : Column names corresponding to axis-1 of *data*.
    target_cols   : Subset of column names to predict.
    input_steps   : Number of past time steps fed to the model  (default 72).
    output_steps  : Number of future time steps to predict      (default 24).

    Returns
    -------
    X : np.ndarray, shape (N, input_steps,  n_features)
        where N = T - input_steps - output_steps + 1
    y : np.ndarray, shape (N, output_steps, len(target_cols))

    Raises
    ------
    ValueError if data is too short to form even one window.
    """
    col_list = list(all_col_names)
    target_indices = [col_list.index(c) for c in target_cols]

    total_window = input_steps + output_steps
    n_windows = len(data) - total_window + 1

    if n_windows <= 0:
        raise ValueError(
            f"Data length {len(data)} is too short for "
            f"input_steps={input_steps} + output_steps={output_steps}."
        )

    X = np.stack([data[i : i + input_steps] for i in range(n_windows)])
    y = np.stack(
        [data[i + input_steps : i + input_steps + output_steps][:, target_indices]
         for i in range(n_windows)]
    )

    log.info(
        "Built sequences: X%s  y%s  (input=%dh, output=%dh, targets=%s)",
        X.shape, y.shape, input_steps, output_steps, list(target_cols),
    )
    return X, y


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    scaler_path: Path | str = DEFAULT_SCALER_PATH,
    input_steps: int = DEFAULT_INPUT_STEPS,
    output_steps: int = DEFAULT_OUTPUT_STEPS,
    target_cols: Sequence[str] = DEFAULT_TARGET_COLS,
    split_ratios: tuple[float, float, float] = SPLIT_RATIOS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execute the full preprocessing pipeline.

    Returns
    -------
    X_train : (N_train, input_steps,  n_features)
    y_train : (N_train, output_steps, n_targets)
    X_val   : (N_val,   input_steps,  n_features)
    y_val   : (N_val,   output_steps, n_targets)
    X_test  : (N_test,  input_steps,  n_features)
    y_test  : (N_test,  output_steps, n_targets)

    Side-effects
    ------------
    Writes models/scaler.pkl (or the path given by scaler_path).
    """
    # 1. Load
    df = load_raw(input_csv)

    # 2. Interpolate
    df = interpolate_missing(df)

    # 3. Cyclical features
    df = add_cyclical_features(df)

    all_cols = list(df.columns)   # feature + cyclical columns

    # 4. Split (on the DataFrame, before scaling)
    train_df, val_df, test_df = chronological_split(df, split_ratios)

    # 5. Fit scaler on train only; transform all three splits
    scaler = fit_and_save_scaler(train_df, scaler_path)
    train_arr = apply_scaler(train_df, scaler)
    val_arr   = apply_scaler(val_df,   scaler)
    test_arr  = apply_scaler(test_df,  scaler)

    # 6. Sliding-window sequences
    X_train, y_train = build_sequences(train_arr, all_cols, target_cols, input_steps, output_steps)
    X_val,   y_val   = build_sequences(val_arr,   all_cols, target_cols, input_steps, output_steps)
    X_test,  y_test  = build_sequences(test_arr,  all_cols, target_cols, input_steps, output_steps)

    return X_train, y_train, X_val, y_val, X_test, y_test


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preprocess",
        description="Run the full weather preprocessing pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input",        default=str(DEFAULT_INPUT_CSV),   metavar="PATH",
                   help="Path to raw weather CSV.")
    p.add_argument("--scaler-path",  default=str(DEFAULT_SCALER_PATH), metavar="PATH",
                   help="Where to save the fitted MinMaxScaler.")
    p.add_argument("--input-steps",  type=int, default=DEFAULT_INPUT_STEPS,
                   help="Sliding-window look-back length (hours).")
    p.add_argument("--output-steps", type=int, default=DEFAULT_OUTPUT_STEPS,
                   help="Forecast horizon (hours).")
    p.add_argument("--targets",      nargs="+", default=DEFAULT_TARGET_COLS,
                   metavar="COL", help="Target column(s) to predict.")
    p.add_argument("--log-level",    default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Logging verbosity.")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.getLogger().setLevel(args.log_level)
    log.setLevel(args.log_level)

    try:
        results = run_pipeline(
            input_csv=args.input,
            scaler_path=args.scaler_path,
            input_steps=args.input_steps,
            output_steps=args.output_steps,
            target_cols=args.targets,
        )
        X_train, y_train, X_val, y_val, X_test, y_test = results
        log.info("Pipeline complete.")
        log.info("  X_train %s  y_train %s", X_train.shape, y_train.shape)
        log.info("  X_val   %s  y_val   %s", X_val.shape,   y_val.shape)
        log.info("  X_test  %s  y_test  %s", X_test.shape,  y_test.shape)
    except Exception as exc:
        log.error("Fatal: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
