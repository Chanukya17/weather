"""
src/evaluate.py
===============
Evaluates the trained LSTM on the held-out test set, compares against two
baselines, plots forecasts for random windows, and writes structured reports.

Outputs
-------
  reports/metrics.json          — full metrics table (JSON)
  reports/evaluation.md         — markdown summary
  reports/forecast_windows.png  — 5 predicted-vs-actual plots

Usage
-----
    python -m src.evaluate
    python -m src.evaluate --config config.yaml --windows 5
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("evaluate")

# Horizons (0-indexed hour offsets) at which to report per-horizon metrics
HORIZON_HOURS = [1, 6, 12, 24]

TARGET_UNITS = {
    "temperature_2m":        "°C",
    "relative_humidity_2m":  "%",
    "wind_speed_10m":        "m/s",
}

# Column order in the scaler (from preprocess.py)
SCALER_COLS = [
    "temperature_2m",        # 0
    "relative_humidity_2m",  # 1
    "surface_pressure",      # 2
    "wind_speed_10m",        # 3
    "precipitation",         # 4
    "cloud_cover",           # 5
    "hour_sin",              # 6
    "hour_cos",              # 7
    "doy_sin",               # 8
    "doy_cos",               # 9
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    log.info("Loaded config from %s", path.resolve())
    return cfg


def load_scaler(path: str | Path) -> Any:
    with open(path, "rb") as f:
        sc = pickle.load(f)
    log.info("Loaded scaler from %s", path)
    return sc


def inverse_transform_targets(
    scaled: np.ndarray,       # shape (N, output_steps, n_targets)
    scaler,
    target_cols: list[str],
) -> np.ndarray:
    """Inverse-transform only the target columns from a scaled array.

    The scaler was fitted on all 10 features.  We embed the target values
    into a full-width zero matrix, inverse-transform, then extract columns.

    Returns
    -------
    np.ndarray of shape (N, output_steps, n_targets) in original units.
    """
    N, T, n_tgt = scaled.shape
    n_feat = scaler.n_features_in_
    target_indices = [SCALER_COLS.index(c) for c in target_cols]

    flat = scaled.reshape(-1, n_tgt)              # (N*T, n_tgt)
    buf  = np.zeros((flat.shape[0], n_feat))
    for out_i, feat_i in enumerate(target_indices):
        buf[:, feat_i] = flat[:, out_i]

    inv = scaler.inverse_transform(buf)
    result = np.stack([inv[:, i] for i in target_indices], axis=-1)
    return result.reshape(N, T, n_tgt)


def inverse_transform_X_targets(
    X: np.ndarray,            # shape (N, input_steps, n_features)
    scaler,
    target_cols: list[str],
) -> np.ndarray:
    """Extract and inverse-transform target columns from X windows."""
    N, T, n_feat = X.shape
    target_indices = [SCALER_COLS.index(c) for c in target_cols]
    flat = X.reshape(-1, n_feat)
    inv  = scaler.inverse_transform(flat)
    result = inv[:, target_indices].reshape(N, T, len(target_cols))
    return result


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,   # (N, output_steps, n_targets)
    y_pred: np.ndarray,
    target_cols: list[str],
    label: str = "lstm",
    horizon_hours: list[int] = HORIZON_HOURS,
) -> dict:
    """Compute MAE, RMSE, R² for overall and per-horizon slices."""
    N, T, n_tgt = y_true.shape
    result: dict = {"label": label, "overall": {}, "per_horizon": {}}

    for ti, col in enumerate(target_cols):
        yt = y_true[:, :, ti]        # (N, T)
        yp = y_pred[:, :, ti]

        mae  = float(mean_absolute_error(yt.flatten(), yp.flatten()))
        rmse = float(np.sqrt(mean_squared_error(yt.flatten(), yp.flatten())))
        r2   = float(r2_score(yt.flatten(), yp.flatten()))

        result["overall"][col] = {"mae": mae, "rmse": rmse, "r2": r2}

        result["per_horizon"][col] = {}
        for h in horizon_hours:
            if h > T:
                continue
            hi = h - 1   # 0-indexed
            m = {
                "mae":  float(mean_absolute_error(yt[:, hi], yp[:, hi])),
                "rmse": float(np.sqrt(mean_squared_error(yt[:, hi], yp[:, hi]))),
                "r2":   float(r2_score(yt[:, hi], yp[:, hi])),
            }
            result["per_horizon"][col][f"{h}h"] = m

    return result


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def persistence_forecast(
    X: np.ndarray,            # (N, input_steps, n_features) — scaled
    output_steps: int,
    scaler,
    target_cols: list[str],
) -> np.ndarray:
    """Last observed value for each target repeated for all forecast hours.

    Returns np.ndarray shape (N, output_steps, n_targets) in REAL units.
    """
    target_indices = [SCALER_COLS.index(c) for c in target_cols]
    n_feat = scaler.n_features_in_

    last_step = X[:, -1, :]                        # (N, n_features)
    inv_last  = scaler.inverse_transform(last_step) # (N, n_features)
    last_vals = inv_last[:, target_indices]          # (N, n_targets)

    # Broadcast across time axis
    return np.stack([last_vals] * output_steps, axis=1)   # (N, T, n_tgt)


def seasonal_naive_forecast(
    X: np.ndarray,            # (N, input_steps, n_features) — scaled
    output_steps: int,
    scaler,
    target_cols: list[str],
) -> np.ndarray:
    """Same hour yesterday: use the values 24 h before each forecast step.

    For forecast step h (0-indexed), the reference is X[:, -(24 - h), :].
    If input_steps < 24 we fall back to persistence.

    Returns np.ndarray shape (N, output_steps, n_targets) in REAL units.
    """
    input_steps   = X.shape[1]
    target_indices = [SCALER_COLS.index(c) for c in target_cols]
    n_feat         = scaler.n_features_in_

    if input_steps < 24:
        log.warning("input_steps=%d < 24; falling back to persistence for seasonal-naive.", input_steps)
        return persistence_forecast(X, output_steps, scaler, target_cols)

    preds = []
    for h in range(output_steps):
        ref_idx = input_steps - 24 + h    # index into input window
        ref_idx = max(0, min(ref_idx, input_steps - 1))
        ref_scaled = X[:, ref_idx, :]      # (N, n_features)
        inv_ref    = scaler.inverse_transform(ref_scaled)
        preds.append(inv_ref[:, target_indices])  # (N, n_targets)

    return np.stack(preds, axis=1)   # (N, output_steps, n_targets)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_forecast_windows(
    X_true_real: np.ndarray,     # (N, input_steps, n_targets) real units
    y_true_real: np.ndarray,     # (N, output_steps, n_targets)
    y_pred_real: np.ndarray,     # (N, output_steps, n_targets)
    y_persist:   np.ndarray,     # (N, output_steps, n_targets)
    y_seasonal:  np.ndarray,     # (N, output_steps, n_targets)
    target_cols: list[str],
    n_windows: int,
    out_path: Path,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    N   = y_true_real.shape[0]
    idx = sorted(rng.choice(N, size=min(n_windows, N), replace=False))

    n_tgt = len(target_cols)
    fig, axes = plt.subplots(
        n_windows, n_tgt,
        figsize=(6 * n_tgt, 3.5 * n_windows),
        squeeze=False,
    )
    fig.suptitle("Forecast Windows: LSTM vs Baselines", fontsize=14, y=1.01)

    for row, wi in enumerate(idx):
        for col, (tgt, unit) in enumerate(
            zip(target_cols, [TARGET_UNITS.get(t, "") for t in target_cols])
        ):
            ax = axes[row][col]
            inp = X_true_real[wi, :, col]
            inp_x = np.arange(-len(inp), 0)

            ax.plot(inp_x, inp, color="grey", lw=1, alpha=0.6, label="History")

            fore_x = np.arange(y_true_real.shape[1])
            ax.plot(fore_x, y_true_real[wi, :, col], color="black", lw=1.8, label="Actual")
            ax.plot(fore_x, y_pred_real[wi, :, col], color="tab:blue",  lw=1.5, ls="-",  label="LSTM")
            ax.plot(fore_x, y_persist [wi, :, col], color="tab:orange", lw=1.2, ls="--", label="Persistence")
            ax.plot(fore_x, y_seasonal [wi, :, col], color="tab:green", lw=1.2, ls=":",  label="Seasonal-naive")

            ax.axvline(0, color="red", lw=0.8, ls=":")
            ax.set_title(f"Window {wi} — {tgt} ({unit})", fontsize=9)
            ax.set_xlabel("Hour offset", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"Window {row+1}", fontsize=8)
            if row == 0 and col == n_tgt - 1:
                ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    log.info("Forecast window plot saved → %s", out_path.resolve())


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def save_metrics_json(all_metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    log.info("Metrics JSON saved → %s", path.resolve())


def _metric_row(m: dict) -> str:
    return f"{m['mae']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f}"


def save_evaluation_md(
    all_metrics: dict,
    target_cols: list[str],
    horizon_hours: list[int],
    path: Path,
    beat_baselines: dict[str, bool],
) -> None:
    lines = [
        "# Model Evaluation Report — Weather LSTM\n",
        f"Generated automatically by `src/evaluate.py`.\n",
        "",
        "## Overall Metrics (all 24 forecast hours)\n",
        "| Target | Model | MAE | RMSE | R² |",
        "|--------|-------|-----|------|----|",
    ]

    models = list(all_metrics.keys())
    for col in target_cols:
        unit = TARGET_UNITS.get(col, "")
        for model in models:
            om = all_metrics[model]["overall"].get(col, {})
            lines.append(
                f"| {col} ({unit}) | {model} | "
                f"{om.get('mae',0):.4f} | {om.get('rmse',0):.4f} | {om.get('r2',0):.4f} |"
            )
        lines.append("|---|---|---|---|---|")

    lines += ["", "## Per-Horizon Metrics\n"]
    for col in target_cols:
        unit = TARGET_UNITS.get(col, "")
        lines += [
            f"### {col} ({unit})\n",
            "| Horizon | Model | MAE | RMSE | R² |",
            "|---------|-------|-----|------|----|",
        ]
        for h in horizon_hours:
            key = f"{h}h"
            for model in models:
                ph = all_metrics[model]["per_horizon"].get(col, {}).get(key, {})
                lines.append(
                    f"| {key} | {model} | "
                    f"{ph.get('mae',0):.4f} | {ph.get('rmse',0):.4f} | {ph.get('r2',0):.4f} |"
                )
            lines.append("|---|---|---|---|---|")
        lines.append("")

    # Baseline comparison verdict
    lines += ["## Baseline Comparison\n"]
    for col in target_cols:
        lstm_mae   = all_metrics["LSTM"]["overall"][col]["mae"]
        pers_mae   = all_metrics["Persistence"]["overall"][col]["mae"]
        seas_mae   = all_metrics["Seasonal-naive"]["overall"][col]["mae"]
        beats_pers = lstm_mae < pers_mae
        beats_seas = lstm_mae < seas_mae
        icon_p = "✅" if beats_pers else "❌"
        icon_s = "✅" if beats_seas else "❌"
        lines.append(
            f"- **{col}**: LSTM MAE={lstm_mae:.4f} | "
            f"Persistence={pers_mae:.4f} {icon_p} | "
            f"Seasonal-naive={seas_mae:.4f} {icon_s}"
        )

    lines += [""]
    any_loss = any(not v for v in beat_baselines.values())
    if any_loss:
        lines += [
            "## ⚠️ Improvement Suggestions\n",
            "The LSTM does not beat at least one baseline on some targets. "
            "Recommended next steps:\n",
            "1. **Bidirectional LSTM** — replace `LSTM` layers with `Bidirectional(LSTM(...))` "
            "for richer temporal context.",
            "2. **GRU variant** — GRUs often converge faster with fewer parameters; "
            "try `GRU(128) → GRU(64)` as a drop-in replacement.",
            "3. **Wider look-back** — increase `input_steps` from 72 → 168 h (1 week) "
            "to capture weekly seasonality.",
            "4. **Additional features** — dew-point temperature, solar radiation, "
            "CAPE (convective available potential energy) from Open-Meteo.",
            "5. **Attention mechanism** — add a temporal attention layer between the "
            "last LSTM and the Dense head.",
            "6. **Multi-step target scaling** — use separate scalers per target to "
            "prevent dominant variables from biasing the shared Huber loss.",
        ]
    else:
        lines += [
            "## ✅ LSTM Beats Both Baselines\n",
            "The model outperforms both Persistence and Seasonal-naive on all targets. "
            "Consider fine-tuning further or deploying as-is.",
        ]

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log.info("Evaluation markdown saved → %s", path.resolve())


# ---------------------------------------------------------------------------
# Main evaluation orchestrator
# ---------------------------------------------------------------------------

def evaluate(
    cfg: dict[str, Any],
    n_windows: int = 5,
) -> dict:
    """Full evaluation pipeline. Returns the all_metrics dict."""

    # 1. Re-run preprocessing to get test arrays
    from src.features.preprocess import run_pipeline

    pre  = cfg["preprocessing"]
    data = cfg["data"]

    input_steps  = int(pre["input_steps"])
    output_steps = int(pre["output_steps"])
    target_cols  = list(data["target_cols"])

    log.info("Rebuilding test split via preprocessing pipeline …")
    X_tr, y_tr, X_va, y_va, X_te, y_te = run_pipeline(
        input_csv    = data["raw_csv"],
        scaler_path  = data["scaler_path"],
        input_steps  = input_steps,
        output_steps = output_steps,
        target_cols  = target_cols,
        split_ratios = tuple(data["split_ratios"]),
    )
    log.info("Test set: X_te%s  y_te%s", X_te.shape, y_te.shape)

    # 2. Load model and scaler
    import keras
    model_path = cfg["outputs"]["model_path"]
    log.info("Loading model from %s …", model_path)
    model = keras.models.load_model(
        model_path,
        compile=False,  # re-compile not needed for inference
    )

    scaler = load_scaler(data["scaler_path"])

    # 3. Predict
    log.info("Running inference on %d test windows …", len(X_te))
    y_pred_scaled = model.predict(X_te, batch_size=512, verbose=0)
    # y_pred_scaled: (N, output_steps, n_targets)

    # 4. Inverse-transform predictions and actuals
    y_pred_real = inverse_transform_targets(y_pred_scaled, scaler, target_cols)
    y_true_real = inverse_transform_targets(y_te,          scaler, target_cols)
    X_true_real = inverse_transform_X_targets(X_te,        scaler, target_cols)

    log.info("Inverse-transformed → real units.")

    # 5. Baselines
    y_persist  = persistence_forecast(X_te, output_steps, scaler, target_cols)
    y_seasonal = seasonal_naive_forecast(X_te, output_steps, scaler, target_cols)

    # 6. Compute metrics for all three
    lstm_metrics    = compute_metrics(y_true_real, y_pred_real, target_cols, label="LSTM")
    persist_metrics = compute_metrics(y_true_real, y_persist,   target_cols, label="Persistence")
    seasonal_metrics= compute_metrics(y_true_real, y_seasonal,  target_cols, label="Seasonal-naive")

    all_metrics = {
        "LSTM":            lstm_metrics,
        "Persistence":     persist_metrics,
        "Seasonal-naive":  seasonal_metrics,
    }

    # Log per-target summary
    for col in target_cols:
        unit = TARGET_UNITS.get(col, "")
        log.info("── %s (%s) ──", col, unit)
        for model_name, m in all_metrics.items():
            om = m["overall"][col]
            log.info("  %-20s MAE=%.4f  RMSE=%.4f  R²=%.4f",
                     model_name, om["mae"], om["rmse"], om["r2"])

    # 7. Determine if LSTM beats both baselines (by MAE)
    beat_baselines: dict[str, bool] = {}
    for col in target_cols:
        lstm_mae  = lstm_metrics["overall"][col]["mae"]
        pers_mae  = persist_metrics["overall"][col]["mae"]
        seas_mae  = seasonal_metrics["overall"][col]["mae"]
        beat_baselines[col] = (lstm_mae < pers_mae) and (lstm_mae < seas_mae)

    all_beats = all(beat_baselines.values())
    if all_beats:
        log.info("✅ LSTM beats both baselines on all targets.")
    else:
        log.warning("⚠️  LSTM does not beat baselines on: %s",
                    [k for k, v in beat_baselines.items() if not v])
        _log_improvement_suggestions()

    # 8. Plots
    plot_forecast_windows(
        X_true_real, y_true_real, y_pred_real, y_persist, y_seasonal,
        target_cols, n_windows,
        out_path=Path("reports/forecast_windows.png"),
        seed=cfg["training"]["seed"],
    )

    # 9. Save reports
    save_metrics_json(all_metrics, Path("reports/metrics.json"))
    save_evaluation_md(
        all_metrics, target_cols, HORIZON_HOURS,
        Path("reports/evaluation.md"),
        beat_baselines,
    )

    return all_metrics


def _log_improvement_suggestions() -> None:
    suggestions = [
        "1. Try Bidirectional LSTM: Bidirectional(LSTM(128)) for richer context.",
        "2. Try GRU layers: GRU(128) → GRU(64) — fewer params, often competitive.",
        "3. Increase look-back window to 168 h (1 week) to capture weekly patterns.",
        "4. Add more features: dew-point, solar radiation from Open-Meteo.",
        "5. Add a temporal attention layer between LSTM and Dense head.",
        "6. Use per-target scalers to balance the Huber loss across targets.",
    ]
    log.warning("Improvement suggestions:")
    for s in suggestions:
        log.warning("  %s", s)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evaluate",
        description="Evaluate the trained weather LSTM on the test set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config",    default="config.yaml", metavar="PATH",
                   help="YAML config file.")
    p.add_argument("--windows",   type=int, default=5,
                   help="Number of random forecast windows to plot.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args   = parser.parse_args(argv)

    logging.getLogger().setLevel(args.log_level)
    log.setLevel(args.log_level)

    try:
        cfg = load_config(args.config)
        evaluate(cfg, n_windows=args.windows)
    except Exception as exc:
        log.exception("Fatal: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
