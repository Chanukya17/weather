"""
src/train.py
============
End-to-end training script for the weather LSTM.

Reads all hyper-parameters from config.yaml (project root), runs the full
preprocessing pipeline, trains the model with EarlyStopping /
ReduceLROnPlateau / ModelCheckpoint callbacks, then saves:
  - models/lstm_best.keras        best checkpoint (by val_loss)
  - reports/training_curves.png   loss + MAE curves for all three splits
  - reports/training_history.csv  per-epoch metrics table

Usage
-----
    # From project root
    python -m src.train
    python -m src.train --config config.yaml
    python -m src.train --config config.yaml --epochs 50 --batch-size 128
    python -m src.train --dry-run          # 2-epoch smoke test, tiny subset
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Logging (before heavy imports so we can see any import-time messages)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Reproducibility — set seeds before importing TF/Keras
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    """Pin Python, NumPy and TensorFlow random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # TF import is deferred to keep startup fast when --help is used
    import tensorflow as tf
    tf.random.set_seed(seed)
    log.info("Random seeds set to %d", seed)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path.resolve()}")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    log.info("Loaded config from %s", path.resolve())
    return cfg


def _override(cfg: dict, key_path: str, value: Any) -> None:
    """Set a dotted key-path in a nested dict. e.g. 'training.epochs'."""
    keys = key_path.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


# ---------------------------------------------------------------------------
# Training-curve plot
# ---------------------------------------------------------------------------

def save_training_curves(history: "keras.callbacks.History",
                          out_path: Path) -> None:
    """Plot loss and MAE curves (train + val) and save to PNG."""
    import matplotlib
    matplotlib.use("Agg")           # non-interactive backend
    import matplotlib.pyplot as plt

    h = history.history
    epochs = range(1, len(h["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — Weather LSTM", fontsize=13)

    # --- Loss (Huber) ---
    ax = axes[0]
    ax.plot(epochs, h["loss"],     label="train loss",  lw=1.8)
    ax.plot(epochs, h["val_loss"], label="val loss",    lw=1.8, ls="--")
    # Mark best epoch (lowest val_loss)
    best_ep = int(np.argmin(h["val_loss"])) + 1
    ax.axvline(best_ep, color="red", lw=1, ls=":", label=f"best epoch={best_ep}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Huber Loss")
    ax.set_title("Loss"); ax.legend(); ax.grid(True, alpha=0.3)

    # --- MAE ---
    ax = axes[1]
    ax.plot(epochs, h["mae"],     label="train MAE",  lw=1.8)
    ax.plot(epochs, h["val_mae"], label="val MAE",    lw=1.8, ls="--")
    ax.axvline(best_ep, color="red", lw=1, ls=":")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MAE (scaled)")
    ax.set_title("Mean Absolute Error"); ax.legend(); ax.grid(True, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info("Training curves saved → %s", out_path.resolve())


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(cfg: dict[str, Any], dry_run: bool = False) -> None:
    """Full training pipeline driven by *cfg*."""

    # --- 0. Seeds ---
    seed = int(cfg["training"]["seed"])
    set_seeds(seed)

    # --- 1. Preprocessing ---
    from src.features.preprocess import run_pipeline

    pre = cfg["preprocessing"]
    data = cfg["data"]

    input_steps  = int(pre["input_steps"])
    output_steps = int(pre["output_steps"])
    target_cols  = list(data["target_cols"])
    n_targets    = len(target_cols)

    log.info("Running preprocessing pipeline …")
    X_tr, y_tr, X_va, y_va, X_te, y_te = run_pipeline(
        input_csv    = data["raw_csv"],
        scaler_path  = data["scaler_path"],
        input_steps  = input_steps,
        output_steps = output_steps,
        target_cols  = target_cols,
        split_ratios = tuple(data["split_ratios"]),
    )
    log.info("Shapes — X_train%s y_train%s", X_tr.shape, y_tr.shape)
    log.info("        — X_val%s   y_val%s",   X_va.shape, y_va.shape)
    log.info("        — X_test%s  y_test%s",  X_te.shape, y_te.shape)

    # Dry-run: use tiny slices (fast smoke test, ~2 epochs)
    if dry_run:
        N_dry = 512
        X_tr, y_tr = X_tr[:N_dry], y_tr[:N_dry]
        X_va, y_va = X_va[:128],   y_va[:128]
        cfg["training"]["epochs"] = 2
        cfg["training"]["batch_size"] = 64
        log.warning("DRY-RUN mode: using %d train / 128 val samples, 2 epochs", N_dry)

    # --- 2. Build model ---
    from src.model.lstm_model import build_model

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    model = build_model(
        input_shape   = (input_steps, X_tr.shape[2]),
        output_steps  = output_steps,
        n_targets     = n_targets,
        lstm_units    = list(m_cfg["lstm_units"]),
        dropout       = float(m_cfg["dropout"]),
        learning_rate = float(t_cfg["learning_rate"]),
        huber_delta   = float(m_cfg["huber_delta"]),
        bidirectional = bool(m_cfg.get("bidirectional", False)),
        use_gru       = bool(m_cfg.get("use_gru", False)),
    )
    model.summary(print_fn=log.info)

    # --- 3. Callbacks ---
    import keras

    ckpt_path = Path(cfg["outputs"]["model_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    hist_csv_path = Path(cfg["outputs"]["history_csv"])
    hist_csv_path.parent.mkdir(parents=True, exist_ok=True)

    es_cfg  = t_cfg["early_stopping"]
    rlr_cfg = t_cfg["reduce_lr"]
    ck_cfg  = t_cfg["checkpoint"]

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor              = es_cfg["monitor"],
            patience             = int(es_cfg["patience"]),
            min_delta            = float(es_cfg["min_delta"]),
            restore_best_weights = bool(es_cfg["restore_best_weights"]),
            verbose              = 1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor  = rlr_cfg["monitor"],
            factor   = float(rlr_cfg["factor"]),
            patience = int(rlr_cfg["patience"]),
            min_lr   = float(rlr_cfg["min_lr"]),
            verbose  = int(rlr_cfg["verbose"]),
        ),
        keras.callbacks.ModelCheckpoint(
            filepath       = str(ckpt_path),
            monitor        = ck_cfg["monitor"],
            save_best_only = bool(ck_cfg["save_best_only"]),
            verbose        = int(ck_cfg["verbose"]),
        ),
        keras.callbacks.CSVLogger(
            str(Path(cfg["outputs"]["history_csv"])),
            append=False,
        ),
    ]

    # --- 4. Train ---
    log.info(
        "Starting training — epochs=%d  batch=%d  seed=%d",
        t_cfg["epochs"], t_cfg["batch_size"], seed,
    )
    history = model.fit(
        X_tr, y_tr,
        validation_data = (X_va, y_va),
        epochs          = int(t_cfg["epochs"]),
        batch_size      = int(t_cfg["batch_size"]),
        callbacks       = callbacks,
        shuffle         = False,          # temporal data — no shuffling
        verbose         = 1,
    )

    # --- 5. Evaluate on test set ---
    log.info("Evaluating on held-out test set …")
    test_results = model.evaluate(X_te, y_te, batch_size=int(t_cfg["batch_size"]), verbose=0)
    metric_names = model.metrics_names
    for name, val in zip(metric_names, test_results):
        log.info("  test %-20s %.6f", name, val)

    # Append test scores to history CSV
    hist_path = Path(cfg["outputs"]["history_csv"])
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    test_row = {f"test_{n}": v for n, v in zip(metric_names, test_results)}
    test_row["epoch"] = "TEST"
    pd.DataFrame([test_row]).to_csv(hist_path, mode="a", header=False, index=False)
    log.info("History + test scores saved → %s", hist_path.resolve())

    # --- 6. Training curves ---
    save_training_curves(history, Path(cfg["outputs"]["training_curves"]))

    # --- 7. Save final model (best weights already restored by EarlyStopping) ---
    final_path = ckpt_path   # checkpoint already saved best; just confirm
    log.info("Best model at → %s", final_path.resolve())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train",
        description="Train the weather LSTM model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config", default="config.yaml", metavar="PATH",
        help="Path to YAML configuration file.",
    )
    p.add_argument(
        "--epochs", type=int, default=None,
        help="Override training.epochs in config.",
    )
    p.add_argument(
        "--batch-size", type=int, default=None, dest="batch_size",
        help="Override training.batch_size in config.",
    )
    p.add_argument(
        "--lr", type=float, default=None,
        help="Override training.learning_rate in config.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="2-epoch smoke test on a 512-sample subset — no real training.",
    )
    p.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.getLogger().setLevel(args.log_level)
    log.setLevel(args.log_level)

    cfg = load_config(args.config)

    # CLI overrides
    if args.epochs is not None:
        _override(cfg, "training.epochs", args.epochs)
    if args.batch_size is not None:
        _override(cfg, "training.batch_size", args.batch_size)
    if args.lr is not None:
        _override(cfg, "training.learning_rate", args.lr)

    try:
        train(cfg, dry_run=args.dry_run)
    except Exception as exc:
        log.exception("Fatal training error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
