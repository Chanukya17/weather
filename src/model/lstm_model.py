"""
src/model/lstm_model.py
=======================
Builds the stacked-LSTM sequence-to-sequence weather forecast model.

Architecture
------------
Input  : (batch, input_steps, n_features)   e.g. (None, 72, 10)
         ↓
LSTM(128, return_sequences=True) + Dropout(0.2)
         ↓
LSTM(64,  return_sequences=False) + Dropout(0.2)
         ↓
Dense(output_steps * n_targets)
         ↓
Reshape → (output_steps, n_targets)          e.g. (None, 24, 3)

Loss      : Huber  (δ=1.0  — robust to precipitation spikes)
Optimiser : Adam   (lr from config, default 1e-3)
Metrics   : MAE, RMSE  (custom tf.keras metric)

Targets (default order)
-----------------------
  0  temperature_2m          °C
  1  relative_humidity_2m    %
  2  wind_speed_10m          m/s
"""

from __future__ import annotations

import logging
from typing import Sequence

import keras
from keras import layers, metrics, losses, optimizers

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom RMSE metric (Keras 3-compatible)
# ---------------------------------------------------------------------------

class RootMeanSquaredError(metrics.Mean):
    """RMSE computed as sqrt(mean(squared_errors)).

    Uses keras.ops (Keras 3 / multi-backend) instead of the deprecated
    keras.backend shim.
    """

    def __init__(self, name: str = "rmse", **kwargs):
        super().__init__(name=name, **kwargs)

    def update_state(self, y_true, y_pred, sample_weight=None):
        import keras.ops as ops
        squared = ops.square(ops.subtract(y_pred, y_true))
        return super().update_state(ops.mean(squared), sample_weight=sample_weight)

    def result(self):
        import keras.ops as ops
        return ops.sqrt(super().result())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_model(
    input_shape: tuple[int, int],
    output_steps: int = 24,
    n_targets: int = 3,
    lstm_units: Sequence[int] = (128, 64),
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    huber_delta: float = 1.0,
    bidirectional: bool = False,
    use_gru: bool = False,
) -> keras.Model:
    """Build and compile the stacked-LSTM (or GRU / Bidirectional) model.

    Parameters
    ----------
    input_shape   : (input_steps, n_features) — shape of a single sample
                    (without the batch dimension).
    output_steps  : Forecast horizon in hours.         Default 24.
    n_targets     : Number of variables to predict.    Default 3.
    lstm_units    : Units for each recurrent layer.    Default (128, 64).
    dropout       : Dropout rate applied after each layer. Default 0.2.
    learning_rate : Adam initial learning rate.        Default 1e-3.
    huber_delta   : Huber loss threshold δ.            Default 1.0.
    bidirectional : Wrap each recurrent layer in Bidirectional. Default False.
    use_gru       : Use GRU instead of LSTM cells.     Default False.

    Returns
    -------
    keras.Model — compiled, ready for `model.fit(...)`.

    Output shape
    ------------
    (batch, output_steps, n_targets)   e.g. (None, 24, 3)
    """
    if len(lstm_units) < 1:
        raise ValueError("lstm_units must contain at least one value.")

    cell_cls = layers.GRU if use_gru else layers.LSTM
    cell_name = "gru" if use_gru else "lstm"

    inputs = keras.Input(shape=input_shape, name="weather_input")
    x = inputs

    # --- Stacked recurrent layers ---
    for i, units in enumerate(lstm_units):
        return_sequences = (i < len(lstm_units) - 1)   # True for all but last
        rnn = cell_cls(
            units,
            return_sequences=return_sequences,
            name=f"{cell_name}_{i+1}",
        )
        if bidirectional:
            x = layers.Bidirectional(rnn, name=f"bidir_{cell_name}_{i+1}")(x)
        else:
            x = rnn(x)
        x = layers.Dropout(dropout, name=f"dropout_{i+1}")(x)

    # --- Dense projection → (output_steps * n_targets,) ---
    x = layers.Dense(output_steps * n_targets, name="dense_projection")(x)

    # --- Reshape to (output_steps, n_targets) ---
    outputs = layers.Reshape(
        (output_steps, n_targets), name="forecast_output"
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="weather_lstm")

    # --- Compile ---
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=losses.Huber(delta=huber_delta, name="huber"),
        metrics=[
            metrics.MeanAbsoluteError(name="mae"),
            RootMeanSquaredError(name="rmse"),
        ],
    )

    arch = ("Bi-" if bidirectional else "") + ("GRU" if use_gru else "LSTM")
    log.info(
        "Model built [%s] — input%s → output(%d, %d)  params=%d",
        arch, input_shape, output_steps, n_targets,
        model.count_params(),
    )
    model.summary(print_fn=log.debug)
    return model


# ---------------------------------------------------------------------------
# Quick sanity-check (run directly: python -m src.model.lstm_model)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    import numpy as np

    INPUT_STEPS = 72
    N_FEATURES  = 10   # 6 raw + 4 cyclical
    OUTPUT_STEPS = 24
    N_TARGETS    = 3

    model = build_model(
        input_shape=(INPUT_STEPS, N_FEATURES),
        output_steps=OUTPUT_STEPS,
        n_targets=N_TARGETS,
    )
    model.summary()

    # Forward-pass smoke test
    dummy = np.random.rand(4, INPUT_STEPS, N_FEATURES).astype("float32")
    out = model.predict(dummy, verbose=0)
    assert out.shape == (4, OUTPUT_STEPS, N_TARGETS), f"Unexpected shape: {out.shape}"
    print(f"\n✓ Forward-pass OK — output shape: {out.shape}")
