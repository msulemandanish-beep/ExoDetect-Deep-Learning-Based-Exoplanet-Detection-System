"""Baseline model registry and inspection helpers for ExoDetect."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import tensorflow as tf

from src import load_config
from src.baselines.bilstm import build_bilstm_model
from src.baselines.cnn import build_cnn_model
from src.baselines.gru import build_gru_model
from src.baselines.lstm import build_lstm_model

BASELINE_BUILDERS: dict[str, Callable[..., tf.keras.Model]] = {
    "cnn": build_cnn_model,
    "lstm": build_lstm_model,
    "gru": build_gru_model,
    "bilstm": build_bilstm_model,
}

BASELINE_DISPLAY_NAMES: dict[str, str] = {
    "cnn": "1D CNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "bilstm": "BiLSTM",
}


def build_baseline_model(
    model_name: str, cfg: dict[str, Any] | None = None
) -> tf.keras.Model:
    """Construct one of the four baseline Keras models from centralized config."""
    key = model_name.lower()
    if key not in BASELINE_BUILDERS:
        raise ValueError(
            f"Unknown baseline model '{model_name}'. Choose from {list(BASELINE_BUILDERS)}."
        )
    cfg = cfg or load_config()
    input_shape = (
        int(cfg["data"]["input_length"]),
        int(cfg["data"]["num_channels"]),
    )
    model_kwargs = dict(cfg.get("models", {}).get(key, {}))
    return BASELINE_BUILDERS[key](input_shape=input_shape, **model_kwargs)


def count_model_parameters(model: tf.keras.Model) -> dict[str, int]:
    """Return exact total, trainable, and non-trainable parameter counts."""
    trainable = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    non_trainable = int(
        sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    )
    return {
        "total_params": trainable + non_trainable,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }


def load_keras_model(model_path: str | Path) -> tf.keras.Model:
    """Load a serialized .keras model cleanly without retraining."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model file not found: {path}")
    return tf.keras.models.load_model(path)
