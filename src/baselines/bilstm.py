"""Baseline 4: Lightweight Bidirectional LSTM model for light-curve classification."""

from __future__ import annotations

import tensorflow as tf


def build_bilstm_model(
    input_shape: tuple[int, int] = (201, 1),
    units: int = 32,
    dense_units: int = 16,
    dropout: float = 0.3,
) -> tf.keras.Model:
    """Build a Bidirectional LSTM classifier mapping (batch, 201, 1) to P(PC)."""
    inputs = tf.keras.Input(shape=input_shape, name="local_view")
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(int(units), name="lstm_cell"),
        name="bidirectional_lstm",
    )(inputs)
    x = tf.keras.layers.Dropout(float(dropout), name="dropout")(x)
    x = tf.keras.layers.Dense(int(dense_units), activation="relu", name="dense_1")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output_prob")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="baseline_bilstm")
