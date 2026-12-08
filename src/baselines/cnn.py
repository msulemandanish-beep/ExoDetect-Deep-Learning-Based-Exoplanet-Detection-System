"""Baseline 1: Lightweight 1D Convolutional Neural Network for light-curve classification."""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf


def build_cnn_model(
    input_shape: tuple[int, int] = (201, 1),
    conv_filters: Sequence[int] = (32, 64),
    kernel_size: int = 5,
    pool_size: int = 2,
    dense_units: int = 32,
    dropout: float = 0.3,
) -> tf.keras.Model:
    """Build a 1D CNN classifier mapping (batch, 201, 1) light curves to P(PC)."""
    inputs = tf.keras.Input(shape=input_shape, name="local_view")
    x = inputs
    for idx, filters in enumerate(conv_filters, start=1):
        x = tf.keras.layers.Conv1D(
            filters=int(filters),
            kernel_size=int(kernel_size),
            padding="same",
            activation="relu",
            name=f"conv1d_{idx}",
        )(x)
        x = tf.keras.layers.MaxPooling1D(
            pool_size=int(pool_size), name=f"maxpool_{idx}"
        )(x)

    x = tf.keras.layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dense(int(dense_units), activation="relu", name="dense_1")(x)
    x = tf.keras.layers.Dropout(float(dropout), name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output_prob")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="baseline_1d_cnn")
