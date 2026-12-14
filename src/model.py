"""Production Keras model serialization helpers for ExoDetect."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="ExoDetect", name="BinaryFocalLoss")
class BinaryFocalLoss(tf.keras.losses.Loss):
    """Numerically stable binary focal loss required to deserialize the trained model."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = 0.75,
        from_logits: bool = False,
        reduction: str = "sum_over_batch_size",
        name: str = "binary_focal_loss",
    ) -> None:
        if float(gamma) < 0.0:
            raise ValueError(f"Focal loss gamma must be >= 0.0, got {gamma}.")
        if alpha is not None and not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"Focal loss alpha must be in [0.0, 1.0] or None, got {alpha}.")
        super().__init__(reduction=reduction, name=name)
        self.gamma = float(gamma)
        self.alpha = float(alpha) if alpha is not None else None
        self.from_logits = bool(from_logits)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.cast(y_pred, tf.float32)
        y_true_f = tf.reshape(y_true_f, tf.shape(y_pred_f))

        eps = tf.cast(tf.keras.backend.epsilon(), tf.float32)
        if self.from_logits:
            probs = tf.clip_by_value(tf.math.sigmoid(y_pred_f), eps, 1.0 - eps)
            log_p_pos = -tf.nn.softplus(-y_pred_f)
            log_p_neg = -tf.nn.softplus(y_pred_f)
            bce = -(y_true_f * log_p_pos + (1.0 - y_true_f) * log_p_neg)
        else:
            probs = tf.clip_by_value(y_pred_f, eps, 1.0 - eps)
            bce = -(
                y_true_f * tf.math.log(probs)
                + (1.0 - y_true_f) * tf.math.log(1.0 - probs)
            )

        p_t = y_true_f * probs + (1.0 - y_true_f) * (1.0 - probs)
        modulating_factor = tf.pow(tf.clip_by_value(1.0 - p_t, eps, 1.0), self.gamma)

        if self.alpha is not None:
            alpha_t = y_true_f * self.alpha + (1.0 - y_true_f) * (1.0 - self.alpha)
        else:
            alpha_t = 1.0

        return tf.reduce_mean(alpha_t * modulating_factor * bce, axis=-1)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "gamma": self.gamma,
                "alpha": self.alpha,
                "from_logits": self.from_logits,
            }
        )
        return config


def load_exodetect_model(model_path: str | Path, compile_model: bool = True) -> tf.keras.Model:
    """Load the serialized ExoDetect Keras model with custom objects registered."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model file not found: {path}")
    return tf.keras.models.load_model(
        path,
        custom_objects={"BinaryFocalLoss": BinaryFocalLoss},
        compile=compile_model,
    )
