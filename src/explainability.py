"""Runtime signal-attribution explanations using SHAP DeepExplainer."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import shap
import tensorflow as tf


def compute_deep_shap_values(
    model: tf.keras.Model,
    background_inputs: np.ndarray,
    target_inputs: np.ndarray,
    additivity_tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Compute per-bin SHAP feature attributions for normalized `(N, 201, 1)` inputs."""
    t0 = time.perf_counter()
    explainer = shap.DeepExplainer(model, background_inputs)
    raw_sv = explainer.shap_values(target_inputs)
    elapsed_sec = time.perf_counter() - t0

    if isinstance(raw_sv, list):
        raw_sv = raw_sv[0]
    sv_arr = np.asarray(raw_sv, dtype=np.float64)
    expected_n = int(target_inputs.shape[0])
    expected_len = int(target_inputs.shape[1])
    sv_2d = sv_arr.reshape(expected_n, expected_len)

    if not np.all(np.isfinite(sv_2d)):
        raise ValueError("Non-finite values detected in signal attribution output.")

    base_arr = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    if len(base_arr) == 0 or not np.isfinite(base_arr[0]):
        raise ValueError("Invalid baseline output returned by explainer.")
    base_value = float(base_arr[0])

    model_preds = (
        model(tf.convert_to_tensor(target_inputs, dtype=tf.float32), training=False)
        .numpy()
        .reshape(-1)
    )
    reconstructed = base_value + np.sum(sv_2d, axis=1)
    additivity_errors = np.abs(reconstructed - model_preds.astype(np.float64))
    max_add_err = float(np.max(additivity_errors))
    if max_add_err > float(additivity_tolerance):
        raise RuntimeError(
            f"Signal attribution consistency check failed (error {max_add_err:.6e})."
        )

    return {
        "method": "DeepExplainer",
        "base_value": base_value,
        "shap_values": sv_2d,
        "model_outputs": model_preds.astype(np.float64),
        "reconstructed_outputs": reconstructed,
        "max_additivity_error": max_add_err,
        "elapsed_sec": round(elapsed_sec, 3),
    }


def summarize_signal_attribution(shap_1d: np.ndarray, top_k: int = 5) -> dict[str, Any]:
    """Summarize which light-curve regions pushed toward or away from a transit signal."""
    sv = np.asarray(shap_1d, dtype=np.float64).reshape(-1)
    abs_sv = np.abs(sv)
    total_abs = float(np.sum(abs_sv))

    pos_order = np.argsort(-sv)[:top_k]
    neg_order = np.argsort(sv)[:top_k]

    center_abs = float(np.sum(abs_sv[80:121]))
    left_abs = float(np.sum(abs_sv[:80]))
    right_abs = float(np.sum(abs_sv[121:]))

    return {
        "shap_sum": round(float(np.sum(sv)), 6),
        "positive_shap_sum": round(float(np.sum(sv[sv > 0.0])), 6),
        "negative_shap_sum": round(float(np.sum(sv[sv < 0.0])), 6),
        "central_window_abs_share": round(center_abs / total_abs, 4) if total_abs > 0 else 0.0,
        "left_flank_abs_share": round(left_abs / total_abs, 4) if total_abs > 0 else 0.0,
        "right_flank_abs_share": round(right_abs / total_abs, 4) if total_abs > 0 else 0.0,
        "top_supporting_bins": [
            {"bin": int(b), "contribution": round(float(sv[b]), 6)}
            for b in pos_order
            if sv[b] > 0.0
        ],
        "top_opposing_bins": [
            {"bin": int(b), "contribution": round(float(sv[b]), 6)}
            for b in neg_order
            if sv[b] < 0.0
        ],
    }
