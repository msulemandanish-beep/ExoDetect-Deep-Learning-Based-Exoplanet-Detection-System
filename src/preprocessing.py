"""Input tensor formatting and validation for normalized 201-point light curves."""

from __future__ import annotations

from typing import Any

import numpy as np


def validate_and_reshape_views(
    views: np.ndarray | list[Any],
    expected_length: int = 201,
    num_channels: int = 1,
) -> np.ndarray:
    """Validate finite 201-point light curves and enforce `(batch, 201, 1)` float32 tensors."""
    arr = np.asarray(views, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != expected_length:
            raise ValueError(f"Expected {expected_length} flux points, got shape {arr.shape}.")
        arr = arr.reshape(1, expected_length, num_channels)
    elif arr.ndim == 2:
        if arr.shape[1] != expected_length:
            raise ValueError(
                f"Expected shape (batch, {expected_length}), got {arr.shape}."
            )
        arr = arr.reshape(arr.shape[0], expected_length, num_channels)
    elif arr.ndim == 3:
        if arr.shape[1:] != (expected_length, num_channels):
            raise ValueError(
                f"Expected shape (batch, {expected_length}, {num_channels}), got {arr.shape}."
            )
    else:
        raise ValueError(
            f"Expected a 1D, 2D, or 3D light-curve array, got shape {arr.shape}."
        )

    if arr.shape[0] == 0:
        raise ValueError("Light-curve batch is empty.")
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.all(np.isfinite(arr), axis=(1, 2))))
        raise ValueError(f"Found {bad} sample(s) containing NaN or infinite values.")
    return arr


def preprocess_local_views(
    views: np.ndarray | list[Any],
    expected_length: int = 201,
    num_channels: int = 1,
) -> np.ndarray:
    """Enforce shape and finiteness on already per-curve normalized local-view light curves.

    Inputs are expected to follow AstroNet local-view normalization (median ~ 0.0, min ~ -1.0);
    no secondary rescaling is applied so baseline flux alignment is preserved identically to training.
    """
    return validate_and_reshape_views(
        views, expected_length=expected_length, num_channels=num_channels
    )
