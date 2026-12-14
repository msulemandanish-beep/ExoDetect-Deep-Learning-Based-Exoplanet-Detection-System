"""Tests for ExoDetect model availability checks and safe loading errors."""

from __future__ import annotations

from pathlib import Path

import pytest

from services.model_loader import (
    ModelLoadError,
    check_model_availability,
    get_predictor,
    load_model_metadata,
)


def test_production_model_available_and_loads_cleanly() -> None:
    status = check_model_availability()
    assert status["ready"] is True
    assert status["input_length"] == 201
    assert status["checkpoint_size_mb"] > 0.1

    meta = load_model_metadata()
    assert meta["total_params"] == 36825
    assert meta["preprocessing"]["use_secondary_scaler"] is False

    predictor = get_predictor(use_cache=False)
    assert tuple(predictor.model.input_shape) == (None, 201, 1)


def test_missing_checkpoint_raises_user_safe_error_without_path_leak(tmp_path: Path) -> None:
    fake_cfg = {
        "app": {
            "checkpoint_path": "saved_models/exodetect_cnn.keras",
            "metadata_path": "saved_models/model_metadata.json",
        },
        "input": {"length": 201, "channels": 1},
        "inference": {"decision_threshold": 0.5},
    }
    status = check_model_availability(cfg=fake_cfg, base_dir=tmp_path)
    assert status["ready"] is False

    with pytest.raises(ModelLoadError) as exc_info:
        get_predictor(cfg=fake_cfg, base_dir=tmp_path, use_cache=False)

    err_msg = str(exc_info.value)
    assert str(tmp_path) not in err_msg
    assert "unavailable" in err_msg.lower()
