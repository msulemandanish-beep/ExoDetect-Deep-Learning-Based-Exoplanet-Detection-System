"""Stage 1 unit tests for services/inference_service.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from services.inference_service import (
    load_shap_background,
    run_live_shap_explanation,
    run_prediction,
)


def _sample_curve() -> np.ndarray:
    return np.load("experiments/sample_inference_input.npy")


def test_run_prediction_proposed_and_baseline_models() -> None:
    sample = _sample_curve()

    res_prop = run_prediction(sample, model_key="proposed")
    assert res_prop["model_key"] == "proposed"
    assert res_prop["predicted_class"] == "PC"
    assert res_prop["predicted_label"] == 1
    assert 0.0 <= res_prop["pc_probability"] <= 1.0
    assert pytest.approx(res_prop["pc_probability"], abs=1e-5) == 0.830559
    assert pytest.approx(res_prop["pc_probability"] + res_prop["non_pc_probability"], abs=1e-9) == 1.0
    assert res_prop["confidence"] == pytest.approx(res_prop["pc_probability"], abs=1e-9)
    assert res_prop["threshold"] == 0.5
    assert res_prop["latency_ms"] >= 0.0
    assert res_prop["supports_live_shap"] is True
    assert res_prop["near_threshold"] is False
    assert res_prop["explanation"]["method"] == "light_curve_signal_summary"

    # Also verify a Week 1 baseline executes cleanly through the same service contract.
    res_cnn = run_prediction(sample, model_key="cnn")
    assert res_cnn["model_key"] == "cnn"
    assert 0.0 <= res_cnn["pc_probability"] <= 1.0
    assert res_cnn["supports_live_shap"] is False


def test_live_shap_explanation_runs_for_proposed_only() -> None:
    sample = _sample_curve()

    # Guardrail: recurrent and baseline models must NOT run DeepSHAP.
    for forbidden in ("lstm", "gru", "bilstm", "cnn"):
        with pytest.raises(ValueError, match="Proposed Residual SE-Attention CNN"):
            run_live_shap_explanation(sample, model_key=forbidden)

    # Proposed CNN optional live DeepSHAP reproduces archived Case 1 cleanly.
    bg = load_shap_background()
    assert bg["X_bg"].shape == (50, 201, 1)

    shap_out = run_live_shap_explanation(sample, model_key="proposed")
    assert shap_out["method"] == "shap.DeepExplainer"
    assert shap_out["background_size"] == 50
    assert len(shap_out["shap_values"]) == 201
    assert np.all(np.isfinite(shap_out["shap_values"]))
    assert shap_out["additivity_error"] < 1e-4
    assert pytest.approx(shap_out["base_value"], abs=1e-5) == 0.338802
    assert pytest.approx(shap_out["predicted_pc_prob"], abs=1e-5) == 0.830559
    assert len(shap_out["top_positive_bins"]) == 5
    assert len(shap_out["top_negative_bins"]) == 5


def test_load_shap_background_missing_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="SHAP background reference not found"):
        load_shap_background(base_dir=tmp_path)
