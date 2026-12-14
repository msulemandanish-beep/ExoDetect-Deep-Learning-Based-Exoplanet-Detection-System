"""Tests for signal analysis and optional SHAP signal explanation services."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from services.inference_service import (
    InferenceServiceError,
    load_reference_background,
    run_signal_analysis,
    run_signal_explanation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_run_signal_analysis_on_built_in_example() -> None:
    sample = np.load(PROJECT_ROOT / "assets" / "sample_light_curve.npy")
    result = run_signal_analysis(sample)

    assert result["predicted_label"] == 1
    assert result["prediction"] == "Possible Planet Signal"
    assert abs(result["transit_score"] - 0.830559) < 1e-5
    assert result["threshold"] == pytest.approx(0.5, abs=1e-6)
    assert result["input_stats"]["length"] == 201


def test_run_signal_explanation_exact_additivity() -> None:
    sample = np.load(PROJECT_ROOT / "assets" / "sample_light_curve.npy")
    expl = run_signal_explanation(sample)

    assert expl["method"] == "DeepExplainer"
    assert expl["background_size"] == 50
    assert len(expl["attributions"]) == 201
    assert np.all(np.isfinite(expl["attributions"]))
    assert expl["additivity_error"] < 1e-3
    assert expl["central_window_abs_share"] > 0.0


def test_missing_background_raises_clean_service_error(tmp_path: Path) -> None:
    with pytest.raises(InferenceServiceError, match="unavailable"):
        load_reference_background(background_path=tmp_path / "missing_bg.npy")
