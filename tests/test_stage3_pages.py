"""Stage 3 Streamlit UI tests for Exoplanet Detection, Analytics & Benchmarks, and full app routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _all_text(at: AppTest) -> str:
    parts: list[str] = []
    for coll in (
        at.markdown,
        at.subheader,
        at.title,
        at.header,
        at.text,
        at.caption,
        at.info,
        at.warning,
        at.error,
    ):
        for elem in coll:
            parts.append(str(getattr(elem, "value", "")))
    return "\n".join(parts)


def test_detection_page_sample_prediction_model_switching_and_shap() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "pages" / "2_Exoplanet_Detection.py"))
    at.run(timeout=30)
    assert not at.exception

    # Proposed model is default selection and all 5 models are selectable.
    model_select = at.selectbox[0]
    assert model_select.value == "proposed"
    assert len(model_select.options) == 5
    joined_opts = " | ".join(model_select.options)
    for expected_name in ("Proposed Residual SE-Attention CNN", "1D CNN", "LSTM", "GRU", "BiLSTM"):
        assert expected_name in joined_opts

    # Load archived sample input
    sample_btn = next(b for b in at.button if b.label == "Load Sample Light Curve")
    sample_btn.click().run(timeout=30)
    assert not at.exception
    assert "sample_inference_input.npy" in _all_text(at)

    # Run detection with Proposed CNN -> P(PC) = 83.06%, no auto live SHAP
    predict_btn = next(b for b in at.button if b.label == "Run Exoplanet Detection")
    predict_btn.click().run(timeout=30)
    assert not at.exception
    rendered = _all_text(at)
    assert "Planet Candidate (PC)" in rendered
    assert "83.06%" in rendered
    assert "16.94%" in rendered
    assert "50%" in rendered
    assert "SHAP Computation Time" not in rendered

    # Optional Live DeepSHAP button executes on demand for Proposed CNN
    shap_btn = next(b for b in at.button if b.label == "Compute Live DeepSHAP Explanation")
    shap_btn.click().run(timeout=45)
    assert not at.exception
    assert "SHAP Computation Time" in _all_text(at)

    # Switch to LSTM baseline: live SHAP must remain disabled & prediction updates cleanly
    at.selectbox[0].set_value("lstm").run(timeout=30)
    assert not at.exception
    assert "Live DeepSHAP is intentionally disabled" in _all_text(at)
    predict_btn = next(b for b in at.button if b.label == "Run Exoplanet Detection")
    predict_btn.click().run(timeout=30)
    assert not at.exception
    rendered_lstm = _all_text(at)
    assert "LSTM (Baseline)" in rendered_lstm
    assert "81.74%" in rendered_lstm


def test_detection_page_csv_upload_valid_and_invalid_error_display() -> None:
    sample = np.load(PROJECT_ROOT / "experiments" / "sample_inference_input.npy")
    valid_csv = (",".join(f"{float(v):.6f}" for v in sample) + "\n").encode("utf-8")

    at = AppTest.from_file(str(PROJECT_ROOT / "pages" / "2_Exoplanet_Detection.py"))
    at.run(timeout=30)

    # Upload valid CSV -> predicts cleanly
    at.file_uploader[0].set_value(("valid_curve.csv", valid_csv, "text/csv")).run(timeout=30)
    assert not at.exception
    assert not at.error
    assert "valid_curve.csv" in _all_text(at)

    predict_btn = next(b for b in at.button if b.label == "Run Exoplanet Detection")
    predict_btn.click().run(timeout=30)
    assert not at.exception
    assert "83.06%" in _all_text(at)

    # Upload invalid short CSV -> displays clean error message without crashing
    bad_csv = b"0.0,-0.5,-1.0\n"
    at.file_uploader[0].set_value(("short_bad.csv", bad_csv, "text/csv")).run(timeout=30)
    assert not at.exception
    assert len(at.error) >= 1
    assert "Expected exactly 201" in str(at.error[0].value)


def test_analytics_page_renders_real_metrics_ablations_failures_and_architecture() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "pages" / "3_Analytics_and_Benchmarks.py"))
    at.run(timeout=30)
    assert not at.exception

    rendered = _all_text(at)
    assert "Analytics & Benchmarks" in rendered
    assert "Test-Set Provenance Disclosure" in rendered
    assert "0.9500" in rendered
    assert "Supplementary Ablation (No SE)" in _all_text(at) or "Supplementary: No SE" in rendered
    assert "15,737" in rendered
    assert "36,825" in rendered

    # Main test comparison DF (6 models), ablation DF (4 variants), failure DF (5 cases)
    assert len(at.dataframe) >= 3
    assert len(at.dataframe[0].value) == 6
    assert len(at.dataframe[1].value) == 4

    # Interact with metric and CM selectors
    at.selectbox[0].set_value("pr_auc").run(timeout=30)
    assert not at.exception
    at.selectbox[1].set_value("1D CNN").run(timeout=30)
    assert not at.exception


def test_app_navigation_reaches_detection_and_analytics_from_home() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=30)
    assert not at.exception

    det_btn = next(b for b in at.button if b.label == "Start Detection")
    det_btn.click().run(timeout=30)
    assert not at.exception
    assert "Exoplanet Detection" in _all_text(at)

    # Start fresh at Home and verify Analytics CTA route
    at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at2.run(timeout=30)
    ana_btn = next(b for b in at2.button if b.label == "View Analytics")
    ana_btn.click().run(timeout=30)
    assert not at2.exception
    assert "Unified Held-Out Test Comparison" in _all_text(at2)
