"""Tests for the standalone ExoDetect inference engine and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.inference import ModelPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_predictor_loads_and_matches_expected_sample_score() -> None:
    sample = np.load(PROJECT_ROOT / "assets" / "sample_light_curve.npy")
    predictor = ModelPredictor(warmup=False)

    assert tuple(predictor.model.input_shape) == (None, 201, 1)
    assert tuple(predictor.model.output_shape) == (None, 1)
    assert predictor.metadata.get("preprocessing", {}).get("use_secondary_scaler") is False

    res = predictor.predict(sample)
    assert res["predicted_label"] == 1
    assert res["prediction"] == "Possible Planet Signal"
    assert res["signal_code"] == "PC"
    assert abs(res["transit_score"] - 0.830559) < 1e-5
    assert abs((res["transit_score"] + res["non_transit_score"]) - 1.0) < 1e-6


def test_batch_shapes_and_order_preservation() -> None:
    sample = np.load(PROJECT_ROOT / "assets" / "sample_light_curve.npy").reshape(201)
    flat_curve = np.zeros(201, dtype=np.float32)

    predictor = ModelPredictor(warmup=False)
    batch_2d = np.stack([sample, flat_curve], axis=0)
    batch_3d = batch_2d[..., None]

    res_2d = predictor.predict(batch_2d)
    scores_3d = predictor.predict_scores(batch_3d)

    assert res_2d["batch_size"] == 2
    assert len(res_2d["predictions"]) == 2
    assert np.allclose(res_2d["transit_scores"], scores_3d, atol=1e-7)
    assert res_2d["transit_scores"][0] >= 0.5


@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        "invalid_string",
        {"flux": [0.0] * 201},
        [],
        np.zeros(100, dtype=np.float32),
        np.zeros((2, 200), dtype=np.float32),
        np.zeros((2, 201, 2), dtype=np.float32),
        np.zeros((1, 2, 201, 1), dtype=np.float32),
        np.ones(201, dtype=bool),
        np.array(["nan"] * 201),
    ],
)
def test_invalid_inputs_raise_value_error(bad_input: object) -> None:
    predictor = ModelPredictor(warmup=False)
    with pytest.raises(ValueError):
        predictor.predict(bad_input)


def test_nan_and_inf_rejected() -> None:
    predictor = ModelPredictor(warmup=False)
    sample = np.load(PROJECT_ROOT / "assets" / "sample_light_curve.npy").copy()

    nan_curve = sample.copy()
    nan_curve[10] = np.nan
    with pytest.raises(ValueError):
        predictor.predict(nan_curve)

    inf_curve = sample.copy()
    inf_curve[25] = np.inf
    with pytest.raises(ValueError):
        predictor.predict(inf_curve)


def test_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelPredictor(checkpoint_path=tmp_path / "missing.keras", warmup=False)


def test_cli_json_execution_in_fresh_process() -> None:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "inference.py"),
        "--input",
        str(PROJECT_ROOT / "assets" / "sample_light_curve.npy"),
        "--json",
    ]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["predicted_label"] == 1
    assert payload["prediction"] == "Possible Planet Signal"
    assert abs(payload["transit_score"] - 0.830559) < 1e-5
