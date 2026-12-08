"""Stage 7 unit tests for standalone ModelPredictor, validation, CLI, and Stage 5 parity."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import load_config
from src.evaluate_models import load_locked_test_split
from src.inference import ModelPredictor
from src.metrics import compute_classification_metrics


@pytest.fixture(scope="module")
def shared_predictor() -> ModelPredictor:
    """Initialize ModelPredictor once for lightweight inference tests."""
    return ModelPredictor()


def test_model_predictor_loads_and_matches_expected_contract(
    shared_predictor: ModelPredictor,
) -> None:
    assert shared_predictor.checkpoint_path.name == "best_model.keras"
    assert tuple(shared_predictor.model.input_shape) == (None, 201, 1)
    assert tuple(shared_predictor.model.output_shape) == (None, 1)
    assert shared_predictor.threshold == pytest.approx(0.5)


def test_single_light_curve_array_and_list_inputs(shared_predictor: ModelPredictor) -> None:
    curve = np.load("experiments/sample_inference_input.npy", allow_pickle=False)
    res_arr = shared_predictor.predict(curve)
    res_list = shared_predictor.predict(curve.tolist())

    expected_keys = {
        "prediction",
        "predicted_class",
        "predicted_label",
        "pc_probability",
        "non_pc_probability",
        "confidence",
        "threshold",
        "latency_ms",
        "explanation",
    }
    assert expected_keys.issubset(res_arr.keys())
    assert res_arr["predicted_class"] == res_arr["prediction"] in {"PC", "Non-PC"}
    assert res_arr["predicted_label"] == (1 if res_arr["predicted_class"] == "PC" else 0)
    assert 0.0 <= res_arr["pc_probability"] <= 1.0
    assert res_arr["pc_probability"] + res_arr["non_pc_probability"] == pytest.approx(1.0, abs=1e-7)
    assert res_arr["latency_ms"] >= 0.0
    # Explanation must serialize cleanly to JSON.
    json.dumps(res_arr["explanation"])
    assert res_arr["pc_probability"] == pytest.approx(res_list["pc_probability"], abs=1e-7)


def test_batch_shapes_2d_3d_order_preservation_and_threshold(
    shared_predictor: ModelPredictor,
) -> None:
    rng = np.random.default_rng(42)
    c_dip = np.load("experiments/sample_inference_input.npy", allow_pickle=False)
    c_noise = rng.normal(0.0, 0.25, size=(201,)).astype(np.float32)
    c_alt = rng.normal(0.2, 0.3, size=(201,)).astype(np.float32)

    batch_2d = np.stack([c_dip, c_noise, c_alt], axis=0)
    batch_3d = batch_2d[:, :, np.newaxis]

    out_2d = shared_predictor.predict(batch_2d)
    out_3d = shared_predictor.predict(batch_3d)

    assert out_2d["batch_size"] == 3
    assert len(out_2d["predictions"]) == 3
    np.testing.assert_allclose(
        out_2d["pc_probabilities"],
        out_3d["pc_probabilities"],
        rtol=0.0,
        atol=1e-7,
    )

    # Order must be preserved when reversed.
    out_rev = shared_predictor.predict(batch_2d[::-1])
    np.testing.assert_allclose(
        out_2d["pc_probabilities"],
        out_rev["pc_probabilities"][::-1],
        rtol=0.0,
        atol=1e-7,
    )

    # Verify fixed 0.5 threshold rule consistently.
    for item in out_2d["predictions"]:
        expected_lbl = 1 if item["pc_probability"] >= 0.5 else 0
        expected_cls = "PC" if expected_lbl == 1 else "Non-PC"
        assert item["predicted_label"] == expected_lbl
        assert item["predicted_class"] == expected_cls
        assert item["threshold"] == pytest.approx(0.5)
        assert item["pc_probability"] + item["non_pc_probability"] == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize(
    "bad_input",
    [
        np.zeros(200, dtype=np.float32),                 # wrong length (1D)
        np.zeros((2, 202), dtype=np.float32),            # wrong length (2D)
        np.zeros((2, 201, 2), dtype=np.float32),         # wrong channels
        [],                                              # empty list
        np.empty((0,), dtype=np.float32),                # empty 1D
        np.empty((0, 201, 1), dtype=np.float32),         # empty 3D batch
        np.array(1.0, dtype=np.float32),                 # unsupported 0D scalar
        np.zeros((1, 1, 201, 1), dtype=np.float32),      # unsupported 4D
        "invalid_string",                                # non-numeric string
        {"a": 1},                                        # unsupported dict
        ["bad"] * 201,                                   # non-numeric string array
        [True] * 201,                                    # boolean array rejected
        [None] * 201,                                    # object array with None rejected
    ],
)
def test_invalid_inputs_raise_value_error(
    shared_predictor: ModelPredictor, bad_input: object
) -> None:
    with pytest.raises(ValueError):
        shared_predictor.predict(bad_input)


def test_nan_and_inf_rejected(shared_predictor: ModelPredictor) -> None:
    curve_nan = np.zeros(201, dtype=np.float32)
    curve_nan[50] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        shared_predictor.predict(curve_nan)

    curve_inf = np.zeros((2, 201), dtype=np.float32)
    curve_inf[1, 100] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        shared_predictor.predict(curve_inf)


def test_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelPredictor(checkpoint_path=tmp_path / "does_not_exist.keras")


def test_inference_is_decoupled_from_training_and_dataset_loading() -> None:
    source = Path("src/inference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                imported_names.add(f"{mod}.{alias.name}")

    forbidden_substrings = (
        "train_proposed",
        "train_baselines",
        "ablation_study",
        "load_dataset_splits",
        "load_astronet_records",
        "prepare_dataset",
        "compute_balanced_class_weights",
    )
    for item in imported_names:
        assert not any(f in item for f in forbidden_substrings), f"Forbidden import: {item}"
    assert ".fit(" not in source


def test_standalone_cli_works_in_fresh_process() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "src/inference.py",
            "--input",
            "experiments/sample_inference_input.npy",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["predicted_class"] == "PC"
    assert payload["predicted_label"] == 1
    assert payload["pc_probability"] == pytest.approx(0.830559, abs=1e-5)


def test_stage5_prediction_and_confusion_matrix_reproducibility(
    shared_predictor: ModelPredictor,
) -> None:
    cfg = load_config()
    split = load_locked_test_split(cfg)
    probs = shared_predictor.predict_probabilities(split["X_test"])

    cm_metrics = compute_classification_metrics(split["y_test"], probs, threshold=0.5)
    assert (cm_metrics["tn"], cm_metrics["fp"], cm_metrics["fn"], cm_metrics["tp"]) == (
        1593,
        225,
        27,
        513,
    )

    test_df = pd.read_csv("experiments/lab4_test_results.csv")
    row = test_df.loc[test_df["model_key"] == "proposed"].iloc[0]
    assert cm_metrics["roc_auc"] == pytest.approx(float(row["roc_auc"]), abs=1e-5)
    assert cm_metrics["pr_auc"] == pytest.approx(float(row["pr_auc"]), abs=1e-5)

    fail_df = pd.read_csv("experiments/lab4_failure_cases.csv")
    saved_probs = fail_df["predicted_pc_prob"].to_numpy(dtype=float)
    pred_fail_probs = probs[fail_df["test_position"].to_numpy(dtype=int)]
    assert float(np.max(np.abs(pred_fail_probs - saved_probs))) <= 1e-6
