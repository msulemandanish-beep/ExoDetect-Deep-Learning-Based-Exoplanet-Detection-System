"""Stage 6 unit tests for SHAP explainability (DeepExplainer, background & case selection)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src import load_config
from src.explainability import (
    compute_deep_shap_values,
    load_locked_train_and_test_for_shap,
    run_shap_explainability,
    select_representative_test_cases,
    select_training_background,
)
from src.proposed_model import build_proposed_model_from_config, load_proposed_model


def test_designated_proposed_model_loads_with_expected_shapes() -> None:
    cfg = load_config()
    proposed_path = Path(cfg["outputs"]["proposed_dir"]) / "best_model.keras"
    assert proposed_path.exists()
    model = load_proposed_model(proposed_path, compile_model=False)
    assert model.name == "exodetect_res_se_cnn"
    assert tuple(model.input_shape) == (None, 201, 1)
    assert tuple(model.output_shape) == (None, 1)


def test_training_background_selection_reproducible_and_leakage_free() -> None:
    bundle = load_locked_train_and_test_for_shap()
    bg1 = select_training_background(
        X_train=bundle["X_train"],
        y_train=bundle["y_train"],
        train_idx=bundle["train_idx"],
        train_kepids=bundle["train_kepids"],
        val_idx=bundle["val_idx"],
        test_idx=bundle["test_idx"],
        background_size=50,
        seed=42,
    )
    bg2 = select_training_background(
        X_train=bundle["X_train"],
        y_train=bundle["y_train"],
        train_idx=bundle["train_idx"],
        train_kepids=bundle["train_kepids"],
        val_idx=bundle["val_idx"],
        test_idx=bundle["test_idx"],
        background_size=50,
        seed=42,
    )

    assert bg1["X_bg"].shape == (50, 201, 1)
    assert np.array_equal(bg1["bg_dataset_indices"], bg2["bg_dataset_indices"])
    bg_set = set(bg1["bg_dataset_indices"].tolist())
    assert bg_set.issubset(set(bundle["train_idx"].tolist()))
    assert not (bg_set & set(bundle["val_idx"].tolist()))
    assert not (bg_set & set(bundle["test_idx"].tolist()))
    assert bg1["n_positive_pc"] + bg1["n_negative"] == 50

    # Leakage guard rejects validation/test contamination if train_idx overlaps.
    with pytest.raises(RuntimeError, match="Validation indices leaked"):
        select_training_background(
            X_train=bundle["X_train"][:20],
            y_train=bundle["y_train"][:20],
            train_idx=np.concatenate([bundle["val_idx"][:5], bundle["train_idx"][5:20]]),
            train_kepids=bundle["train_kepids"][:20],
            val_idx=bundle["val_idx"],
            test_idx=bundle["test_idx"],
            background_size=10,
            seed=42,
        )


def test_representative_case_selection_and_distinct_kepids(tmp_path: Path) -> None:
    y_test = np.array([1, 1, 0, 0, 0, 1, 0], dtype=np.int32)
    y_prob = np.array([0.91, 0.22, 0.08, 0.79, 0.504, 0.85, 0.48], dtype=np.float64)
    kepids = np.array([101, 102, 103, 104, 105, 101, 106], dtype=np.int64)
    test_idx = np.arange(10, 17, dtype=np.int64)
    raw = np.array(["PC", "PC", "NTP", "AFP", "AFP", "PC", "AFP"])

    # Mock failure CSV pointing to pos 3 (FP) and pos 1 (FN).
    f_csv = tmp_path / "failure.csv"
    pd.DataFrame(
        [
            {"error_type": "False Positive", "test_position": 3},
            {"error_type": "False Negative", "test_position": 1},
        ]
    ).to_csv(f_csv, index=False)

    cases = select_representative_test_cases(
        y_test=y_test,
        y_prob=y_prob,
        raw_labels_test=raw,
        test_kepids=kepids,
        test_idx=test_idx,
        failure_cases_csv=f_csv,
        threshold=0.5,
    )
    assert len(cases) == 5
    assert [c["selection_role"] for c in cases] == ["TP", "TN", "FP", "FN", "NearThreshold"]
    assert len({c["kepid"] for c in cases}) == 5
    assert cases[0]["kepid"] == 101  # highest TP
    assert cases[1]["kepid"] == 103  # lowest TN
    assert cases[2]["kepid"] == 104  # Stage 5 FP
    assert cases[3]["kepid"] == 102  # Stage 5 FN
    assert cases[4]["kepid"] == 105  # P=0.504 is closest to 0.5


def test_shap_deep_explainer_outputs_plots_and_reproducibility(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["outputs"]["shap_dir"] = str(tmp_path / "shap")
    cfg["outputs"]["shap_plots_dir"] = str(tmp_path / "shap" / "plots")
    cfg["outputs"]["shap_case_results_csv"] = str(tmp_path / "shap" / "shap_case_results.csv")
    cfg["outputs"]["shap_case_results_json"] = str(tmp_path / "shap" / "shap_case_results.json")
    cfg["outputs"]["shap_summary_json"] = str(tmp_path / "shap" / "shap_summary.json")
    cfg["outputs"]["failure_cases_csv"] = ""
    cfg["outputs"]["test_results_csv"] = ""

    rng = np.random.default_rng(42)
    X_fit = rng.normal(0.0, 0.05, size=(24, 201, 1)).astype(np.float32)
    y_train = np.array([1 if i % 2 == 0 else 0 for i in range(24)], dtype=np.int32)
    X_fit[y_train == 1, 95:106, 0] -= 1.0

    X_test = rng.normal(0.0, 0.05, size=(10, 201, 1)).astype(np.float32)
    X_test[:5, 95:106, 0] -= 1.0  # clear synthetic dips -> high P(PC)

    model = build_proposed_model_from_config(cfg, use_residual=True, use_se=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss="binary_crossentropy")
    model.fit(X_fit, y_train, epochs=4, batch_size=4, verbose=0)

    # Shift output bias by negative mean logit on X_test so half lie >=0.5 and half <0.5 deterministically.
    raw_p = np.clip(model(X_test, training=False).numpy().reshape(-1), 1e-5, 1.0 - 1e-5)
    mean_logit = float(np.mean(np.log(raw_p / (1.0 - raw_p))))
    out_layer = model.get_layer("output_prob")
    w_out, b_out = out_layer.get_weights()
    out_layer.set_weights([w_out, b_out - mean_logit])

    probs = model(X_test, training=False).numpy().reshape(-1)
    assert np.sum(probs >= 0.5) >= 2 and np.sum(probs < 0.5) >= 2

    order = np.argsort(probs)
    y_test = np.zeros(10, dtype=np.int32)
    y_test[order[-1]] = 1   # TP (high prob >= 0.5)
    y_test[order[-2]] = 0   # FP (2nd highest >= 0.5)
    y_test[order[0]] = 1    # FN (lowest < 0.5)
    y_test[order[1]] = 0    # TN (2nd lowest < 0.5)

    data_bundle = {
        "X_train": X_fit,
        "y_train": y_train,
        "train_idx": np.arange(0, 24, dtype=np.int64),
        "val_idx": np.arange(24, 34, dtype=np.int64),
        "train_kepids": np.arange(1000, 1024, dtype=np.int64),
        "X_test": X_test,
        "y_test": y_test,
        "test_idx": np.arange(34, 44, dtype=np.int64),
        "test_kepids": np.arange(2000, 2010, dtype=np.int64),
        "raw_labels_test": np.array(["PC" if v == 1 else "AFP" for v in y_test]),
        "data_manifest": {"split_id": "synthetic_shap_fixture"},
    }
    out = run_shap_explainability(
        cfg=cfg,
        data_bundle=data_bundle,
        model=model,
        background_size=8,
        generate_plots=True,
    )
    df = pd.read_csv(out["csv_path"])
    assert len(df) == 5
    assert np.all(np.isfinite(df["shap_sum"]))
    assert df["additivity_error"].max() < 1e-3
    assert Path(out["json_path"]).exists()
    assert Path(out["summary_path"]).exists()
    summary = json.loads(Path(out["summary_path"]).read_text(encoding="utf-8"))
    assert Path(summary["outputs"]["comparison_plot"]).exists()
    assert Path(summary["outputs"]["summary_plot"]).exists()
    assert len(summary["outputs"]["individual_plots"]) == 5

    # Explicit DeepExplainer reproducibility check directly.
    sv1 = compute_deep_shap_values(model, X_fit[:8], X_test[:2])
    sv2 = compute_deep_shap_values(model, X_fit[:8], X_test[:2])
    assert sv1["shap_values"].shape == (2, 201)
    assert np.all(np.isfinite(sv1["shap_values"]))
    np.testing.assert_allclose(sv1["shap_values"], sv2["shap_values"], rtol=0.0, atol=1e-7)
