"""Stage 5 tests for multi-metric evaluation, latency measurement, CSV, and plot outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import load_config
from src.baselines.train_baselines import train_single_baseline
from src.metrics import compute_classification_metrics, evaluate_saved_models


def test_compute_classification_metrics_exact() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int32)
    y_prob = np.array([0.1, 0.8, 0.4, 0.9], dtype=np.float32)  # TN=1, FP=1, FN=1, TP=1
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["accuracy"] == 0.5
    assert m["macro_f1"] == 0.5
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert 0.0 <= m["pr_auc"] <= 1.0

    # Single-class edge case returns NaN for ROC-AUC / PR-AUC cleanly instead of crashing.
    m_single = compute_classification_metrics(np.zeros(4), np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.isnan(m_single["roc_auc"])
    assert np.isnan(m_single["pr_auc"])


def test_evaluate_saved_models_on_fixture(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)

    def make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.array([1 if i % 4 == 0 else 0 for i in range(n)], dtype=np.int32)
        X = rng.normal(0.0, 0.1, size=(n, 201, 1)).astype(np.float32)
        for i in range(n):
            if y[i] == 1:
                X[i, 95:106, 0] -= 0.9
        return X, y

    X_train, y_train = make_split(24)
    X_val, y_val = make_split(12)
    X_test, y_test = make_split(12)
    raw_test = np.array(["PC" if v == 1 else "AFP" for v in y_test])

    splits = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "raw_labels_test": raw_test,
        "class_weights": {0: 0.67, 1: 2.0},
        "manifest": {"split_id": "fixture_eval"},
    }

    cfg = load_config()
    cfg["training"]["max_epochs"] = 1
    cfg["training"]["batch_size"] = 8
    cfg["training"]["latency_warmup_runs"] = 2
    cfg["training"]["latency_benchmark_runs"] = 5
    cfg["outputs"]["preprocessors_dir"] = str(tmp_path / "preprocessors")
    cfg["outputs"]["baselines_dir"] = str(tmp_path / "baselines")
    cfg["outputs"]["weights_manifest"] = str(tmp_path / "weights_manifest.json")
    cfg["outputs"]["plots_dir"] = str(tmp_path / "plots")
    cfg["outputs"]["metrics_table"] = str(tmp_path / "lab3_baselines_table.csv")

    train_single_baseline("cnn", cfg=cfg, splits=splits)
    df, _ = evaluate_saved_models(
        model_specs=[("cnn", "1D CNN", tmp_path / "baselines" / "cnn_best.keras")],
        cfg=cfg,
        splits=splits,
        generate_plots=True,
    )

    assert len(df) == 1
    assert df.loc[0, "total_params"] == 12609
    assert df.loc[0, "single_latency_ms"] > 0
    assert df.loc[0, "batch_throughput_sps"] > 0

    csv_df = pd.read_csv(tmp_path / "lab3_baselines_table.csv")
    assert len(csv_df) == 1
    for plot_name in (
        "accuracy_comparison.png",
        "macro_f1_comparison.png",
        "confusion_matrix_cnn.png",
        "roc_curves.png",
        "precision_recall_curves.png",
        "inference_performance.png",
    ):
        assert (tmp_path / "plots" / plot_name).exists()
