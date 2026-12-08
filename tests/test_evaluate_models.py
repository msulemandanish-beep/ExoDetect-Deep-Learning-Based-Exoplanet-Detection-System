"""Stage 5 unit tests for unified held-out test evaluation and 5-case failure audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import load_config
from src.evaluate_models import (
    get_unified_model_specs,
    load_locked_test_split,
    run_unified_evaluation,
    select_failure_cases,
)
from src.metrics import compute_classification_metrics
from src.proposed_model import BinaryFocalLoss, build_proposed_model_from_config


def test_locked_test_split_integrity_and_zero_overlap() -> None:
    split = load_locked_test_split()
    y_test = split["y_test"]
    assert split["X_test"].shape == (2358, 201, 1)
    assert y_test.shape == (2358,)
    assert split["unique_test_kepids"] == 1480
    assert int(np.sum(y_test == 1)) == 540
    assert int(np.sum(y_test == 0)) == 1818
    assert split["verified_kepid_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }


def test_load_locked_test_split_rejects_kepid_leakage(tmp_path: Path) -> None:
    cfg = load_config()
    proc_dir = tmp_path / "processed"
    prep_dir = tmp_path / "preprocessors"
    proc_dir.mkdir()
    prep_dir.mkdir()

    X = np.random.default_rng(11).normal(0.0, 0.2, size=(6, 201, 1)).astype(np.float32)
    y = np.array([1, 0, 1, 0, 0, 1], dtype=np.int32)
    np.savez(proc_dir / "exoplanet_local_view.npz", X=X, y=y)
    np.savez(
        prep_dir / "split_indices.npz",
        train_idx=np.array([0, 1], dtype=np.int64),
        val_idx=np.array([2, 3], dtype=np.int64),
        test_idx=np.array([4, 5], dtype=np.int64),
        train_kepids=np.array([1001, 1002], dtype=np.int64),
        val_kepids=np.array([1003, 1004], dtype=np.int64),
        test_kepids=np.array([1002, 1005], dtype=np.int64),  # deliberate train-test overlap
        raw_labels_test=np.array(["AFP", "PC"], dtype=str),
    )
    (prep_dir / "data_manifest.json").write_text(json.dumps({"split_id": "leak"}), encoding="utf-8")

    cfg["data"]["processed_dir"] = str(proc_dir)
    cfg["outputs"]["preprocessors_dir"] = str(prep_dir)

    with pytest.raises(RuntimeError, match="Target kepid leakage detected"):
        load_locked_test_split(cfg)


def test_probability_metrics_threshold_and_confusion_matrix() -> None:
    # Exact threshold 0.5 boundary + continuous probabilities vs binary predictions for AUC.
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    y_prob = np.array([0.10, 0.20, 0.85, 0.45, 0.50, 0.90], dtype=np.float64)
    # Predictions at 0.5 -> [0, 0, 1, 0, 1, 1]: TN=2, FP=1, FN=1, TP=2
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["pc_precision"] == pytest.approx(2 / 3)
    assert m["pc_recall"] == pytest.approx(2 / 3)
    assert np.array_equal(m["confusion_matrix"], np.array([[2, 1], [1, 2]]))

    # Analytical ROC-AUC for continuous probs = 7/9 (beats hard-thresholded 0.6667)
    assert m["roc_auc"] == pytest.approx(7.0 / 9.0)
    m_hard = compute_classification_metrics(y_true, (y_prob >= 0.5).astype(float), threshold=0.5)
    assert m["roc_auc"] > m_hard["roc_auc"]
    assert m["pr_auc"] > m_hard["pr_auc"]


def test_select_failure_cases_distinct_kepids_and_backfill() -> None:
    rng = np.random.default_rng(42)
    X_test = rng.normal(0.0, 0.2, size=(8, 201, 1)).astype(np.float32)
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 0], dtype=np.int32)
    # Two FPs share kepid=9001, plus two more FPs (9002, 9003) and two FNs (9004, 9005).
    y_prob = np.array([0.92, 0.89, 0.81, 0.77, 0.12, 0.25, 0.88, 0.10], dtype=np.float64)
    kepids = np.array([9001, 9001, 9002, 9003, 9004, 9005, 9006, 9007], dtype=np.int64)
    test_idx = np.arange(100, 108, dtype=np.int64)
    raw = np.array(["AFP", "NTP", "AFP", "AFP", "PC", "PC", "PC", "NTP"])

    res = select_failure_cases(
        y_true=y_true,
        y_prob=y_prob,
        raw_labels=raw,
        test_kepids=kepids,
        test_idx=test_idx,
        X_test=X_test,
        threshold=0.5,
        max_cases=5,
        target_fp=3,
        target_fn=2,
    )
    assert res["total_fp_available"] == 4
    assert res["total_fn_available"] == 2
    assert res["distinct_kepids_selected"] == 5
    cases = res["cases"]
    assert len(cases) == 5
    assert [c["kepid"] for c in cases] == [9001, 9002, 9003, 9004, 9005]
    assert [c["error_type"] for c in cases] == [
        "False Positive",
        "False Positive",
        "False Positive",
        "False Negative",
        "False Negative",
    ]

    # When zero FNs exist, must cleanly backfill remaining slots with FPs.
    res_fp_only = select_failure_cases(
        y_true=np.zeros(6, dtype=np.int32),
        y_prob=np.array([0.9, 0.85, 0.8, 0.75, 0.7, 0.1]),
        raw_labels=np.array(["AFP"] * 6),
        test_kepids=np.arange(1, 7, dtype=np.int64),
        test_idx=np.arange(6, dtype=np.int64),
        X_test=X_test[:6],
        max_cases=5,
    )
    assert res_fp_only["total_fn_available"] == 0
    assert len(res_fp_only["cases"]) == 5
    assert all(c["error_type"] == "False Positive" for c in res_fp_only["cases"])


def test_unified_evaluation_outputs_and_manifest_preservation(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["training"]["batch_size"] = 8
    cfg["training"]["latency_warmup_runs"] = 1
    cfg["training"]["latency_benchmark_runs"] = 2

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True)
    m_base = build_proposed_model_from_config(cfg, use_residual=False, use_se=False, name="toy_cnn")
    m_base.compile(optimizer="adam", loss="binary_crossentropy")
    p_base = ckpt_dir / "cnn.keras"
    m_base.save(p_base)

    m_prop = build_proposed_model_from_config(cfg, use_residual=True, use_se=True, name="toy_prop")
    m_prop.compile(optimizer="adam", loss=BinaryFocalLoss(gamma=2.0, alpha=0.75))
    p_prop = ckpt_dir / "proposed.keras"
    m_prop.save(p_prop)

    # Tiny synthetic test split containing both FPs and FNs regardless of untrained weights.
    rng = np.random.default_rng(7)
    X_test = rng.normal(0.0, 0.25, size=(12, 201, 1)).astype(np.float32)
    y_test = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int32)
    test_split = {
        "X_test": X_test,
        "y_test": y_test,
        "test_idx": np.arange(12, dtype=np.int64),
        "test_kepids": np.arange(5000, 5012, dtype=np.int64),
        "raw_labels_test": np.array(["AFP"] * 6 + ["PC"] * 6),
        "unique_test_kepids": 12,
        "verified_kepid_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "data_manifest": {"split_id": "synthetic_eval_split"},
    }

    manifest_path = tmp_path / "weights_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "baselines": {"cnn": {"best_val_epoch": 5, "best_val_accuracy": 0.9}},
                "proposed": {"best_val_epoch": 3, "best_val_accuracy": 0.91},
                "ablations": {"no_se_focal": {"best_val_epoch": 11}},
            }
        ),
        encoding="utf-8",
    )

    cfg["outputs"]["weights_manifest"] = str(manifest_path)
    cfg["outputs"]["test_results_csv"] = str(tmp_path / "lab4_test_results.csv")
    cfg["outputs"]["test_results_json"] = str(tmp_path / "lab4_test_results.json")
    cfg["outputs"]["failure_cases_csv"] = str(tmp_path / "lab4_failure_cases.csv")
    cfg["outputs"]["failure_cases_dir"] = str(tmp_path / "failure_cases")
    cfg["outputs"]["plots_dir"] = str(tmp_path / "plots")

    specs = [
        {
            "model_key": "cnn",
            "display_name": "1D CNN",
            "role": "baseline",
            "is_supplementary": False,
            "manifest_section": "baselines",
            "manifest_key": "cnn",
            "checkpoint_path": p_base,
        },
        {
            "model_key": "proposed",
            "display_name": "Proposed Residual SE CNN",
            "role": "proposed",
            "is_supplementary": False,
            "manifest_section": "proposed",
            "manifest_key": None,
            "checkpoint_path": p_prop,
        },
    ]

    out = run_unified_evaluation(
        cfg=cfg,
        test_split=test_split,
        model_specs=specs,
        generate_plots=True,
    )

    df = pd.read_csv(out["results_csv_path"])
    assert len(df) == 2
    assert {"accuracy", "macro_f1", "roc_auc", "pr_auc", "single_latency_ms", "batch_throughput_sps"}.issubset(df.columns)
    assert Path(out["results_json_path"]).exists()
    assert Path(out["failure_cases_csv_path"]).exists()

    for plot_key in ("metrics_comparison", "confusion_matrices", "roc_curves", "pr_curves", "efficiency_comparison"):
        assert Path(out["plots"][plot_key]).exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["baselines"]["cnn"]["best_val_epoch"] == 5
    assert "test_evaluation" in manifest["baselines"]["cnn"]
    assert manifest["proposed"]["best_val_epoch"] == 3
    assert "test_evaluation" in manifest["proposed"]
    assert manifest["ablations"]["no_se_focal"]["best_val_epoch"] == 11
    assert "test_evaluation_summary" in manifest


def test_unified_model_specs_cover_all_six_checkpoints() -> None:
    specs = get_unified_model_specs()
    assert len(specs) == 6
    assert [s["model_key"] for s in specs] == ["cnn", "lstm", "gru", "bilstm", "proposed", "no_se_focal"]
    for spec in specs:
        assert Path(spec["checkpoint_path"]).exists()
