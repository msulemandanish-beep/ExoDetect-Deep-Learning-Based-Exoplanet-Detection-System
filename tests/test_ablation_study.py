"""Stage 4 unit tests for the controlled sequential ablation study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src import load_config
from src.ablation_study import (
    _build_loss_for_variant,
    compare_stage3_with_variant_a,
    get_ablation_variants,
    run_ablation_study,
)
from src.proposed_model import BinaryFocalLoss, count_model_parameters
from src.train_proposed import load_train_val_splits


def _synthetic_train_val(seed: int = 42, n_train: int = 24, n_val: int = 12) -> dict:
    rng = np.random.default_rng(seed)

    def make_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([1 if i % 4 == 0 else 0 for i in range(n)], dtype=np.int32)
        X = rng.normal(0.0, 0.08, size=(n, 201, 1)).astype(np.float32)
        for i in range(n):
            if y[i] == 1:
                X[i, 95:106, 0] -= 0.9
            X[i] -= np.median(X[i])
            X[i] /= max(abs(float(np.min(X[i]))), 1e-6)
        kepids = np.arange(2000, 2000 + n, dtype=np.int64)
        return X, y, kepids

    X_train, y_train, k_train = make_split(n_train)
    X_val, y_val, k_val = make_split(n_val)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "kepids_train": k_train,
        "kepids_val": k_val + 10_000,
        "manifest": {"split_id": "synthetic_stage4_split"},
    }


def test_ablation_configs_and_loss_definitions() -> None:
    cfg = load_config()
    assert bool(cfg["ablation"]["use_class_weights"]) is False

    variants = get_ablation_variants(cfg)
    assert list(variants.keys()) == [
        "full_res_se_focal",
        "no_se_focal",
        "no_residual_focal",
        "full_res_se_bce",
    ]

    expected = {
        "full_res_se_focal": (True, True, True, "full_res_se_focal.keras"),
        "no_se_focal": (True, False, True, "no_se_focal.keras"),
        "no_residual_focal": (False, True, True, "no_residual_focal.keras"),
        "full_res_se_bce": (True, True, False, "full_res_se_bce.keras"),
    }
    for key, (res, se, focal, ckpt) in expected.items():
        spec = variants[key]
        assert bool(spec["use_residual"]) is res
        assert bool(spec["use_se"]) is se
        assert bool(spec["use_focal_loss"]) is focal
        assert spec["checkpoint_name"] == ckpt

        loss_obj, _ = _build_loss_for_variant(use_focal_loss=focal, cfg=cfg)
        if focal:
            assert isinstance(loss_obj, BinaryFocalLoss)
            assert loss_obj.gamma == pytest.approx(2.0)
            assert loss_obj.alpha == pytest.approx(0.75)
        else:
            assert isinstance(loss_obj, tf.keras.losses.BinaryCrossentropy)


def test_ablation_uses_locked_splits_with_zero_kepid_overlap() -> None:
    splits = load_train_val_splits()
    assert len(splits["X_train"]) == 11021
    assert len(splits["X_val"]) == 2358
    assert len(set(splits["kepids_train"].tolist()) & set(splits["kepids_val"].tolist())) == 0


def test_ablation_study_end_to_end_on_synthetic_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config()
    cfg["proposed_training"]["max_epochs"] = 2
    cfg["proposed_training"]["batch_size"] = 8
    cfg["outputs"]["preprocessors_dir"] = str(tmp_path / "preprocessors")
    cfg["outputs"]["proposed_dir"] = str(tmp_path / "saved_models" / "proposed")
    cfg["outputs"]["ablations_dir"] = str(tmp_path / "saved_models" / "ablations")
    cfg["outputs"]["ablation_histories_dir"] = str(tmp_path / "experiments" / "ablation_histories")
    cfg["outputs"]["ablation_results_csv"] = str(tmp_path / "experiments" / "lab4_ablation_results.csv")
    cfg["outputs"]["plots_dir"] = str(tmp_path / "experiments" / "plots")
    manifest_path = tmp_path / "saved_models" / "weights_manifest.json"
    cfg["outputs"]["weights_manifest"] = str(manifest_path)

    # Seed sentinel baseline & Stage 3 proposed entries to verify preservation.
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_baselines = {"cnn": {"total_params": 12609}}
    sentinel_proposed = {"model_key": "proposed", "total_params": 36825}
    manifest_path.write_text(
        json.dumps({"baselines": sentinel_baselines, "proposed": sentinel_proposed}),
        encoding="utf-8",
    )

    observed_class_weights: list[object] = []
    orig_fit = tf.keras.Model.fit

    def spy_fit(self, *args, **kwargs):
        observed_class_weights.append(kwargs.get("class_weight"))
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(tf.keras.Model, "fit", spy_fit)

    train_val = _synthetic_train_val()
    out = run_ablation_study(
        cfg=cfg,
        train_val_data=train_val,
        skip_existing=False,
        generate_plots=True,
    )

    # All four sequential runs must use class_weight=None.
    assert observed_class_weights == [None, None, None, None]

    results_csv = Path(out["results_csv_path"])
    assert results_csv.exists()
    df = pd.read_csv(results_csv)
    assert len(df) == 4
    expected_cols = {
        "variant_key",
        "variant_name",
        "residual_enabled",
        "se_enabled",
        "loss_function",
        "total_params",
        "trainable_params",
        "best_epoch",
        "best_val_loss",
        "val_accuracy",
        "val_macro_precision",
        "val_macro_recall",
        "val_macro_f1",
        "val_pc_precision",
        "val_pc_recall",
        "val_roc_auc",
        "val_pr_auc",
        "training_duration_sec",
        "checkpoint_size_mb",
        "checkpoint_path",
    }
    assert expected_cols.issubset(df.columns)

    expected_params = {
        "full_res_se_focal": 36825,
        "no_se_focal": 34145,
        "no_residual_focal": 34521,
        "full_res_se_bce": 36825,
    }
    expected_ckpts = {
        "full_res_se_focal": "full_res_se_focal.keras",
        "no_se_focal": "no_se_focal.keras",
        "no_residual_focal": "no_residual_focal.keras",
        "full_res_se_bce": "full_res_se_bce.keras",
    }
    for key, ckpt_name in expected_ckpts.items():
        ckpt = tmp_path / "saved_models" / "ablations" / ckpt_name
        hist = tmp_path / "experiments" / "ablation_histories" / f"{key}_history.csv"
        assert ckpt.exists() and ckpt.stat().st_size > 10_000
        assert hist.exists()
        reloaded = tf.keras.models.load_model(
            ckpt, custom_objects={"BinaryFocalLoss": BinaryFocalLoss}, compile=True
        )
        assert count_model_parameters(reloaded)["total_params"] == expected_params[key]
        layers = {l.name for l in reloaded.layers}
        if key == "no_se_focal":
            assert "se1_scale" not in layers and "res1_add" in layers
        elif key == "no_residual_focal":
            assert "res1_add" not in layers and "se1_scale" in layers
        else:
            assert "res1_add" in layers and "se1_scale" in layers
        if key == "full_res_se_bce":
            assert isinstance(reloaded.loss, tf.keras.losses.BinaryCrossentropy)
        else:
            assert isinstance(reloaded.loss, BinaryFocalLoss)

    assert Path(out["comparison_plot_path"]).exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["baselines"] == sentinel_baselines
    assert manifest["proposed"] == sentinel_proposed
    assert set(manifest["ablations"].keys()) == set(expected_ckpts.keys())

    # Verify Stage 3 vs Variant A comparison helper works when Stage 3 checkpoint exists.
    proposed_dir = tmp_path / "saved_models" / "proposed"
    proposed_dir.mkdir(parents=True, exist_ok=True)
    ckpt_a = tmp_path / "saved_models" / "ablations" / "full_res_se_focal.keras"
    (proposed_dir / "best_model.keras").write_bytes(ckpt_a.read_bytes())
    cmp_res = compare_stage3_with_variant_a(cfg, train_val)
    assert cmp_res is not None
    assert cmp_res["max_abs_prob_diff"] == pytest.approx(0.0, abs=1e-6)
    assert cmp_res["label_agreement_rate"] == pytest.approx(1.0)
