"""Stage 3 unit tests for the proposed model training pipeline (test-set isolated)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src import load_config
from src.proposed_model import BinaryFocalLoss
from src.train_proposed import (
    load_train_val_splits,
    resolve_proposed_training_config,
    train_proposed_model,
)


def _synthetic_train_val(seed: int = 42, n_train: int = 32, n_val: int = 16) -> dict:
    rng = np.random.default_rng(seed)

    def make_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([1 if i % 4 == 0 else 0 for i in range(n)], dtype=np.int32)
        X = rng.normal(0.0, 0.08, size=(n, 201, 1)).astype(np.float32)
        for i in range(n):
            if y[i] == 1:
                X[i, 95:106, 0] -= 0.9
            X[i] -= np.median(X[i])
            X[i] /= max(abs(float(np.min(X[i]))), 1e-6)
        kepids = np.arange(1000, 1000 + n, dtype=np.int64)
        return X, y, kepids

    X_train, y_train, k_train = make_split(n_train)
    X_val, y_val, k_val = make_split(n_val)
    k_val = k_val + 10_000
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "kepids_train": k_train,
        "kepids_val": k_val,
        "manifest": {"split_id": "synthetic_stage3_split"},
    }


def test_proposed_training_config_and_focal_defaults() -> None:
    cfg = load_config()
    train_cfg = resolve_proposed_training_config(cfg)

    assert train_cfg["optimizer"] == "adam"
    assert float(train_cfg["learning_rate"]) == pytest.approx(0.001)
    assert float(train_cfg["clipnorm"]) == pytest.approx(1.0)
    assert int(train_cfg["batch_size"]) == 32
    assert int(train_cfg["max_epochs"]) == 50
    assert int(train_cfg["early_stopping_patience"]) == 7
    assert train_cfg["early_stopping_monitor"] == "val_loss"
    assert train_cfg["loss"] == "binary_focal_loss"
    assert bool(train_cfg["use_class_weights"]) is False

    fl = cfg["focal_loss"]
    assert float(fl["gamma"]) == pytest.approx(2.0)
    assert float(fl["alpha"]) == pytest.approx(0.75)
    assert bool(fl["use_class_weights"]) is False


def test_locked_train_val_splits_isolation_and_zero_overlap() -> None:
    splits = load_train_val_splits()
    assert set(splits.keys()) == {
        "X_train",
        "y_train",
        "X_val",
        "y_val",
        "kepids_train",
        "kepids_val",
        "manifest",
    }
    assert splits["X_train"].shape == (11021, 201, 1)
    assert splits["X_val"].shape == (2358, 201, 1)
    assert len(set(splits["kepids_train"].tolist()) & set(splits["kepids_val"].tolist())) == 0


def test_load_train_val_splits_rejects_kepid_overlap(tmp_path: Path) -> None:
    cfg = load_config()
    proc_dir = tmp_path / "processed"
    prep_dir = tmp_path / "preprocessors"
    proc_dir.mkdir()
    prep_dir.mkdir()

    X = np.random.default_rng(7).normal(0.0, 0.2, size=(6, 201, 1)).astype(np.float32)
    y = np.array([1, 0, 1, 0, 0, 1], dtype=np.int32)
    np.savez(proc_dir / "exoplanet_local_view.npz", X=X, y=y)
    np.savez(
        prep_dir / "split_indices.npz",
        train_idx=np.array([0, 1, 2], dtype=np.int64),
        val_idx=np.array([3, 4], dtype=np.int64),
        train_kepids=np.array([101, 102, 103], dtype=np.int64),
        val_kepids=np.array([103, 104], dtype=np.int64),  # deliberate kepid overlap
    )
    (prep_dir / "data_manifest.json").write_text(json.dumps({"split_id": "bad"}), encoding="utf-8")

    cfg["data"]["processed_dir"] = str(proc_dir)
    cfg["outputs"]["preprocessors_dir"] = str(prep_dir)

    with pytest.raises(RuntimeError, match="kepid leakage"):
        load_train_val_splits(cfg)


def test_train_proposed_pipeline_outputs_manifest_and_skip_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config()
    cfg["proposed_training"]["max_epochs"] = 3
    cfg["proposed_training"]["batch_size"] = 8
    cfg["outputs"]["preprocessors_dir"] = str(tmp_path / "preprocessors")
    cfg["outputs"]["proposed_dir"] = str(tmp_path / "saved_models" / "proposed")
    cfg["outputs"]["proposed_history_csv"] = str(tmp_path / "experiments" / "lab4_proposed_history.csv")
    cfg["outputs"]["plots_dir"] = str(tmp_path / "experiments" / "plots")
    manifest_path = tmp_path / "saved_models" / "weights_manifest.json"
    cfg["outputs"]["weights_manifest"] = str(manifest_path)

    # Seed a pre-existing Week 1 baseline entry and confirm it stays intact.
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_sentinel = {"cnn": {"model_name": "1D CNN", "total_params": 12609}}
    manifest_path.write_text(json.dumps({"baselines": baseline_sentinel}), encoding="utf-8")

    observed_class_weights: list[object] = []
    orig_fit = tf.keras.Model.fit

    def spy_fit(self, *args, **kwargs):
        observed_class_weights.append(kwargs.get("class_weight"))
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(tf.keras.Model, "fit", spy_fit)

    train_val = _synthetic_train_val()
    res = train_proposed_model(cfg=cfg, train_val_data=train_val, skip_existing=False, generate_plots=True)

    assert observed_class_weights == [None]
    assert res["skipped"] is False

    best_keras = tmp_path / "saved_models" / "proposed" / "best_model.keras"
    hist_csv = tmp_path / "experiments" / "lab4_proposed_history.csv"
    assert best_keras.exists() and best_keras.stat().st_size > 10_000
    assert hist_csv.exists()

    hist_df = pd.read_csv(hist_csv)
    assert len(hist_df) == 3
    assert {"epoch", "loss", "accuracy", "auc", "pr_auc", "val_loss", "val_accuracy"}.issubset(
        hist_df.columns
    )

    for plot_name in (
        "lab4_proposed_loss.png",
        "lab4_proposed_accuracy.png",
        "lab4_proposed_history.png",
    ):
        assert (tmp_path / "experiments" / "plots" / plot_name).exists()

    # Best checkpoint on disk must match recorded best_val_loss via ModelCheckpoint + EarlyStopping.
    reloaded = tf.keras.models.load_model(
        best_keras, custom_objects={"BinaryFocalLoss": BinaryFocalLoss}, compile=True
    )
    eval_loss = float(reloaded.evaluate(train_val["X_val"], train_val["y_val"], verbose=0)[0])
    assert eval_loss == pytest.approx(float(hist_df["val_loss"].min()), abs=1e-4)

    # Manifest retains Week 1 baselines untouched while adding proposed entry.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["baselines"] == baseline_sentinel
    assert manifest["proposed"]["architecture"] == "exodetect_res_se_cnn"
    assert manifest["proposed"]["total_params"] == 36825
    assert manifest["proposed"]["loss_config"]["name"] == "BinaryFocalLoss"
    assert manifest["proposed"]["training_config"]["use_class_weights"] is False
    assert manifest["proposed"]["reload_verified"] is True

    # skip_existing=True must reuse saved artifacts without calling fit again.
    res_skip = train_proposed_model(cfg=cfg, train_val_data=train_val, skip_existing=True)
    assert res_skip["skipped"] is True
    assert len(observed_class_weights) == 1
