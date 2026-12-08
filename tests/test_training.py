"""Stage 4 unit tests for baseline training orchestration, manifest, and history plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import load_config
from src.baselines import load_keras_model
from src.baselines.train_baselines import plot_training_histories, train_single_baseline


def _synthetic_splits(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    def make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.array([1 if i % 4 == 0 else 0 for i in range(n)], dtype=np.int32)
        X = rng.normal(0.0, 0.1, size=(n, 201, 1)).astype(np.float32)
        for i in range(n):
            if y[i] == 1:
                X[i, 95:106, 0] -= 0.9
            X[i] -= np.median(X[i])
            X[i] /= max(abs(float(np.min(X[i]))), 1e-6)
        return X, y

    X_train, y_train = make_split(32)
    X_val, y_val = make_split(16)
    X_test, y_test = make_split(16)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "class_weights": {0: 0.67, 1: 2.0},
        "manifest": {"split_id": "synthetic_unit_test_split"},
    }


def test_train_single_baseline_manifest_and_reload(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["training"]["max_epochs"] = 2
    cfg["training"]["batch_size"] = 8
    cfg["outputs"]["preprocessors_dir"] = str(tmp_path / "preprocessors")
    cfg["outputs"]["baselines_dir"] = str(tmp_path / "baselines")
    cfg["outputs"]["weights_manifest"] = str(tmp_path / "weights_manifest.json")
    cfg["outputs"]["plots_dir"] = str(tmp_path / "plots")

    splits = _synthetic_splits()
    result = train_single_baseline("cnn", cfg=cfg, splits=splits)
    assert result["epochs_completed"] == 2
    assert 1 <= result["best_val_epoch"] <= 2

    best_keras = tmp_path / "baselines" / "cnn_best.keras"
    history_json = tmp_path / "baselines" / "cnn_history.json"
    manifest_json = tmp_path / "weights_manifest.json"
    assert best_keras.exists()
    assert history_json.exists()
    assert manifest_json.exists()

    reloaded = load_keras_model(best_keras)
    preds = reloaded.predict(splits["X_val"], verbose=0)
    assert preds.shape == (16, 1)

    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert "cnn" in manifest["baselines"]
    assert manifest["baselines"]["cnn"]["reload_verified"] is True

    # Incrementally add a second model and verify existing manifest entry is preserved.
    train_single_baseline("gru", cfg=cfg, splits=splits)
    manifest_after = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert set(manifest_after["baselines"].keys()) == {"cnn", "gru"}

    plot_path = plot_training_histories(
        baselines_dir=tmp_path / "baselines",
        output_path=tmp_path / "plots" / "training_history.png",
        model_keys=["cnn", "gru"],
    )
    assert plot_path is not None and plot_path.exists()
