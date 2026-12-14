"""Stage 1 unit tests for services/model_loader.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import tensorflow as tf

from services.model_loader import (
    discover_models,
    get_cached_predictor,
    get_default_model_key,
    get_model_spec,
    load_keras_checkpoint,
)


def test_discover_models_returns_all_five_with_proposed_default() -> None:
    models = discover_models()
    keys = [m["key"] for m in models]
    assert keys == ["proposed", "cnn", "lstm", "gru", "bilstm"]
    assert all(m["available"] is True for m in models)
    assert get_default_model_key(models) == "proposed"

    proposed_meta = next(m for m in models if m["key"] == "proposed")
    assert proposed_meta["supports_live_shap"] is True
    assert proposed_meta["total_params"] == 36825
    for b_key in ("cnn", "lstm", "gru", "bilstm"):
        b_meta = next(m for m in models if m["key"] == b_key)
        assert b_meta["supports_live_shap"] is False


def test_discover_models_marks_missing_checkpoint_unavailable(tmp_path: Path) -> None:
    # Copy only weights_manifest absent empty dir -> all checkpoints reported unavailable cleanly.
    models = discover_models(base_dir=tmp_path)
    assert all(m["available"] is False for m in models)
    assert all(m["status"] == "missing" for m in models)
    with pytest.raises(RuntimeError, match="No trained model checkpoints"):
        get_default_model_key(models)


def test_load_keras_checkpoint_valid_missing_corrupted_and_incompatible(tmp_path: Path) -> None:
    # Valid checkpoints (Proposed + CNN baseline)
    proposed = load_keras_checkpoint("saved_models/proposed/best_model.keras")
    assert tuple(proposed.input_shape) == (None, 201, 1)
    assert tuple(proposed.output_shape) == (None, 1)

    cnn = load_keras_checkpoint("saved_models/baselines/cnn_best.keras")
    assert tuple(cnn.input_shape) == (None, 201, 1)

    # Missing file
    with pytest.raises(FileNotFoundError):
        load_keras_checkpoint(tmp_path / "does_not_exist.keras")

    # Empty / corrupted file
    empty_ckpt = tmp_path / "empty.keras"
    empty_ckpt.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty/corrupted"):
        load_keras_checkpoint(empty_ckpt)

    corrupt_ckpt = tmp_path / "corrupt.keras"
    corrupt_ckpt.write_bytes(b"not a valid keras archive")
    with pytest.raises(RuntimeError, match="Failed to load model checkpoint"):
        load_keras_checkpoint(corrupt_ckpt)

    # Shape-incompatible saved model
    bad_shape_ckpt = tmp_path / "bad_shape.keras"
    bad_model = tf.keras.Sequential([tf.keras.layers.Input(shape=(50, 1)), tf.keras.layers.Dense(1)])
    bad_model.save(bad_shape_ckpt)
    with pytest.raises(ValueError, match="Incompatible checkpoint input shape"):
        load_keras_checkpoint(bad_shape_ckpt)


def test_get_model_spec_and_predictor_error_handling(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported model"):
        get_model_spec("transformer_xyz")

    with pytest.raises(FileNotFoundError, match="unavailable"):
        get_cached_predictor("proposed", base_dir=tmp_path, use_cache=False)
