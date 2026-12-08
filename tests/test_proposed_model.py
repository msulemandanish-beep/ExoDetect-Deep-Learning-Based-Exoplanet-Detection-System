"""Stage 2 unit tests for the proposed Residual SE-Attention 1D CNN and BinaryFocalLoss."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src import load_config, set_global_seed
from src.proposed_model import (
    BinaryFocalLoss,
    build_focal_loss,
    build_proposed_model_from_config,
    count_model_parameters,
    load_proposed_model,
    save_architecture_diagram,
    summarize_architecture,
)


def test_proposed_model_construction_and_parameter_counts() -> None:
    set_global_seed(42, enable_tf=True)
    cfg = load_config()
    model = build_proposed_model_from_config(cfg)

    assert model.name == "exodetect_res_se_cnn"
    assert tuple(model.input_shape) == (None, 201, 1)
    assert tuple(model.output_shape) == (None, 1)

    params = count_model_parameters(model)
    assert params["total_params"] == 36825
    assert params["trainable_params"] == 36249
    assert params["non_trainable_params"] == 576


@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_proposed_model_batch_sizes_and_probability_bounds(batch_size: int) -> None:
    set_global_seed(42, enable_tf=True)
    model = build_proposed_model_from_config()

    rng = np.random.default_rng(batch_size)
    x = rng.normal(0.0, 0.3, size=(batch_size, 201, 1)).astype(np.float32)
    probs = model(x, training=False).numpy()

    assert probs.shape == (batch_size, 1)
    assert probs.dtype == np.float32
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


@pytest.mark.parametrize(
    ("use_residual", "use_se", "expected_total"),
    [
        (True, True, 36825),
        (True, False, 34145),
        (False, True, 34521),
        (False, False, 31841),
    ],
)
def test_ablation_component_toggles(
    use_residual: bool,
    use_se: bool,
    expected_total: int,
) -> None:
    model = build_proposed_model_from_config(use_residual=use_residual, use_se=use_se)
    layer_names = {layer.name for layer in model.layers}

    assert ("res1_add" in layer_names) is use_residual
    assert ("res2_add" in layer_names) is use_residual
    assert ("res2_proj_conv" in layer_names) is use_residual
    assert ("se1_scale" in layer_names) is use_se
    assert ("se2_scale" in layer_names) is use_se

    assert count_model_parameters(model)["total_params"] == expected_total

    x = np.zeros((4, 201, 1), dtype=np.float32)
    out = model(x, training=False).numpy()
    assert out.shape == (4, 1)
    assert np.all(np.isfinite(out))


def test_binary_focal_loss_stability_shapes_and_equivalence() -> None:
    loss_fn = build_focal_loss()
    assert isinstance(loss_fn, BinaryFocalLoss)
    assert loss_fn.gamma == pytest.approx(2.0)
    assert loss_fn.alpha == pytest.approx(0.75)

    # Extreme predictions at 0.0 and 1.0 must produce finite losses and gradients.
    y_true_2d = tf.constant([[0.0], [1.0], [1.0], [0.0]], dtype=tf.float32)
    y_true_1d = tf.constant([0.0, 1.0, 1.0, 0.0], dtype=tf.float32)
    y_extreme = tf.Variable([[0.0], [1.0], [1e-12], [1.0 - 1e-12]], dtype=tf.float32)

    with tf.GradientTape() as tape:
        loss_val_2d = loss_fn(y_true_2d, y_extreme)
    grads = tape.gradient(loss_val_2d, y_extreme)

    assert np.isfinite(float(loss_val_2d.numpy()))
    assert float(loss_val_2d.numpy()) >= 0.0
    assert np.all(np.isfinite(grads.numpy()))

    # 1D and 2D target shapes must produce identical scalar loss (no batch broadcasting).
    loss_val_1d = loss_fn(y_true_1d, y_extreme)
    assert float(loss_val_1d.numpy()) == pytest.approx(float(loss_val_2d.numpy()), abs=1e-6)

    # Logits mode stability on large magnitude logits.
    logits_loss = BinaryFocalLoss(gamma=2.0, alpha=0.75, from_logits=True)
    y_logits = tf.Variable([[-100.0], [100.0], [-50.0], [50.0]], dtype=tf.float32)
    with tf.GradientTape() as tape2:
        lv_logits = logits_loss(y_true_2d, y_logits)
    grads_logits = tape2.gradient(lv_logits, y_logits)
    assert np.isfinite(float(lv_logits.numpy()))
    assert np.all(np.isfinite(grads_logits.numpy()))

    # gamma=0.0 and alpha=None must match unweighted binary cross-entropy.
    fl_bce = BinaryFocalLoss(gamma=0.0, alpha=None)
    probs = tf.constant([[0.15], [0.85], [0.40], [0.60]], dtype=tf.float32)
    bce_ref = tf.keras.losses.BinaryCrossentropy()(y_true_2d, probs)
    assert float(fl_bce(y_true_2d, probs).numpy()) == pytest.approx(float(bce_ref.numpy()), abs=1e-6)

    with pytest.raises(ValueError):
        BinaryFocalLoss(gamma=-0.5)
    with pytest.raises(ValueError):
        BinaryFocalLoss(alpha=1.2)


def test_save_and_reload_compiled_model_in_fresh_process(tmp_path: Path) -> None:
    set_global_seed(42, enable_tf=True)
    model = build_proposed_model_from_config()
    loss_fn = build_focal_loss()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss=loss_fn)

    rng = np.random.default_rng(42)
    x_batch = rng.normal(0.0, 0.25, size=(6, 201, 1)).astype(np.float32)
    preds_before = model.predict(x_batch, verbose=0)

    save_path = tmp_path / "proposed_test.keras"
    x_path = tmp_path / "x_batch.npy"
    p_path = tmp_path / "preds_before.npy"
    model.save(save_path)
    np.save(x_path, x_batch)
    np.save(p_path, preds_before)

    # Same-process reload via helper.
    reloaded = load_proposed_model(save_path, compile_model=True)
    assert isinstance(reloaded.loss, BinaryFocalLoss)
    preds_after = reloaded.predict(x_batch, verbose=0)
    np.testing.assert_allclose(preds_before, preds_after, rtol=1e-6, atol=1e-6)

    # Fresh Python process reload without custom helper imports beyond src.proposed_model registration.
    script = (
        "import numpy as np, tensorflow as tf, src.proposed_model; "
        f"m = tf.keras.models.load_model(r'{save_path}'); "
        f"x = np.load(r'{x_path}'); "
        f"ref = np.load(r'{p_path}'); "
        "out = m.predict(x, verbose=0); "
        "diff = float(np.max(np.abs(out - ref))); "
        "assert diff < 1e-6, f'diff={diff}'; "
        "print(f'FRESH_RELOAD_MAX_DIFF:{diff:.8e}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "FRESH_RELOAD_MAX_DIFF:" in proc.stdout


def test_architecture_summary_and_diagram_generation(tmp_path: Path) -> None:
    model = build_proposed_model_from_config()
    summary = summarize_architecture(model)
    assert summary["total_params"] == 36825
    assert summary["input_shape"] == "(None, 201, 1)"
    assert summary["output_shape"] == "(None, 1)"

    out_png = tmp_path / "arch_test.png"
    saved = save_architecture_diagram(model, out_png)
    assert saved.exists()
    assert saved.stat().st_size > 10_000
