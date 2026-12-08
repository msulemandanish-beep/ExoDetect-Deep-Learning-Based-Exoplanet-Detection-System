"""Stage 3 unit tests for all four baseline TensorFlow/Keras architectures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src import load_config, set_global_seed
from src.baselines import (
    BASELINE_BUILDERS,
    build_baseline_model,
    count_model_parameters,
    load_keras_model,
)


@pytest.mark.parametrize("model_name", list(BASELINE_BUILDERS.keys()))
def test_baseline_construction_forward_and_reload(model_name: str, tmp_path: Path) -> None:
    set_global_seed(42, enable_tf=True)
    cfg = load_config()
    model = build_baseline_model(model_name, cfg=cfg)

    assert tuple(model.input_shape) == (None, 201, 1)
    assert tuple(model.output_shape) == (None, 1)

    params = count_model_parameters(model)
    assert params["total_params"] > 0
    assert params["trainable_params"] == params["total_params"]
    assert params["non_trainable_params"] == 0

    rng = np.random.default_rng(42)
    x_batch = rng.normal(0.0, 0.3, size=(4, 201, 1)).astype(np.float32)
    probs = model.predict(x_batch, verbose=0)
    assert probs.shape == (4, 1)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    x_single = x_batch[:1]
    p_single = model.predict(x_single, verbose=0)
    assert p_single.shape == (1, 1)

    save_path = tmp_path / f"{model_name}_test.keras"
    model.save(save_path)
    assert save_path.exists()

    reloaded = load_keras_model(save_path)
    probs_reloaded = reloaded.predict(x_batch, verbose=0)
    np.testing.assert_allclose(probs, probs_reloaded, rtol=1e-5, atol=1e-6)


def test_unknown_baseline_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown baseline model"):
        build_baseline_model("transformer")
