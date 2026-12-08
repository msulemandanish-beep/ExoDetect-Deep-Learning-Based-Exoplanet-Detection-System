"""ExoDetect package configuration and reproducibility utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration relative to the project root."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path


def set_global_seed(seed: int = 42, enable_tf: bool = True) -> None:
    """Set deterministic random seeds across Python, NumPy, and optionally TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    if enable_tf:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
