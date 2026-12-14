"""Model discovery, compatibility validation, and cached loading for ExoDetect UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tensorflow as tf

from src import PROJECT_ROOT, load_config, resolve_path
from src.proposed_model import load_proposed_model

try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional outside Streamlit runtime
    st = None  # type: ignore[assignment]


MODEL_REGISTRY_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "proposed",
        "display_name": "Proposed Residual SE-Attention CNN",
        "role": "Proposed Model (Week 2)",
        "manifest_section": "proposed",
        "manifest_key": None,
        "checkpoint_rel_path": "saved_models/proposed/best_model.keras",
        "supports_live_shap": True,
        "is_default": True,
        "architecture_summary": "1D Conv stem + 2 residual conv blocks + SE attention + Focal Loss",
    },
    {
        "key": "cnn",
        "display_name": "1D CNN (Baseline)",
        "role": "Baseline (Week 1)",
        "manifest_section": "baselines",
        "manifest_key": "cnn",
        "checkpoint_rel_path": "saved_models/baselines/cnn_best.keras",
        "supports_live_shap": False,
        "is_default": False,
        "architecture_summary": "Two Conv1D + MaxPooling1D blocks with GlobalAveragePooling1D",
    },
    {
        "key": "lstm",
        "display_name": "LSTM (Baseline)",
        "role": "Baseline (Week 1)",
        "manifest_section": "baselines",
        "manifest_key": "lstm",
        "checkpoint_rel_path": "saved_models/baselines/lstm_best.keras",
        "supports_live_shap": False,
        "is_default": False,
        "architecture_summary": "Single LSTM(32) recurrent sequence classifier",
    },
    {
        "key": "gru",
        "display_name": "GRU (Baseline)",
        "role": "Baseline (Week 1)",
        "manifest_section": "baselines",
        "manifest_key": "gru",
        "checkpoint_rel_path": "saved_models/baselines/gru_best.keras",
        "supports_live_shap": False,
        "is_default": False,
        "architecture_summary": "Single GRU(32) recurrent sequence classifier",
    },
    {
        "key": "bilstm",
        "display_name": "BiLSTM (Baseline)",
        "role": "Baseline (Week 1)",
        "manifest_section": "baselines",
        "manifest_key": "bilstm",
        "checkpoint_rel_path": "saved_models/baselines/bilstm_best.keras",
        "supports_live_shap": False,
        "is_default": False,
        "architecture_summary": "Bidirectional LSTM(32) sequence classifier",
    },
)


def _read_weights_manifest(cfg: dict[str, Any], base_dir: Path | None = None) -> dict[str, Any]:
    manifest_rel = cfg.get("outputs", {}).get("weights_manifest", "saved_models/weights_manifest.json")
    manifest_path = (base_dir / manifest_rel) if base_dir is not None else resolve_path(manifest_rel)
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _extract_manifest_entry(manifest: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    section = manifest.get(spec["manifest_section"], {})
    if spec["manifest_key"] is None:
        return section if isinstance(section, dict) else {}
    entry = section.get(spec["manifest_key"], {}) if isinstance(section, dict) else {}
    return entry if isinstance(entry, dict) else {}


def _resolve_checkpoint_path(
    spec: dict[str, Any],
    manifest_entry: dict[str, Any],
    cfg: dict[str, Any],
    base_dir: Path | None = None,
) -> Path:
    root = base_dir if base_dir is not None else PROJECT_ROOT
    outputs = cfg.get("outputs", {})
    if spec["key"] == "proposed":
        proposed_dir = Path(outputs.get("proposed_dir", "saved_models/proposed"))
        rel = Path(manifest_entry.get("relative_path") or (proposed_dir / "best_model.keras"))
        return rel if rel.is_absolute() else (root / rel)
    baselines_dir = Path(outputs.get("baselines_dir", "saved_models/baselines"))
    default_rel = baselines_dir / f"{spec['key']}_best.keras"
    rel = Path(manifest_entry.get("relative_path") or default_rel)
    return rel if rel.is_absolute() else (root / rel)


def get_model_spec(model_key: str) -> dict[str, Any]:
    """Return registry spec for a supported UI model key or raise ValueError."""
    normalized = str(model_key).strip().lower()
    for spec in MODEL_REGISTRY_SPECS:
        if spec["key"] == normalized:
            return dict(spec)
    supported = ", ".join(s["key"] for s in MODEL_REGISTRY_SPECS)
    raise ValueError(f"Unsupported model '{model_key}'. Supported models: {supported}.")


def discover_models(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Inspect expected checkpoints and report real availability without silent fallback."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    manifest = _read_weights_manifest(cfg, root)

    discovered: list[dict[str, Any]] = []
    for spec in MODEL_REGISTRY_SPECS:
        entry = _extract_manifest_entry(manifest, spec)
        ckpt_path = _resolve_checkpoint_path(spec, entry, cfg, root)
        exists = ckpt_path.is_file() and ckpt_path.stat().st_size > 0
        test_eval = entry.get("test_evaluation", {}) if isinstance(entry, dict) else {}
        discovered.append(
            {
                **spec,
                "checkpoint_path": ckpt_path,
                "available": bool(exists),
                "status": "ready" if exists else "missing",
                "total_params": entry.get("total_params"),
                "trainable_params": entry.get("trainable_params"),
                "non_trainable_params": entry.get("non_trainable_params"),
                "file_size_mb": entry.get("file_size_mb"),
                "architecture": entry.get("architecture"),
                "test_macro_f1": test_eval.get("macro_f1"),
                "test_pr_auc": test_eval.get("pr_auc"),
                "test_roc_auc": test_eval.get("roc_auc"),
                "test_pc_recall": test_eval.get("pc_recall"),
                "test_pc_precision": test_eval.get("pc_precision"),
            }
        )
    return discovered


def get_default_model_key(models: list[dict[str, Any]] | None = None) -> str:
    """Return 'proposed' when available, or raise RuntimeError if no default model is loadable."""
    entries = models if models is not None else discover_models()
    for entry in entries:
        if entry["is_default"] and entry["available"]:
            return str(entry["key"])
    for entry in entries:
        if entry["available"]:
            return str(entry["key"])
    raise RuntimeError(
        "No trained model checkpoints are available under saved_models/. "
        "Restore saved checkpoints before running detection."
    )


def load_keras_checkpoint(
    checkpoint_path: str | Path,
    expected_length: int = 201,
    num_channels: int = 1,
    compile_model: bool = False,
) -> tf.keras.Model:
    """Load and validate a .keras model checkpoint cleanly, wrapping corruption errors."""
    path = resolve_path(checkpoint_path) if not Path(checkpoint_path).is_absolute() else Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model checkpoint not found: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Saved model checkpoint is empty/corrupted: {path}")

    try:
        model = load_proposed_model(path, compile_model=compile_model)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model checkpoint '{path}': {exc}") from exc

    expected_in = (None, int(expected_length), int(num_channels))
    expected_out = (None, 1)
    if tuple(model.input_shape) != expected_in:
        raise ValueError(
            f"Incompatible checkpoint input shape in '{path}': expected {expected_in}, got {model.input_shape}."
        )
    if tuple(model.output_shape) != expected_out:
        raise ValueError(
            f"Incompatible checkpoint output shape in '{path}': expected {expected_out}, got {model.output_shape}."
        )
    return model


def _build_predictor_uncached(
    checkpoint_path_str: str,
    threshold: float | None = None,
) -> Any:
    """Load an existing ModelPredictor around a validated checkpoint without training."""
    from src.inference import ModelPredictor

    ckpt = Path(checkpoint_path_str)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Saved model checkpoint not found: {ckpt}")
    try:
        return ModelPredictor(checkpoint_path=ckpt, threshold=threshold, warmup=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Unable to initialize ModelPredictor from '{ckpt}': {exc}") from exc


if st is not None:

    @st.cache_resource(show_spinner=False)
    def _cached_predictor_resource(checkpoint_path_str: str, threshold_key: float | None) -> Any:
        return _build_predictor_uncached(checkpoint_path_str, threshold=threshold_key)

else:  # pragma: no cover

    def _cached_predictor_resource(checkpoint_path_str: str, threshold_key: float | None) -> Any:
        return _build_predictor_uncached(checkpoint_path_str, threshold=threshold_key)


def get_cached_predictor(
    model_key: str,
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    threshold: float | None = None,
    use_cache: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Resolve model_key cleanly and return `(ModelPredictor, model_metadata)`."""
    spec = get_model_spec(model_key)
    models = discover_models(cfg=cfg, base_dir=base_dir)
    meta = next(item for item in models if item["key"] == spec["key"])
    ckpt_path = Path(meta["checkpoint_path"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint for '{meta['display_name']}' is unavailable at: {ckpt_path}"
        )

    thresh_val = float(threshold) if threshold is not None else None
    if use_cache and st is not None and _in_streamlit_runtime():
        predictor = _cached_predictor_resource(str(ckpt_path.resolve()), thresh_val)
    else:
        predictor = _build_predictor_uncached(str(ckpt_path), threshold=thresh_val)
    return predictor, meta


def _in_streamlit_runtime() -> bool:
    if st is None:
        return False
    try:
        from streamlit.runtime import exists as runtime_exists

        return bool(runtime_exists())
    except Exception:
        return False
