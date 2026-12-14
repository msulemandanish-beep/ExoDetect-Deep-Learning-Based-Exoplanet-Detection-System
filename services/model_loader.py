"""Production model loading and caching service for ExoDetect."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from services.logging_utils import get_logger
from src import PROJECT_ROOT, load_config, resolve_path
from src.inference import ModelPredictor

try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional outside Streamlit runtime
    st = None  # type: ignore[assignment]

logger = get_logger("exodetect.model_loader")


class ModelLoadError(RuntimeError):
    """User-safe error raised when the trained inference model cannot be initialized."""


def load_model_metadata(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read verified runtime model metadata without mutating files."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    rel = cfg.get("app", {}).get("metadata_path", "saved_models/model_metadata.json")
    meta_path = Path(rel) if Path(rel).is_absolute() else (root / rel)
    if not meta_path.is_file():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed reading model metadata from %s", meta_path)
        return {}


def resolve_checkpoint_path(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> Path:
    """Resolve the production model checkpoint path relative to base_dir or project root."""
    cfg = cfg or load_config()
    rel = cfg.get("app", {}).get("checkpoint_path", "saved_models/exodetect_cnn.keras")
    if base_dir is not None:
        p = Path(rel)
        return p if p.is_absolute() else (Path(base_dir) / p)
    return resolve_path(rel)


def check_model_availability(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify the production model checkpoint exists and return non-sensitive status info."""
    cfg = cfg or load_config()
    ckpt_path = resolve_checkpoint_path(cfg=cfg, base_dir=base_dir)
    meta = load_model_metadata(cfg=cfg, base_dir=base_dir)
    exists = ckpt_path.is_file() and ckpt_path.stat().st_size > 0
    return {
        "ready": bool(exists),
        "model_name": str(meta.get("model_name", "ExoDetect Residual SE-Attention 1D CNN")),
        "input_length": int(cfg.get("input", {}).get("length", 201)),
        "decision_threshold": float(cfg.get("inference", {}).get("decision_threshold", 0.5)),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3) if exists else 0.0,
        "checkpoint_path": ckpt_path,
        "metadata": meta,
    }


def _build_predictor_uncached(checkpoint_path_str: str, metadata_path_str: str | None) -> ModelPredictor:
    ckpt = Path(checkpoint_path_str)
    meta = Path(metadata_path_str) if metadata_path_str else None
    if not ckpt.is_file() or ckpt.stat().st_size == 0:
        logger.error("Model checkpoint unavailable or empty at %s", ckpt)
        raise ModelLoadError(
            "The trained analysis model is unavailable on this server. "
            "Verify the saved model file and restart the application."
        )
    try:
        return ModelPredictor(checkpoint_path=ckpt, metadata_path=meta)
    except Exception as exc:
        logger.exception("Failed to load ExoDetect ModelPredictor from %s", ckpt)
        raise ModelLoadError(
            "Unable to initialize the signal screening model right now. "
            "Check server logs for installation details."
        ) from exc


if st is not None:

    @st.cache_resource(show_spinner=False)
    def _cached_predictor_resource(
        checkpoint_path_str: str,
        metadata_path_str: str | None,
    ) -> ModelPredictor:
        return _build_predictor_uncached(checkpoint_path_str, metadata_path_str)

else:  # pragma: no cover

    def _cached_predictor_resource(
        checkpoint_path_str: str,
        metadata_path_str: str | None,
    ) -> ModelPredictor:
        return _build_predictor_uncached(checkpoint_path_str, metadata_path_str)


def _in_streamlit_runtime() -> bool:
    if st is None:
        return False
    try:
        from streamlit.runtime import exists as runtime_exists

        return bool(runtime_exists())
    except Exception:
        return False


def get_predictor(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    use_cache: bool = True,
) -> ModelPredictor:
    """Load and cache the production ModelPredictor cleanly without exposing paths on error."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    ckpt_path = resolve_checkpoint_path(cfg=cfg, base_dir=base_dir)
    meta_rel = cfg.get("app", {}).get("metadata_path", "saved_models/model_metadata.json")
    meta_path = Path(meta_rel) if Path(meta_rel).is_absolute() else (root / meta_rel)
    meta_arg = str(meta_path.resolve()) if meta_path.is_file() else None

    if use_cache and st is not None and _in_streamlit_runtime():
        return _cached_predictor_resource(str(ckpt_path.resolve()), meta_arg)
    return _build_predictor_uncached(str(ckpt_path), meta_arg)
