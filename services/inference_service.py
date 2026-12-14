"""Signal analysis and simplified attribution explanation orchestration for ExoDetect."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from services.input_validator import InputValidationError, validate_light_curve_array
from services.logging_utils import get_logger
from services.model_loader import ModelLoadError, get_predictor
from src import PROJECT_ROOT, load_config
from src.explainability import compute_deep_shap_values, summarize_signal_attribution

logger = get_logger("exodetect.inference_service")


class InferenceServiceError(RuntimeError):
    """User-safe runtime error surfaced cleanly when analysis cannot complete."""


def run_signal_analysis(
    raw_input: Any,
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    predictor: Any | None = None,
    require_normalized_scale: bool = False,
) -> dict[str, Any]:
    """Validate input light curve and return screening prediction without exposing raw errors."""
    cfg = cfg or load_config()
    validated = validate_light_curve_array(
        raw_input,
        expected_length=int(cfg.get("input", {}).get("length", 201)),
        num_channels=int(cfg.get("input", {}).get("channels", 1)),
        require_normalized_scale=require_normalized_scale,
    )

    try:
        active_predictor = predictor if predictor is not None else get_predictor(cfg=cfg, base_dir=base_dir)
        result = active_predictor.predict(validated["curve"])
    except (InputValidationError, ModelLoadError):
        raise
    except Exception as exc:
        logger.exception("Signal analysis failed unexpectedly")
        raise InferenceServiceError(
            "Unable to complete the signal analysis right now. Verify your input values and try again."
        ) from exc

    return {
        **result,
        "input_stats": validated["stats"],
        "input_warnings": validated["warnings"],
    }


def load_reference_background(
    cfg: dict[str, Any] | None = None,
    background_path: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load reference curves for DeepSHAP signal attribution safely."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    rel = cfg.get("app", {}).get("shap_background_path", "assets/shap_background.npy")
    bg_path = (
        Path(background_path)
        if background_path is not None
        else (Path(rel) if Path(rel).is_absolute() else (root / rel))
    )

    if not bg_path.is_file():
        logger.warning("Reference background array missing at %s", bg_path)
        raise InferenceServiceError(
            "Signal explanation reference data is unavailable in this installation."
        )

    try:
        bg_arr = np.load(bg_path, allow_pickle=False).astype(np.float32)
    except Exception as exc:
        logger.exception("Failed loading reference background from %s", bg_path)
        raise InferenceServiceError("Unable to load signal explanation reference data.") from exc

    expected_len = int(cfg.get("input", {}).get("length", 201))
    expected_ch = int(cfg.get("input", {}).get("channels", 1))
    if bg_arr.ndim != 3 or bg_arr.shape[1:] != (expected_len, expected_ch):
        logger.error("Invalid reference background shape %s at %s", bg_arr.shape, bg_path)
        raise InferenceServiceError("Signal explanation reference data has an incompatible shape.")

    return {
        "background": bg_arr,
        "size": int(bg_arr.shape[0]),
    }


def run_signal_explanation(
    raw_input: Any,
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    background_path: str | Path | None = None,
    predictor: Any | None = None,
) -> dict[str, Any]:
    """Compute optional per-point attribution showing which regions influenced the model score."""
    cfg = cfg or load_config()
    validated = validate_light_curve_array(
        raw_input,
        expected_length=int(cfg.get("input", {}).get("length", 201)),
        num_channels=int(cfg.get("input", {}).get("channels", 1)),
        require_normalized_scale=False,
    )

    try:
        active_predictor = predictor if predictor is not None else get_predictor(cfg=cfg, base_dir=base_dir)
        bg_info = load_reference_background(cfg=cfg, background_path=background_path, base_dir=base_dir)
        tol = float(cfg.get("explainability", {}).get("additivity_tolerance", 1e-3))

        raw_out = compute_deep_shap_values(
            model=active_predictor.model,
            background_inputs=bg_info["background"],
            target_inputs=validated["tensor"],
            additivity_tolerance=tol,
        )
        sv = np.asarray(raw_out["shap_values"][0], dtype=np.float64)
        profile = summarize_signal_attribution(sv, top_k=4)
    except (InputValidationError, ModelLoadError, InferenceServiceError):
        raise
    except Exception as exc:
        logger.exception("Signal explanation failed unexpectedly")
        raise InferenceServiceError(
            "Unable to compute the detailed signal explanation right now."
        ) from exc

    return {
        "method": raw_out["method"],
        "background_size": bg_info["size"],
        "base_value": float(raw_out["base_value"]),
        "model_score": float(raw_out["model_outputs"][0]),
        "reconstructed_score": float(raw_out["reconstructed_outputs"][0]),
        "additivity_error": float(raw_out["max_additivity_error"]),
        "computation_sec": float(raw_out["elapsed_sec"]),
        "attributions": [float(v) for v in sv],
        **profile,
    }
