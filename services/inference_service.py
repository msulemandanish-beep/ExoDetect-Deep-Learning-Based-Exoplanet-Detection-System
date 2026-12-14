"""Inference orchestration & optional Proposed-CNN live DeepSHAP service for ExoDetect UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src import load_config, resolve_path
from src.explainability import compute_deep_shap_values, summarize_case_shap_profile
from services.input_validator import validate_light_curve_array
from services.model_loader import discover_models, get_cached_predictor, get_model_spec

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None  # type: ignore[assignment]

NEAR_THRESHOLD_MARGIN = 0.10


def run_prediction(
    raw_input: Any,
    model_key: str = "proposed",
    threshold: float | None = None,
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    predictor: Any | None = None,
    require_astronet_scale: bool = False,
) -> dict[str, Any]:
    """Validate input, load selected checkpoint via cache/service, and execute inference."""
    cfg = cfg or load_config()
    spec = get_model_spec(model_key)

    validated = validate_light_curve_array(
        raw_input,
        expected_length=int(cfg.get("data", {}).get("input_length", 201)),
        num_channels=int(cfg.get("data", {}).get("num_channels", 1)),
        require_astronet_scale=require_astronet_scale,
    )

    if predictor is None:
        predictor, meta = get_cached_predictor(
            model_key=spec["key"],
            cfg=cfg,
            base_dir=base_dir,
            threshold=threshold,
            use_cache=True,
        )
    else:
        meta = spec

    raw_result = predictor.predict(validated["curve"])
    pc_prob = float(raw_result["pc_probability"])
    thresh = float(raw_result["threshold"])

    return {
        **raw_result,
        "model_key": spec["key"],
        "model_name": meta.get("display_name", spec["display_name"]),
        "model_role": meta.get("role", spec["role"]),
        "checkpoint_path": str(meta.get("checkpoint_path", getattr(predictor, "checkpoint_path", ""))),
        "supports_live_shap": bool(spec["supports_live_shap"]),
        "near_threshold": abs(pc_prob - thresh) <= NEAR_THRESHOLD_MARGIN,
        "distance_from_threshold": round(abs(pc_prob - thresh), 6),
        "input_stats": validated["stats"],
        "input_warnings": validated["warnings"],
    }


def load_shap_background(
    cfg: dict[str, Any] | None = None,
    background_path: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load the 50-sample training-only DeepSHAP background distribution read-only."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    rel_default = "assets/shap_background_50.npy"
    bg_path = (
        Path(background_path)
        if background_path is not None
        else ((root / rel_default) if root is not None else resolve_path(rel_default))
    )

    if bg_path.is_file():
        X_bg = np.load(bg_path, allow_pickle=False).astype(np.float32)
        if X_bg.ndim != 3 or X_bg.shape[1:] != (201, 1):
            raise ValueError(f"Invalid SHAP background array shape {X_bg.shape} in {bg_path}.")
        return {
            "X_bg": X_bg,
            "source": str(bg_path),
            "size": int(X_bg.shape[0]),
            "strategy": "archived_training_only_reference_50",
        }

    # Optional fallback ONLY if processed dataset + shap_summary.json exist locally.
    summary_rel = cfg.get("outputs", {}).get("shap_summary_json", "experiments/shap/shap_summary.json")
    summary_path = (root / summary_rel) if root is not None else resolve_path(summary_rel)
    proc_rel = Path(cfg.get("data", {}).get("processed_dir", "data/processed")) / "exoplanet_local_view.npz"
    proc_path = (root / proc_rel) if root is not None else resolve_path(proc_rel)

    if summary_path.is_file() and proc_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        indices = np.asarray(summary["background_dataset"]["dataset_indices"], dtype=np.int64)
        with np.load(proc_path, allow_pickle=False) as data:
            X_bg = np.asarray(data["X"][indices], dtype=np.float32).reshape(len(indices), 201, 1)
        return {
            "X_bg": X_bg,
            "source": f"{proc_path} (indices from {summary_path.name})",
            "size": int(X_bg.shape[0]),
            "strategy": "locked_training_indices_fallback",
        }

    raise FileNotFoundError(
        "Training-only SHAP background reference not found (expected 'assets/shap_background_50.npy'). "
        "Live DeepSHAP explanation is unavailable, though archived Stage 6 SHAP outputs remain viewable."
    )


def run_live_shap_explanation(
    raw_input: Any,
    model_key: str = "proposed",
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    background_path: str | Path | None = None,
    predictor: Any | None = None,
) -> dict[str, Any]:
    """Compute optional DeepSHAP attributions strictly for the Proposed Residual SE-Attention CNN."""
    spec = get_model_spec(model_key)
    if not spec["supports_live_shap"]:
        raise ValueError(
            f"Live DeepSHAP is supported only for the Proposed Residual SE-Attention CNN, "
            f"not '{spec['display_name']}'. Avoid applying DeepSHAP to recurrent/other baselines."
        )

    cfg = cfg or load_config()
    validated = validate_light_curve_array(
        raw_input,
        expected_length=int(cfg.get("data", {}).get("input_length", 201)),
        num_channels=int(cfg.get("data", {}).get("num_channels", 1)),
        require_astronet_scale=False,
    )

    if predictor is None:
        predictor, _ = get_cached_predictor(
            model_key=spec["key"],
            cfg=cfg,
            base_dir=base_dir,
            use_cache=True,
        )

    bg_info = load_shap_background(cfg=cfg, background_path=background_path, base_dir=base_dir)
    additivity_tol = float(cfg.get("explainability", {}).get("additivity_tolerance", 1e-3))

    shap_out = compute_deep_shap_values(
        model=predictor.model,
        X_bg=bg_info["X_bg"],
        X_targets=validated["tensor"],
        additivity_tolerance=additivity_tol,
    )
    sv = np.asarray(shap_out["shap_values"][0], dtype=np.float64)
    profile = summarize_case_shap_profile(sv, top_k=5)

    return {
        "model_key": spec["key"],
        "model_name": spec["display_name"],
        "method": "shap.DeepExplainer",
        "background_size": bg_info["size"],
        "background_source": bg_info["source"],
        "base_value": float(shap_out["base_value"]),
        "predicted_pc_prob": float(shap_out["model_outputs"][0]),
        "reconstructed_prob": float(shap_out["reconstructed_outputs"][0]),
        "additivity_error": float(shap_out["max_additivity_error"]),
        "computation_sec": round(float(shap_out["elapsed_sec"]), 3),
        "shap_values": [float(v) for v in sv],
        **profile,
    }


def get_available_models_summary(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Convenience wrapper returning model discovery metadata."""
    return discover_models(cfg=cfg)
