"""Service layer decoupling ExoDetect Streamlit UI from core ML implementations."""

from services.inference_service import (
    load_shap_background,
    run_live_shap_explanation,
    run_prediction,
)
from services.input_validator import (
    LIGHT_CURVE_LENGTH,
    load_sample_input,
    parse_csv_light_curve,
    validate_light_curve_array,
)
from services.model_loader import (
    MODEL_REGISTRY_SPECS,
    discover_models,
    get_cached_predictor,
    get_default_model_key,
    get_model_spec,
    load_keras_checkpoint,
)
from services.results_service import (
    list_available_visualizations,
    load_ablation_histories,
    load_ablation_results,
    load_dataset_statistics,
    load_failure_cases,
    load_proposed_history,
    load_shap_archive,
    load_test_results,
    load_weights_manifest,
)

__all__ = [
    "LIGHT_CURVE_LENGTH",
    "MODEL_REGISTRY_SPECS",
    "discover_models",
    "get_cached_predictor",
    "get_default_model_key",
    "get_model_spec",
    "list_available_visualizations",
    "load_ablation_histories",
    "load_ablation_results",
    "load_dataset_statistics",
    "load_failure_cases",
    "load_keras_checkpoint",
    "load_proposed_history",
    "load_sample_input",
    "load_shap_archive",
    "load_shap_background",
    "load_test_results",
    "load_weights_manifest",
    "parse_csv_light_curve",
    "run_live_shap_explanation",
    "run_prediction",
    "validate_light_curve_array",
]
