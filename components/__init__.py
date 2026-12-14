"""Shared scientific UI components for the ExoDetect Streamlit application."""

from components.charts import (
    plot_class_distribution,
    plot_efficiency_comparison,
    plot_light_curve_chart,
    plot_metric_comparison_bars,
    plot_shap_attribution_chart,
    plot_single_confusion_matrix,
)
from components.metrics import render_kpi_strip, render_pipeline_workflow, render_section_card
from components.prediction import render_live_shap_summary, render_prediction_result_card
from components.sidebar import apply_exodetect_theme, render_page_header, render_sidebar
from components.visualizations import render_saved_figure

__all__ = [
    "apply_exodetect_theme",
    "plot_class_distribution",
    "plot_efficiency_comparison",
    "plot_light_curve_chart",
    "plot_metric_comparison_bars",
    "plot_shap_attribution_chart",
    "plot_single_confusion_matrix",
    "render_kpi_strip",
    "render_live_shap_summary",
    "render_page_header",
    "render_pipeline_workflow",
    "render_prediction_result_card",
    "render_saved_figure",
    "render_section_card",
    "render_sidebar",
]
