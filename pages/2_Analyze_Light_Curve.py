"""Analyze Light Curve workspace: load/upload 201-point brightness data, validate, screen, and explain."""

from __future__ import annotations

import hashlib
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from components.charts import plot_light_curve_chart, plot_signal_explanation_chart
from components.results_view import render_analysis_result, render_signal_explanation_summary
from components.theme import apply_exodetect_theme, render_kpi_strip, render_page_header, render_sidebar
from services.inference_service import (
    InferenceServiceError,
    run_signal_analysis,
    run_signal_explanation,
)
from services.input_validator import InputValidationError, load_sample_input, parse_csv_light_curve
from services.logging_utils import get_logger
from services.model_loader import ModelLoadError, check_model_availability

logger = get_logger("exodetect.analyze_page")


def _curve_digest(curve_1d: np.ndarray) -> str:
    arr = np.asarray(curve_1d, dtype=np.float32).reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def main() -> None:
    apply_exodetect_theme()
    render_sidebar()

    render_page_header(
        title="Analyze a Light Curve",
        subtitle="Load an example or upload a normalized 201-point CSV to screen for transit-like signals",
    )

    model_status = check_model_availability()
    if not model_status["ready"]:
        st.error(
            "The transit analysis model could not be found on this server. "
            "Check your installation or contact the administrator."
        )
        return

    # 1. Data Input Section
    st.subheader("1. Provide Your Data")
    col_example, col_upload = st.columns([1.0, 1.35], gap="large")

    with col_example:
        st.markdown("**Try the Built-in Example**")
        st.caption(
            "Loads a real 201-point pre-normalized light curve showing a centered stellar brightness dip."
        )
        if st.button("Load Built-in Example", key="btn_load_example", width="stretch"):
            try:
                sample_payload = load_sample_input()
                sample_payload["digest"] = _curve_digest(sample_payload["curve"])
                st.session_state["active_curve"] = sample_payload
                st.session_state["last_csv_error"] = None
            except InputValidationError as exc:
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected failure loading built-in example light curve")
                st.error("Unable to load the built-in example right now.")

        try:
            template_curve = load_sample_input()
            csv_bytes = (",".join(f"{float(v):.6f}" for v in template_curve["curve"]) + "\n").encode("utf-8")
            st.download_button(
                label="Download Example CSV Template",
                data=csv_bytes,
                file_name="example_light_curve.csv",
                mime="text/csv",
                width="stretch",
            )
        except Exception:
            pass

    with col_upload:
        st.markdown("**Upload Your Data (CSV)**")
        st.caption(
            "Accepted formats: **1 row × 201 columns** or **201 rows × 1 column** (optional text header row). "
            "Values must be normalized near baseline `0.0` with deepest dip near `-1.0`; unnormalized raw "
            "telescope flux cannot be rescaled safely."
        )
        uploaded_file = st.file_uploader(
            "Choose a CSV light curve",
            type=["csv"],
            key="analyze_csv_uploader",
        )
        if uploaded_file is None:
            st.session_state["last_uploaded_sig"] = None
            st.session_state["last_csv_error"] = None
        else:
            file_bytes = uploaded_file.getvalue()
            file_sig = f"{uploaded_file.name}:{uploaded_file.size}:{hashlib.sha256(file_bytes).hexdigest()[:12]}"
            if st.session_state.get("last_uploaded_sig") != file_sig:
                try:
                    parsed = parse_csv_light_curve(file_bytes, filename=uploaded_file.name)
                    parsed["digest"] = _curve_digest(parsed["curve"])
                    st.session_state["active_curve"] = parsed
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.session_state["last_csv_error"] = None
                except InputValidationError as exc:
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.session_state["last_csv_error"] = str(exc)
                except Exception:
                    logger.exception("Unexpected CSV parsing failure for file '%s'", uploaded_file.name)
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.session_state["last_csv_error"] = (
                        "Could not read the uploaded file as a valid 201-point light-curve CSV. "
                        "Download the example CSV template to verify formatting."
                    )

        if st.session_state.get("last_csv_error"):
            st.error(f"Input Validation Issue: {st.session_state['last_csv_error']}")

    active_curve: dict[str, Any] | None = st.session_state.get("active_curve")
    if active_curve is None:
        st.info(
            "Select **Load Built-in Example** or upload a **201-point CSV** above to inspect your "
            "brightness curve and run transit screening."
        )
        return

    # 2. Curve Preview Section
    curve_1d = active_curve["curve"]
    digest = active_curve["digest"]
    stats = active_curve["stats"]

    st.divider()
    st.subheader(f"2. Brightness Curve Preview ({active_curve['source']})")
    fig_lc = plot_light_curve_chart(
        curve_1d,
        title=f"Normalized Brightness Profile — {active_curve['source']}",
        highlight_center_window=True,
    )
    st.pyplot(fig_lc, width="stretch")
    plt.close(fig_lc)

    render_kpi_strip(
        [
            {"label": "Observations", "value": str(int(stats["length"])), "caption": active_curve["layout"]},
            {"label": "Median Brightness", "value": f"{stats['median_flux']:.3f}", "caption": "Baseline target: ~0.0"},
            {"label": "Deepest Dip", "value": f"{stats['min_flux']:.3f}", "caption": "Expected scale: ~-1.0"},
            {"label": "Variation (Std)", "value": f"{stats['std_flux']:.3f}", "caption": f"Peak: {stats['max_flux']:.3f}"},
        ]
    )

    st.divider()

    # 3. Signal Analysis & Result
    st.subheader("3. Transit Screening Analysis")
    result_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("analysis_cache", {})

    if st.button("Analyze Signal", type="primary", key="btn_analyze_signal", width="stretch"):
        with st.spinner("Analyzing brightness curve..."):
            try:
                res = run_signal_analysis(curve_1d)
                result_cache[digest] = res
            except (InputValidationError, ModelLoadError, InferenceServiceError) as exc:
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected error during signal screening")
                st.error("Unable to analyze this light curve right now. Please try again.")

    current_result = result_cache.get(digest)
    if current_result is None:
        st.info(f"Click **Analyze Signal** to screen `{active_curve['source']}`.")
        return

    render_analysis_result(current_result)
    diag = current_result.get("diagnostics", {})
    if diag:
        st.caption(
            f"Observable curve check: deepest dip in center window (steps 80-120) occurs at step "
            f"`{diag.get('deepest_center_bin')}` (`{diag.get('center_window_min_flux')}` normalized flux); "
            f"left/right baseline variation std = `{diag.get('left_baseline_std')}` / `{diag.get('right_baseline_std')}`."
        )

    # 4. Optional Advanced Signal Explanation (Collapsed by default; never cluttering primary view)
    with st.expander("Advanced: Signal Explanation (Which Parts Influenced the Score?)", expanded=False):
        st.write(
            "Inspect which regions of your 201-point light curve pushed the model toward **Possible Planet Signal** "
            "(green bars) or away toward **Other Signal** (red bars). Computed on demand (~1-2 s)."
        )
        expl_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("explanation_cache", {})
        if st.button("Generate Signal Explanation", key="btn_explain_signal"):
            with st.spinner("Computing region-by-region signal influence..."):
                try:
                    expl_res = run_signal_explanation(curve_1d)
                    expl_cache[digest] = expl_res
                except (InputValidationError, ModelLoadError, InferenceServiceError) as exc:
                    st.error(str(exc))
                except Exception:
                    logger.exception("Unexpected error computing signal explanation")
                    st.error("Unable to generate a signal explanation right now.")

        current_expl = expl_cache.get(digest)
        if current_expl is not None:
            fig_expl = plot_signal_explanation_chart(
                curve_1d,
                current_expl["attributions"],
                title=f"Signal Attribution Profile — Score {current_expl['model_score'] * 100.0:.1f}%",
            )
            st.pyplot(fig_expl, width="stretch")
            plt.close(fig_expl)
            render_signal_explanation_summary(current_expl)
            st.caption(
                "Explanation Notice: Feature attributions show local sensitivity of the screening model relative to "
                "reference transit curves and do not establish astrophysical causation."
            )


main()
