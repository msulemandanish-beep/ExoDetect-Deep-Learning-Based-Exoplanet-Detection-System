"""Page 2 — Interactive Exoplanet Detection, Light-Curve Validation & SHAP Explainability."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from components.charts import plot_light_curve_chart, plot_shap_attribution_chart
from components.metrics import render_kpi_strip
from components.prediction import render_live_shap_summary, render_prediction_result_card
from components.sidebar import apply_exodetect_theme, render_page_header, render_sidebar
from components.visualizations import render_saved_figure
from services.inference_service import run_live_shap_explanation, run_prediction
from services.input_validator import load_sample_input, parse_csv_light_curve
from services.model_loader import discover_models, get_default_model_key
from services.results_service import load_shap_archive


def _curve_digest(curve_1d: np.ndarray) -> str:
    arr = np.asarray(curve_1d, dtype=np.float32).reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _render_archived_shap_explorer() -> None:
    st.markdown(
        "Explore precomputed Assignment 4 `shap.DeepExplainer` outputs for the designated "
        "**Proposed Residual SE-Attention CNN** (`50`-curve training-only background, seed `42`)."
    )
    try:
        shap_arch = load_shap_archive()
    except FileNotFoundError as exc:
        st.info(str(exc))
        return

    summary = shap_arch["summary"]
    expl = summary.get("explainer", {})
    cases_df = shap_arch["cases_df"]
    plots = shap_arch["plots"]

    render_kpi_strip(
        [
            {
                "label": "Explainer Method",
                "value": str(expl.get("method", "shap.DeepExplainer")),
                "caption": str(expl.get("output_scale", "Sigmoid P(PC)")),
            },
            {
                "label": "Base Value E[f(X_bg)]",
                "value": f"{float(expl.get('base_value', 0.0)):.6f}",
                "caption": f"{int(summary['background_dataset']['size'])} training-only curves",
            },
            {
                "label": "Max Additivity Error",
                "value": f"{float(expl.get('max_additivity_error', 0.0)):.2e}",
                "caption": "Exact DeepLIFT rescale parity",
            },
            {
                "label": "CPU Runtime (5 Cases)",
                "value": f"{float(expl.get('shap_computation_sec', 0.0)):.3f} s",
                "caption": "Deterministic repeatability: 0.0 diff",
            },
        ]
    )

    st.markdown("**Representative Test Cases Audited (`threshold = 0.50`)**")
    display_cols = [
        "case_number",
        "selection_role",
        "kepid",
        "raw_disposition",
        "actual_class",
        "predicted_class",
        "predicted_pc_prob",
        "shap_sum",
        "central_80_120_abs_share",
        "top_positive_bin",
        "top_negative_bin",
    ]
    present_cols = [c for c in display_cols if c in cases_df.columns]
    st.dataframe(cases_df[present_cols], width="stretch", hide_index=True)

    indiv_plots = plots.get("individual_plots", [])
    case_options = []
    for idx, row in cases_df.iterrows():
        label = (
            f"Case {int(row['case_number'])}: {row['selection_role']} "
            f"(KIC {int(row['kepid'])}, {row['raw_disposition']}, P={float(row['predicted_pc_prob']):.4f})"
        )
        case_options.append((idx, label))

    if case_options:
        selected_idx = st.selectbox(
            "Inspect Archived SHAP Case Profile",
            options=[i for i, _ in case_options],
            format_func=lambda i: dict(case_options)[i],
            key="archived_shap_case_select",
        )
        if selected_idx < len(indiv_plots):
            render_saved_figure(
                indiv_plots[selected_idx],
                caption=dict(case_options)[selected_idx],
            )

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        render_saved_figure(
            plots.get("comparison_plot"),
            caption="Combined DeepSHAP signed attribution comparison across all 5 test cases.",
        )
    with c_right:
        render_saved_figure(
            plots.get("summary_plot"),
            caption="Phase-position |SHAP| magnitude envelope and signed attribution heatmap.",
        )


def main() -> None:
    apply_exodetect_theme()
    render_sidebar()

    render_page_header(
        title="Exoplanet Detection",
        subtitle="Validate a 201-Point AstroNet Light Curve, Run Trained Model Inference & Inspect SHAP Attributions",
    )

    # 1. Model Discovery & Selection
    models = discover_models()
    model_by_key: dict[str, dict[str, Any]] = {m["key"]: m for m in models}
    available_keys = [m["key"] for m in models if m["available"]]
    unavailable_models = [m for m in models if not m["available"]]

    if unavailable_models:
        missing_names = ", ".join(m["display_name"] for m in unavailable_models)
        st.warning(f"Unavailable model checkpoint(s) (missing on disk): {missing_names}")

    if not available_keys:
        st.error(
            "No trained model checkpoints are available under `saved_models/`. "
            "Restore checkpoints before running inference."
        )
        return

    default_key = get_default_model_key(models)
    default_idx = available_keys.index(default_key) if default_key in available_keys else 0

    col_model, col_meta = st.columns([1.15, 1.35], gap="large")
    with col_model:
        selected_key = st.selectbox(
            "Select Trained Model",
            options=available_keys,
            index=default_idx,
            format_func=lambda k: f"{model_by_key[k]['display_name']} — {model_by_key[k]['role']}",
            key="detection_model_selector",
        )
    selected_meta = model_by_key[selected_key]

    with col_meta:
        params_str = (
            f"{int(selected_meta['total_params']):,}"
            if selected_meta.get("total_params") is not None
            else "N/A"
        )
        shap_support = (
            "Supported (Optional Button)"
            if selected_meta["supports_live_shap"]
            else "Disabled (Use Proposed CNN for Live DeepSHAP)"
        )
        st.markdown(
            f"""
            <div class="exo-card-muted">
              <div style="font-weight:700; color:#0f172a; margin-bottom:0.2rem;">
                {selected_meta['display_name']}
              </div>
              <div style="font-size:0.84rem; color:#334155;">
                <strong>Architecture:</strong> {selected_meta['architecture_summary']}<br/>
                <strong>Parameters:</strong> {params_str} |
                <strong>Live DeepSHAP:</strong> {shap_support}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # 2. Input Methods (Method 1: CSV Upload | Method 2: Archived Sample)
    st.subheader("1. Provide Input Light Curve (201 Points)")
    col_sample, col_csv = st.columns([1.0, 1.35], gap="large")

    with col_sample:
        st.markdown("**Method A — Archived Sample Input**")
        st.caption(
            "Loads `experiments/sample_inference_input.npy` (unseen held-out test sample `KIC 8613535`, "
            "Astronet pre-normalized 201-bin curve)."
        )
        if st.button("Load Sample Light Curve", key="btn_load_sample", width="stretch"):
            try:
                sample_payload = load_sample_input()
                sample_payload["digest"] = _curve_digest(sample_payload["curve"])
                st.session_state["active_curve_payload"] = sample_payload
                st.session_state["active_input_origin"] = "sample_button"
            except Exception as exc:
                st.error(f"Could not load archived sample input: {exc}")

        # Optional CSV download of the valid sample curve for testing Method B cleanly
        try:
            sample_csv_preview = load_sample_input()
            csv_bytes = (",".join(f"{float(v):.6f}" for v in sample_csv_preview["curve"]) + "\n").encode("utf-8")
            st.download_button(
                label="Download Sample CSV Template (1x201)",
                data=csv_bytes,
                file_name="sample_light_curve.csv",
                mime="text/csv",
                width="stretch",
            )
        except Exception:
            pass

    with col_csv:
        st.markdown("**Method B — Upload Light-Curve CSV**")
        st.caption(
            "Accepted unambiguous CSV formats: **1 row x 201 values** or **201 rows x 1 column** "
            "(optional single pure-text header row). Values must already follow AstroNet local-view normalization "
            "(`median ~ 0.0`, `min ~ -1.0`); raw flux will not be silently rescaled."
        )
        uploaded_file = st.file_uploader(
            "Upload CSV light curve",
            type=["csv"],
            key="detection_csv_uploader",
        )
        if uploaded_file is None:
            st.session_state["last_uploaded_sig"] = None
            st.session_state["last_csv_error"] = None
        else:
            file_sig = f"{uploaded_file.name}:{uploaded_file.size}:{hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:12]}"
            if st.session_state.get("last_uploaded_sig") != file_sig:
                try:
                    parsed = parse_csv_light_curve(uploaded_file.getvalue(), filename=uploaded_file.name)
                    parsed["digest"] = _curve_digest(parsed["curve"])
                    st.session_state["active_curve_payload"] = parsed
                    st.session_state["active_input_origin"] = "csv_upload"
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.session_state["last_csv_error"] = None
                except Exception as exc:
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.session_state["last_csv_error"] = str(exc)

        if st.session_state.get("last_csv_error"):
            st.error(f"CSV Validation Error: {st.session_state['last_csv_error']}")

    active_payload: dict[str, Any] | None = st.session_state.get("active_curve_payload")
    if active_payload is None:
        st.info(
            "Select **Load Sample Light Curve** or upload a validated **201-point CSV** above to inspect "
            "the flux profile and run detection."
        )
        with st.expander("Archived Stage 6 DeepSHAP Explorer (Precomputed Reference Cases)", expanded=False):
            _render_archived_shap_explorer()
        return

    # 3. Light-Curve Visualization & Diagnostics
    curve_1d = active_payload["curve"]
    digest = active_payload["digest"]
    stats = active_payload["stats"]

    st.subheader(f"2. Validated Input Light Curve (`{active_payload['source']}`)")
    fig_lc = plot_light_curve_chart(
        curve_1d,
        title=f"Input 201-Bin Light Curve — Source: {active_payload['source']}",
        highlight_center_window=True,
    )
    st.pyplot(fig_lc, width="stretch")
    plt.close(fig_lc)

    render_kpi_strip(
        [
            {"label": "Observations", "value": str(int(stats["length"])), "caption": f"Layout: {active_payload['layout']}"},
            {"label": "Median Flux", "value": f"{stats['median_flux']:.4f}", "caption": "AstroNet target: 0.0"},
            {"label": "Minimum Flux", "value": f"{stats['min_flux']:.4f}", "caption": "AstroNet transit scale: -1.0"},
            {"label": "Flux Std. Dev.", "value": f"{stats['std_flux']:.4f}", "caption": f"Max: {stats['max_flux']:.4f}"},
        ]
    )

    st.divider()

    # 4. Real-Time Inference Execution (No retraining)
    st.subheader("3. Model Inference")
    pred_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("prediction_cache", {})
    cache_key = f"{selected_key}:{digest}"

    if st.button("Run Exoplanet Detection", type="primary", key="btn_run_predict", width="stretch"):
        with st.spinner(f"Running {selected_meta['display_name']} inference..."):
            try:
                res = run_prediction(curve_1d, model_key=selected_key)
                pred_cache[cache_key] = res
            except Exception as exc:
                st.error(f"Inference failed: {exc}")

    current_result = pred_cache.get(cache_key)
    if current_result is not None:
        render_prediction_result_card(current_result)
        expl_diag = current_result.get("explanation", {})
        if expl_diag:
            st.caption(
                f"Morphology summary: deepest central bin [80-120] = `bin {expl_diag.get('deepest_center_bin')}` "
                f"(`min flux = {expl_diag.get('center_window_80_120_min_flux')}`), "
                f"left baseline std = `{expl_diag.get('left_baseline_0_79_std')}`, "
                f"right baseline std = `{expl_diag.get('right_baseline_121_200_std')}`."
            )
    else:
        st.info(
            f"Click **Run Exoplanet Detection** to classify `{active_payload['source']}` using "
            f"**{selected_meta['display_name']}**."
        )

    st.divider()

    # 5. SHAP Explainability (Optional Live DeepSHAP + Archived Explorer)
    st.subheader("4. Model Explainability (SHAP)")
    tab_live, tab_archived = st.tabs(
        ["Optional Live DeepSHAP (Proposed CNN Only)", "Archived Stage 6 SHAP Explorer"]
    )

    with tab_live:
        if not selected_meta["supports_live_shap"]:
            st.info(
                f"Live DeepSHAP is intentionally disabled for **{selected_meta['display_name']}**. "
                "Per project methodology, live DeepSHAP applies strictly to the **Proposed Residual SE-Attention CNN** "
                "and is not executed on LSTM, GRU, BiLSTM, or Week 1 CNN baselines."
            )
        else:
            st.write(
                "Compute local `shap.DeepExplainer` bin attributions on demand relative to the locked `50`-curve "
                "training-only background (`E[f(X_bg)] = 0.338802`). Computation is optional (~3-5 s CPU) and "
                "never runs automatically on every prediction."
            )
            shap_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("live_shap_cache", {})
            shap_key = f"proposed:{digest}"

            if st.button("Compute Live DeepSHAP Explanation", key="btn_run_live_shap"):
                with st.spinner("Computing DeepExplainer attributions on CPU..."):
                    try:
                        shap_res = run_live_shap_explanation(curve_1d, model_key="proposed")
                        shap_cache[shap_key] = shap_res
                    except Exception as exc:
                        st.error(f"Live DeepSHAP computation unavailable: {exc}")

            live_shap = shap_cache.get(shap_key)
            if live_shap is not None:
                fig_shap = plot_shap_attribution_chart(
                    curve_1d,
                    live_shap["shap_values"],
                    title=f"Live DeepSHAP Attribution — {active_payload['source']} (P(PC) = {live_shap['predicted_pc_prob']:.4f})",
                )
                st.pyplot(fig_shap, width="stretch")
                plt.close(fig_shap)
                render_live_shap_summary(live_shap)
                st.caption(
                    "Note: Positive SHAP values push P(PC) toward Planet Candidate and negative values push toward Non-PC "
                    "relative to the 50-sample training background. This does not establish physical causation or confirm an exoplanet."
                )

    with tab_archived:
        _render_archived_shap_explorer()


main()
