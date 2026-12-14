"""Prediction summary card and SHAP metrics components for Page 2."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from components.metrics import render_kpi_strip


def render_prediction_result_card(result: dict[str, Any]) -> None:
    """Render clean prediction output metrics, near-threshold caution, and class semantics."""
    pred_class = str(result["predicted_class"])
    pred_label = int(result["predicted_label"])
    p_pc = float(result["pc_probability"])
    p_non = float(result["non_pc_probability"])
    conf = float(result["confidence"])
    thresh = float(result["threshold"])
    latency_ms = float(result["latency_ms"])
    model_name = str(result.get("model_name", result.get("model_key", "")))
    near_thresh = bool(result.get("near_threshold", False))

    class_title = "Planet Candidate (PC)" if pred_label == 1 else "Non-Planet Candidate (Non-PC)"
    accent = "#1e3a8a" if pred_label == 1 else "#475569"
    bg = "#eff6ff" if pred_label == 1 else "#f8fafc"

    st.markdown(
        f"""
        <div style="background:{bg}; border:1px solid #cbd5e1; border-left:4px solid {accent};
                    border-radius:4px; padding:0.9rem 1.05rem; margin-bottom:0.85rem;">
          <div style="font-size:0.76rem; font-weight:700; text-transform:uppercase;
                      letter-spacing:0.05em; color:{accent}; margin-bottom:0.2rem;">
            Prediction Result ({html.escape(model_name)})
          </div>
          <div style="font-size:1.38rem; font-weight:700; color:#0f172a;">
            {html.escape(class_title)}
          </div>
          <div style="font-size:0.86rem; color:#334155; margin-top:0.25rem;">
            Numeric Label: <code>{pred_label}</code> (<code>{html.escape(pred_class)}</code>) |
            Classification Threshold: <code>{thresh * 100.0:.0f}%</code>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_strip(
        [
            {
                "label": "Planet Candidate Prob.",
                "value": f"{p_pc * 100.0:.2f}%",
                "caption": f"P(PC) = {p_pc:.6f}",
            },
            {
                "label": "Non-Planet Candidate Prob.",
                "value": f"{p_non * 100.0:.2f}%",
                "caption": f"P(Non-PC) = {p_non:.6f}",
            },
            {
                "label": "Confidence",
                "value": f"{conf * 100.0:.2f}%",
                "caption": "Predicted class probability",
            },
            {
                "label": "Inference Latency",
                "value": f"{latency_ms:.3f} ms",
                "caption": "CPU single-sample forward pass",
            },
        ]
    )

    if near_thresh:
        st.warning(
            f"**Low-Margin Borderline Prediction:** `P(PC) = {p_pc:.4f}` lies within `0.10` of the "
            f"`{thresh:.2f}` decision threshold. Treat this classification with extra caution and inspect "
            "the light-curve morphology and SHAP attribution pattern carefully."
        )

    if pred_label == 1:
        st.info(
            "**Interpretation:** `Planet Candidate (PC)` indicates the local transit dip resembles candidate "
            "signatures seen in training data. **This is a statistical screening score and not a confirmation of an exoplanet.**"
        )
    else:
        st.info(
            "**Interpretation:** `Non-Planet Candidate (Non-PC)` indicates the flux profile aligns closer to "
            "Astrophysical False Positives (`AFP`) or Non-Transiting Phenomena (`NTP`) at threshold `0.50`. "
            "Model predictions can still miss subtle or sloped transits and do not replace astrophysical inspection."
        )

    st.caption(
        "Scientific Screening Disclaimer: Output probabilities `P(PC | x)` are candidate triage indicators "
        "conditioned on AstroNet DR24 local-view flux curves and cannot guarantee scientific correctness."
    )


def render_live_shap_summary(shap_res: dict[str, Any]) -> None:
    """Display summary metrics and top contributing bins for optional live DeepSHAP."""
    render_kpi_strip(
        [
            {
                "label": "Baseline Output E[f(X_bg)]",
                "value": f"{float(shap_res['base_value']):.6f}",
                "caption": f"{int(shap_res['background_size'])} training-only curves",
            },
            {
                "label": "Sum of SHAP Values",
                "value": f"{float(shap_res['shap_sum']):+.6f}",
                "caption": f"Reconstructed = {float(shap_res['reconstructed_prob']):.6f}",
            },
            {
                "label": "Central [80-120] |SHAP|",
                "value": f"{float(shap_res['central_80_120_abs_share']) * 100.0:.2f}%",
                "caption": f"Additivity err: {float(shap_res['additivity_error']):.2e}",
            },
            {
                "label": "SHAP Computation Time",
                "value": f"{float(shap_res['computation_sec']):.3f} s",
                "caption": "CPU DeepExplainer runtime",
            },
        ]
    )

    c_pos, c_neg = st.columns(2, gap="medium")
    with c_pos:
        st.markdown("**Top Positive Bins (Push Toward `PC`)**")
        pos_df = pd.DataFrame(shap_res.get("top_positive_bins", []))
        if not pos_df.empty:
            st.dataframe(pos_df, width="stretch", hide_index=True)
    with c_neg:
        st.markdown("**Top Negative Bins (Push Toward `Non-PC`)**")
        neg_df = pd.DataFrame(shap_res.get("top_negative_bins", []))
        if not neg_df.empty:
            st.dataframe(neg_df, width="stretch", hide_index=True)
