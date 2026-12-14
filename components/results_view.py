"""Plain-language screening result and signal explanation components for ExoDetect."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from components.theme import render_kpi_strip


def render_analysis_result(result: dict[str, Any]) -> None:
    """Render understandable transit screening results, model score disclosures, and disclaimers."""
    pred_label = int(result["predicted_label"])
    score = float(result["transit_score"])
    other_score = float(result["non_transit_score"])
    thresh = float(result["threshold"])
    latency_ms = float(result["latency_ms"])
    near_thresh = bool(result.get("near_threshold", False))

    verdict_title = "Possible Planet Signal" if pred_label == 1 else "Likely Non-Planetary Signal"
    accent = "#1e3a8a" if pred_label == 1 else "#475569"
    bg = "#eff6ff" if pred_label == 1 else "#f8fafc"

    st.markdown(
        f"""
        <div style="background:{bg}; border:1px solid #cbd5e1; border-left:4px solid {accent};
                    border-radius:5px; padding:0.95rem 1.15rem; margin-bottom:0.9rem;">
          <div style="font-size:0.75rem; font-weight:700; text-transform:uppercase;
                      letter-spacing:0.06em; color:{accent}; margin-bottom:0.2rem;">
            Screening Assessment
          </div>
          <div style="font-size:1.45rem; font-weight:700; color:#0f172a;">
            {html.escape(verdict_title)}
          </div>
          <div style="font-size:0.88rem; color:#334155; margin-top:0.28rem;">
            Transit Signal Score: <code>{score * 100.0:.1f}%</code> ({score:.3f}) |
            Screening Cutoff: <code>{thresh:.2f}</code>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_strip(
        [
            {
                "label": "Transit Signal Score",
                "value": f"{score * 100.0:.1f}%",
                "caption": f"Raw model score: {score:.4f}",
            },
            {
                "label": "Other Signal Score",
                "value": f"{other_score * 100.0:.1f}%",
                "caption": f"Complement: {other_score:.4f}",
            },
            {
                "label": "Decision Cutoff",
                "value": f"{thresh:.2f}",
                "caption": "Borderline margin: +/- 0.10",
            },
            {
                "label": "Analysis Time",
                "value": f"{latency_ms:.1f} ms",
                "caption": "Local model forward pass",
            },
        ]
    )

    if near_thresh:
        st.warning(
            f"**Borderline Signal:** The transit score (`{score:.3f}`) sits close to the `{thresh:.2f}` cutoff. "
            "Review the brightness dip symmetry and the optional Signal Explanation below before drawing conclusions."
        )

    if pred_label == 1:
        st.info(
            "**What this means:** The brightness dip matches patterns commonly associated with transiting "
            "planet candidates in the training catalog. However, eclipsing binary stars can produce very similar "
            "dips—**this screening result does not confirm the existence of an exoplanet.**"
        )
    else:
        st.info(
            "**What this means:** At the standard cutoff, the light curve aligns more closely with stellar "
            "variability, eclipsing binaries, or measurement noise than a clean planetary transit. Automated "
            "screening can occasionally miss faint or noisy transits."
        )

    st.caption(
        "Model Score Notice: The displayed score (0-100%) is a raw uncalibrated neural-network score reflecting "
        "pattern similarity, not a statistically calibrated physical probability or discovery confirmation."
    )


def render_signal_explanation_summary(explanation: dict[str, Any]) -> None:
    """Present simplified region-influence diagnostics without overwhelming technical jargon."""
    center_pct = float(explanation.get("central_window_abs_share", 0.0)) * 100.0
    left_pct = float(explanation.get("left_flank_abs_share", 0.0)) * 100.0
    right_pct = float(explanation.get("right_flank_abs_share", 0.0)) * 100.0
    elapsed = float(explanation.get("computation_sec", 0.0))

    render_kpi_strip(
        [
            {
                "label": "Center Window Influence",
                "value": f"{center_pct:.1f}%",
                "caption": "Steps 80-120 (expected transit)",
            },
            {
                "label": "Left Baseline Influence",
                "value": f"{left_pct:.1f}%",
                "caption": "Steps 0-79",
            },
            {
                "label": "Right Baseline Influence",
                "value": f"{right_pct:.1f}%",
                "caption": "Steps 121-200",
            },
            {
                "label": "Explanation Time",
                "value": f"{elapsed:.2f} s",
                "caption": "On-demand attribution",
            },
        ]
    )

    supp = explanation.get("top_supporting_bins", [])
    opp = explanation.get("top_opposing_bins", [])
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("**Strongest Supporting Time Steps**")
        if supp:
            df_s = pd.DataFrame(supp).rename(columns={"bin": "Step", "contribution": "Support (+)"})
            st.dataframe(df_s, width="stretch", hide_index=True)
        else:
            st.caption("No prominent supporting steps detected above zero.")
    with c2:
        st.markdown("**Strongest Opposing Time Steps**")
        if opp:
            df_o = pd.DataFrame(opp).rename(columns={"bin": "Step", "contribution": "Opposition (-)"})
            st.dataframe(df_o, width="stretch", hide_index=True)
        else:
            st.caption("No prominent opposing steps detected below zero.")
