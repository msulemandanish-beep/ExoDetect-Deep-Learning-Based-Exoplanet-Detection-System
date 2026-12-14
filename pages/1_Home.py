"""Home landing page introducing ExoDetect and guiding users into light-curve screening."""

from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from components.charts import plot_light_curve_chart
from components.theme import (
    apply_exodetect_theme,
    render_info_card,
    render_kpi_strip,
    render_page_header,
    render_sidebar,
)
from services.input_validator import InputValidationError, load_sample_input


def main() -> None:
    apply_exodetect_theme()
    render_sidebar()

    render_page_header(
        title="ExoDetect",
        subtitle="Automated Screening for Potential Exoplanet Transit Signals",
    )

    hero_left, hero_right = st.columns([1.15, 1.0], gap="large")
    with hero_left:
        st.subheader("Screen Stellar Light Curves for Transit-Like Dips")
        st.write(
            "When a distant planet passes in front of its host star from our perspective, it causes a slight, "
            "temporary dip in observed starlight. ExoDetect examines normalized 201-point brightness sequences "
            "to flag signals that resemble planetary transit candidates for closer scientific inspection."
        )
        st.info(
            "**Scientific Screening Notice:** ExoDetect prioritizes candidate signals (`Possible Planet Signal` vs. "
            "`Other Signal`). It does **not** confirm the discovery of a physical exoplanet."
        )

        if st.button("Analyze a Light Curve", type="primary", width="stretch"):
            st.switch_page("pages/2_Analyze_Light_Curve.py")

    with hero_right:
        try:
            sample = load_sample_input()
            fig = plot_light_curve_chart(
                sample["curve"],
                title="Example Normalized Transit Light Curve (201 Points)",
                highlight_center_window=True,
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption(
                "Centered brightness dip typical of a phase-folded transit event (baseline near 0.0, minimum at -1.0)."
            )
        except InputValidationError as exc:
            st.warning(str(exc))

    st.divider()

    st.subheader("How It Works")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        render_info_card(
            "1. Provide Your Data",
            "Load the built-in example light curve immediately or upload your own CSV file containing "
            "201 pre-normalized brightness observations.",
        )
    with c2:
        render_info_card(
            "2. Check & Analyze",
            "ExoDetect verifies file format, length, finite numbers, and brightness scale automatically "
            "before evaluating the curve with its trained convolutional screening model.",
        )
    with c3:
        render_info_card(
            "3. Understand the Result",
            "Review a clear plain-language verdict, raw model similarity score, curve summary metrics, "
            "and an optional region-by-region signal explanation.",
        )

    st.divider()

    st.subheader("Input Requirements & Capabilities")
    render_kpi_strip(
        [
            {
                "label": "Supported File",
                "value": "CSV (.csv)",
                "caption": "1 row x 201 cols or 201 rows x 1 col",
            },
            {
                "label": "Brightness Scale",
                "value": "Normalized",
                "caption": "Median near 0.0, dip near -1.0",
            },
            {
                "label": "Built-In Sample",
                "value": "Included",
                "caption": "Try screening with one click",
            },
            {
                "label": "Result Scope",
                "value": "Screening Only",
                "caption": "Candidate triage, not confirmation",
            },
        ]
    )


main()
