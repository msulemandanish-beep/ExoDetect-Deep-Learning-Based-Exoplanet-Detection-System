"""About page describing product scope, input requirements, model overview, and limitations."""

from __future__ import annotations

import streamlit as st

from components.theme import apply_exodetect_theme, render_info_card, render_page_header, render_sidebar
from services.model_loader import load_model_metadata


def main() -> None:
    apply_exodetect_theme()
    render_sidebar()

    render_page_header(
        title="About ExoDetect",
        subtitle="Intended Use, Signal Input Contract, Model Overview, Scientific Scope & Attribution",
    )

    meta = load_model_metadata()
    model_name = str(meta.get("model_name", "ExoDetect Residual SE-Attention 1D CNN"))
    total_params = int(meta.get("total_params", 36825))
    sci_attr = meta.get("scientific_attribution", {})

    st.subheader("What ExoDetect Does")
    st.write(
        "ExoDetect is an automated transit screening tool designed to examine phase-folded stellar brightness "
        "time series (**light curves**) and highlight signals that resemble planetary transits. Because space "
        "telescope surveys monitor hundreds of thousands of stars continuously, automated triage helps researchers "
        "and citizen scientists prioritize candidates for deeper astrophysical vetting."
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        render_info_card(
            "Intended Users",
            "Built for astronomy researchers, educators, students, and citizen scientists working with normalized "
            "phase-folded transit light-curve windows.",
        )
    with c2:
        render_info_card(
            "Analysis Engine",
            f"Runs `{model_name}` (`{total_params:,}` parameters) optimized for 1D transit dip morphology, "
            "with optional on-demand local region explanations.",
        )

    st.divider()

    st.subheader("Input Format & Normalization Contract")
    st.markdown(
        "- **Sequence Length:** Exactly `201` finite numeric brightness values per light curve.\n"
        "- **CSV Layouts Accepted:** Single horizontal row (`1 row × 201 columns`) or single vertical column "
        "(`201 rows × 1 column`), UTF-8 encoded, with at most one optional text header row.\n"
        "- **Required Normalization:** Brightness observations must already be phase-folded around the transit "
        "midpoint (`steps 80–120`) and normalized per curve with out-of-transit baseline median near `0.0` and "
        "deepest dip near `-1.0`.\n"
        "- **Why Raw Flux Files Are Rejected:** Raw unnormalized telescope time series cannot be folded or "
        "rescaled safely without orbital period, transit epoch, and duration metadata. ExoDetect validates "
        "input scale strictly instead of guessing or silently distorting measurements."
    )

    st.divider()

    st.subheader("Scientific Scope & Limitations")
    st.warning(
        "**Candidate Screening Only — Not Planetary Confirmation:** ExoDetect produces a pattern-matching model "
        "score in `[0, 1]` and classifies signals as **Possible Planet Signal** or **Other Signal** at a "
        "fixed `0.50` cutoff. The numeric score is an **uncalibrated model output**, not a calibrated physical "
        "discovery probability."
    )
    st.markdown(
        "- **Eclipsing Binary Mimics:** Grazing or blended binary star systems whose secondary eclipses fall "
        "outside the short 201-point local transit window can produce symmetric dips closely resembling planetary transits.\n"
        "- **False Negatives on Noisy or Sloped Curves:** Strong stellar variability, baseline drift, or narrow "
        "off-center dips may cause a genuine candidate to score below `0.50`.\n"
        "- **Explanation Boundaries:** The optional Signal Explanation visualizes which observation steps drove "
        "the neural network score relative to reference light curves; it does not prove physical transit causation."
    )

    st.divider()

    st.subheader("Data Attribution & Licensing")
    st.markdown(
        f"- **Training Data Heritage:** Trained on public light-curve representations derived from the "
        f"{sci_attr.get('training_data_source', 'NASA Kepler Q1-Q17 DR24 catalog')}, following the "
        f"local-view formulation introduced by {sci_attr.get('reference', 'Shallue & Vanderburg (2018)')}.\n"
        f"- **Affiliation Disclaimer:** {sci_attr.get('affiliation_disclaimer', 'Independent scientific software; not affiliated with or endorsed by NASA.')}\n"
        "- **License:** Released under the MIT License (`LICENSE`)."
    )


main()
