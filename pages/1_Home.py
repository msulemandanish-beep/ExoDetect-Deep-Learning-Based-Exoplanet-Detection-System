"""Page 1 — Home landing overview for ExoDetect."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from components.charts import plot_light_curve_chart
from components.metrics import render_kpi_strip, render_pipeline_workflow, render_section_card
from components.sidebar import apply_exodetect_theme, render_page_header, render_sidebar
from services.input_validator import load_sample_input
from services.model_loader import discover_models
from services.results_service import load_dataset_statistics, load_weights_manifest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _page_exists(rel_path: str) -> bool:
    return (PROJECT_ROOT / rel_path).is_file()


def main() -> None:
    apply_exodetect_theme()
    render_sidebar()

    render_page_header(
        title="ExoDetect",
        subtitle="Deep Learning-Based Exoplanet Detection System Using NASA Kepler Light Curves",
    )

    # Load verified repository metadata read-only
    ds = load_dataset_statistics()
    audit = ds.get("audit", {})
    splits = ds.get("splits", {})
    manifest = load_weights_manifest()
    models = discover_models()
    proposed_meta = manifest.get("proposed", {})
    baseline_count = len(manifest.get("baselines", {}))
    ready_count = sum(1 for m in models if m.get("available"))

    # Hero Section
    hero_left, hero_right = st.columns([1.15, 1.0], gap="large")
    with hero_left:
        st.subheader("Automated Candidate Screening on Phase-Folded Transit Light Curves")
        st.write(
            "ExoDetect analyzes 201-point phase-folded local brightness sequences from the NASA Kepler "
            "Q1-Q17 DR24 Threshold Crossing Event (TCE) catalog to distinguish likely **Planet Candidates "
            "(PC)** from **Astrophysical False Positives (AFP)** and **Non-Transiting Phenomena (NTP)**."
        )
        st.info(
            "**Scientific Screening Notice:** A Planet Candidate prediction (`PC`, probability >= 0.50) "
            "prioritizes a signal for follow-up vetting and **does not** independently confirm an exoplanet."
        )

        det_ready = _page_exists("pages/2_Exoplanet_Detection.py")
        if st.button("Open Exoplanet Detection", type="primary", width="stretch"):
            if det_ready:
                st.switch_page("pages/2_Exoplanet_Detection.py")
            else:
                st.info(
                    "The interactive Exoplanet Detection page (`pages/2_Exoplanet_Detection.py`) "
                    "will be enabled in Stage 3. Service validation and inference checks are ready."
                )

    with hero_right:
        sample = load_sample_input()
        fig = plot_light_curve_chart(
            sample["curve"],
            title="Real Kepler DR24 Sample Local Light Curve (Archived Inference Sample)",
            highlight_center_window=True,
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(
            f"Source: `{sample['source']}` (`{sample['curve'].shape[0]}` bins, "
            f"median={sample['stats']['median_flux']:.1f}, min={sample['stats']['min_flux']:.1f})."
        )

    st.divider()

    # Project Overview (4 structured cards)
    st.subheader("Project Overview: Astronomical Context & Deep Learning")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        render_section_card(
            "What Is an Exoplanet?",
            "An exoplanet is a planet orbiting a star outside our Solar System. Because distant exoplanets "
            "are faint next to bright host stars, space telescopes detect most candidates indirectly by "
            "monitoring periodic dips in stellar light rather than direct imaging.",
        )
        render_section_card(
            "How Does a Transit Affect Stellar Brightness?",
            "During a transit, the orbiting planet blocks a tiny fraction of the star's disk, creating a "
            "characteristic U-shaped drop in normalized flux centered around zero phase. Eclipsing binary "
            "stars (`AFP`) and stellar noise (`NTP`) produce competing brightness dips that confound screening.",
        )
    with c2:
        render_section_card(
            "What Is a Transit?",
            "A planetary transit occurs when a planet passes directly between its host star and the space "
            "observatory along our line of sight. Repeating transits at consistent orbital periods produce "
            "Threshold Crossing Events (TCEs) recorded by NASA's Kepler pipeline.",
        )
        render_section_card(
            "How Deep Learning Helps Screen Signals",
            "One-dimensional convolutional and recurrent networks learn morphological features across the "
            "201-bin transit ingress, bottom flatness, and flanking baselines directly from AstroNet "
            "phase-folded curves, outputting continuous candidate triage scores `P(PC | x)`.",
        )

    st.divider()

    # Factual Project Highlights
    st.subheader("Verified Project Highlights")
    total_records = int(audit.get("total_usable_records", 0))
    unique_stars = int(audit.get("unique_kepids_total", 0))
    train_n = int(splits.get("train", {}).get("count", 0))
    val_n = int(splits.get("val", {}).get("count", 0))
    test_n = int(splits.get("test", {}).get("count", 0))
    proposed_params = int(proposed_meta.get("total_params", 36825))

    render_kpi_strip(
        [
            {
                "label": "Dataset Source",
                "value": "Kepler DR24",
                "caption": "AstroNet local_view TFRecords",
            },
            {
                "label": "Total Records",
                "value": f"{total_records:,}",
                "caption": f"{unique_stars:,} unique kepid stars",
            },
            {
                "label": "Locked Partitions",
                "value": f"{train_n:,} / {val_n:,} / {test_n:,}",
                "caption": "Train / Val / Test (0 kepid overlap)",
            },
            {
                "label": "Input & Labels",
                "value": "(201, 1)",
                "caption": "Binary: PC (1) vs Non-PC (0)",
            },
            {
                "label": "Baseline Models",
                "value": str(baseline_count),
                "caption": "1D CNN, LSTM, GRU, BiLSTM",
            },
            {
                "label": "Proposed Model",
                "value": f"{proposed_params:,} params",
                "caption": f"Residual SE-CNN ({ready_count}/5 ready)",
            },
        ]
    )

    st.divider()

    # End-to-End System Workflow
    st.subheader("System Workflow")
    render_pipeline_workflow(
        [
            "NASA Kepler Dataset",
            "Data Verification",
            "Preprocessing",
            "Model Training",
            "Evaluation",
            "Explainability",
            "Prediction",
        ]
    )

    # Call to Action
    st.subheader("Navigate ExoDetect")
    cta1, cta2, cta3 = st.columns(3, gap="medium")
    with cta1:
        if st.button("Start Detection", key="cta_detect", width="stretch"):
            if _page_exists("pages/2_Exoplanet_Detection.py"):
                st.switch_page("pages/2_Exoplanet_Detection.py")
            else:
                st.info("Detection page (`pages/2_Exoplanet_Detection.py`) will be built in Stage 3.")
    with cta2:
        if st.button("View Analytics", key="cta_analytics", width="stretch"):
            if _page_exists("pages/3_Analytics_and_Benchmarks.py"):
                st.switch_page("pages/3_Analytics_and_Benchmarks.py")
            else:
                st.info("Analytics page (`pages/3_Analytics_and_Benchmarks.py`) will be built in Stage 3.")
    with cta3:
        if st.button("Learn About the Project", key="cta_docs", width="stretch"):
            st.switch_page("pages/4_About_and_Documentation.py")


main()
