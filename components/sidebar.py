"""Central academic theme styling, page header, and shared sidebar for ExoDetect."""

from __future__ import annotations

from typing import Any

import streamlit as st

from services.model_loader import discover_models
from services.results_service import load_dataset_statistics

_CUSTOM_CSS = """
<style>
  html, body, [class*="css"] {
    font-family: "Segoe UI", "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0f172a;
  }
  .stApp {
    background-color: #ffffff;
  }
  section[data-testid="stSidebar"] {
    background-color: #f8fafc;
    border-right: 1px solid #e2e8f0;
  }
  .block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
  }
  .exo-header {
    border-top: 3px solid #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding: 0.75rem 0 0.85rem 0;
    margin-bottom: 1.25rem;
  }
  .exo-kicker {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #1e3a8a;
    margin-bottom: 0.25rem;
  }
  .exo-title {
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.2;
    color: #0f172a;
    margin: 0 0 0.25rem 0;
  }
  .exo-subtitle {
    font-size: 0.98rem;
    color: #475569;
    margin: 0;
  }
  .exo-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 0.95rem 1.05rem;
    margin-bottom: 0.85rem;
  }
  .exo-card-muted {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #1e3a8a;
    border-radius: 4px;
    padding: 0.85rem 1.0rem;
    margin-bottom: 0.85rem;
  }
  .exo-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 0.65rem;
    margin-bottom: 0.85rem;
  }
  .exo-kpi {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 0.75rem 0.9rem;
    height: 100%;
    overflow-wrap: break-word;
  }
  .exo-kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #475569;
    margin-bottom: 0.2rem;
  }
  .exo-kpi-value {
    font-size: 1.28rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
  }
  .exo-kpi-caption {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.2rem;
  }
  .exo-workflow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    padding: 0.75rem 0.9rem;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    margin: 0.5rem 0 1.0rem 0;
  }
  .exo-step {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 3px;
    padding: 0.35rem 0.65rem;
    font-size: 0.83rem;
    font-weight: 600;
    color: #0f172a;
  }
  .exo-arrow {
    color: #1e3a8a;
    font-weight: 700;
    font-size: 0.92rem;
  }
  .exo-sidebar-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 0.75rem 0.85rem;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
    font-size: 0.82rem;
    color: #334155;
  }
  .exo-disclaimer {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 3px solid #b45309;
    border-radius: 4px;
    padding: 0.75rem 0.9rem;
    font-size: 0.84rem;
    color: #78350f;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
  }
</style>
"""


def apply_exodetect_theme() -> None:
    """Inject crisp, light-mode academic styling cleanly across pages."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    kicker: str = "ExoDetect | Deep Learning-Based Exoplanet Detection System",
) -> None:
    """Render a consistent academic top header without decorative clutter."""
    st.markdown(
        f"""
        <div class="exo-header">
          <div class="exo-kicker">{kicker}</div>
          <h1 class="exo-title">{title}</h1>
          <p class="exo-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _safe_sidebar_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "total_records": "N/A",
        "unique_stars": "N/A",
        "ready_models": 0,
        "total_models": 0,
    }
    try:
        ds = load_dataset_statistics()
        audit = ds.get("audit", {})
        snapshot["total_records"] = f"{int(audit.get('total_usable_records', 0)):,}"
        snapshot["unique_stars"] = f"{int(audit.get('unique_kepids_total', 0)):,}"
    except Exception:
        pass
    try:
        models = discover_models()
        snapshot["total_models"] = len(models)
        snapshot["ready_models"] = sum(1 for m in models if m.get("available"))
    except Exception:
        pass
    return snapshot


def render_sidebar() -> None:
    """Render concise factual project metadata and scientific disclaimer in the sidebar."""
    snap = _safe_sidebar_snapshot()
    with st.sidebar:
        st.markdown(
            f"""
            <div class="exo-sidebar-box">
              <div style="font-weight:700; color:#1e3a8a; font-size:0.9rem; margin-bottom:0.35rem;">
                ExoDetect System Summary
              </div>
              <div><strong>Course:</strong> AIC380 (Fall 2026)</div>
              <div><strong>Institution:</strong> COMSATS Attock</div>
              <div><strong>Dataset:</strong> Kepler DR24 / AstroNet</div>
              <div><strong>Records:</strong> {snap['total_records']} ({snap['unique_stars']} stars)</div>
              <div><strong>Input Tensor:</strong> <code>(201, 1)</code> float32</div>
              <div><strong>Checkpoints Ready:</strong> {snap['ready_models']} / {snap['total_models']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="exo-disclaimer">
              <strong>Scientific Notice:</strong><br/>
              Outputs represent candidate triage scores <em>P(PC | x)</em> for follow-up screening and <strong>do not</strong> constitute confirmed exoplanet discoveries.
            </div>
            """,
            unsafe_allow_html=True,
        )
