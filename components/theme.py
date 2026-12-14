"""Light-mode scientific observatory styling, headers, and navigation chrome for ExoDetect."""

from __future__ import annotations

import html
import re
from typing import Sequence

import streamlit as st

from services.model_loader import check_model_availability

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
    max-width: 1120px;
  }
  .exo-header {
    border-top: 3px solid #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding: 0.75rem 0 0.9rem 0;
    margin-bottom: 1.35rem;
  }
  .exo-kicker {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1e3a8a;
    margin-bottom: 0.25rem;
  }
  .exo-title {
    font-size: 1.95rem;
    font-weight: 700;
    line-height: 1.18;
    color: #0f172a;
    margin: 0 0 0.25rem 0;
  }
  .exo-subtitle {
    font-size: 1.0rem;
    color: #475569;
    margin: 0;
  }
  .exo-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 1.0rem 1.1rem;
    margin-bottom: 0.85rem;
    height: 100%;
  }
  .exo-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 0.7rem;
    margin-bottom: 0.9rem;
  }
  .exo-kpi {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 0.75rem 0.95rem;
    overflow-wrap: break-word;
  }
  .exo-kpi-label {
    font-size: 0.74rem;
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
    font-size: 0.79rem;
    color: #64748b;
    margin-top: 0.22rem;
  }
  .exo-sidebar-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 0.8rem 0.9rem;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
    font-size: 0.83rem;
    color: #334155;
    line-height: 1.5;
  }
  .exo-disclaimer {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 3px solid #b45309;
    border-radius: 5px;
    padding: 0.75rem 0.9rem;
    font-size: 0.83rem;
    color: #78350f;
    line-height: 1.45;
  }
</style>
"""


def _format_inline_code(text: str) -> str:
    escaped = html.escape(str(text))
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def apply_exodetect_theme() -> None:
    """Inject consistent light-mode scientific typography and card styling."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    kicker: str = "ExoDetect · Transit Light-Curve Screening",
) -> None:
    """Render a clean, restrained header block at the top of each page."""
    st.markdown(
        f"""
        <div class="exo-header">
          <div class="exo-kicker">{html.escape(kicker)}</div>
          <div class="exo-title">{html.escape(title)}</div>
          <p class="exo-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: Sequence[dict[str, str]]) -> None:
    """Render a responsive horizontal strip of concise metric tiles."""
    if not items:
        return
    cards: list[str] = []
    for item in items:
        label = _format_inline_code(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "")))
        caption = _format_inline_code(str(item.get("caption", "")))
        cards.append(
            f"""
            <div class="exo-kpi">
              <div class="exo-kpi-label">{label}</div>
              <div class="exo-kpi-value">{value}</div>
              <div class="exo-kpi-caption">{caption}</div>
            </div>
            """.strip()
        )
    st.markdown(f'<div class="exo-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_info_card(title: str, body: str) -> None:
    """Render a bordered explanatory card with safe inline code formatting."""
    st.markdown(
        f"""
        <div class="exo-card">
          <div style="font-weight:700; font-size:0.98rem; color:#0f172a; margin-bottom:0.35rem;">{html.escape(title)}</div>
          <div style="font-size:0.91rem; color:#334155; line-height:1.52;">{_format_inline_code(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render shared product status and screening notice in the sidebar."""
    status = check_model_availability()
    engine_state = "Ready" if status["ready"] else "Unavailable"

    with st.sidebar:
        st.markdown(
            f"""
            <div class="exo-sidebar-box">
              <div style="font-weight:700; color:#1e3a8a; margin-bottom:0.35rem;">ExoDetect Status</div>
              <div><strong>Analysis Engine:</strong> {html.escape(engine_state)}</div>
              <div><strong>Expected Input:</strong> {int(status['input_length'])} flux points</div>
              <div><strong>Score Cutoff:</strong> {float(status['decision_threshold']):.2f}</div>
            </div>
            <div class="exo-disclaimer">
              <strong>Screening Notice:</strong> Results highlight light-curve patterns resembling
              planetary transits for follow-up review and do not confirm an exoplanet.
            </div>
            """,
            unsafe_allow_html=True,
        )
