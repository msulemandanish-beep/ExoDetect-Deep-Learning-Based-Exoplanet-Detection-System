"""Metric cards, section containers, and workflow diagram components."""

from __future__ import annotations

import html
import re
from typing import Sequence

import streamlit as st


def _format_inline_code(text: str) -> str:
    """Escape HTML special characters safely while styling inline `code` spans."""
    escaped = html.escape(str(text))
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def render_kpi_strip(items: Sequence[dict[str, str]]) -> None:
    """Render a responsive grid of factual KPI summary boxes."""
    if not items:
        return
    cards_html: list[str] = []
    for item in items:
        label = _format_inline_code(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "")))
        caption = _format_inline_code(str(item.get("caption", "")))
        cards_html.append(
            f"""
            <div class="exo-kpi">
              <div class="exo-kpi-label">{label}</div>
              <div class="exo-kpi-value">{value}</div>
              <div class="exo-kpi-caption">{caption}</div>
            </div>
            """.strip()
        )
    st.markdown(
        f'<div class="exo-kpi-grid">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def render_section_card(title: str, body_html: str, muted: bool = False) -> None:
    """Render a bordered academic content card."""
    css_class = "exo-card-muted" if muted else "exo-card"
    formatted_body = _format_inline_code(body_html)
    st.markdown(
        f"""
        <div class="{css_class}">
          <div style="font-weight:700; font-size:0.96rem; color:#0f172a; margin-bottom:0.35rem;">{html.escape(title)}</div>
          <div style="font-size:0.90rem; color:#334155; line-height:1.5;">{formatted_body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_workflow(steps: Sequence[str]) -> None:
    """Render the sequential ExoDetect pipeline stages horizontally."""
    parts: list[str] = []
    for idx, step in enumerate(steps):
        if idx > 0:
            parts.append('<span class="exo-arrow">&rarr;</span>')
        parts.append(f'<span class="exo-step">{html.escape(step)}</span>')
    st.markdown(
        f'<div class="exo-workflow">{"".join(parts)}</div>',
        unsafe_allow_html=True,
    )
