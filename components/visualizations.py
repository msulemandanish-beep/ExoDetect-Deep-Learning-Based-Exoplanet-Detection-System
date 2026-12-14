"""Helpers for rendering archived project visualizations safely in Streamlit."""

from __future__ import annotations

from pathlib import Path

import streamlit as st


def render_saved_figure(
    image_path: str | Path | None,
    caption: str,
    missing_message: str = "Requested figure file is not available in the workspace.",
) -> bool:
    """Display an existing saved PNG figure if present, or show a clean info notice."""
    if image_path is None:
        st.info(missing_message)
        return False
    path = Path(image_path)
    if not path.is_file():
        st.info(f"{missing_message} (`{path}`)")
        return False
    st.image(str(path), caption=caption, width="stretch")
    return True
