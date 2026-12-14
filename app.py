"""Streamlit multipage application entrypoint for ExoDetect (Week 3)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from components.sidebar import apply_exodetect_theme


def build_navigation_pages() -> list[Any]:
    """Register available ExoDetect pages cleanly without failing on later-stage placeholders."""
    candidates = [
        ("pages/1_Home.py", "Home", True),
        ("pages/2_Exoplanet_Detection.py", "Exoplanet Detection", False),
        ("pages/3_Analytics_and_Benchmarks.py", "Analytics & Benchmarks", False),
        ("pages/4_About_and_Documentation.py", "About & Documentation", False),
    ]
    registered = []
    for rel_path, title, is_default in candidates:
        if (PROJECT_ROOT / rel_path).is_file():
            registered.append(st.Page(rel_path, title=title, default=is_default))
    return registered


def main() -> None:
    st.set_page_config(
        page_title="ExoDetect — Deep Learning Exoplanet Candidate Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_exodetect_theme()
    pages = build_navigation_pages()
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
