"""ExoDetect multipage Streamlit application entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from components.theme import apply_exodetect_theme


def build_navigation_pages() -> list[st.Page]:
    """Register the core product workflow pages cleanly."""
    specs = [
        ("pages/1_Home.py", "Home", True),
        ("pages/2_Analyze_Light_Curve.py", "Analyze Light Curve", False),
        ("pages/3_About.py", "About", False),
    ]
    return [
        st.Page(rel_path, title=title, default=is_default)
        for rel_path, title, is_default in specs
        if (PROJECT_ROOT / rel_path).is_file()
    ]


def main() -> None:
    st.set_page_config(
        page_title="ExoDetect — Exoplanet Transit Signal Screening",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_exodetect_theme()
    nav = st.navigation(build_navigation_pages())
    nav.run()


if __name__ == "__main__":
    main()
