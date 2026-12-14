"""Stage 2 Streamlit UI tests for app.py, Home, and About & Documentation pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _all_text(at: AppTest) -> str:
    parts: list[str] = []
    for coll in (at.markdown, at.subheader, at.title, at.header, at.text, at.caption, at.info, at.warning):
        for elem in coll:
            parts.append(str(getattr(elem, "value", "")))
    return "\n".join(parts)


def test_app_entrypoint_renders_home_with_navigation() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=30)
    assert not at.exception
    rendered = _all_text(at)
    assert "ExoDetect" in rendered
    assert "15,737" in rendered
    assert "Kepler DR24" in rendered


def test_home_page_displays_real_metadata_and_handles_ctas() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "pages" / "1_Home.py"))
    at.run(timeout=30)
    assert not at.exception

    rendered = _all_text(at)
    assert "What Is an Exoplanet?" in rendered
    assert "What Is a Transit?" in rendered
    assert "How Does a Transit Affect Stellar Brightness?" in rendered
    assert "How Deep Learning Helps Screen Signals" in rendered
    assert "36,825" in rendered
    assert "NASA Kepler Dataset" in rendered
    btn_labels = [b.label for b in at.button]
    assert "Open Exoplanet Detection" in btn_labels
    assert "Start Detection" in btn_labels
    assert "View Analytics" in btn_labels
    assert "Learn About the Project" in btn_labels


def test_documentation_page_loads_real_artifacts_tables_and_citations() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "pages" / "4_About_and_Documentation.py"))
    at.run(timeout=30)
    assert not at.exception

    rendered = _all_text(at)
    assert "About & Documentation" in rendered
    assert "Test-Set Provenance Disclosure" in rendered
    assert "BinaryFocalLoss" in rendered
    assert "Shallue, C. J., & Vanderburg, A. (2018)" in rendered
    assert "Hernàndez-Carnerero" in rendered
    assert "Xie, D." in rendered
    assert "Waghumbare, A." in rendered
    assert len(at.dataframe) >= 3
    assert len(at.dataframe[0].value) == 3
    assert len(at.dataframe[1].value) == 4


def test_app_can_switch_from_home_to_documentation() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=30)
    assert not at.exception

    docs_btn = next(b for b in at.button if b.label == "Learn About the Project")
    docs_btn.click().run(timeout=30)
    assert not at.exception
    rendered = _all_text(at)
    assert "Complete Project Methodology" in rendered
