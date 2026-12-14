"""End-to-end Streamlit UI and academic-content isolation tests for ExoDetect."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_ACADEMIC_TERMS = (
    "COMSATS",
    "Attock",
    "AIC380",
    "Maryam Bibi",
    "Fall 2026",
    "Lab Assignment",
    "Assignment 3",
    "Assignment 4",
    "Week 1",
    "Week 2",
    "Week 3",
    "StratifiedGroupKFold",
    "weights_manifest",
)


def _collect_text(at: AppTest) -> str:
    parts: list[str] = []
    for coll in (
        at.markdown,
        at.subheader,
        at.title,
        at.header,
        at.text,
        at.caption,
        at.info,
        at.warning,
        at.error,
    ):
        for elem in coll:
            parts.append(str(getattr(elem, "value", "")))
    return "\n".join(parts)


def test_home_page_renders_and_navigates_cleanly() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=30)
    assert not at.exception

    text = _collect_text(at)
    assert "ExoDetect" in text
    assert "Analyze a Light Curve" in [b.label for b in at.button]
    for term in FORBIDDEN_ACADEMIC_TERMS:
        assert term.lower() not in text.lower()

    cta = next(b for b in at.button if b.label == "Analyze a Light Curve")
    cta.click().run(timeout=30)
    assert not at.exception
    assert "Provide Your Data" in _collect_text(at)


def test_analyze_page_sample_csv_validation_prediction_and_explanation() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "pages" / "2_Analyze_Light_Curve.py"))
    at.run(timeout=30)
    assert not at.exception

    # Load built-in example
    sample_btn = next(b for b in at.button if b.label == "Load Built-in Example")
    sample_btn.click().run(timeout=30)
    assert not at.exception
    assert "Built-in Example Light Curve" in _collect_text(at)

    # Analyze signal -> Possible Planet Signal, optional explanation stays uncomputed
    analyze_btn = next(b for b in at.button if b.label == "Analyze Signal")
    analyze_btn.click().run(timeout=30)
    assert not at.exception
    rendered = _collect_text(at)
    assert "Possible Planet Signal" in rendered
    assert "83.1%" in rendered
    assert "does not confirm" in rendered.lower()
    assert "Center Window Influence" not in rendered

    # Generate Signal Explanation on demand
    expl_btn = next(b for b in at.button if b.label == "Generate Signal Explanation")
    expl_btn.click().run(timeout=45)
    assert not at.exception
    assert "Center Window Influence" in _collect_text(at)

    # Upload valid CSV
    sample = np.load(PROJECT_ROOT / "assets" / "sample_light_curve.npy")
    valid_csv = (",".join(f"{float(v):.6f}" for v in sample) + "\n").encode("utf-8")
    at.file_uploader[0].set_value(("valid_curve.csv", valid_csv, "text/csv")).run(timeout=30)
    assert not at.exception
    assert not at.error
    assert "valid_curve.csv" in _collect_text(at)

    # Upload invalid short CSV -> clean guidance without Python traceback or Windows path
    at.file_uploader[0].set_value(("short.csv", b"0.0,-0.5,-1.0\n", "text/csv")).run(timeout=30)
    assert not at.exception
    assert len(at.error) == 1
    err_text = str(at.error[0].value)
    assert "Expected exactly 201 brightness values" in err_text
    assert "Traceback" not in err_text
    assert "E:\\" not in err_text


def test_about_page_is_product_focused_and_free_of_academic_jargon() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "pages" / "3_About.py"))
    at.run(timeout=30)
    assert not at.exception

    text = _collect_text(at)
    assert "About ExoDetect" in text
    assert "Candidate Screening Only" in text
    for term in FORBIDDEN_ACADEMIC_TERMS:
        assert term.lower() not in text.lower()
