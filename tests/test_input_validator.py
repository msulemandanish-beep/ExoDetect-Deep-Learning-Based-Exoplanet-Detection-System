"""Stage 1 unit tests for services/input_validator.py."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from services.input_validator import (
    LIGHT_CURVE_LENGTH,
    load_sample_input,
    parse_csv_light_curve,
    validate_light_curve_array,
)


def _sample_curve() -> np.ndarray:
    return np.load("experiments/sample_inference_input.npy")


def test_load_sample_input_valid() -> None:
    out = load_sample_input()
    assert out["curve"].shape == (LIGHT_CURVE_LENGTH,)
    assert out["tensor"].shape == (1, LIGHT_CURVE_LENGTH, 1)
    assert out["tensor"].dtype == np.float32
    assert out["stats"]["length"] == LIGHT_CURVE_LENGTH
    assert pytest.approx(out["stats"]["median_flux"], abs=1e-6) == 0.0
    assert pytest.approx(out["stats"]["min_flux"], abs=1e-6) == -1.0


def test_parse_csv_single_row_and_single_column_with_and_without_headers() -> None:
    sample = _sample_curve()

    # 1. Single row without header (1 x 201)
    row_csv = ",".join(f"{float(v):.6f}" for v in sample)
    parsed_row = parse_csv_light_curve(row_csv, filename="curve_row.csv")
    assert parsed_row["tensor"].shape == (1, 201, 1)
    assert parsed_row["layout"] == "single_row_1x201"
    np.testing.assert_allclose(parsed_row["curve"], sample, atol=1e-5)

    # 2. Single row WITH text header (2 x 201 -> 1 header + 1 data)
    header_row = ",".join(f"bin_{i}" for i in range(201))
    parsed_row_hdr = parse_csv_light_curve(f"{header_row}\n{row_csv}", filename="curve_row_hdr.csv")
    assert parsed_row_hdr["layout"] == "single_row_1x201"
    np.testing.assert_allclose(parsed_row_hdr["curve"], sample, atol=1e-5)

    # 3. Single column without header (201 x 1)
    col_csv = "\n".join(f"{float(v):.6f}" for v in sample)
    parsed_col = parse_csv_light_curve(io.BytesIO(col_csv.encode("utf-8")), filename="curve_col.csv")
    assert parsed_col["layout"] == "single_column_201x1"
    np.testing.assert_allclose(parsed_col["curve"], sample, atol=1e-5)

    # 4. Single column WITH text header (202 x 1 -> 1 header + 201 values)
    parsed_col_hdr = parse_csv_light_curve(f"flux\n{col_csv}", filename="curve_col_hdr.csv")
    assert parsed_col_hdr["layout"] == "single_column_201x1"
    np.testing.assert_allclose(parsed_col_hdr["curve"], sample, atol=1e-5)


def test_parse_csv_rejects_invalid_files_formats_and_values() -> None:
    sample = _sample_curve()

    # Unsupported extension
    with pytest.raises(ValueError, match="Unsupported file format"):
        parse_csv_light_curve(",".join(map(str, sample)), filename="curve.txt")

    # Empty CSV
    with pytest.raises(ValueError, match="empty"):
        parse_csv_light_curve("   \n  ", filename="empty.csv")

    # Header only
    with pytest.raises(ValueError, match="zero flux observations"):
        parse_csv_light_curve("flux\n", filename="header_only.csv")

    # Incorrect lengths (200 and 202)
    with pytest.raises(ValueError, match="Expected exactly 201"):
        parse_csv_light_curve("\n".join(f"{float(v):.6f}" for v in sample[:200]), filename="short.csv")
    with pytest.raises(ValueError, match="Expected exactly 201"):
        parse_csv_light_curve(",".join([f"{float(v):.6f}" for v in sample] + ["0.0"]), filename="long.csv")

    # NaN / Inf / missing cell / non-numeric string
    bad_nan = list(sample)
    bad_nan[100] = np.nan
    with pytest.raises(ValueError, match="Invalid non-finite"):
        parse_csv_light_curve("\n".join(str(v) for v in bad_nan), filename="nan.csv")

    bad_inf = list(sample)
    bad_inf[50] = np.inf
    with pytest.raises(ValueError, match="Invalid non-finite"):
        parse_csv_light_curve("\n".join(str(v) for v in bad_inf), filename="inf.csv")

    row_missing = [f"{float(v):.6f}" for v in sample]
    row_missing[10] = ""
    with pytest.raises(ValueError, match="empty or missing cells"):
        parse_csv_light_curve(",".join(row_missing), filename="missing.csv")

    row_text = [f"{float(v):.6f}" for v in sample]
    row_text[10] = "not_a_number"
    with pytest.raises(ValueError):
        parse_csv_light_curve("flux\n" + "\n".join(row_text), filename="bad_str.csv")

    # Ambiguous multi-row / multi-column CSV (2 rows x 201 cols, or 201 rows x 2 cols)
    two_rows = "\n".join([",".join(f"{float(v):.6f}" for v in sample)] * 2)
    with pytest.raises(ValueError, match="Ambiguous CSV dimensions"):
        parse_csv_light_curve(two_rows, filename="multi_row.csv")

    two_cols = "\n".join(f"{i},{float(v):.6f}" for i, v in enumerate(sample))
    with pytest.raises(ValueError, match="Ambiguous CSV dimensions"):
        parse_csv_light_curve(two_cols, filename="two_cols.csv")

    # Jagged CSV rows
    jagged = ",".join(["0.0"] * 201) + "\n" + ",".join(["0.0"] * 200)
    with pytest.raises(ValueError, match="Inconsistent CSV column counts"):
        parse_csv_light_curve(jagged, filename="jagged.csv")


def test_parse_csv_rejects_raw_unnormalized_or_constant_curves() -> None:
    # Unnormalized raw Kepler flux (~100,000 counts) must not be silently rescaled.
    raw_flux = 100000.0 + np.random.default_rng(7).normal(0.0, 20.0, size=201)
    with pytest.raises(ValueError, match="Input scale mismatch"):
        parse_csv_light_curve("\n".join(f"{v:.4f}" for v in raw_flux), filename="raw.csv")

    # Constant zero-variance flux
    with pytest.raises(ValueError, match="zero flux variance"):
        parse_csv_light_curve("\n".join(["0.0"] * 201), filename="flat.csv")


def test_validate_light_curve_array_shapes_and_errors() -> None:
    sample = _sample_curve()
    for arr in (sample, sample.reshape(1, 201), sample.reshape(201, 1), sample.reshape(1, 201, 1)):
        res = validate_light_curve_array(arr, require_astronet_scale=True)
        assert res["tensor"].shape == (1, 201, 1)

    with pytest.raises(ValueError):
        validate_light_curve_array(np.zeros((2, 201)))
    with pytest.raises(ValueError):
        validate_light_curve_array([True] * 201)
    with pytest.raises(ValueError):
        validate_light_curve_array(np.array([np.nan] * 201))
