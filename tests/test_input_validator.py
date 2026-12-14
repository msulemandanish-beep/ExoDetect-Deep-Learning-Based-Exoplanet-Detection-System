"""Tests for strict input validation, CSV parsing, and user-safe error messages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from services.input_validator import (
    InputValidationError,
    load_sample_input,
    parse_csv_light_curve,
    validate_light_curve_array,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _valid_sample_curve() -> np.ndarray:
    return np.load(PROJECT_ROOT / "assets" / "sample_light_curve.npy").reshape(201)


def test_load_built_in_example_curve() -> None:
    payload = load_sample_input()
    assert payload["curve"].shape == (201,)
    assert payload["tensor"].shape == (1, 201, 1)
    assert payload["stats"]["length"] == 201
    assert payload["stats"]["median_flux"] == pytest.approx(0.0, abs=1e-4)
    assert payload["stats"]["min_flux"] == pytest.approx(-1.0, abs=1e-4)


def test_parse_csv_valid_horizontal_and_vertical_with_optional_header() -> None:
    sample = _valid_sample_curve()

    row_csv = ",".join(f"{float(v):.6f}" for v in sample) + "\n"
    res_row = parse_csv_light_curve(row_csv, filename="horizontal.csv")
    assert res_row["layout"] == "1 row x 201 columns"
    assert np.allclose(res_row["curve"], sample, atol=1e-5)

    col_csv = "flux\n" + "\n".join(f"{float(v):.6f}" for v in sample) + "\n"
    res_col = parse_csv_light_curve(col_csv, filename="vertical.csv")
    assert res_col["layout"] == "201 rows x 1 column"
    assert np.allclose(res_col["curve"], sample, atol=1e-5)


def test_parse_csv_rejects_bad_formats_missing_values_and_wrong_lengths() -> None:
    sample = _valid_sample_curve()

    with pytest.raises(InputValidationError, match="Unsupported file type"):
        parse_csv_light_curve("0.0\n", filename="light_curve.txt")

    with pytest.raises(InputValidationError, match="empty"):
        parse_csv_light_curve("   \n\n  ", filename="empty.csv")

    with pytest.raises(InputValidationError, match="Expected exactly 201"):
        parse_csv_light_curve(",".join("0.0" for _ in range(50)), filename="short.csv")

    with pytest.raises(InputValidationError, match="Expected exactly 201"):
        parse_csv_light_curve("\n".join("0.0" for _ in range(250)), filename="long_col.csv")

    bad_missing = list(sample)
    tokens = [f"{float(v):.6f}" for v in bad_missing]
    tokens[10] = ""
    with pytest.raises(InputValidationError, match="Missing values or blank cells"):
        parse_csv_light_curve(",".join(tokens), filename="missing_cell.csv")

    tokens[10] = "NaN"
    with pytest.raises(InputValidationError, match="Invalid entry"):
        parse_csv_light_curve(",".join(tokens), filename="nan_token.csv")

    with pytest.raises(InputValidationError, match="Unsupported table dimensions"):
        parse_csv_light_curve("0.1,0.2,0.3\n0.4,0.5,0.6\n", filename="matrix.csv")


def test_parse_csv_rejects_raw_unscaled_and_constant_curves() -> None:
    sample = _valid_sample_curve()
    raw_unscaled = 12000.0 + sample * 50.0
    raw_csv = ",".join(f"{float(v):.6f}" for v in raw_unscaled)

    with pytest.raises(InputValidationError, match="normalized range"):
        parse_csv_light_curve(raw_csv, filename="raw_flux.csv")

    flat_csv = ",".join("0.0" for _ in range(201))
    with pytest.raises(InputValidationError, match="identical"):
        parse_csv_light_curve(flat_csv, filename="flat.csv")


def test_error_messages_never_leak_local_filesystem_paths(tmp_path: Path) -> None:
    with pytest.raises(InputValidationError) as exc_info:
        load_sample_input(sample_path=tmp_path / "missing_secret_dir" / "sample.npy")
    msg = str(exc_info.value)
    assert "missing_secret_dir" not in msg
    assert "://" not in msg and ":\\" not in msg


def test_validate_light_curve_array_rejects_non_finite() -> None:
    arr = _valid_sample_curve().copy()
    arr[0] = np.nan
    with pytest.raises(InputValidationError, match="NaN or infinite"):
        validate_light_curve_array(arr)
