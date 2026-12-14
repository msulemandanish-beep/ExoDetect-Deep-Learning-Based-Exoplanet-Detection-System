"""Strict light-curve input validation and CSV/sample parsing for ExoDetect UI."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

import numpy as np

from src import load_config, resolve_path
from src.data_pipeline import preprocess_local_views

LIGHT_CURVE_LENGTH = 201
NUM_CHANNELS = 1

_ASTRONET_FORMAT_HELP = (
    "Expected an AstroNet local_view light curve of exactly 201 finite numeric flux points, "
    "already phase-folded and per-curve normalized near median = 0.0 and minimum = -1.0. "
    "Arbitrary raw Kepler fluxes cannot be rescaled safely without period/epoch metadata."
)


def compute_curve_statistics(curve_1d: np.ndarray) -> dict[str, float]:
    """Return summary diagnostics of a validated 1D flux curve without modifying values."""
    arr = np.asarray(curve_1d, dtype=np.float64).reshape(-1)
    return {
        "length": int(arr.size),
        "min_flux": float(np.min(arr)),
        "max_flux": float(np.max(arr)),
        "median_flux": float(np.median(arr)),
        "mean_flux": float(np.mean(arr)),
        "std_flux": float(np.std(arr)),
    }


def check_astronet_normalization(
    curve_1d: np.ndarray,
    strict: bool = True,
) -> list[str]:
    """Verify curve scale against empirical AstroNet local_view convention (median=0, min=-1)."""
    stats = compute_curve_statistics(curve_1d)
    std_val = stats["std_flux"]
    med_val = stats["median_flux"]
    min_val = stats["min_flux"]
    max_val = stats["max_flux"]

    warnings_list: list[str] = []
    if std_val == 0.0:
        msg = "Light curve has zero flux variance (all values identical). " + _ASTRONET_FORMAT_HELP
        if strict:
            raise ValueError(msg)
        warnings_list.append(msg)
        return warnings_list

    # Empirically across all 15,737 DR24 local_view records: median=0.0, min=-1.0, max<=55.33.
    outside_scale = (
        abs(med_val) > 0.15
        or min_val > -0.25
        or min_val < -1.5
        or max_val > 100.0
    )
    if outside_scale:
        msg = (
            f"Input scale mismatch (observed median={med_val:.4f}, min={min_val:.4f}, max={max_val:.4f}). "
            + _ASTRONET_FORMAT_HELP
        )
        if strict:
            raise ValueError(msg)
        warnings_list.append(msg)
    return warnings_list


def validate_light_curve_array(
    raw_input: Any,
    expected_length: int = LIGHT_CURVE_LENGTH,
    num_channels: int = NUM_CHANNELS,
    require_astronet_scale: bool = False,
) -> dict[str, Any]:
    """Validate array/list compatibility and return `(201,)`, `(1, 201, 1)` tensor, and stats."""
    if raw_input is None or isinstance(raw_input, (str, bytes, dict)):
        raise ValueError(
            f"Unsupported input type '{type(raw_input).__name__}'; expected numeric 1D sequence of length {expected_length}."
        )

    try:
        arr = np.asarray(raw_input)
    except Exception as exc:
        raise ValueError(f"Unable to convert input into numeric array: {exc}") from exc

    if arr.size == 0:
        raise ValueError("Light-curve input is empty.")
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"Non-numeric values detected (dtype='{arr.dtype}'). Expected numeric flux observations."
        )

    if arr.ndim == 2 and arr.shape == (1, expected_length):
        arr_1d = arr.reshape(expected_length)
    elif arr.ndim == 2 and arr.shape == (expected_length, 1):
        arr_1d = arr.reshape(expected_length)
    elif arr.ndim == 3 and arr.shape == (1, expected_length, num_channels):
        arr_1d = arr.reshape(expected_length)
    elif arr.ndim == 1:
        if arr.shape[0] != expected_length:
            raise ValueError(f"Expected exactly {expected_length} flux observations, got {arr.shape[0]}.")
        arr_1d = arr
    else:
        raise ValueError(
            f"Unsupported input shape {arr.shape}. Expected a single {expected_length}-point light curve."
        )

    if not np.all(np.isfinite(arr_1d)):
        raise ValueError("Light-curve input contains NaN or infinite values.")

    tensor = preprocess_local_views(arr_1d, expected_length=expected_length, num_channels=num_channels)
    curve_1d = tensor.reshape(expected_length)
    warnings_list = check_astronet_normalization(curve_1d, strict=require_astronet_scale)

    return {
        "curve": curve_1d,
        "tensor": tensor,
        "stats": compute_curve_statistics(curve_1d),
        "warnings": warnings_list,
    }


def _decode_csv_text(file_or_bytes: Any, filename: str | None = None) -> tuple[str, str]:
    resolved_name = filename
    if resolved_name is None and hasattr(file_or_bytes, "name"):
        resolved_name = str(file_or_bytes.name)

    if resolved_name is not None:
        suffix = Path(resolved_name).suffix.lower()
        if suffix and suffix != ".csv":
            raise ValueError(
                f"Unsupported file format '{suffix}'. Please upload a '.csv' file containing 201 flux values."
            )

    if isinstance(file_or_bytes, Path):
        if not file_or_bytes.is_file():
            raise FileNotFoundError(f"CSV file not found: {file_or_bytes}")
        raw_bytes = file_or_bytes.read_bytes()
        resolved_name = resolved_name or file_or_bytes.name
    elif isinstance(file_or_bytes, (bytes, bytearray)):
        raw_bytes = bytes(file_or_bytes)
    elif isinstance(file_or_bytes, str):
        raw_bytes = file_or_bytes.encode("utf-8")
    elif hasattr(file_or_bytes, "getvalue"):
        raw_bytes = file_or_bytes.getvalue()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
    elif hasattr(file_or_bytes, "read"):
        if hasattr(file_or_bytes, "seek"):
            file_or_bytes.seek(0)
        data = file_or_bytes.read()
        raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    else:
        raise ValueError(f"Unsupported CSV input source type: {type(file_or_bytes).__name__}.")

    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded CSV file is empty.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV file is not valid UTF-8 text (binary or corrupted upload).") from exc

    return text, (resolved_name or "uploaded.csv")


def _try_parse_float(token: str) -> float:
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("CSV contains empty or missing cells.")
    low = cleaned.lower()
    if low in ("true", "false", "na", "nan", "null", "none", "inf", "-inf", "+inf", "infinity", "-infinity"):
        raise ValueError(f"Invalid non-finite or non-numeric token '{cleaned}' in light curve CSV.")
    val = float(cleaned)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value '{cleaned}' encountered in CSV.")
    return val


def _looks_like_text_header(row: list[str]) -> bool:
    """Return True only when every non-empty cell in the row is non-numeric header text."""
    for cell in row:
        cleaned = cell.strip()
        if not cleaned:
            return False
        try:
            float(cleaned)
            return False
        except ValueError:
            continue
    return True


def parse_csv_light_curve(
    file_or_bytes: Any,
    filename: str | None = None,
    expected_length: int = LIGHT_CURVE_LENGTH,
    require_astronet_scale: bool = True,
) -> dict[str, Any]:
    """Parse strictly unambiguous CSV (1x201 row or 201x1 column, optional single header) without rescaling."""
    text, display_name = _decode_csv_text(file_or_bytes, filename=filename)

    rows = [
        row
        for row in csv.reader(io.StringIO(text))
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        raise ValueError("Uploaded CSV file is empty.")

    col_counts = {len(r) for r in rows}
    if len(col_counts) != 1:
        raise ValueError(
            f"Inconsistent CSV column counts {sorted(col_counts)}. "
            "Provide either 1 row of 201 values or 1 column of 201 rows."
        )
    n_cols = next(iter(col_counts))
    if n_cols == 0:
        raise ValueError("Uploaded CSV contains empty rows.")

    # Allow at most one pure-text header row; partial numeric rows with missing/bad cells stay data.
    layout_format = ""
    data_rows = rows
    if rows and _looks_like_text_header(rows[0]):
        data_rows = rows[1:]

    n_rows = len(data_rows)
    if n_rows == 0:
        raise ValueError("Uploaded CSV contains a header row only and zero flux observations.")

    if n_rows == 1 and n_cols >= 2:
        if n_cols != expected_length:
            raise ValueError(
                f"Expected exactly {expected_length} flux observations in single-row CSV, got {n_cols}."
            )
        values = [_try_parse_float(c) for c in data_rows[0]]
        layout_format = f"single_row_1x{expected_length}"
    elif n_cols == 1:
        if n_rows != expected_length:
            raise ValueError(
                f"Expected exactly {expected_length} rows in single-column CSV, got {n_rows}."
            )
        values = [_try_parse_float(r[0]) for r in data_rows]
        layout_format = f"single_column_{expected_length}x1"
    else:
        raise ValueError(
            f"Ambiguous CSV dimensions ({n_rows} rows x {n_cols} columns). "
            f"Expected either 1 row x {expected_length} columns or {expected_length} rows x 1 column."
        )

    validated = validate_light_curve_array(
        np.asarray(values, dtype=np.float32),
        expected_length=expected_length,
        require_astronet_scale=require_astronet_scale,
    )
    return {
        **validated,
        "source": display_name,
        "layout": layout_format,
    }


def load_sample_input(
    sample_path: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the archived sample light curve (experiments/sample_inference_input.npy) read-only."""
    cfg = cfg or load_config()
    exp_dir = Path(cfg.get("outputs", {}).get("experiments_dir", "experiments"))
    target = (
        Path(sample_path)
        if sample_path is not None
        else resolve_path(exp_dir / "sample_inference_input.npy")
    )
    if not target.is_file():
        raise FileNotFoundError(f"Sample light-curve artifact not found: {target}")

    try:
        arr = np.load(target, allow_pickle=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to read sample file '{target}': {exc}") from exc

    validated = validate_light_curve_array(
        arr,
        expected_length=int(cfg.get("data", {}).get("input_length", LIGHT_CURVE_LENGTH)),
        num_channels=int(cfg.get("data", {}).get("num_channels", NUM_CHANNELS)),
        require_astronet_scale=True,
    )
    return {
        **validated,
        "source": target.name,
        "source_path": str(target),
        "layout": "npy_sample",
    }
