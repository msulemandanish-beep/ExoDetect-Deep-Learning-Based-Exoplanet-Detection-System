"""Strict light-curve input validation and CSV/sample loading with user guidance."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

import numpy as np

from services.logging_utils import get_logger
from src import PROJECT_ROOT, load_config
from src.preprocessing import preprocess_local_views

logger = get_logger("exodetect.input_validator")

LIGHT_CURVE_LENGTH = 201
NUM_CHANNELS = 1

_NORMALIZATION_GUIDANCE = (
    "Data must be a phase-folded local brightness curve of exactly 201 finite values, "
    "already normalized near median = 0.0 and deepest dip near -1.0. "
    "Raw unnormalized telescope fluxes are not rescaled automatically."
)


class InputValidationError(ValueError):
    """User-facing validation error describing what failed and how to fix input data."""


def compute_curve_statistics(curve_1d: np.ndarray) -> dict[str, float]:
    """Compute summary statistics of a validated 1D curve without modifying values."""
    arr = np.asarray(curve_1d, dtype=np.float64).reshape(-1)
    return {
        "length": int(arr.size),
        "min_flux": float(np.min(arr)),
        "max_flux": float(np.max(arr)),
        "median_flux": float(np.median(arr)),
        "mean_flux": float(np.mean(arr)),
        "std_flux": float(np.std(arr)),
    }


def check_normalization_scale(
    curve_1d: np.ndarray,
    strict: bool = True,
) -> list[str]:
    """Verify brightness values match the expected median=0.0, min=-1.0 local-view convention."""
    stats = compute_curve_statistics(curve_1d)
    std_val = stats["std_flux"]
    med_val = stats["median_flux"]
    min_val = stats["min_flux"]
    max_val = stats["max_flux"]

    warnings_list: list[str] = []
    if std_val == 0.0:
        msg = (
            "All 201 brightness values are identical (zero variation). "
            "Transit analysis requires varying brightness measurements across the observation window."
        )
        if strict:
            raise InputValidationError(msg)
        warnings_list.append(msg)
        return warnings_list

    outside_scale = (
        abs(med_val) > 0.15
        or min_val > -0.25
        or min_val < -1.5
        or max_val > 100.0
    )
    if outside_scale:
        msg = (
            f"The brightness scale (median = {med_val:.2f}, minimum = {min_val:.2f}) does not match "
            f"the expected normalized range. {_NORMALIZATION_GUIDANCE}"
        )
        if strict:
            raise InputValidationError(msg)
        warnings_list.append(msg)
    return warnings_list


def validate_light_curve_array(
    raw_input: Any,
    expected_length: int = LIGHT_CURVE_LENGTH,
    num_channels: int = NUM_CHANNELS,
    require_normalized_scale: bool = False,
) -> dict[str, Any]:
    """Validate array shape, finiteness, and optional scale; return curve, tensor, and stats."""
    if raw_input is None or isinstance(raw_input, (str, bytes, dict)):
        raise InputValidationError(
            f"Unsupported input format. Expected a numeric sequence of {expected_length} brightness values."
        )

    try:
        arr = np.asarray(raw_input)
    except Exception as exc:
        logger.warning("Array conversion failed for light-curve input: %s", exc)
        raise InputValidationError(
            f"Unable to read brightness values consistently. Provide {expected_length} numeric entries."
        ) from exc

    if arr.size == 0:
        raise InputValidationError("The light-curve input is empty. Provide 201 numeric values.")
    if arr.dtype.kind not in ("i", "u", "f"):
        raise InputValidationError(
            "Non-numeric entries were found in the data. Ensure every observation is a real number."
        )

    if arr.ndim == 2 and arr.shape == (1, expected_length):
        arr_1d = arr.reshape(expected_length)
    elif arr.ndim == 2 and arr.shape == (expected_length, 1):
        arr_1d = arr.reshape(expected_length)
    elif arr.ndim == 3 and arr.shape == (1, expected_length, num_channels):
        arr_1d = arr.reshape(expected_length)
    elif arr.ndim == 1:
        if arr.shape[0] != expected_length:
            raise InputValidationError(
                f"Expected exactly {expected_length} brightness observations, but received {arr.shape[0]}."
            )
        arr_1d = arr
    else:
        raise InputValidationError(
            f"Unsupported data dimensions {arr.shape}. Provide a single {expected_length}-point light curve."
        )

    if not np.all(np.isfinite(arr_1d)):
        raise InputValidationError(
            "The light curve contains NaN or infinite values. Replace or clean missing entries before uploading."
        )

    tensor = preprocess_local_views(arr_1d, expected_length=expected_length, num_channels=num_channels)
    curve_1d = tensor.reshape(expected_length)
    warnings_list = check_normalization_scale(curve_1d, strict=require_normalized_scale)

    return {
        "curve": curve_1d,
        "tensor": tensor,
        "stats": compute_curve_statistics(curve_1d),
        "warnings": warnings_list,
    }


def _decode_csv_text(file_or_bytes: Any, filename: str | None = None) -> tuple[str, str]:
    resolved_name = filename
    if resolved_name is None and hasattr(file_or_bytes, "name"):
        resolved_name = Path(str(file_or_bytes.name)).name

    if resolved_name is not None:
        suffix = Path(resolved_name).suffix.lower()
        if suffix and suffix != ".csv":
            raise InputValidationError(
                f"Unsupported file type '{suffix}'. Please upload a plain-text CSV (.csv) file."
            )

    if isinstance(file_or_bytes, Path):
        if not file_or_bytes.is_file():
            logger.warning("CSV file not found at %s", file_or_bytes)
            raise InputValidationError("Selected CSV file could not be read.")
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
        raise InputValidationError("Unsupported upload source. Please select a valid CSV file.")

    if not raw_bytes or not raw_bytes.strip():
        raise InputValidationError(
            "The uploaded CSV file is empty. Provide a file with 201 numeric brightness values."
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputValidationError(
            "The uploaded file is not valid UTF-8 CSV text. Save your table as standard comma-separated CSV."
        ) from exc

    return text, Path(resolved_name or "uploaded.csv").name


def _try_parse_float(token: str) -> float:
    cleaned = token.strip()
    if not cleaned:
        raise InputValidationError(
            "Missing values or blank cells were detected in your CSV. Ensure all 201 entries contain numbers."
        )
    low = cleaned.lower()
    if low in ("true", "false", "na", "n/a", "nan", "null", "none", "inf", "-inf", "+inf", "infinity", "-infinity"):
        raise InputValidationError(
            f"Invalid entry '{cleaned}' detected in CSV. Replace missing or non-numeric entries with finite numbers."
        )
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise InputValidationError(
            f"Non-numeric value '{cleaned}' found in CSV. Ensure only one optional header row uses text."
        ) from exc
    if not math.isfinite(val):
        raise InputValidationError(
            f"Non-finite number '{cleaned}' found in CSV. All values must be finite."
        )
    return val


def _looks_like_text_header(row: list[str]) -> bool:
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
    require_normalized_scale: bool = True,
) -> dict[str, Any]:
    """Parse strictly valid CSV (1x201 row or 201x1 column, optional text header) cleanly."""
    text, display_name = _decode_csv_text(file_or_bytes, filename=filename)

    rows = [
        row
        for row in csv.reader(io.StringIO(text))
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        raise InputValidationError("The uploaded CSV file contains no data rows.")

    col_counts = {len(r) for r in rows}
    if len(col_counts) != 1:
        raise InputValidationError(
            f"Inconsistent column counts across rows ({sorted(col_counts)}). "
            f"Provide either 1 row of {expected_length} values or 1 column of {expected_length} rows."
        )
    n_cols = next(iter(col_counts))
    if n_cols == 0:
        raise InputValidationError("The uploaded CSV file contains empty rows.")

    data_rows = rows
    if rows and _looks_like_text_header(rows[0]):
        data_rows = rows[1:]

    n_rows = len(data_rows)
    if n_rows == 0:
        raise InputValidationError(
            "The uploaded CSV contains only a header row and zero brightness observations."
        )

    if n_rows == 1 and n_cols >= 2:
        if n_cols != expected_length:
            raise InputValidationError(
                f"Expected exactly {expected_length} brightness values in a single-row CSV, but found {n_cols}. "
                "Download the example CSV template to check the required structure."
            )
        values = [_try_parse_float(c) for c in data_rows[0]]
        layout_format = f"1 row x {expected_length} columns"
    elif n_cols == 1:
        if n_rows != expected_length:
            raise InputValidationError(
                f"Expected exactly {expected_length} rows in a single-column CSV, but found {n_rows}. "
                "Download the example CSV template to check the required structure."
            )
        values = [_try_parse_float(r[0]) for r in data_rows]
        layout_format = f"{expected_length} rows x 1 column"
    else:
        raise InputValidationError(
            f"Unsupported table dimensions ({n_rows} rows x {n_cols} columns). "
            f"Upload either 1 row of {expected_length} values or 1 column of {expected_length} rows."
        )

    validated = validate_light_curve_array(
        np.asarray(values, dtype=np.float32),
        expected_length=expected_length,
        require_normalized_scale=require_normalized_scale,
    )
    return {
        **validated,
        "source": display_name,
        "layout": layout_format,
    }


def load_sample_input(
    sample_path: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load the built-in example light curve without exposing internal directory paths."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    rel = cfg.get("app", {}).get("sample_curve_path", "assets/sample_light_curve.npy")
    target = Path(sample_path) if sample_path is not None else (Path(rel) if Path(rel).is_absolute() else (root / rel))

    if not target.is_file():
        logger.error("Built-in sample light curve missing at %s", target)
        raise InputValidationError(
            "The built-in example light curve is currently unavailable. Try uploading a CSV file instead."
        )

    try:
        arr = np.load(target, allow_pickle=False)
    except Exception as exc:
        logger.exception("Failed reading sample file %s", target)
        raise InputValidationError("Could not read the built-in example light curve.") from exc

    validated = validate_light_curve_array(
        arr,
        expected_length=int(cfg.get("input", {}).get("length", LIGHT_CURVE_LENGTH)),
        num_channels=int(cfg.get("input", {}).get("channels", NUM_CHANNELS)),
        require_normalized_scale=True,
    )
    return {
        **validated,
        "source": "Built-in Example Light Curve",
        "layout": "201 points (pre-normalized)",
    }
