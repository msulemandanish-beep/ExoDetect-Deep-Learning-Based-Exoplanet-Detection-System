"""Standalone inference engine and CLI for ExoDetect."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf

from src import load_config, resolve_path
from src.model import load_exodetect_model
from src.preprocessing import preprocess_local_views


class ModelPredictor:
    """Inference wrapper around the saved ExoDetect Residual SE-Attention 1D CNN."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        cfg: dict[str, Any] | None = None,
        threshold: float | None = None,
        batch_size: int | None = None,
        warmup: bool | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        app_cfg = self.cfg.get("app", {})
        input_cfg = self.cfg.get("input", {})
        inf_cfg = self.cfg.get("inference", {})

        default_ckpt = app_cfg.get("checkpoint_path", "saved_models/exodetect_cnn.keras")
        ckpt_resolved = resolve_path(checkpoint_path) if checkpoint_path else resolve_path(default_ckpt)
        if not ckpt_resolved.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {ckpt_resolved}")

        self.checkpoint_path = ckpt_resolved
        self.expected_length = int(input_cfg.get("length", 201))
        self.num_channels = int(input_cfg.get("channels", 1))
        self.threshold = float(
            threshold if threshold is not None else inf_cfg.get("decision_threshold", 0.5)
        )
        self.borderline_margin = float(inf_cfg.get("borderline_margin", 0.10))
        self.batch_size = int(batch_size if batch_size is not None else inf_cfg.get("batch_size", 32))
        should_warmup = bool(inf_cfg.get("warmup", True)) if warmup is None else bool(warmup)

        default_meta = app_cfg.get("metadata_path", "saved_models/model_metadata.json")
        self.metadata_path = resolve_path(metadata_path) if metadata_path else resolve_path(default_meta)
        self.metadata = self._load_metadata()

        self.model = load_exodetect_model(self.checkpoint_path, compile_model=True)
        expected_in = (None, self.expected_length, self.num_channels)
        expected_out = (None, 1)
        if tuple(self.model.input_shape) != expected_in:
            raise ValueError(
                f"Model input shape mismatch: expected {expected_in}, got {self.model.input_shape}."
            )
        if tuple(self.model.output_shape) != expected_out:
            raise ValueError(
                f"Model output shape mismatch: expected {expected_out}, got {self.model.output_shape}."
            )

        if should_warmup:
            dummy = tf.zeros((1, self.expected_length, self.num_channels), dtype=tf.float32)
            _ = self.model(dummy, training=False).numpy()

    def _load_metadata(self) -> dict[str, Any]:
        if not self.metadata_path.is_file():
            return {
                "use_secondary_scaler": False,
                "normalization": "per_curve_median_zero_min_minus_one",
            }
        meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        pp = meta.get("preprocessing", {})
        if bool(pp.get("use_secondary_scaler", False)):
            raise RuntimeError(
                "Unsupported secondary scaler enabled in model metadata; "
                "ExoDetect expects per-curve normalized local views."
            )
        return meta

    def validate_and_preprocess(self, raw_input: Any) -> tuple[np.ndarray, bool]:
        """Validate shape, numeric dtype, and finiteness; return `(batch, 201, 1)` float32 tensor."""
        if raw_input is None or isinstance(raw_input, (str, bytes, dict)):
            raise ValueError(
                f"Unsupported input type '{type(raw_input).__name__}'; expected numeric array or list."
            )

        try:
            raw_arr = np.asarray(raw_input)
        except Exception as exc:
            raise ValueError(f"Could not convert input into a uniform numeric array: {exc}") from exc

        if raw_arr.size == 0:
            raise ValueError("Light-curve input is empty.")
        if raw_arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"Non-numeric input dtype '{raw_arr.dtype}' is not allowed; expected numbers."
            )
        if raw_arr.ndim not in (1, 2, 3):
            raise ValueError(
                f"Unsupported input dimensions ndim={raw_arr.ndim} (shape {raw_arr.shape}); "
                f"expected ({self.expected_length},), (batch, {self.expected_length}), "
                f"or (batch, {self.expected_length}, {self.num_channels})."
            )

        is_single = raw_arr.ndim == 1
        processed = preprocess_local_views(
            raw_arr,
            expected_length=self.expected_length,
            num_channels=self.num_channels,
        )
        return processed, is_single

    def _run_batched_forward(self, X: np.ndarray) -> np.ndarray:
        tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        chunks = [
            self.model(tensor[start : start + self.batch_size], training=False).numpy()
            for start in range(0, len(X), self.batch_size)
        ]
        scores = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float64)
        if not np.all(np.isfinite(scores)) or not np.all((scores >= 0.0) & (scores <= 1.0)):
            raise RuntimeError("Model returned non-finite or out-of-range scores.")
        return scores

    @staticmethod
    def _build_signal_diagnostics(curve_1d: np.ndarray) -> dict[str, Any]:
        """Summarize observable brightness behavior inside and outside the transit window."""
        mid_min = float(np.min(curve_1d[80:121]))
        mid_bin = int(80 + np.argmin(curve_1d[80:121]))
        left_std = float(np.std(curve_1d[:80]))
        right_std = float(np.std(curve_1d[121:]))
        return {
            "min_flux": round(float(np.min(curve_1d)), 6),
            "median_flux": round(float(np.median(curve_1d)), 6),
            "center_window_min_flux": round(mid_min, 6),
            "deepest_center_bin": mid_bin,
            "left_baseline_std": round(left_std, 6),
            "right_baseline_std": round(right_std, 6),
        }

    def predict_scores(self, raw_input: Any) -> np.ndarray:
        """Return ordered raw model transit similarity scores in `[0, 1]`."""
        X, _ = self.validate_and_preprocess(raw_input)
        return self._run_batched_forward(X)

    def predict(self, raw_input: Any) -> dict[str, Any]:
        """Score a single light curve or batch and return structured predictions."""
        X, is_single = self.validate_and_preprocess(raw_input)

        t0 = time.perf_counter()
        scores = self._run_batched_forward(X)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        items: list[dict[str, Any]] = []
        per_sample_ms = latency_ms / float(len(scores))
        for i, raw_score in enumerate(scores):
            score = float(raw_score)
            other_score = float(1.0 - score)
            label = int(score >= self.threshold)
            signal_class = "Possible Planet Signal" if label == 1 else "Other Signal"
            signal_code = "PC" if label == 1 else "Non-PC"
            items.append(
                {
                    "prediction": signal_class,
                    "signal_code": signal_code,
                    "predicted_label": label,
                    "transit_score": score,
                    "non_transit_score": other_score,
                    "threshold": float(self.threshold),
                    "near_threshold": abs(score - self.threshold) <= self.borderline_margin,
                    "distance_from_threshold": round(abs(score - self.threshold), 6),
                    "latency_ms": round(per_sample_ms, 3),
                    "diagnostics": self._build_signal_diagnostics(X[i, :, 0]),
                }
            )

        if is_single:
            return items[0]

        return {
            "batch_size": len(items),
            "threshold": float(self.threshold),
            "latency_ms": round(latency_ms, 3),
            "transit_scores": [item["transit_score"] for item in items],
            "non_transit_scores": [item["non_transit_score"] for item in items],
            "predictions": items,
        }


def _load_cli_input(input_path: Path) -> np.ndarray:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    suffix = input_path.suffix.lower()
    if suffix == ".npy":
        return np.load(input_path, allow_pickle=False)
    if suffix == ".json":
        return np.asarray(json.loads(input_path.read_text(encoding="utf-8")))
    raise ValueError(f"Unsupported file format '{suffix}'. Provide a .npy or .json file.")


def main() -> None:
    parser = argparse.ArgumentParser(description="ExoDetect light-curve transit screening CLI.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a .npy or .json file containing a (201,), (N, 201), or (N, 201, 1) curve.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional .keras checkpoint path.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional score cutoff (default 0.5).")
    parser.add_argument("--json", action="store_true", help="Output prediction JSON.")
    args = parser.parse_args()

    raw_data = _load_cli_input(args.input)
    predictor = ModelPredictor(checkpoint_path=args.checkpoint, threshold=args.threshold)
    result = predictor.predict(raw_data)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=== ExoDetect Signal Screening Result ===")
    if "batch_size" in result:
        print(f"Batch size: {result['batch_size']} | Total latency: {result['latency_ms']:.3f} ms")
        for idx, item in enumerate(result["predictions"]):
            print(
                f"  [{idx}] {item['prediction']} ({item['signal_code']}) | "
                f"score={item['transit_score']:.6f}"
            )
    else:
        print(
            f"Result: {result['prediction']} ({result['signal_code']}) | "
            f"score={result['transit_score']:.6f} | threshold={result['threshold']:.2f} | "
            f"latency={result['latency_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
