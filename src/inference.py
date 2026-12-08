"""Standalone inference engine for ExoDetect Week 2 (Stage 7).

Provides the decoupled `ModelPredictor` class and CLI entrypoint for scoring raw
201-point Kepler local-view light curves using only saved model weights and
lightweight preprocessing metadata—without training, dataset loading, or splitting.
"""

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
from src.data_pipeline import preprocess_local_views
from src.proposed_model import load_proposed_model


class ModelPredictor:
    """Decoupled inference wrapper around the saved ExoDetect proposed model."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        preprocessors_dir: str | Path | None = None,
        cfg: dict[str, Any] | None = None,
        threshold: float | None = None,
        batch_size: int | None = None,
        warmup: bool = True,
    ) -> None:
        self.cfg = cfg or load_config()
        outputs_cfg = self.cfg.get("outputs", {})
        data_cfg = self.cfg.get("data", {})
        train_cfg = self.cfg.get("training", {})

        default_ckpt = Path(outputs_cfg.get("proposed_dir", "saved_models/proposed")) / "best_model.keras"
        ckpt_resolved = resolve_path(checkpoint_path) if checkpoint_path else resolve_path(default_ckpt)
        if not ckpt_resolved.exists():
            raise FileNotFoundError(
                f"Designated model checkpoint not found: {ckpt_resolved}. "
                "Cannot initialize ModelPredictor without saved weights."
            )

        self.checkpoint_path = ckpt_resolved
        self.expected_length = int(data_cfg.get("input_length", 201))
        self.num_channels = int(data_cfg.get("num_channels", 1))
        self.threshold = float(
            threshold if threshold is not None else train_cfg.get("prediction_threshold", 0.5)
        )
        self.batch_size = int(batch_size if batch_size is not None else train_cfg.get("batch_size", 32))

        self.preprocessors_dir = (
            resolve_path(preprocessors_dir)
            if preprocessors_dir
            else resolve_path(outputs_cfg.get("preprocessors_dir", "saved_models/preprocessors"))
        )
        self.class_map, self.preprocessing_metadata = self._load_preprocessing_metadata()

        # Load compiled model with registered ExoDetect BinaryFocalLoss custom object.
        self.model = load_proposed_model(self.checkpoint_path, compile_model=True)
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

        if warmup:
            dummy = tf.zeros((1, self.expected_length, self.num_channels), dtype=tf.float32)
            _ = self.model(dummy, training=False).numpy()

    def _load_preprocessing_metadata(self) -> tuple[dict[str, int], dict[str, Any]]:
        """Read saved lightweight preprocessing metadata without loading datasets or splits."""
        class_map: dict[str, int] = {"PC": 1, "AFP": 0, "NTP": 0}
        prep_meta: dict[str, Any] = {
            "use_secondary_scaler": False,
            "scaler_artifact": None,
            "normalization": "per_curve_median_zero_min_minus_one",
        }
        class_map_path = self.preprocessors_dir / "class_map.json"
        if class_map_path.exists():
            raw_cm = json.loads(class_map_path.read_text(encoding="utf-8"))
            if "raw_to_binary" in raw_cm:
                class_map = {str(k): int(v) for k, v in raw_cm["raw_to_binary"].items()}

        manifest_path = self.preprocessors_dir / "data_manifest.json"
        if manifest_path.exists():
            dm = json.loads(manifest_path.read_text(encoding="utf-8"))
            pp = dm.get("preprocessing", {})
            if bool(pp.get("use_secondary_scaler", False)):
                raise RuntimeError(
                    "Unexpected secondary scaler enabled in data_manifest.json; "
                    "standalone inference expects pre-normalized AstroNet local views."
                )
            prep_meta["use_secondary_scaler"] = bool(pp.get("use_secondary_scaler", False))
            prep_meta["scaler_artifact"] = pp.get("secondary_scaler_artifact")
            prep_meta["split_id"] = dm.get("split_id")

        return class_map, prep_meta

    def validate_and_preprocess(self, raw_input: Any) -> tuple[np.ndarray, bool]:
        """Validate shape, numeric dtype, and finiteness; return (batch, 201, 1) float32 tensor."""
        if raw_input is None or isinstance(raw_input, (str, bytes, dict)):
            raise ValueError(
                f"Unsupported input type '{type(raw_input).__name__}'; expected numeric 1D, 2D, or 3D sequence."
            )

        try:
            raw_arr = np.asarray(raw_input)
        except Exception as exc:
            raise ValueError(f"Could not convert input into a uniform numeric array: {exc}") from exc

        if raw_arr.size == 0:
            raise ValueError("Light-curve input is empty.")

        if raw_arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"Non-numeric input dtype '{raw_arr.dtype}' is not allowed; "
                "expected integer or floating-point values."
            )

        if raw_arr.ndim not in (1, 2, 3):
            raise ValueError(
                f"Unsupported input dimensionality ndim={raw_arr.ndim} (shape {raw_arr.shape}); "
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
        probs = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float64)
        if not np.all(np.isfinite(probs)) or not np.all((probs >= 0.0) & (probs <= 1.0)):
            raise RuntimeError("Model returned non-finite or out-of-bounds probabilities.")
        return probs

    @staticmethod
    def _build_local_explanation_summary(curve_1d: np.ndarray) -> dict[str, Any]:
        """Build lightweight JSON-serializable curve diagnostics without dataset dependencies."""
        mid_min = float(np.min(curve_1d[80:121]))
        mid_bin = int(80 + np.argmin(curve_1d[80:121]))
        left_std = float(np.std(curve_1d[:80]))
        right_std = float(np.std(curve_1d[121:]))
        return {
            "method": "light_curve_signal_summary",
            "note": (
                "Lightweight standalone signal diagnostics; full training-background SHAP "
                "attributions are generated offline via src/explainability.py."
            ),
            "min_flux": round(float(np.min(curve_1d)), 6),
            "median_flux": round(float(np.median(curve_1d)), 6),
            "center_window_80_120_min_flux": round(mid_min, 6),
            "deepest_center_bin": mid_bin,
            "left_baseline_0_79_std": round(left_std, 6),
            "right_baseline_121_200_std": round(right_std, 6),
        }

    def predict_probabilities(self, raw_input: Any) -> np.ndarray:
        """Validate, preprocess, and return ordered continuous PC probabilities in [0, 1]."""
        X, _ = self.validate_and_preprocess(raw_input)
        return self._run_batched_forward(X)

    def predict(self, raw_input: Any) -> dict[str, Any]:
        """Predict PC vs Non-PC class, probabilities, confidence, and latency for single or batch input."""
        X, is_single = self.validate_and_preprocess(raw_input)

        t0 = time.perf_counter()
        pc_probs = self._run_batched_forward(X)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        items: list[dict[str, Any]] = []
        per_sample_latency = latency_ms / float(len(pc_probs))
        for i, p_pc in enumerate(pc_probs):
            pc_prob = float(p_pc)
            non_pc_prob = float(1.0 - pc_prob)
            pred_label = int(pc_prob >= self.threshold)
            pred_class = "PC" if pred_label == 1 else "Non-PC"
            conf = pc_prob if pred_label == 1 else non_pc_prob
            items.append(
                {
                    "prediction": pred_class,
                    "predicted_class": pred_class,
                    "predicted_label": pred_label,
                    "pc_probability": pc_prob,
                    "non_pc_probability": non_pc_prob,
                    "confidence": conf,
                    "threshold": float(self.threshold),
                    "latency_ms": round(per_sample_latency, 3),
                    "explanation": self._build_local_explanation_summary(X[i, :, 0]),
                }
            )

        if is_single:
            return items[0]

        return {
            "batch_size": len(items),
            "threshold": float(self.threshold),
            "latency_ms": round(latency_ms, 3),
            "pc_probabilities": [item["pc_probability"] for item in items],
            "non_pc_probabilities": [item["non_pc_probability"] for item in items],
            "predicted_classes": [item["predicted_class"] for item in items],
            "predicted_labels": [item["predicted_label"] for item in items],
            "confidences": [item["confidence"] for item in items],
            "predictions": items,
        }


def _load_input_file(input_path: Path) -> np.ndarray:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    suffix = input_path.suffix.lower()
    if suffix == ".npy":
        return np.load(input_path, allow_pickle=False)
    if suffix == ".json":
        return np.asarray(json.loads(input_path.read_text(encoding="utf-8")))
    raise ValueError(f"Unsupported input file extension '{suffix}'. Provide a .npy or .json file.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to .npy or .json file containing a (201,), (N, 201), or (N, 201, 1) curve.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional path to saved .keras model checkpoint (defaults to saved_models/proposed/best_model.keras).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional classification threshold (defaults to 0.5 from config.yaml).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print prediction result as formatted JSON.",
    )
    args = parser.parse_args()

    raw_data = _load_input_file(args.input)
    predictor = ModelPredictor(checkpoint_path=args.checkpoint, threshold=args.threshold)
    result = predictor.predict(raw_data)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=== ExoDetect Standalone Inference ===")
    print(f"Checkpoint: {predictor.checkpoint_path}")
    if "batch_size" in result:
        print(f"Batch size: {result['batch_size']} | Total latency: {result['latency_ms']:.3f} ms")
        for idx, item in enumerate(result["predictions"]):
            print(
                f"  [{idx}] class={item['predicted_class']} (label={item['predicted_label']}) | "
                f"P(PC)={item['pc_probability']:.6f} | P(Non-PC)={item['non_pc_probability']:.6f}"
            )
    else:
        print(
            f"Prediction: {result['predicted_class']} (label={result['predicted_label']}) | "
            f"P(PC)={result['pc_probability']:.6f} | P(Non-PC)={result['non_pc_probability']:.6f} | "
            f"confidence={result['confidence']:.6f} | threshold={result['threshold']:.2f} | "
            f"latency={result['latency_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
