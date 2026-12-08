# Lab 4 Standalone Inference Specification — `ModelPredictor`

**Module:** [`src/inference.py`](../src/inference.py)  
**Designated Model:** [`saved_models/proposed/best_model.keras`](../saved_models/proposed/best_model.keras) (`exodetect_res_se_cnn`, `36,825` parameters)  
**Preprocessing Metadata:** [`saved_models/preprocessors/class_map.json`](../saved_models/preprocessors/class_map.json), [`saved_models/preprocessors/data_manifest.json`](../saved_models/preprocessors/data_manifest.json)  
**Unit Tests:** [`tests/test_inference.py`](../tests/test_inference.py)

---

## 1. Architecture & Decoupled Responsibilities

`ModelPredictor` provides a clean, standalone inference wrapper strictly isolated from model training, dataset acquisition, TFRecord parsing, split generation, and scaler fitting:

- **Initialization (`ModelPredictor(...)`)**:
  - Resolves and checks existence of the saved `.keras` checkpoint (defaults to `saved_models/proposed/best_model.keras`).
  - Reads saved class mapping and verifies `use_secondary_scaler: false` from `saved_models/preprocessors/`.
  - Loads the Keras model with `load_proposed_model(..., compile_model=True)` (registering `ExoDetect>BinaryFocalLoss`) and validates `(None, 201, 1)` input shape and `(None, 1)` output shape.
  - Runs a single `(1, 201, 1)` zero-tensor warmup pass so inference latency measurements avoid initial TensorFlow graph-compilation overhead.
- **No Training Dependencies**: Does not import `train_proposed`, `train_baselines`, `ablation_study`, `load_dataset_splits`, `prepare_dataset`, or `load_astronet_records`.

---

## 2. Supported Inputs, Validation, & Preprocessing

| Accepted Format | Normalized Tensor Shape | Validation Rules Enforced |
|---|---|---|
| Single curve (`list` or `np.ndarray`) | `(1, 201, 1)` `float32` | Exact length `201`, finite, numeric (`i/u/f` dtype; booleans/strings/`None` rejected) |
| 2D batch `(batch, 201)` | `(batch, 201, 1)` `float32` | `batch >= 1`, exact width `201`, finite numeric values |
| 3D batch `(batch, 201, 1)` | `(batch, 201, 1)` `float32` | `batch >= 1`, exact `(201, 1)` tail shape, finite numeric values |

**Rejected with explicit `ValueError` / `FileNotFoundError`**: missing checkpoint files, empty inputs (`[]`, `batch = 0`), non-numeric inputs (booleans, strings, dicts, `None`), unsupported dimensions (`0D`, `4D`, wrong channel count), wrong sequence lengths (`!= 201`), and `NaN` or `Inf` values. No silent truncation, padding, or secondary scaler fitting occurs (`preprocess_local_views()` from `src.data_pipeline` is reused directly for shape/finiteness normalization matching AstroNet's per-curve median=`0.0`, min=`-1.0` normalization).

---

## 3. Prediction Output Schema

Using fixed decision threshold `0.5` (`PC probability >= 0.5` -> `PC` (`1`); `< 0.5` -> `Non-PC` (`0`)):

- **Single curve `(201,)`** returns:
  - `prediction` / `predicted_class`: `"PC"` or `"Non-PC"`
  - `predicted_label`: `1` or `0`
  - `pc_probability`: continuous $P(\text{PC}) \in [0, 1]$
  - `non_pc_probability`: $1 - P(\text{PC})$
  - `confidence`: predicted class probability
  - `threshold`: `0.5`
  - `latency_ms`: forward inference duration in milliseconds
  - `explanation`: JSON-serializable local curve signal diagnostics (flux min/median, central `[80–120]` dip min & bin, left/right flank standard deviation)
- **Batch `(batch, 201)` or `(batch, 201, 1)`** preserves exact sample ordering and returns `batch_size`, `threshold`, `latency_ms`, ordered lists (`pc_probabilities`, `non_pc_probabilities`, `predicted_classes`, `predicted_labels`, `confidences`), and `predictions` (list of per-sample dictionaries).

---

## 4. Usage Examples

### Python API
```python
import numpy as np
from src.inference import ModelPredictor

predictor = ModelPredictor()

# Single 201-point light curve
curve = np.load("experiments/sample_inference_input.npy")
single_result = predictor.predict(curve)
print(single_result["predicted_class"], single_result["pc_probability"])

# Batch of light curves (N, 201) or (N, 201, 1)
batch_curves = np.stack([curve, np.zeros(201, dtype=np.float32)], axis=0)
batch_result = predictor.predict(batch_curves)
print(batch_result["predicted_classes"], batch_result["pc_probabilities"])
```

### Fresh-Process CLI Verification
Sample input file [`experiments/sample_inference_input.npy`](../experiments/sample_inference_input.npy) contains an unseen held-out test sample (`KIC 8613535`, `test_position = 1426`, `dataset_index = 9886`, raw disposition `PC`; never used in training or SHAP background selection):

```bash
python src/inference.py --input experiments/sample_inference_input.npy
```

Observed output:
- `Prediction: PC (label=1) | P(PC)=0.830559 | P(Non-PC)=0.169441 | confidence=0.830559 | threshold=0.50 | latency=69.252 ms`

---

## 5. Verification Against Stage 5 Held-Out Test Outputs

- **All `2,358` locked test curves (`ModelPredictor.predict_probabilities`)**:
  - Confusion Matrix: **`TP = 513`, `TN = 1593`, `FP = 225`, `FN = 27`** (exact match to Stage 5).
  - Aggregate Continuous Metrics: `Accuracy = 0.893130`, `Macro-F1 = 0.864759`, `ROC-AUC = 0.965492`, `PR-AUC = 0.887191` (exact match to `experiments/lab4_test_results.csv`).
  - Maximum absolute probability difference vs. `load_proposed_model` + `predict_probabilities` across all `2,358` test samples: **`0.0`**.
  - Continuous probability difference against all `5` saved Stage 5 failure cases (`experiments/lab4_failure_cases.csv`, 6-decimal CSV): **`4.99 × 10⁻⁷`** (strictly within 6-decimal CSV rounding).
  - Continuous probability difference against all `5` saved Stage 6 SHAP cases (`experiments/shap/shap_case_results.csv`, 6-decimal CSV): **`3.42 × 10⁻⁷`**.
  - *Artifact transparency note*: Stage 5 persisted aggregate test metrics (`lab4_test_results.csv/.json`) and 5 failure-case probabilities (`lab4_failure_cases.csv`) rather than a full `2,358`-element raw probability `.npy` file; per-sample saved-file equivalence therefore rests on the saved 5 Stage 5 failure probabilities + 5 Stage 6 probabilities (`<= 5e-7`) plus full-2,358 exact agreement on confusion matrix, continuous `ROC-AUC`/`PR-AUC`, and direct checkpoint reference (`0.0` diff).

---

## 6. Known Limitations

- Assumes incoming light curves already follow AstroNet's `local_view` per-curve normalization (median-centered at `0.0`, transit dip normalized near `-1.0`, length `201`). Raw unnormalized Kepler PDC flux curves must be detrended, phase-folded, binned, and normalized before calling `ModelPredictor`.
- The lightweight `explanation` field returned during interactive inference computes signal morphology statistics rather than live DeepSHAP attributions, avoiding loading the 50-curve training background set into inference memory.
- Fixed threshold `0.5` inherits the Stage 3 Focal Loss calibration (`PC Recall = 0.9500`, `PC Precision = 0.6951` on DR24 test set) and should be interpreted as candidate screening score, not confirmed planet discovery.
