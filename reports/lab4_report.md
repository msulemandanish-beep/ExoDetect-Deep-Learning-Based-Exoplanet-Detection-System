# ExoDetect — Lab Assignment 4 Technical Report
## Residual Squeeze-and-Excitation 1D CNN, Controlled Ablation Study, Unified Evaluation, SHAP Explainability & Standalone Inference

**Institution:** COMSATS University Islamabad, Attock Campus — Department of Computer Science  
**Course:** AIC380 — Artificial Neural Networks & Deep Learning (Fall 2026)  
**Instructor:** Maryam Bibi | **Phase / Release Target:** Week 2 — Lab Assignment No. 4 (`week2-lab4` / `v2.0-lab4`)

---

## 1. Introduction and Dataset Methodology

### 1.1 Problem Statement and Week 2 Objective
Automated space-based transit surveys such as NASA's Kepler telescope generate thousands of Threshold Crossing Events (TCEs), requiring scalable screening to distinguish likely **Planet Candidates (`PC`, label `1`)** from **Astrophysical False Positives (`AFP`, e.g., eclipsing binaries)** and **Non-Transiting Phenomena (`NTP`, combined negative label `0`)**. Output probabilities $P(\text{PC} \mid \mathbf{x}) \in [0, 1]$ serve strictly as candidate triage scores for astronomical follow-up and **do not** constitute confirmed planetary discoveries.

Building upon the four Week 1 (`v1.0-lab3`) baselines, Week 2 designs, ablates, evaluates, explains, and exports a standalone lightweight deep learning architecture tailored to the failure modes diagnosed in Lab Assignment 3—specifically excessive `AFP` false positives (`176` of `182` false alarms for the `1D CNN` baseline) and recurrent sequence instability on CPU.

### 1.2 Kepler Dataset, Leakage Resolution & Preprocessing
We use Google Research's AstroNet TFRecord dataset extracted from the **NASA Kepler Q1–Q17 DR24 TCE table** (`10` shards, `15,737` validated TCEs across `9,865` unique `kepid` target stars; `0` dropped/NaN/Inf/zero-variance records): `3,600` `PC` (`22.88%`), `9,596` `AFP` (`60.98%`), and `2,541` `NTP` (`16.15%`). Each sample is a `201`-bin phase-folded `local_view` flux window centered on the transit midpoint, formatted as `(batch_size, 201, 1)` in `float32`.

Because AstroNet's original random row partition leaked stars across splits (`849` shared `kepid`s train/val, `851` train/test, `151` val/test), all records were deterministically re-partitioned by star ID (`kepid`) via `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` and locked in [`saved_models/preprocessors/split_indices.npz`](../saved_models/preprocessors/split_indices.npz):

| Partition | Samples | Share | Unique `kepid`s | Positive `PC` Count (`Rate`) | Negative Count (`AFP` / `NTP`) | `kepid` Overlap |
|---|---:|---:|---:|---:|---|---:|
| **Train (`train_idx`)** | 11,021 | 70.03% | 6,905 | 2,523 (`22.89%`) | 8,498 non-PC | 0 across all pairs |
| **Validation (`val_idx`)** | 2,358 | 14.98% | 1,480 | 537 (`22.77%`) | 1,821 non-PC | 0 across all pairs |
| **Test (`test_idx`, Locked)** | 2,358 | 14.98% | 1,480 | 540 (`22.90%`) | 1,818 (`1,446 AFP` / `372 NTP`) | 0 across all pairs |
| **Total** | **15,737** | **100.0%** | **9,865** | **3,600 (`22.88%`)** | **12,137 (`77.12%`)** | **0** |

AstroNet TFRecords already store per-curve zero-baseline normalization ($\text{median} = 0.0$, $\min = -1.0$; training mean `-0.0334`, std `0.4277`). Therefore `use_secondary_scaler: false` is preserved (`scaler: null`), avoiding global rescaling distortion from rare stellar outliers (`max = 55.33`).

---

## 2. Proposed Architecture (`exodetect_res_se_cnn`) and Training

### 2.1 Architecture Design Decisions
To retain parallel convolutional speed while sharpening transit-ingress discrimination and focusing updates on ambiguous `AFP`/`PC` boundaries, [`src/proposed_model.py`](../src/proposed_model.py) implements **ExoDetect Residual SE-Attention 1D CNN** (`36,825` total parameters: `36,249` trainable, `576` non-trainable `BatchNormalization` moving stats; pure built-in Keras layers with zero `Lambda` layers for safe CPU serialization):

1. **Convolutional Stem (`Conv1D(32, k=5) + BN + ReLU`) -> `(None, 201, 32)`**: Extracts initial transit flux motifs.
2. **Residual Block 1 + Identity Skip (`32 ch, k=5`)**: Two `[Conv1D(32, k=5) + BN]` layers with a zero-parameter **identity skip connection** (`res1_add`) preserve gradient flow -> `(None, 201, 32)`.
3. **SE Attention Block 1 + Pool (`r=4`)**: `GlobalAveragePooling1D -> Dense(8, relu) -> Dense(32, sigmoid) -> Reshape -> Multiply` recalibrates channel importance globally before `MaxPooling1D(2)` -> `(None, 100, 32)`.
4. **Residual Block 2 + 1x1 Projection Skip (`64 ch, k=3`)**: Expands channels `32 -> 64` using two `[Conv1D(64, k=3) + BN]` layers plus a **`1x1 Conv1D(64) + BN` projection shortcut** only because channel depth increases -> `(None, 100, 64)`.
5. **SE Attention Block 2 + Pool (`r=4`)**: `Dense(16, relu) -> Dense(64, sigmoid) -> Multiply -> MaxPooling1D(2)` -> `(None, 50, 64)`.
6. **Compact Head**: `GlobalAveragePooling1D` `(None, 64)` -> `Dense(32, relu)` -> `Dropout(0.3)` -> `Dense(1, sigmoid)` `(None, 1)`.

![ExoDetect Proposed Residual SE-Attention 1D CNN Architecture](figures/lab4_architecture.png)

### 2.2 Focal Loss & Stage 3 Training Configuration and Results
[`src/proposed_model.py`](../src/proposed_model.py) registers a numerically stable, serialized `BinaryFocalLoss(gamma=2.0, alpha=0.75, from_logits=False)` clipped away from `{0, 1}` by `epsilon = 1e-7`. The positive-class focal-loss weight (`alpha = 0.75`) was selected near the training negative-class prevalence (`0.7711`). Stage 3 therefore disabled the previous balanced class weights (`use_class_weights: false`) to avoid applying additional class weighting.

Executed sequentially on CPU (`AMD Ryzen 5 7430U`, `seed = 42`) via [`src/train_proposed.py`](../src/train_proposed.py) strictly on `train_idx` / `val_idx` (`Adam lr = 0.001`, `clipnorm = 1.0`, `batch_size = 32`, `max_epochs = 50`, `EarlyStopping(patience=7)` on `val_loss`):

| Metric / Field | Stage 3 Observed Value | Notes |
|---|---:|---|
| **Checkpoint Path / Size** | `0.5591 MB` (`586,305` bytes) | [`saved_models/proposed/best_model.keras`](../saved_models/proposed/best_model.keras) |
| **Epochs Run / Best Epoch / Time** | `10` / **Epoch `3`** / `80.2 s` | EarlyStopping restored best checkpoint |
| **Best Train / Val Focal Loss** | `0.025652` / **`0.023731`** | Reload parity error: `0.0` (`max_abs_diff`) |
| **Val Accuracy / Macro Prec / Macro Rec** | `0.899915` / `0.846453` / `0.912879` | Monitoring split (`N = 2,358`, threshold `0.5`) |
| **Val Macro-F1 / PC Prec / PC Rec** | `0.871025` / `0.713475` / **`0.936685`** | Strong sensitivity on `PC` validation targets |
| **Val ROC-AUC / Val PR-AUC** | `0.965088` / `0.883714` | Peak validation ranking occurred at Epoch 3 |

---

## 3. Controlled Ablation Study and Unified Held-Out Test Evaluation

### 3.1 Stage 4 Controlled Ablation Study (`val_idx`, `N = 2,358`)
[`src/ablation_study.py`](../src/ablation_study.py) trained four single-factor variants sequentially (`seed = 42`, `batch_size = 32`, `Adam lr = 0.001`, **`class_weight=None` across all variants**, total `387.91 s` CPU):

| Variant | Res | SE | Loss | Params | Best Ep | Val Loss | Val Acc | Macro-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A — Full Proposed (`full_res_se_focal`)** | Yes | Yes | Focal | 36,825 | 3 | 0.023731 | 0.899915 | 0.871025 | 0.713475 | **0.936685** | 0.965088 | 0.883714 |
| **B — Without SE (`no_se_focal`)** | Yes | No | Focal | 34,145 | 11 | **0.021732** | **0.913486** | **0.884583** | 0.759750 | 0.906890 | **0.969080** | **0.895487** |
| **C — Without Residual (`no_residual_focal`)** | No | Yes | Focal | 34,521 | 6 | 0.022126 | 0.905428 | 0.876116 | 0.732938 | 0.919926 | 0.966716 | 0.881175 |
| **D — BCE Loss (`full_res_se_bce`)** | Yes | Yes | BCE | 36,825 | 3 | 0.212133 | 0.912638 | 0.880703 | **0.775374** | 0.867784 | 0.963180 | 0.881222 |

*Ablation Findings:* Variant A reproduced Stage 3 `best_model.keras` identically on validation (`max_abs_prob_diff = 0.0`). Removing SE attention (Variant B) trained smoothly to Epoch 11 and outperformed Full Variant A on Validation `Macro-F1` (`+0.0136`) and `PR-AUC` (`+0.0118`), whereas SE yielded peak `PC Recall` (`0.9367`) and faster early stopping (Epoch 3). Removing residual connections (Variant C) lowered `PR-AUC` (`-0.0025`). Replacing Focal Loss with unweighted BCE (Variant D) lowered ranking `ROC-AUC` (`-0.0019`) and `PR-AUC` (`-0.0025`) and reduced `PC Recall` (`-6.89%`) while increasing threshold-0.5 `PC Precision` (`+6.19%`).

![Controlled Ablation Study Validation Comparison](../experiments/plots/lab4_ablation_comparison.png)

### 3.2 Stage 5 Unified Held-Out Test Comparison (`test_idx`, `N = 2,358`, Threshold `0.5`)
Evaluated once in [`src/evaluate_models.py`](../src/evaluate_models.py) across the four frozen Week 1 baselines, the designated Stage 3 proposed model (`exodetect_res_se_cnn`), and the top validation ablation (`Supplementary: No SE` — kept strictly separately labelled and not promoted over the designated model):

| Model | Params (M) | Acc | Macro Prec | Macro Rec | Macro-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC | TN / FP / FN / TP | Latency (ms) | Tput (/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **1D CNN** (Baseline) | 0.012609 | 0.9063 | 0.8551 | 0.9138 | 0.8780 | 0.7335 | 0.9278 | 0.9666 | 0.8910 | 1636 / 182 / 39 / 501 | 12.917 | **9,700.3** |
| **LSTM** (Baseline) | 0.004897 | 0.7973 | 0.7524 | 0.8425 | 0.7645 | 0.5330 | 0.9259 | 0.8833 | 0.5899 | 1380 / 438 / 40 / 500 | **5.041** | 3,315.9 |
| **GRU** (Baseline) | 0.003905 | 0.7511 | 0.7194 | 0.8054 | 0.7193 | 0.4771 | 0.9056 | 0.8121 | 0.4614 | 1282 / 536 / 51 / 489 | 8.222 | 2,572.7 |
| **BiLSTM** (Baseline) | 0.009761 | 0.8159 | 0.7640 | 0.8494 | 0.7812 | 0.5604 | 0.9111 | 0.9113 | 0.6715 | 1432 / 386 / 48 / 492 | 10.505 | 2,601.6 |
| **Proposed Res-SE CNN** (Designated) | 0.036825 | 0.8931 | 0.8392 | 0.9131 | 0.8648 | 0.6951 | **0.9500** | 0.9655 | 0.8872 | 1593 / 225 / **27** / **513** | 36.051 | 6,780.4 |
| *Supplementary: No SE* (`no_se_focal`) | 0.034145 | **0.9135** | **0.8655** | 0.9133 | **0.8854** | **0.7585** | 0.9130 | **0.9695** | **0.8982** | **1661** / **157** / 47 / 493 | 35.782 | 7,477.1 |

*Concise Generalization Interpretation:* The designated `Proposed Residual SE CNN` clearly outperforms all recurrent baselines (`LSTM`, `GRU`, `BiLSTM`) by `+0.084` to `+0.145` Macro-F1 and `+0.216` to `+0.426` PR-AUC, generalizes tightly from validation (`Val PR-AUC = 0.8837 -> Test = 0.8872`), and achieves the **highest PC Recall overall (`0.9500`, `513/540` candidates detected vs. `501` for `1D CNN`)**. However, at fixed threshold `0.5`, `alpha = 0.75` Focal Loss increases false positives (`225`, `218 AFP` / `7 NTP`), placing its Accuracy (`0.8931`), PC Precision (`0.6951`), and Macro-F1 (`0.8648`) slightly below Week 1 `1D CNN` (`0.9063` / `0.7335` / `0.8780`). Meanwhile, `Supplementary: No SE` maintained its validation lead on unseen stars, achieving the strongest `Accuracy` (`0.9135`), `Macro-F1` (`0.8854`), `PC Precision` (`0.7585`), `ROC-AUC` (`0.9695`), and `PR-AUC` (`0.8982`), with `152` `AFP` false alarms (`157` total FP). In this experiment, the SE-enabled model produced more `AFP` false positives; the selected SHAP cases suggest that some `AFP` signals can resemble central transit dips, but further analysis is needed to establish why.

| Held-Out Test Confusion Matrices (All 6 Models) | Held-Out Test Precision-Recall Curves |
|---|---|
| ![Confusion Matrices](../experiments/plots/lab4_test_confusion_matrices.png) | ![PR Curves](../experiments/plots/lab4_test_precision_recall_curves.png) |

---

## 4. SHAP Explainability, Failure Audit & Standalone Inference

### 4.1 Five-Case Failure Audit & DeepSHAP Analysis
Using [`src/explainability.py`](../src/explainability.py) (`shap==0.51.0`), both gradient explainers were benchmarked on `best_model.keras` (`50`-sample stratified **training-only** background, `seed = 42`, `base_value = E[f(X_bg)] = 0.338802`). **`shap.DeepExplainer`** was selected over `GradientExplainer` (`nsamples=400`) because it achieved near-zero additivity error (`6.88 × 10⁻⁸` vs. `4.19 × 10⁻²` Monte Carlo variance) and exact `0.0` repeatability in `3.39 s` CPU time.

| Role / Selection | `kepid` | Raw Disp. | Actual -> Pred | `P(PC)` | `Σ SHAP` | Additivity Err | Central `[80–120]` `|SHAP|` | Observed Signal Profile |
|---|---|---|---:|---:|---:|---:|---|---|
| **TP** (SHAP 1) | `8613535` | `PC` | `PC` -> `PC` | `0.8306` | `+0.4918` | `6.88e-08` | `37.5%` | Centered dip; `+` peaks at bins `110, 90, 93` |
| **TN** (SHAP 2) | `7199037` | `NTP` | `Non-PC` -> `Non-PC` | `0.0000` | `-0.3388` | `3.96e-09` | `5.1%` | `+10.5` surge in `[121–200]` (`87.5%` `|SHAP|` negative) |
| **FP** (SHAP 3 / Fail 1) | `10485250` | `AFP` | `Non-PC` -> `PC` | `0.7827` | `+0.4439` | `6.76e-09` | `39.5%` | Centered box-like dip indistinguishable in local view |
| **FN** (SHAP 4 / Fail 4) | `9153823` | `PC` | `PC` -> `Non-PC` | `0.0318` | `-0.3070` | `1.98e-09` | `13.4%` | Monotonic drift `+1.9 -> -1.0` (`86.6%` flank `|SHAP|`) |
| **Near-0.5** (SHAP 5) | `9719636` | `AFP` | `Non-PC` -> `Non-PC` | `0.4999` | `+0.1611` | `4.69e-09` | `63.4%` | Core `+` (`100`) balanced by egress `-` (`111`) |

*(Remaining deterministic Stage 5 failure cases recorded in [`lab4_failure_cases.csv`](../experiments/lab4_failure_cases.csv): Fail 2 FP `KIC 10005020` `P=0.7802`, Fail 3 FP `KIC 10152836` `P=0.7507`, Fail 5 FN `KIC 7434875` `P=0.2421` narrow asymmetric dip `std=0.148`.)*

![DeepSHAP Comparison Across Five Representative Test Cases](../experiments/shap/plots/shap_cases_comparison.png)

### 4.2 Standalone Inference Engine (`ModelPredictor`)
[`src/inference.py`](../src/inference.py) provides `ModelPredictor`, strictly decoupled from training, split generation, TFRecord parsing, and dataset loading:
- **Loads only**: `saved_models/proposed/best_model.keras` (registered `BinaryFocalLoss`) and `saved_models/preprocessors/{class_map.json,data_manifest.json}`.
- **Supported inputs**: Single 1D curve `(201,)` (NumPy/list), `(batch, 201)`, or `(batch, 201, 1)` converted to `(batch, 201, 1)` `float32`; rejects wrong lengths, empty arrays, booleans/strings/`None`, unsupported dims, and `NaN`/`Inf`.
- **Fresh-process CLI check** (`python src/inference.py --input experiments/sample_inference_input.npy` on unseen test sample `KIC 8613535`, `test_position = 1426`):
  - Output: `Prediction: PC (label=1) | P(PC)=0.830559 | P(Non-PC)=0.169441 | confidence=0.830559 | threshold=0.50 | latency=69.252 ms`
- **Stage 5 equivalence verified**: Across all `2,358` locked test curves, `ModelPredictor.predict_probabilities()` matches exact confusion counts **`TP=513, TN=1593, FP=225, FN=27`**, `ROC-AUC=0.965492`, `PR-AUC=0.887191`, direct checkpoint reference (`0.0` diff), and saved 5-case Stage 5 failure CSV (`<= 4.99 × 10⁻⁷`). Automated suite passes **`65/65`** (`pytest -v`).

---

## 5. Conclusions and Mandatory Scientific Limitations

### 5.1 Overall Findings
- Residual skip connections combined with Focal Loss (`no_se_focal`) generalized best overall on unseen DR24 targets (`Macro-F1 = 0.8854`, `PR-AUC = 0.8982`), outperforming Week 1 `1D CNN` (`0.8780` / `0.8910`) and all RNN baselines while lowering `AFP` false alarms (`152` vs. `176`).
- The designated `Proposed Residual SE CNN` achieved peak candidate recall (`0.9500`), zero leakage, `0.0` reload/equivalence discrepancies, exact DeepSHAP additivity, and verified training-free inference (`65/65` passing tests), though threshold-0.5 precision (`0.6951`) was lower than `1D CNN` and `Supplementary: No SE`.

### 5.2 Critical Methodological, Explainability, and Inference Limitations
1. **Test-Set Provenance Disclosure (Mandatory Caveat):** Per Lab Assignment 3 requirements, Week 1 baseline metrics (`experiments/lab3_baselines_table.csv`) were evaluated on the locked held-out test partition (`test_idx`), and the resulting Gap Analysis (`reports/gap_analysis.md`) directly informed the high-level Week 2 model-family choice (`Residual SE-CNN + Focal Loss`). While Week 2 model fitting, early stopping, and Stage 4 ablations used training/validation data strictly—with zero test-set gradients, hyperparameter search, or threshold (`0.5`) tuning, and no model swapping after Stage 5—Stage 5 metrics must **not** be interpreted as a completely untouched, blind evaluation.
2. **SHAP Explainability Limitations:** DeepSHAP values describe local feature sensitivity of `exodetect_res_se_cnn` relative to the 50-sample training background (`E[f] = 0.338802`). Positive attributions over a dip do not establish physical causation or confirm an exoplanet transit.
3. **Standalone Inference & Input Scope:** `ModelPredictor` assumes preprocessed `201`-bin AstroNet `local_view` inputs; raw full-orbit Kepler flux requires external detrending, phase folding, binning, and median/min normalization. Single-sample CPU latency (`~36 ms` warm / `~69 ms` cold script call) reflects CPU-only hardware (AMD Ryzen 5 7430U).
4. **Future Work — Week 3 Roadmap (Planned — Not Yet Implemented; Target Release: `v3.0-terminal`):** Incorporate AstroNet's `global_view` (`2,001` bins) and stellar metadata to disambiguate `AFP` secondary eclipses, evaluate operating thresholds on validation before test, and build the multi-page Streamlit vetting interface over `ModelPredictor`.
