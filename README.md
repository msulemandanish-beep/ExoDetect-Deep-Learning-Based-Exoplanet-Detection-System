# ExoDetect — Deep Learning-Based Exoplanet Candidate Detection Using Kepler Light Curves

**Institution:** COMSATS University Islamabad, Attock Campus — Department of Computer Science  
**Course:** AIC380 — Artificial Neural Networks & Deep Learning (Fall 2026)  
**Instructor:** Maryam Bibi  
**Release Target:** `v2.0-lab4` (pending Stage 9 approval and publication; branch: `week2-lab4`; prior published Week 1 release: `v1.0-lab3`)

> **Scientific Terminology Note:** ExoDetect classifies phase-folded Kepler Threshold Crossing Events (TCEs) as likely **Planet Candidates (`PC`, label `1`)** versus **Non-Planet / False Positives (`AFP` / `NTP`, label `0`)**. Model outputs represent candidate triage probabilities ($P(\text{PC} \mid \mathbf{x}) \in [0, 1]$) for astronomical follow-up prioritization and **do not** independently confirm a planetary discovery.

---

## 1. Problem Statement & Project Overview

Automated photometric transit surveys such as NASA's Kepler Space Telescope generate tens of thousands of periodic brightness-dip Threshold Crossing Events (TCEs), requiring scalable screening to separate genuine planetary transit signatures from eclipsing binaries (`AFP`) and stellar/instrumental artifacts (`NTP`).

- **Week 1 (`v1.0-lab3`, Complete):**
  1. Verified **2024–2026 peer-reviewed literature review** ([`reports/literature_review.md`](reports/literature_review.md)).
  2. Deterministic, star-disjoint **Kepler DR24 data pipeline** enforcing zero target-star (`kepid`) overlap across splits ([`src/data_pipeline.py`](src/data_pipeline.py)).
  3. Four frozen TensorFlow/Keras baseline models (**1D CNN, LSTM, GRU, BiLSTM**) and Lab 3 benchmark report ([`reports/lab3_report.md`](reports/lab3_report.md), [`reports/gap_analysis.md`](reports/gap_analysis.md)).
- **Week 2 (`v2.0-lab4` target on `week2-lab4` — Stages 1–8 Implemented, Release Pending Stage 9):**
  1. **Proposed Residual SE-Attention 1D CNN (`exodetect_res_se_cnn`)** (`36,825` parameters, pure built-in Keras layers, configurable ablation switches) with serialized `BinaryFocalLoss(gamma=2.0, alpha=0.75)` ([`src/proposed_model.py`](src/proposed_model.py), [`reports/lab4_architecture.md`](reports/lab4_architecture.md)).
  2. **Stage 3 leakage-free CPU training** checkpointing [`saved_models/proposed/best_model.keras`](saved_models/proposed/best_model.keras) cleanly without accessing `test_idx` ([`src/train_proposed.py`](src/train_proposed.py)).
  3. **Stage 4 controlled 4-variant ablation study** isolating SE attention, residual skips, and Focal Loss on validation ([`src/ablation_study.py`](src/ablation_study.py)).
  4. **Stage 5 unified held-out test evaluation & 5-case failure audit** across all Week 1 + Week 2 models ([`src/evaluate_models.py`](src/evaluate_models.py)).
  5. **Stage 6 DeepSHAP explainability** audit (`shap==0.51.0`) quantifying transit-window vs. flank attribution ([`src/explainability.py`](src/explainability.py), [`reports/lab4_shap_explainability.md`](reports/lab4_shap_explainability.md)).
  6. **Stage 7 standalone inference interface (`ModelPredictor`)** decoupled from training and TFRecord pipelines ([`src/inference.py`](src/inference.py), [`reports/lab4_inference.md`](reports/lab4_inference.md)).
  7. **Stage 8 Lab Assignment 4 Report** ([`reports/lab4_report.pdf`](reports/lab4_report.pdf), [`reports/lab4_report.md`](reports/lab4_report.md)).

---

## 2. Dataset Source, Leakage Resolution & Preprocessing

- **Source:** [NASA Kepler Q1–Q17 DR24 TCE Catalog](https://exoplanetarchive.ipac.caltech.edu/) in Google Research's [AstroNet](https://github.com/google-research/exoplanet-ml/blob/master/exoplanet-ml/astronet/README.md) TFRecord shards (`10` shards; phase-folded `201`-bin `local_view` flux window centered on transit midpoint, tensor shape `(batch_size, 201, 1)` `float32`).
- **Dataset Citation:** Shallue, C. J., & Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90*. The Astronomical Journal, 155(2), 94.
- **Verified Counts:** `15,737` usable TCEs across `9,865` unique `kepid` stars (`0` dropped/missing/NaN/Inf/zero-variance records):
  - `PC` (Label `1`): `3,600` (`22.88%`)
  - `AFP` (Label `0`): `9,596` (`60.98%`)
  - `NTP` (Label `0`): `2,541` (`16.15%`) -> Total Negative (`0`): `12,137` (`77.12%`)
- **Target Leakage Audit & Star-Disjoint Splits:** AstroNet's default random partition leaked stars across splits (`849` shared `kepid`s train/val, `851` train/test, `151` val/test). All `15,737` rows were deterministically ordered by `(kepid, tce_plnt_num)` and partitioned with `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` into [`saved_models/preprocessors/split_indices.npz`](saved_models/preprocessors/split_indices.npz):
  - **Train (`train_idx`):** `11,021` samples (`70.03%`, `6,905` unique stars, `2,523 PC` / `22.89%`)
  - **Validation (`val_idx`):** `2,358` samples (`14.98%`, `1,480` unique stars, `537 PC` / `22.77%`)
  - **Test (`test_idx`, Locked):** `2,358` samples (`14.98%`, `1,480` unique stars, `540 PC` / `22.90%`, `1,446 AFP` + `372 NTP`)
  - **Cross-split `kepid` overlap:** **`0`** across every partition pair.
- **Normalization & Imbalance Handling:** Each AstroNet `local_view` arrives per-curve normalized ($\text{median}=0.0$, $\min=-1.0$; train mean `-0.0334`, std `0.4277`), so secondary global scaling stays disabled (`use_secondary_scaler: false`). Week 1 weighted-BCE baselines use balanced `class_weight` (`0: 0.648447`, `1: 2.184106`). For Week 2 Focal Loss runs, the positive-class focal-loss weight (`alpha = 0.75`) was selected near the training negative-class prevalence (`0.7711`); Stage 3 therefore disabled the previous balanced class weights (`use_class_weights: false`) to avoid applying additional class weighting.

![Representative Local-View Light Curves](experiments/plots/sample_light_curves.png)

---

## 3. Architectures & Stage 3 Training Results

### Week 1 Baselines (`v1.0-lab3`)
All four baselines share `(201, 1)` input, Sigmoid output, weighted BCE loss, Adam (`lr=0.001`, `clipnorm=1.0`), batch size `32`, max `50` epochs, and `EarlyStopping(patience=7)` (`seed=42`, CPU):

| Baseline | Module | Key Layers | Parameters | Checkpoint Size |
|---|---|---|---:|---:|
| **1D CNN** | [`src/baselines/cnn.py`](src/baselines/cnn.py) | `Conv1D(32,5)` -> `MaxPool(2)` -> `Conv1D(64,5)` -> `MaxPool(2)` -> `GAP` -> `Dense(32)` -> `Dropout(0.3)` -> `Sigmoid` | 12,609 | 190.81 KB |
| **LSTM** | [`src/baselines/lstm.py`](src/baselines/lstm.py) | `LSTM(32)` -> `Dropout(0.3)` -> `Dense(16)` -> `Sigmoid` | 4,897 | 91.23 KB |
| **GRU** | [`src/baselines/gru.py`](src/baselines/gru.py) | `GRU(32)` -> `Dropout(0.3)` -> `Dense(16)` -> `Sigmoid` | 3,905 | 79.59 KB |
| **BiLSTM** | [`src/baselines/bilstm.py`](src/baselines/bilstm.py) | `Bidirectional(LSTM(32))` -> `Dropout(0.3)` -> `Dense(16)` -> `Sigmoid` | 9,761 | 158.65 KB |

### Week 2 Proposed Model (`exodetect_res_se_cnn` — Stage 2 & Stage 3)
Implemented in [`src/proposed_model.py`](src/proposed_model.py) (`36,825` total parameters: `36,249` trainable, `576` non-trainable BatchNorm moving stats; `0.5591 MB`; zero `Lambda` layers; configurable `use_residual` & `use_se`):
- **Pipeline:** `Conv1D(32, k=5)+BN+ReLU` -> **Res Block 1** (`32 ch, k=5`, zero-param identity skip) -> **SE 1** (`r=4`) -> `MaxPool(2)` -> `(100, 32)` -> **Res Block 2** (`64 ch, k=3`, `1x1 Conv1D(64)+BN` projection skip) -> **SE 2** (`r=4`) -> `MaxPool(2)` -> `(50, 64)` -> `GlobalAveragePooling1D` -> `Dense(32, relu)` -> `Dropout(0.3)` -> `Dense(1, sigmoid)`.
- **Loss & Optimization:** Registered `BinaryFocalLoss(gamma=2.0, alpha=0.75, epsilon=1e-7)`, `Adam(lr=0.001, clipnorm=1.0)`, `batch_size=32`, `class_weight=None`, trained strictly on `train_idx`/`val_idx` (`seed=42`, CPU).
- **Stage 3 Validation Result ([`saved_models/proposed/best_model.keras`](saved_models/proposed/best_model.keras)):** Ran `10` epochs (`80.2 s`), restored **Epoch `3`**: `Val Loss = 0.023731`, `Val Accuracy = 0.8999`, `Val Macro-F1 = 0.8710`, `Val PC Precision = 0.7135`, **`Val PC Recall = 0.9367`**, `Val ROC-AUC = 0.9651`, `Val PR-AUC = 0.8837` (`0.0` reload discrepancy).

| Proposed Architecture (`36,825` Params) | Stage 3 Training History (`10` Epochs, Best Epoch `3`) |
|---|---|
| ![Proposed Architecture Diagram](reports/figures/lab4_architecture.png) | ![Stage 3 Training Curves](experiments/plots/lab4_proposed_history.png) |

---

## 4. Controlled Ablations & Unified Held-Out Test Benchmarks

### Stage 4 Controlled Ablation Study (`val_idx`, `N = 2,358`, `class_weight = None`)
Sequential single-factor ablations ([`src/ablation_study.py`](src/ablation_study.py), total `387.91 s` CPU; full log in [`experiments/lab4_ablation_results.csv`](experiments/lab4_ablation_results.csv)):

| Variant | Res | SE | Loss | Params | Best Ep | Val Loss | Val Acc | Macro-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A — Full Proposed (`full_res_se_focal`)** | Yes | Yes | Focal | 36,825 | 3 | 0.023731 | 0.8999 | 0.8710 | 0.7135 | **0.9367** | 0.9651 | 0.8837 |
| **B — Without SE (`no_se_focal`)** | Yes | No | Focal | 34,145 | 11 | **0.021732** | **0.9135** | **0.8846** | 0.7598 | 0.9069 | **0.9691** | **0.8955** |
| **C — Without Residual (`no_residual_focal`)** | No | Yes | Focal | 34,521 | 6 | 0.022126 | 0.9054 | 0.8761 | 0.7329 | 0.9199 | 0.9667 | 0.8812 |
| **D — BCE Loss (`full_res_se_bce`)** | Yes | Yes | BCE | 36,825 | 3 | 0.212133 | 0.9126 | 0.8807 | **0.7754** | 0.8678 | 0.9632 | 0.8812 |

![Controlled Ablation Validation Comparison](experiments/plots/lab4_ablation_comparison.png)

### Stage 5 Unified Held-Out Test Comparison (`test_idx`, `N = 2,358`, Threshold = `0.5`)
Evaluated once across all four frozen Week 1 baselines, the designated Stage 3 proposed checkpoint (`saved_models/proposed/best_model.keras`), and the separately labelled `Supplementary: No SE` ablation variant ([`experiments/lab4_test_results.csv`](experiments/lab4_test_results.csv)):

| Model | Params (M) | Accuracy | Macro Prec | Macro Rec | Macro-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC | TN / FP / FN / TP | Latency (ms) | Tput (/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **1D CNN** (Baseline) | 0.012609 | 0.9063 | 0.8551 | 0.9138 | 0.8780 | 0.7335 | 0.9278 | 0.9666 | 0.8910 | 1636 / 182 / 39 / 501 | 12.917 | **9,700.3** |
| **LSTM** (Baseline) | 0.004897 | 0.7973 | 0.7524 | 0.8425 | 0.7645 | 0.5330 | 0.9259 | 0.8833 | 0.5899 | 1380 / 438 / 40 / 500 | **5.041** | 3,315.9 |
| **GRU** (Baseline) | 0.003905 | 0.7511 | 0.7194 | 0.8054 | 0.7193 | 0.4771 | 0.9056 | 0.8121 | 0.4614 | 1282 / 536 / 51 / 489 | 8.222 | 2,572.7 |
| **BiLSTM** (Baseline) | 0.009761 | 0.8159 | 0.7640 | 0.8494 | 0.7812 | 0.5604 | 0.9111 | 0.9113 | 0.6715 | 1432 / 386 / 48 / 492 | 10.505 | 2,601.6 |
| **Proposed Residual SE CNN** (Designated) | 0.036825 | 0.8931 | 0.8392 | 0.9131 | 0.8648 | 0.6951 | **0.9500** | 0.9655 | 0.8872 | 1593 / 225 / **27** / **513** | 36.051 | 6,780.4 |
| *Supplementary: No SE* (`no_se_focal`) | 0.034145 | **0.9135** | **0.8655** | 0.9133 | **0.8854** | **0.7585** | 0.9130 | **0.9695** | **0.8982** | **1661** / **157** / 47 / 493 | 35.782 | 7,477.1 |

- **Fair Performance Summary:** The designated `Proposed Residual SE CNN` outperforms `LSTM`, `GRU`, and `BiLSTM` substantially (`+0.084` to `+0.145` Macro-F1; `+0.216` to `+0.426` PR-AUC), transfers cleanly from validation (`PR-AUC 0.8837 -> 0.8872`), and sets the **highest `PC Recall` (`0.9500`, `513/540`)**. At fixed threshold `0.5`, however, its precision is lower (`225` FP: `218 AFP` / `7 NTP`), putting its `Macro-F1` (`0.8648`) slightly below Week 1 `1D CNN` (`0.8780`). Separately labelled `Supplementary: No SE` achieves the strongest overall test `Accuracy` (`0.9135`), `Macro-F1` (`0.8854`), `PC Precision` (`0.7585`), `ROC-AUC` (`0.9695`), and `PR-AUC` (`0.8982`), kept clearly distinct from the designated proposed checkpoint. In this experiment, the SE-enabled model produced more `AFP` false positives; the selected SHAP cases suggest that some `AFP` signals can resemble central transit dips, though further analysis is needed to establish why.

| Held-Out Test Confusion Matrices | Held-Out Test Precision-Recall Curves |
|---|---|
| ![Confusion Matrices](experiments/plots/lab4_test_confusion_matrices.png) | ![PR Curves](experiments/plots/lab4_test_precision_recall_curves.png) |

---

## 5. SHAP Explainability & Five-Case Failure Audit

Using [`src/explainability.py`](src/explainability.py) (`shap==0.51.0`), `DeepExplainer` was selected over `GradientExplainer(nsamples=400)` relative to a 50-sample stratified **training-only** background (`seed=42`, `E[f(X_bg)] = 0.338802`) due to near-zero additivity error (`6.88e-08` vs. `4.19e-02`), exact `0.0` determinism, and `3.39 s` CPU runtime:

| Audit Case | `kepid` | Raw Disp. | Actual -> Pred | `P(PC)` | `Σ SHAP` | Central `[80–120]` `|SHAP|` | Observed Diagnosis |
|---|---:|---|---|---:|---:|---:|---|
| **Case 1 (TP)** | `8613535` | `PC` | `PC -> PC` | 0.8306 | +0.4918 | 37.53% | Clean central transit dip (peaks bins `110, 90, 93`) |
| **Case 2 (TN)** | `7199037` | `NTP` | `Non-PC -> Non-PC` | 0.0000 | -0.3388 | 5.10% | Right-flank `+10.5` surge rejected (`87.54%` negative flank) |
| **Case 3 (FP / Fail 1)** | `10485250` | `AFP` | `Non-PC -> PC` | 0.7827 | +0.4439 | 39.49% | Flat-bottomed binary dip indistinguishable in `local_view` |
| **Case 4 (FN / Fail 4)** | `9153823` | `PC` | `PC -> Non-PC` | 0.0318 | -0.3070 | 13.37% | Monotonic slope drift (`+1.9 -> -1.0`) triggers `86.64%` flank veto |
| **Case 5 (Boundary)** | `9719636` | `AFP` | `Non-PC -> Non-PC` | 0.4999 | +0.1611 | 63.42% | Core positive pull (`100`) balanced by egress negative (`111`) |

All five Stage 5 failures (`10485250`, `10005020`, `10152836`, `9153823`, `7434875`) and visualizations are archived in [`experiments/lab4_failure_cases.csv`](experiments/lab4_failure_cases.csv) and [`reports/lab4_shap_explainability.md`](reports/lab4_shap_explainability.md).

![DeepSHAP Comparison Across Five Test Cases](experiments/shap/plots/shap_cases_comparison.png)

---

## 6. Standalone Inference (`src/inference.py`)

`ModelPredictor` loads strictly [`saved_models/proposed/best_model.keras`](saved_models/proposed/best_model.keras) and [`saved_models/preprocessors/`](saved_models/preprocessors/), with zero dependencies on training scripts, TFRecord loaders, or split indices. It accepts `(201,)`, `(N, 201)`, and `(N, 201, 1)` `float32`-convertible inputs and fails cleanly on empty, `NaN`, `Inf`, wrong-length, or non-numeric arrays.

### Python API Example
```python
import numpy as np
from src.inference import ModelPredictor

predictor = ModelPredictor()  # loads saved_models/proposed/best_model.keras by default
curve = np.load("experiments/sample_inference_input.npy")  # unseen KIC 8613535 (test_pos=1426)
result = predictor.predict(curve)
print(result["predicted_class"], round(result["pc_probability"], 6), f"{result['latency_ms']:.3f} ms")
```

### CLI Execution
```powershell
python src/inference.py --input experiments/sample_inference_input.npy
# Optional flags: --checkpoint <path>  --threshold <float>  --json
```
Observed fresh-process output on [`experiments/sample_inference_input.npy`](experiments/sample_inference_input.npy):
`Prediction: PC (label=1) | P(PC)=0.830559 | P(Non-PC)=0.169441 | confidence=0.830559 | threshold=0.50 | latency=69.252 ms`  
Full held-out test equivalence verified (`2,358` curves: `TP=513, TN=1593, FP=225, FN=27`, `0.0` max discrepancy vs. Stage 5 checkpoint).

---

## 7. Setup & Reproducible Commands (Windows PowerShell)

### Environment Installation
```powershell
git clone https://github.com/msulemandanish-beep/ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System.git
cd ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Data, Week 1 & Week 2 Reproduction Commands
```powershell
# Dataset download & leakage-free pipeline
python scripts/download_dataset.py
python scripts/verify_dataset.py
python -m src.data_pipeline

# Week 1 baselines & evaluation
python -m src.baselines.train_baselines --all --skip-existing
python -m src.metrics

# Week 2 proposed architecture, training, ablation, test eval, SHAP & inference
python -m src.proposed_model --diagram-only
python -m src.train_proposed --skip-existing
python -m src.ablation_study --skip-existing
python -m src.evaluate_models
python -m src.explainability
python src/inference.py --input experiments/sample_inference_input.npy

# Complete automated test suite (65 tests across 11 modules)
pytest -v
```

---

## 8. Repository Structure & Technical Reports

```text
ExoDetect/
├── configs/config.yaml                   # Centralized config (Week 1 preserved + Week 2 proposed/ablation/SHAP)
├── data/                                 # Local raw TFRecords & processed cache (gitignored)
├── src/
│   ├── __init__.py                       # Config loader, path resolver & deterministic seeding
│   ├── data_pipeline.py                  # TFRecord validation, StratifiedGroupKFold split & manifest
│   ├── metrics.py                        # Week 1 multi-metric evaluator & plotting
│   ├── proposed_model.py                 # Residual SE-Attention 1D CNN + BinaryFocalLoss + diagram
│   ├── train_proposed.py                 # Stage 3 leakage-free CPU training pipeline
│   ├── ablation_study.py                 # Stage 4 controlled 4-variant ablation runner
│   ├── evaluate_models.py                # Stage 5 unified 6-model test evaluation & 5 failure cases
│   ├── explainability.py                 # Stage 6 DeepSHAP & GradientExplainer audit
│   ├── inference.py                      # Stage 7 standalone ModelPredictor & CLI
│   └── baselines/                        # Frozen Week 1 baselines (cnn, lstm, gru, bilstm, train_baselines)
├── saved_models/
│   ├── preprocessors/                    # class_map.json, data_manifest.json, split_indices.npz
│   ├── baselines/                        # Frozen Week 1 *_best.keras & *_history.json
│   ├── proposed/best_model.keras         # Designated Stage 3 proposed checkpoint (0.5591 MB)
│   ├── ablations/                        # 4 ablation .keras checkpoints (no_se_focal, etc.)
│   └── weights_manifest.json             # Complete model registry, parameter counts, sizes & val metrics
├── experiments/
│   ├── lab3_baselines_table.csv          # Week 1 baseline test benchmark
│   ├── lab4_proposed_history.csv         # Stage 3 training history
│   ├── lab4_ablation_results.csv         # Stage 4 validation ablation metrics
│   ├── lab4_test_results.{csv,json}      # Stage 5 unified 6-model held-out test metrics
│   ├── lab4_failure_cases.csv            # Deterministic 5-case held-out failure audit
│   ├── sample_inference_input.npy        # Unseen test KIC 8613535 sample input
│   ├── ablation_histories/               # Per-variant CSV & JSON ablation logs
│   ├── failure_cases/                    # Plots for Failure Cases 1–5
│   ├── plots/                            # Week 1 & Week 2 curves, CMs, ROC/PR & ablation charts
│   └── shap/                             # Stage 6 JSON/CSV outputs & 7 SHAP plots
├── reports/
│   ├── lab4_report.pdf                   # Formatted Lab Assignment 4 Report (5 pages A4)
│   ├── lab4_report.md                    # Lab Assignment 4 technical report (Markdown)
│   ├── lab4_architecture.md              # Stage 2 architecture spec (+ figures/lab4_architecture.png)
│   ├── lab4_shap_explainability.md       # Stage 6 DeepSHAP report
│   ├── lab4_inference.md                 # Stage 7 ModelPredictor verification report
│   ├── lab3_report.{md,pdf}              # Lab Assignment 3 report
│   ├── gap_analysis.md                   # Week 1 failure analysis motivating Week 2
│   └── literature_review.md              # 2024–2026 peer-reviewed transit survey
├── scripts/                              # Dataset download & schema verification scripts
├── tests/                                # 11 pytest suites (65 verified tests)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 9. Mandatory Scientific, Methodological & Technical Limitations

1. **Test-Set Provenance Disclosure:** Per Lab Assignment 3 Task 4, Week 1 baseline metrics ([`experiments/lab3_baselines_table.csv`](experiments/lab3_baselines_table.csv)) were computed on `test_idx`, and the resulting [`reports/gap_analysis.md`](reports/gap_analysis.md) informed high-level Week 2 model-family selection (`Residual SE-CNN + Focal Loss`). All Week 2 weight fitting, early stopping (`Epoch 3`), and Stage 4 ablations accessed strictly `train_idx`/`val_idx` with zero test gradients, zero test hyperparameter search, zero threshold tuning (fixed `0.5`), and zero post-hoc model replacement. Nonetheless, Stage 5 results are **not** a completely untouched blind test because Week 1 test metrics guided initial architecture motivation.
2. **Scientific Classification Scope:** ExoDetect outputs triage probabilities for candidate vetting using preprocessed `201`-bin `local_view` flux curves and does not physically confirm exoplanets. Eclipsing binary mimics whose secondary eclipses fall outside the central window remain challenging without broader phase context (`global_view`).
3. **SHAP Attribution Boundaries:** DeepSHAP attributions reflect local model sensitivity relative to the `50`-sample training background (`E[f(X_bg)] = 0.338802`) and do not prove physical transit causation.
4. **Standalone Inference Scope & Hardware:** `ModelPredictor` assumes preprocessed, AstroNet-normalized `201`-bin `local_view` curves; raw Kepler light curves require external folding and detrending. Training and benchmarking executed on Windows CPU (AMD Ryzen 5 7430U, TensorFlow `2.22.0`), yielding `~36 ms` warm / `~69 ms` cold CLI single-curve latency.

---

## 10. Roadmap (Next Phase — Not Yet Implemented)

- **Week 3 (`v3.0-terminal`, Planned — Not Yet Implemented):** Validation-calibrated threshold optimization (sweeping `val_idx` only), optional `global_view` (`2,001` bins) & auxiliary stellar feature exploration to filter eclipsing binaries, and an interactive multi-page **Streamlit** interface (`app/`) wrapping `ModelPredictor` and SHAP diagnostics.
