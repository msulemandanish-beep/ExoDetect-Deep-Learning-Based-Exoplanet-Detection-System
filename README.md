# ExoDetect — Deep Learning-Based Exoplanet Candidate Detection Using Kepler Light Curves

**Institution:** COMSATS University Islamabad, Attock Campus — Department of Computer Science  
**Course:** AIC380 — Artificial Neural Networks & Deep Learning (Fall 2026)  
**Instructor:** Maryam Bibi  
**Release Target:** `v3.0-terminal` (Week 3 Streamlit web application implemented on branch `week3-terminal`, pending final approval and release publication; prior published releases: [`v1.0-lab3`](https://github.com/msulemandanish-beep/ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System/releases/tag/v1.0-lab3), [`v2.0-lab4`](https://github.com/msulemandanish-beep/ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System/releases/tag/v2.0-lab4))

> **Scientific Screening Disclaimer:** ExoDetect classifies preprocessed, phase-folded Kepler Threshold Crossing Events (TCEs) as likely **Planet Candidates (`PC`, label `1`)** versus **Non-Planet Candidates (`Non-PC`: `AFP` / `NTP`, label `0`)**. Model outputs represent candidate screening triage probabilities $P(\text{PC} \mid \mathbf{x}) \in [0, 1]$ for follow-up prioritization and **do not** independently confirm a physical exoplanet discovery.

---

## 1. Project Overview & Features

ExoDetect is an end-to-end academic deep learning system built over three milestones to detect candidate planetary transit signals in NASA Kepler Q1–Q17 DR24 photometry and expose trained models through an interactive Streamlit demonstration interface:

- **Week 1 — Lab Assignment 3 (`v1.0-lab3`, Complete):**
  - Peer-reviewed 2024–2026 transit classification literature review ([`reports/literature_review.md`](reports/literature_review.md)).
  - Deterministic, group-disjoint **Kepler DR24 data pipeline** resolving AstroNet target-star (`kepid`) cross-split leakage ([`src/data_pipeline.py`](src/data_pipeline.py)).
  - Four frozen TensorFlow/Keras baselines (**1D CNN, LSTM, GRU, BiLSTM**) with balanced class weighting and multi-metric evaluation ([`reports/lab3_report.pdf`](reports/lab3_report.pdf), [`reports/gap_analysis.md`](reports/gap_analysis.md)).
- **Week 2 — Lab Assignment 4 (`v2.0-lab4`, Complete):**
  - Custom **Residual SE-Attention 1D CNN (`exodetect_res_se_cnn`)** (`36,825` parameters) with serialized `BinaryFocalLoss(gamma=2.0, alpha=0.75)` ([`src/proposed_model.py`](src/proposed_model.py)).
  - Leakage-free CPU training on locked training/validation partitions (`saved_models/proposed/best_model.keras`) and controlled 4-variant validation ablation ([`src/train_proposed.py`](src/train_proposed.py), [`src/ablation_study.py`](src/ablation_study.py)).
  - Unified held-out test benchmarking across all six evaluated models + deterministic 5-case failure audit ([`src/evaluate_models.py`](src/evaluate_models.py)).
  - Training-only **DeepSHAP** explainability (`shap==0.51.0`) and decoupled **standalone `ModelPredictor`** inference API & CLI ([`src/explainability.py`](src/explainability.py), [`src/inference.py`](src/inference.py), [`reports/lab4_report.pdf`](reports/lab4_report.pdf)).
- **Week 3 — Interactive Streamlit Application (`week3-terminal`, Implemented — Stage 4 Verified):**
  - Four-page interactive web application ([`app.py`](app.py) + `pages/`) powered by a decoupled service layer (`services/`) and reusable visual components (`components/`).
  - Live candidate inference selector covering all **five** saved models (`Proposed Residual SE-Attention CNN`, `1D CNN`, `LSTM`, `GRU`, `BiLSTM`) without retraining.
  - Archived sample loader (`experiments/sample_inference_input.npy`), CSV template exporter, and strict `201`-point AstroNet CSV uploader with zero silent rescaling.
  - Optional button-triggered **Live DeepSHAP** attributions for the Proposed CNN alongside the interactive **Archived Stage 6 SHAP Explorer**.
  - Complete **Analytics & Benchmarks** dashboard displaying real held-out test tables, interactive confusion matrices, ROC/PR curves, ablations, 5-case failures, dataset statistics, and viva documentation ([`reports/viva_preparation_guide.md`](reports/viva_preparation_guide.md)).

---

## 2. System Architecture & Workflow

ExoDetect separates data processing/ML modeling (`src/`), Streamlit runtime orchestration (`services/`), reusable UI widgets (`components/`), and multi-page presentation (`pages/`):

```text
Kepler DR24 / AstroNet TFRecords ─▶ Audit & StratifiedGroupKFold (kepid) ─▶ Train Models (Week 1 Baselines + Week 2 Res-SE CNN)
                                                                                  │
   ┌──────────────────────────────────────────────────────────────────────────────▼──────────────────────────────────────┐
   │ Saved Checkpoints (.keras) + Split Indices (split_indices.npz) + Experiment CSV/JSON/PNGs + 50-Curve SHAP Background│
   └──────────────────────────────────────────────────────────────────────────────┬──────────────────────────────────────┘
                                                                                  ▼
                  Streamlit UI (app.py ─▶ pages/1..4) ◀─▶ services/ (model_loader, input_validator, inference_service, results_service)
```

| Layer | Modules | Responsibility |
|---|---|---|
| **Core ML Pipeline** | [`src/`](src/) | Dataset verification, `kepid`-disjoint splits, model definitions, training, ablation, test evaluation, DeepSHAP, and standalone `ModelPredictor`. |
| **Application Services** | [`services/`](services/) | Cached `.keras` checkpoint discovery & loading (`model_loader.py`), strict CSV/array validation (`input_validator.py`), inference & optional DeepSHAP (`inference_service.py`), read-only artifact loaders (`results_service.py`). |
| **Shared UI Components** | [`components/`](components/) | Light-mode academic CSS theme & sidebar (`sidebar.py`), responsive KPI grids & cards (`metrics.py`), Matplotlib charts (`charts.py`), prediction summary cards (`prediction.py`), figure wrappers (`visualizations.py`). |
| **Streamlit Pages** | [`app.py`](app.py), [`pages/`](pages/) | Multipage `st.navigation`: `1_Home`, `2_Exoplanet_Detection`, `3_Analytics_and_Benchmarks`, `4_About_and_Documentation`. |

---

## 3. Technology Stack

Pinned versions verified in [`requirements.txt`](requirements.txt) under Python `3.11.7` (CPU-only execution, AMD Ryzen 5 7430U / Windows):

| Component | Package & Version |
|---|---|
| **Web Application Framework** | `streamlit==1.68.0` |
| **Deep Learning / Serialization** | `tensorflow==2.22.0` (Keras `3.16.0`) |
| **Numerical & Tabular Data** | `numpy==2.4.6`, `pandas==3.1.2`, `pyyaml==6.0.4`, `requests==2.34.2` |
| **Evaluation Metrics & Splitting** | `scikit-learn==1.9.1` |
| **Plotting & Explainability** | `matplotlib==3.11.2`, `shap==0.51.0` |
| **Automated Test Suite** | `pytest==9.2.0` |

---

## 4. Dataset Source, Leakage Resolution & Preprocessing

- **Source:** [NASA Kepler Q1–Q17 DR24 TCE Catalog](https://exoplanetarchive.ipac.caltech.edu/) packaged in Google Research's [AstroNet](https://github.com/google-research/exoplanet-ml/blob/master/exoplanet-ml/astronet/README.md) TFRecord shards (`10` shards; phase-folded `201`-bin `local_view` flux window centered on transit midpoint, tensor shape `(batch_size, 201, 1)` `float32`).
- **Dataset Citation:** Shallue, C. J., & Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90*. *The Astronomical Journal*, 155(2), 94.
- **Verified Counts:** `15,737` usable TCEs across `9,865` unique `kepid` stars (`0` dropped, missing, `NaN`, `Inf`, or zero-variance records):
  - `PC` (Label `1` — Planet Candidate): `3,600` (`22.88%`)
  - `AFP` (Label `0` — Astrophysical False Positive): `9,596` (`60.98%`)
  - `NTP` (Label `0` — Non-Transiting Phenomenon): `2,541` (`16.15%`) $\rightarrow$ Total Negative (`0`): `12,137` (`77.12%`)
- **Star-Disjoint Group Partitioning:** AstroNet's original random split leaked stars across partitions (`849` shared `kepid`s train/val, `851` train/test, `151` val/test). All `15,737` records were sorted deterministically by `(kepid, tce_plnt_num)` and partitioned with `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` into [`saved_models/preprocessors/split_indices.npz`](saved_models/preprocessors/split_indices.npz):
  - **Train (`train_idx`):** `11,021` samples (`70.03%`, `6,905` unique stars, `2,523 PC` / `22.89%`)
  - **Validation (`val_idx`):** `2,358` samples (`14.98%`, `1,480` unique stars, `537 PC` / `22.77%`)
  - **Test (`test_idx`, Locked):** `2,358` samples (`14.98%`, `1,480` unique stars, `540 PC` / `22.90%`, `1,446 AFP` + `372 NTP`)
  - **Verified Cross-Split `kepid` Overlap:** **`0`** across every partition pair (`train/val`, `train/test`, `val/test`).
- **Per-Curve Normalization & Imbalance Handling:** AstroNet `local_view` curves arrive already normalized per curve ($\text{median}=0.0$, $\min=-1.0$; train mean `-0.0334`, std `0.4277`), so secondary global scaling remains disabled (`use_secondary_scaler: false`). Week 1 baselines use weighted Binary Cross-Entropy (`class_weight = {0: 0.648447, 1: 2.184106}`). For Week 2 Focal Loss training, the positive-class weight (`alpha = 0.75`) was selected near the training negative-class prevalence (`0.7711`); Stage 3 therefore disabled `class_weight` (`use_class_weights: false`) to avoid double weighting.

![Representative Local-View Light Curves](experiments/plots/sample_light_curves.png)

---

## 5. Assignment 3 Baselines, Assignment 4 Proposed Architecture & Ablation Study

### Assignment 3 Baseline Models (`v1.0-lab3`)
Trained with `(201, 1)` input, Sigmoid output, weighted BCE, `Adam(lr=0.001, clipnorm=1.0)`, `batch_size=32`, max `50` epochs, and `EarlyStopping(patience=7)` (`seed=42`, CPU):

| Baseline | Module | Key Layers | Parameters | Best Val Epoch | Checkpoint Size |
|---|---|---|---:|---:|---:|
| **1D CNN** | [`src/baselines/cnn.py`](src/baselines/cnn.py) | `Conv1D(32,5)` -> `MaxPool(2)` -> `Conv1D(64,5)` -> `MaxPool(2)` -> `GAP` -> `Dense(32)` -> `Dropout(0.3)` -> `Sigmoid` | 12,609 | 34 | 190.81 KB |
| **LSTM** | [`src/baselines/lstm.py`](src/baselines/lstm.py) | `LSTM(32)` -> `Dropout(0.3)` -> `Dense(16)` -> `Sigmoid` | 4,897 | 3 | 91.23 KB |
| **GRU** | [`src/baselines/gru.py`](src/baselines/gru.py) | `GRU(32)` -> `Dropout(0.3)` -> `Dense(16)` -> `Sigmoid` | 3,905 | 5 | 79.59 KB |
| **BiLSTM** | [`src/baselines/bilstm.py`](src/baselines/bilstm.py) | `Bidirectional(LSTM(32))` -> `Dropout(0.3)` -> `Dense(16)` -> `Sigmoid` | 9,761 | 12 | 158.65 KB |

### Assignment 4 Proposed Model (`exodetect_res_se_cnn` — Stage 2 & Stage 3)
Implemented in [`src/proposed_model.py`](src/proposed_model.py) (`36,825` total parameters: `36,249` trainable, `576` non-trainable BatchNorm moving statistics; `0.5591 MB`; built strictly from built-in Keras layers with zero `Lambda` layers and toggleable `use_residual` / `use_se`):
- **Layer Flow:** `Conv1D(32, k=5)+BN+ReLU` -> **Res Block 1** (`32 ch, k=5`, identity shortcut) -> **SE 1** (`r=4`) -> `MaxPool(2)` -> `(100, 32)` -> **Res Block 2** (`64 ch, k=3`, `1x1 Conv1D(64)+BN` projection skip) -> **SE 2** (`r=4`) -> `MaxPool(2)` -> `(50, 64)` -> `GlobalAveragePooling1D` -> `Dense(32, relu)` -> `Dropout(0.3)` -> `Dense(1, sigmoid)`.
- **Loss & Stage 3 Validation (`saved_models/proposed/best_model.keras`):** Registered `BinaryFocalLoss(gamma=2.0, alpha=0.75, epsilon=1e-7)`, `Adam(lr=0.001, clipnorm=1.0)`, `batch_size=32`, `class_weight=None`. Completed `10` epochs (`80.2 s` CPU), restoring **Epoch `3`**: `Val Loss = 0.023731`, `Val Accuracy = 0.8999`, `Val Macro-F1 = 0.8710`, `Val PC Precision = 0.7135`, **`Val PC Recall = 0.9367`**, `Val ROC-AUC = 0.9651`, `Val PR-AUC = 0.8837`.

| Proposed Architecture (`36,825` Params) | Stage 3 Training History (`10` Epochs, Best Epoch `3`) |
|---|---|
| ![Proposed Architecture Diagram](reports/figures/lab4_architecture.png) | ![Stage 3 Training Curves](experiments/plots/lab4_proposed_history.png) |

### Stage 4 Controlled Ablation Study (`val_idx`, `N = 2,358`, `class_weight = None`)
Sequential single-factor ablations ([`src/ablation_study.py`](src/ablation_study.py), total `387.91 s` CPU; full table in [`experiments/lab4_ablation_results.csv`](experiments/lab4_ablation_results.csv)):

| Variant | Res | SE | Loss | Params | Best Ep | Val Loss | Val Acc | Macro-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A — Full Proposed (`full_res_se_focal`)** | Yes | Yes | Focal | 36,825 | 3 | 0.023731 | 0.8999 | 0.8710 | 0.7135 | **0.9367** | 0.9651 | 0.8837 |
| **B — Without SE (`no_se_focal`)** | Yes | No | Focal | 34,145 | 11 | **0.021732** | **0.9135** | **0.8846** | 0.7598 | 0.9069 | **0.9691** | **0.8955** |
| **C — Without Residual (`no_residual_focal`)** | No | Yes | Focal | 34,521 | 6 | 0.022126 | 0.9054 | 0.8761 | 0.7329 | 0.9199 | 0.9667 | 0.8812 |
| **D — BCE Loss (`full_res_se_bce`)** | Yes | Yes | BCE | 36,825 | 3 | 0.212133 | 0.9126 | 0.8807 | **0.7754** | 0.8678 | 0.9632 | 0.8812 |

### Stage 5 Unified Held-Out Test Comparison (`test_idx`, `N = 2,358`, Threshold = `0.50`)
Evaluated across all four frozen Week 1 baselines, the designated Stage 3 proposed checkpoint (`saved_models/proposed/best_model.keras`), and the separately labelled `Supplementary: No SE` ablation variant ([`experiments/lab4_test_results.csv`](experiments/lab4_test_results.csv)):

| Model | Role | Params | Accuracy | Macro-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC | TN / FP / FN / TP | Latency (ms) | Tput (/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **1D CNN** | Baseline (Wk 1) | 12,609 | 0.9063 | 0.8780 | 0.7335 | 0.9278 | 0.9666 | 0.8910 | 1636 / 182 / 39 / 501 | 12.917 | **9,700.3** |
| **LSTM** | Baseline (Wk 1) | 4,897 | 0.7973 | 0.7645 | 0.5330 | 0.9259 | 0.8833 | 0.5899 | 1380 / 438 / 40 / 500 | **5.041** | 3,315.9 |
| **GRU** | Baseline (Wk 1) | 3,905 | 0.7511 | 0.7193 | 0.4771 | 0.9056 | 0.8121 | 0.4614 | 1282 / 536 / 51 / 489 | 8.222 | 2,572.7 |
| **BiLSTM** | Baseline (Wk 1) | 9,761 | 0.8159 | 0.7812 | 0.5604 | 0.9111 | 0.9113 | 0.6715 | 1432 / 386 / 48 / 492 | 10.505 | 2,601.6 |
| **Proposed Residual SE CNN** | Designated Proposed | 36,825 | 0.8931 | 0.8648 | 0.6951 | **0.9500** | 0.9655 | 0.8872 | 1593 / 225 / **27** / **513** | 36.051 | 6,780.4 |
| *Supplementary: No SE* | Ablation (`no_se_focal`) | 34,145 | **0.9135** | **0.8854** | **0.7585** | 0.9130 | **0.9695** | **0.8982** | **1661** / **157** / 47 / 493 | 35.782 | 7,477.1 |

- **Empirical Takeaway:** `Proposed Residual SE CNN` outperforms all recurrent baselines substantially and achieves the **highest `PC Recall` (`0.9500`, `513/540` test PCs)**, though at threshold `0.50` it incurs more `AFP` false positives (`218 AFP` / `7 NTP`), placing its `Macro-F1` (`0.8648`) slightly below Week 1 `1D CNN` (`0.8780`). Separately labelled `Supplementary: No SE` achieves the highest overall `Accuracy` (`0.9135`), `Macro-F1` (`0.8854`), `ROC-AUC` (`0.9695`), and `PR-AUC` (`0.8982`) without replacing the designated proposed checkpoint.

---

## 6. SHAP Explainability (`src/explainability.py`)

Using `shap==0.51.0` (`DeepExplainer` over `GradientExplainer` due to `6.88e-08` max additivity error, exact `0.0` determinism, and `3.39 s` CPU runtime across 5 cases) against a stratified `50`-curve **training-only** background ([`assets/shap_background_50.npy`](assets/shap_background_50.npy), `seed=42`, `E[f(X_bg)] = 0.338802`):

- **Audited Test Cases:** Case 1 TP (`KIC 8613535`, `P=0.8306`), Case 2 TN (`KIC 7199037`, `P=0.0000`), Case 3 FP (`KIC 10485250`, `AFP`, `P=0.7827`), Case 4 FN (`KIC 9153823`, `PC`, `P=0.0318`), and Case 5 Near-Threshold (`KIC 9719636`, `AFP`, `P=0.4999`).
- **Application Scope:** Inside Page 2 (`Exoplanet Detection`), **Live DeepSHAP** executes strictly **on demand** (button-triggered, never automatically per prediction) and **only** for `Proposed Residual SE-Attention CNN`. It is intentionally disabled for `1D CNN`, `LSTM`, `GRU`, and `BiLSTM`. The **Archived Stage 6 SHAP Explorer** lets reviewers inspect all precomputed Assignment 4 plots and tables.

![DeepSHAP Comparison Across Five Test Cases](experiments/shap/plots/shap_cases_comparison.png)

---

## 7. Streamlit Web Application & Genuine Screenshots

All four pages in [`app.py`](app.py) (`pages/1_Home.py` – `pages/4_About_and_Documentation.py`) were verified live in Chromium on `http://localhost:8501` with zero Streamlit exceptions and zero broken media assets:

1. **Page 1 — Home ([`pages/1_Home.py`](pages/1_Home.py)):** Problem introduction, transit & DL context cards, `sample_inference_input.npy` light-curve preview, `6`-card KPI summary strip, 7-step methodology diagram, and CTA routing buttons.
2. **Page 2 — Exoplanet Detection ([`pages/2_Exoplanet_Detection.py`](pages/2_Exoplanet_Detection.py)):** Five-model selector (`Proposed` default + `1D CNN`, `LSTM`, `GRU`, `BiLSTM`), archived sample loader + template exporter + strict CSV uploader (`parse_csv_light_curve`), light-curve visualization, prediction card with near-threshold warnings and screening disclaimer, optional Live DeepSHAP (Proposed CNN only), and Archived Stage 6 SHAP Explorer.
3. **Page 3 — Analytics & Benchmarks ([`pages/3_Analytics_and_Benchmarks.py`](pages/3_Analytics_and_Benchmarks.py)):** Five interactive tabs (`Held-Out Test Comparison`, `ROC, PR & Confusion Matrices`, `Controlled Ablation Study`, `Five-Case Failure Audit`, `Dataset Stats & Architecture`) reading directly from archived CSV/JSON/PNG outputs.
4. **Page 4 — About & Documentation ([`pages/4_About_and_Documentation.py`](pages/4_About_and_Documentation.py)):** Group-disjoint split table, 11-step methodology, Week 1 & Week 2 summaries, verified architecture diagram, tech stack, mandatory limitations/provenance disclosure, and literature citations.

### Captured Application Screenshots

| Page 1 — Home | Page 2 — Exoplanet Detection |
|---|---|
| ![Page 1 Home](assets/screenshots/page1_home.png) | ![Page 2 Exoplanet Detection](assets/screenshots/page2_detection.png) |

| Page 3 — Analytics & Benchmarks | Page 4 — About & Documentation |
|---|---|
| ![Page 3 Analytics and Benchmarks](assets/screenshots/page3_analytics.png) | ![Page 4 About and Documentation](assets/screenshots/page4_documentation.png) |

---

## 8. Installation & Execution Instructions (Windows PowerShell)

### Setup Virtual Environment
```powershell
git clone https://github.com/msulemandanish-beep/ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System.git
cd ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Launch Streamlit Web Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
# Opens locally at http://localhost:8501
```

### Standalone CLI Inference & Test Verification
```powershell
# Standalone single-curve inference using Proposed Residual SE-Attention CNN (no training / no TFRecords)
.\.venv\Scripts\python.exe src/inference.py --input experiments/sample_inference_input.npy

# Complete automated test suite (Assignment 3 + Assignment 4 + Week 3 UI/service tests)
.\.venv\Scripts\python.exe -m pytest -v
```

### Reproduce Earlier Data / Training / Evaluation Pipelines (Optional)
```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
.\.venv\Scripts\python.exe scripts/verify_dataset.py
.\.venv\Scripts\python.exe -m src.data_pipeline
.\.venv\Scripts\python.exe -m src.baselines.train_baselines --all --skip-existing
.\.venv\Scripts\python.exe -m src.metrics
.\.venv\Scripts\python.exe -m src.proposed_model --diagram-only
.\.venv\Scripts\python.exe -m src.train_proposed --skip-existing
.\.venv\Scripts\python.exe -m src.ablation_study --skip-existing
.\.venv\Scripts\python.exe -m src.evaluate_models
.\.venv\Scripts\python.exe -m src.explainability
```

---

## 9. CSV Input Format & Normalization Contract

[`services/input_validator.py`](services/input_validator.py) (`parse_csv_light_curve`) enforces strict scientific input hygiene before running inference:

- **Accepted Layouts:** Either **1 row × 201 numeric columns** (`single_row_1x201`) or **201 rows × 1 column** (`single_column_201x1`), UTF-8 CSV, with at most **one** optional pure-text header row.
- **AstroNet Normalization Requirement (No Silent Rescaling):** Curves must already be phase-folded `local_view` observations following AstroNet convention ($\text{median} \approx 0.0$, $\min \approx -1.0$, non-zero variance, finite numeric values only).
- **Explicit Rejections:** Empty files, non-CSV formats, wrong point counts (`Expected exactly 201...`), `NaN`/`Inf`/text tokens, ambiguous 2D matrices, and unscaled raw fluxes (`Input scale mismatch`) raise clear validation errors instead of being silently padded, truncated, or rescaled (arbitrary raw stellar flux cannot be folded/detrended validly without orbital period, transit epoch, and duration metadata).
- You can download a ready-to-use `sample_light_curve.csv` template directly from **Page 2 — Exoplanet Detection**.

---

## 10. Repository Structure & Documentation Links

```text
ExoDetect Project/
├── .streamlit/config.toml                # Light-mode academic Streamlit theme configuration
├── app.py                                # Multipage st.navigation entrypoint
├── pages/
│   ├── 1_Home.py                         # Overview, sample curve preview, KPI strip & CTAs
│   ├── 2_Exoplanet_Detection.py          # 5-model inference, CSV/sample upload & Live/Archived SHAP
│   ├── 3_Analytics_and_Benchmarks.py     # Test benchmarks, ROC/PR/CM, ablations, 5 failures & arch
│   └── 4_About_and_Documentation.py      # Methodology, dataset stats, limitations & references
├── components/                           # Shared UI modules (sidebar, metrics, charts, prediction, visuals)
├── services/                             # UI service layer (model_loader, input_validator, inference, results)
├── assets/
│   ├── shap_background_50.npy            # Pre-extracted 50-curve training-only DeepSHAP background
│   └── screenshots/                      # Verified browser screenshots (page1..page4 .png)
├── configs/config.yaml                   # Centralized config (Week 1 + Week 2 preserved)
├── data/                                 # Local raw/processed data (gitignored)
├── src/                                  # ML pipeline, baselines, Res-SE CNN, training, ablation, eval, SHAP, CLI
├── saved_models/                         # Frozen baselines, proposed checkpoint, 4 ablations & weights_manifest.json
├── experiments/                          # Benchmark CSV/JSON tables, histories, failure cases, plots & SHAP outputs
├── reports/
│   ├── viva_preparation_guide.md         # Week 3 oral defense & technical viva study guide
│   ├── lab4_report.{md,pdf}              # Lab Assignment 4 5-page technical report
│   ├── lab3_report.{md,pdf}              # Lab Assignment 3 baseline report
│   ├── lab4_architecture.md              # Architecture & BinaryFocalLoss spec (+ figures/lab4_architecture.png)
│   ├── lab4_shap_explainability.md       # Stage 6 DeepSHAP technical audit
│   ├── lab4_inference.md                 # Stage 7 ModelPredictor report
│   ├── gap_analysis.md                   # Week 1 weakness analysis
│   └── literature_review.md              # 2024–2026 peer-reviewed transit classification survey
├── scripts/                              # Dataset download & schema verification scripts
├── tests/                                # Automated pytest suites covering Week 1, Week 2 & Week 3
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 11. Limitations & Scientific Disclaimer

1. **Test-Set Provenance Disclosure:** Per Lab Assignment 3 Task 4, Week 1 baseline metrics ([`experiments/lab3_baselines_table.csv`](experiments/lab3_baselines_table.csv)) were evaluated on `test_idx`, and [`reports/gap_analysis.md`](reports/gap_analysis.md) informed high-level Week 2 architectural direction (`Residual SE-CNN + Focal Loss`). All Week 2 weight fitting, early stopping (`Epoch 3`), and Stage 4 ablations accessed strictly `train_idx` / `val_idx` with zero test gradients, zero test hyperparameter tuning, fixed `0.50` threshold, and zero post-hoc model replacement. Nonetheless, Stage 5 test results should **not** be treated as a completely untouched blind evaluation.
2. **Candidate Screening Scope Only:** Predictions classify `201`-bin `local_view` curves for candidate prioritization and never replace astrophysical follow-up (radial velocity, secondary-eclipse inspection, centroid vetting).
3. **Eclipsing Binary (`AFP`) Context Limit:** Without full-orbit `global_view` (`2,001` bins) or stellar metadata, eclipsing binary mimics whose secondary eclipse lies outside `[80–120]` bins can resemble U-shaped transits (`218` of `225` proposed FPs are `AFP`).
4. **SHAP Attribution Scope:** `DeepExplainer` explains local sensitivity relative to the `50`-curve training background (`E[f(X_bg)] = 0.338802`); positive/negative bin contributions do not prove physical transit causation.
5. **Hardware & Live SHAP Scope:** Executed on Windows CPU (AMD Ryzen 5 7430U). Live DeepSHAP takes `~1–2 s` per curve and is restricted strictly to the Proposed CNN (`LSTM`/`GRU`/`BiLSTM`/`1D CNN` excluded).
