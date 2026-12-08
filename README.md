# ExoDetect — Deep Learning-Based Exoplanet Candidate Detection Using Kepler Light Curves

**Course:** AIC380 — Artificial Neural Networks & Deep Learning (COMSATS University Islamabad, Attock Campus)  
**Instructor:** Maryam Bibi  
**Release:** `v1.0-lab3` (Week 1 — Lab Assignment 3 Complete)

> **Scientific Terminology Note:** ExoDetect classifies phase-folded Kepler Threshold Crossing Events (TCEs) as likely **Planet Candidates (`PC`)** versus **Non-Planet / False Positives (`AFP` / `NTP`)**. Model outputs represent candidate likelihood scores ($P(\text{PC} \mid \mathbf{x}) \in [0, 1]$) for candidate triage and **do not** independently confirm an astronomical discovery.

---

## 1. Problem Statement & Objectives

Space-based transit missions such as NASA's Kepler telescope produce tens of thousands of periodic brightness dip events (TCEs) requiring automated screening to separate genuine planetary transit signatures from eclipsing binaries (`AFP`) and stellar/instrumental artifacts (`NTP`).

Week 1 (`v1.0-lab3`) delivers:
1. A verified **2024–2026 peer-reviewed literature review** ([`reports/literature_review.md`](reports/literature_review.md)).
2. A **deterministic, leakage-free Kepler data pipeline** enforcing zero target-star (`kepid`) overlap across Train, Validation, and Test splits ([`src/data_pipeline.py`](src/data_pipeline.py)).
3. Four trained, serialized TensorFlow/Keras baseline models (**1D CNN, LSTM, GRU, BiLSTM**) with tracked metadata in [`saved_models/weights_manifest.json`](saved_models/weights_manifest.json).
4. Shared **multi-metric benchmarking, latency profiling, and gap analysis** on the locked held-out test set ([`src/metrics.py`](src/metrics.py), [`reports/gap_analysis.md`](reports/gap_analysis.md), [`reports/lab3_report.md`](reports/lab3_report.md)).

---

## 2. Dataset Source, Statistics & Preprocessing

- **Source:** [NASA Kepler DR24 TCE Catalog](https://exoplanetarchive.ipac.caltech.edu/) precomputed into TFRecord shards by Google Research's [AstroNet](https://github.com/google-research/exoplanet-ml/blob/master/exoplanet-ml/astronet/README.md) (`local_view`: 201-bin phase-folded flux window centered on the transit midpoint, tensor shape `(batch_size, 201, 1)` `float32`).
- **Dataset Citation:** Shallue, C. J., & Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90*. The Astronomical Journal, 155(2), 94.
- **Verified Counts:** `15,737` usable TCEs across `9,865` unique `kepid` stars (`0` dropped/missing/NaN/Inf/zero-variance records):
  - `PC` (Label `1`): `3,600` (`22.88%`)
  - `AFP` (Label `0`): `9,596` (`60.98%`)
  - `NTP` (Label `0`): `2,541` (`16.15%`) -> Total Negative (`0`): `12,137` (`77.12%`)
- **Target Leakage Audit & Resolution:** AstroNet's original `train` (`12,589`), `val` (`1,574`), and `test` (`1,574`) partitions shuffled TCE rows without grouping by star `kepid`, leaking `849` stars across train/val, `851` across train/test, and `151` across val/test. All `15,737` records were canonically ordered by `(kepid, tce_plnt_num)` and re-split with `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`:
  - **Train:** `11,021` samples (`70.03%`, `6,905` stars, `2,523 PC` / `22.89%`)
  - **Validation:** `2,358` samples (`14.98%`, `1,480` stars, `537 PC` / `22.77%`)
  - **Test (Locked):** `2,358` samples (`14.98%`, `1,480` stars, `540 PC` / `22.90%`)
  - **Final `kepid` overlap across all pairs:** `0`
- **Preprocessing:** Each AstroNet `local_view` is already normalized per curve ($\text{median}=0.0$, $\min=-1.0$; train-only mean `-0.0334`, std `0.4277`), so no redundant global scaler (`scaler.pkl`) is required (`use_secondary_scaler: false`). Class imbalance uses training-only balanced weights (`0: 0.648447`, `1: 2.184106`).

![Representative Local-View Light Curves](experiments/plots/sample_light_curves.png)

---

## 3. Baseline Architectures & Training Configuration

All four models share input `(201, 1)`, single Sigmoid output, Binary Cross-Entropy loss, Adam (`lr=0.001`, `clipnorm=1.0`), batch size `32`, max `50` epochs, `EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)`, `ModelCheckpoint`, and `seed=42` (executed on CPU: AMD Ryzen 5 7430U, Python 3.11.7, TensorFlow `2.22.0`).

| Baseline | Module | Key Layers | Parameters | Checkpoint Size |
|---|---|---|---:|---:|
| **1D CNN** | [`src/baselines/cnn.py`](src/baselines/cnn.py) | `Conv1D(32,5)` → `MaxPool(2)` → `Conv1D(64,5)` → `MaxPool(2)` → `GlobalAvgPool1D` → `Dense(32)` → `Dropout(0.3)` → `Sigmoid` | 12,609 | 190.81 KB |
| **LSTM** | [`src/baselines/lstm.py`](src/baselines/lstm.py) | `LSTM(32)` → `Dropout(0.3)` → `Dense(16)` → `Sigmoid` | 4,897 | 91.23 KB |
| **GRU** | [`src/baselines/gru.py`](src/baselines/gru.py) | `GRU(32)` → `Dropout(0.3)` → `Dense(16)` → `Sigmoid` | 3,905 | 79.59 KB |
| **BiLSTM** | [`src/baselines/bilstm.py`](src/baselines/bilstm.py) | `Bidirectional(LSTM(32))` → `Dropout(0.3)` → `Dense(16)` → `Sigmoid` | 9,761 | 158.65 KB |

---

## 4. Actual Benchmark Results

### Validation Results (Stage 4 Checkpoints)

| Model | Epochs Run | Best Epoch | Best Train Loss | Best Val Loss | Val Accuracy | Val Macro-F1 | Val ROC-AUC | Val PR-AUC | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1D CNN** | 41 | 34 | 0.2530 | **0.2212** | **0.9050** | **0.8762** | **0.9672** | **0.8906** | **88.33** |
| **BiLSTM** | 19 | 12 | 0.3852 | 0.3663 | 0.8130 | 0.7781 | 0.9167 | 0.6887 | 240.28 |
| **LSTM** | 10 | 3 | 0.4784 | 0.4177 | 0.7994 | 0.7665 | 0.8929 | 0.6202 | 103.00 |
| **GRU** | 12 | 5 | 0.4676 | 0.4257 | 0.7621 | 0.7282 | 0.8321 | 0.4882 | 136.60 |

### Held-Out Test Set Results (`N = 2,358`, Threshold = `0.5`)

| Model | Accuracy | Macro Prec | Weighted Prec | Macro Rec | Macro-F1 | Weighted-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC | TN / FP / FN / TP | Single Latency (ms) | Batch Throughput (/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **1D CNN** | **0.9063** | **0.8551** | **0.9210** | **0.9138** | **0.8780** | **0.9098** | **0.7335** | **0.9278** | **0.9666** | **0.8910** | 1636 / 182 / 39 / 501 | 9.611 ± 1.337 | **18,714.8** |
| **BiLSTM** | 0.8159 | 0.7640 | 0.8743 | 0.8494 | 0.7812 | 0.8285 | 0.5604 | 0.9111 | 0.9113 | 0.6715 | 1432 / 386 / 48 / 492 | 21.877 ± 0.582 | 2,059.7 |
| **LSTM** | 0.7973 | 0.7524 | 0.8713 | 0.8425 | 0.7645 | 0.8121 | 0.5330 | 0.9259 | 0.8833 | 0.5899 | 1380 / 438 / 40 / 500 | **4.846 ± 0.771** | 3,365.2 |
| **GRU** | 0.7511 | 0.7194 | 0.8507 | 0.8054 | 0.7193 | 0.7705 | 0.4771 | 0.9056 | 0.8121 | 0.4614 | 1282 / 536 / 51 / 489 | 7.651 ± 0.985 | 2,637.5 |

| Training & Validation Loss Curves | Held-Out Test Macro-F1 Comparison |
|---|---|
| ![Training History](experiments/plots/training_history.png) | ![Macro-F1 Comparison](experiments/plots/macro_f1_comparison.png) |

| ROC Curves | Precision-Recall Curves |
|---|---|
| ![ROC Curves](experiments/plots/roc_curves.png) | ![Precision-Recall Curves](experiments/plots/precision_recall_curves.png) |

---

## 5. Setup & Execution Instructions (Windows PowerShell)

### Environment Setup

```powershell
git clone https://github.com/msulemandanish-beep/ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System.git
cd ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Dataset Download, Verification & Leakage-Free Pipeline

```powershell
python scripts/download_dataset.py
python scripts/verify_dataset.py
python -m src.data_pipeline
```

### Baseline Model Training

```powershell
# Train an individual baseline (cnn | lstm | gru | bilstm)
python -m src.baselines.train_baselines --model cnn

# Train all four baselines (or use --skip-existing to resume)
python -m src.baselines.train_baselines --all
```

### Evaluation & Automated Tests

```powershell
python -m src.metrics
pytest -v
```

---

## 6. Repository Structure

```text
ExoDetect/
├── configs/config.yaml                   # Centralized seed, splits, hyperparameters & paths
├── data/                                 # Local raw TFRecords & processed cache (gitignored)
├── src/
│   ├── __init__.py                       # Config loader, path resolver & deterministic seeding
│   ├── data_pipeline.py                  # TFRecord validation, group-aware split & manifest
│   ├── metrics.py                        # Multi-metric test evaluator, latency & plot export
│   └── baselines/
│       ├── __init__.py                   # Model registry, parameter counting & reload helper
│       ├── cnn.py                        # Baseline 1: 1D CNN
│       ├── lstm.py                       # Baseline 2: LSTM
│       ├── gru.py                        # Baseline 3: GRU
│       ├── bilstm.py                     # Baseline 4: BiLSTM
│       └── train_baselines.py            # Reproducible training & weights_manifest updater
├── saved_models/
│   ├── preprocessors/                    # class_map.json, split_indices.npz, data_manifest.json
│   ├── baselines/                        # *_best.keras checkpoints & *_history.json logs
│   └── weights_manifest.json             # Real parameter counts, sizes & validation metrics
├── experiments/
│   ├── lab3_baselines_table.csv          # Locked held-out test comparison table
│   └── plots/                            # Light curves, histories, ROC/PR, CMs & latency plots
├── reports/
│   ├── literature_review.md              # 2024–2026 verified journal survey & problem spec
│   ├── gap_analysis.md                   # Failure mode & AFP false-positive diagnosis
│   └── lab3_report.md                    # Lab Assignment 3 technical report
├── scripts/
│   ├── download_dataset.py               # Resumable Drive TFRecord downloader
│   └── verify_dataset.py                 # TFRecord schema & kepid overlap auditor
├── tests/                                # Automated unit & fixture integration tests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 7. Known Limitations

- **Local-View Only:** Week 1 uses only the 201-bin `local_view` without the 2001-bin `global_view` or auxiliary orbital parameters, making deep V-shaped eclipsing binaries (`AFP`) harder to reject (`176` of `1D CNN`'s `182` test false positives are `AFP`s).
- **Weighted BCE Boundary Calibration:** Class weights prevent minority recall collapse (`90.56%–92.78%` PC recall) but increase false-positive rates across recurrent models (`PC` precision `0.4771–0.5604`).
- **CPU Execution:** Native Windows TensorFlow `2.22.0` runs on CPU only; Google Colab GPU can be used for larger runs.

---

## 8. Roadmap (Planned — Not Yet Implemented)

- **Week 2 (`v2.0-lab4`, Planned):** Custom **Residual SE-Attention 1D CNN** (`src/proposed_model.py`, `src/train_proposed.py`), **Focal Loss**, 4-variant controlled ablation study (`src/ablation_study.py`), unified comparison on the identical locked test set, 5-case error analysis, and decoupled SHAP-enabled `src/inference.py`.
- **Week 3 (`v3.0-terminal`, Planned):** Multi-page **Streamlit** web application (`app/`) importing `src/inference.py` for live CSV curve inference, Baseline vs. Proposed model switching, latency/confidence warnings, SHAP overlays, and interactive benchmark/ablation dashboards.
