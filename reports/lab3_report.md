# ExoDetect: Literature-Backed Baseline Benchmarking for Kepler Exoplanet Candidate Detection

**Course:** AIC380 — Artificial Neural Networks & Deep Learning | **Lab Assignment No. 3 (`v1.0-lab3`)**  
**Institution:** COMSATS University Islamabad, Attock Campus — Department of Computer Science  
**Instructor:** Maryam Bibi | **Date:** December 2026

---

## 1. Problem Statement and Objectives

Automated space-based transit surveys generate tens of thousands of periodic Threshold Crossing Events (TCEs) whose manual astronomical vetting does not scale. **ExoDetect** formulates TCE screening as a supervised binary time-series classification task over phase-folded light curves from NASA's Kepler space telescope: distinguishing likely **Planet Candidates (`PC`, label `1`)** from **Non-Planet False Positives (`AFP` and `NTP`, label `0`)**. In strict accordance with astronomical validation practice, model probabilities $P(\text{PC} \mid \mathbf{x}) \in [0, 1]$ indicate likely candidates for follow-up analysis rather than confirmed planetary discoveries.

The Week 1 (Lab Assignment 3) objectives are:
1. Ground the modeling pipeline in verified 2024–2026 peer-reviewed deep learning literature.
2. Construct a modular, deterministic, leakage-free data pipeline with locked Train/Validation/Test splits (`seed=42`).
3. Implement, train, and serialize four baseline TensorFlow/Keras models (**1D CNN, LSTM, GRU, BiLSTM**) under identical experimental controls.
4. Benchmark all saved checkpoints on a locked held-out test set using multi-metric evaluation and diagnose structural bottlenecks for Week 2 (`v2.0-lab4`).

---

## 2. Literature Survey Summary (2024–2026)

Six verified peer-reviewed journal papers (2024–2026) anchor our baseline choices and planned extensions (full bibliographic analysis in [reports/literature_review.md](file:///E:/7th%20Semester/ANN%20%26%20Deep%20Learning/ExoDetect%20Project/reports/literature_review.md)):

| Study | Journal (Year) | Scope | Dataset & Method | Key Verified Finding | Mapping |
|---|---|---|---|---|---|
| **Hernàndez-Carnerero et al.** (`10.3847/1538-3881/add2f1`) | *Astron. J.* (2025) | Direct | Kepler DR24 & TESS; CNN + LSTM + Additive Attention | 1-unit LSTM collapses (`AUC=0.4988`); CNN+LSTM+Attn reaches `Acc=95.56%`, `Sens=91.26%`, `AUC=0.9852` | **LSTM, CNN** |
| **Xie et al.** (`10.1088/1674-4527/adf70e`) | *RAA* (2025) | Direct | Kepler & TESS; CNN + Channel Attention + Residual FC | Kepler `Acc=96.2%`, `F1=95.7%`; TESS `Acc=99.9%`, `F1=99.5%`; `0.3–0.6 hr` training | **1D CNN** (+ Week 2 SE/Residual) |
| **Waghumbare et al.** (`10.1007/s10686-026-10069-5`) | *Exp. Astron.* (2026) | Direct | Kepler DR24; Dual-view DenseNet + BiLSTM + Attention | Interpretable bidirectional transit vetting *(Crossref verified; full text paywalled)* | **BiLSTM** |
| **Miller et al.** (`10.1093/rasti/rzae015`) | *RASTI* (2024) | Supporting | Multi-survey phase-folded curves (incl. Kepler/TESS); GRU | GRU yielded lower empirical loss than LSTM on phase-folded periodicity checks | **GRU** |
| **Iglesias Álvarez et al.** (`10.3390/axioms13020083`) | *Axioms* (2024) | Supporting | Simulated + TESS phase-folded curves; 1D CNN | Period `MAE=0.015 d`, $(R_p/R_\star)^2$ `MAE=0.0003` with low compute | **1D CNN** |
| **Wang** (`10.1038/s41598-025-98935-8`) | *Sci. Rep.* (2025) | Supporting | Tabular Kepler KOI (`9,564 × 50`); CNN | `Acc=92.5%`, `AUC=0.91`, `5%` FP vs `40%` confirmed-planet miss rate | Imbalance caveat |

---

## 3. Dataset, Leakage Audit, and Preprocessing

We use Google Research's precomputed AstroNet TFRecord dataset derived from the **NASA Kepler Q1–Q17 DR24 TCE table** (`10` shards, `~138 MB` total). Each record stores a `201`-point phase-folded `local_view` centered on the transit event (`(batch_size, 201, 1)`, `float32`), disposition label `av_training_set`, and star identifier `kepid`.

- **Dataset Integrity Audit:** Across all `15,737` records (`9,865` unique Kepler stars), verification in [src/data_pipeline.py](file:///E:/7th%20Semester/ANN%20%26%20Deep%20Learning/ExoDetect%20Project/src/data_pipeline.py) confirmed `0` missing/unknown labels, `0` invalid sequence lengths, `0` NaN/Inf values, and `0` zero-variance curves. Class totals are `PC = 3,600` (`22.88%`), `AFP = 9,596` (`60.98%`), and `NTP = 2,541` (`16.15%`), yielding `3,600` positives (`1`) and `12,137` negatives (`0`).
- **Critical Target Leakage Discovery & Fix:** AstroNet's original `generate_input_records.py` shuffled individual TCE rows without grouping by target star `kepid`, resulting in **`849` shared stars between train/val, `851` between train/test, and `151` between val/test**. To eliminate star-level leakage, all `15,737` canonically sorted records were re-partitioned via `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` into locked **70% / 15% / 15%** splits:
  - **Train:** `11,021` samples (`6,905` stars, `2,523 PC`, `22.89%`)
  - **Validation:** `2,358` samples (`1,480` stars, `537 PC`, `22.77%`)
  - **Test:** `2,358` samples (`1,480` stars, `540 PC`, `22.90%`)
  - **Verified `kepid` overlap across all final pairs:** **`0`**.
- **Preprocessing Decision:** Empirical inspection confirmed AstroNet's TFRecords are already normalized per curve ($\text{median}=0.0$, $\min=-1.0$; train-only mean `-0.0334`, std `0.4277`). Adding a global scaler would distort zero-baseline alignment and compress signals due to rare positive flux spikes (up to `55.33`); thus no secondary `scaler.pkl` was fitted (`use_secondary_scaler: false`). Class imbalance was handled strictly on Train via balanced weights (`0: 0.648447`, `1: 2.184106`).

![Representative Kepler DR24 Local-View Light Curves](../experiments/plots/sample_light_curves.png)

---

## 4. Baseline Architectures and Experimental Setup

All four baselines share the `(201, 1)` input contract, single Sigmoid output, Binary Cross-Entropy loss, Adam optimizer (`lr = 0.001`, `clipnorm = 1.0`), batch size `32`, max `50` epochs, `EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)`, `ModelCheckpoint`, and deterministic `seed = 42` on CPU (AMD Ryzen 5 7430U, 7.41 GB RAM, TensorFlow `2.22.0`).

1. **1D CNN** (`src/baselines/cnn.py`, **12,609** params): `Conv1D(32, k=5, relu)` → `MaxPool(2)` → `Conv1D(64, k=5, relu)` → `MaxPool(2)` → `GlobalAvgPool1D` → `Dense(32, relu)` → `Dropout(0.3)` → `Dense(1, sigmoid)`.
2. **LSTM** (`src/baselines/lstm.py`, **4,897** params): `LSTM(32)` → `Dropout(0.3)` → `Dense(16, relu)` → `Dense(1, sigmoid)`.
3. **GRU** (`src/baselines/gru.py`, **3,905** params): `GRU(32)` → `Dropout(0.3)` → `Dense(16, relu)` → `Dense(1, sigmoid)`.
4. **BiLSTM** (`src/baselines/bilstm.py`, **9,761** params): `Bidirectional(LSTM(32))` → `Dropout(0.3)` → `Dense(16, relu)` → `Dense(1, sigmoid)`.

---

## 5. Experimental Results (Training, Validation, and Held-Out Test)

### 5.1 Training & Validation Convergence
- **1D CNN** converged smoothly over `41` epochs (**best epoch 34**: `val_loss = 0.2212`, `val_acc = 0.9050`, `val_macro_f1 = 0.8762`, `val_auc = 0.9672`, `88.33 s`).
- **BiLSTM** improved upon unidirectional RNNs across `19` epochs (**best epoch 12**: `val_loss = 0.3663`, `val_acc = 0.8130`, `val_macro_f1 = 0.7781`, `val_auc = 0.9167`, `240.28 s`).
- **LSTM** (**best epoch 3**: `val_loss = 0.4177`, `10` epochs, `103.00 s`) and **GRU** (**best epoch 5**: `val_loss = 0.4257`, `12` epochs, `136.60 s`) exhibited early validation plateaus followed by loss instability over the 201-step phase sequence.

### 5.2 Held-Out Test Set Benchmark (`N = 2,358`, Threshold = `0.5`)

| Model | Params | Size (MB) | Acc | Macro Prec | Weighted Prec | Macro Rec | Macro-F1 | Weighted-F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP | Single Latency (ms) | Batch Throughput (/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **1D CNN** | 12,609 | 0.1863 | **0.9063** | **0.8551** | **0.9210** | **0.9138** | **0.8780** | **0.9098** | **0.9666** | **0.8910** | 1636 / 182 / 39 / 501 | 9.611 | **18,714.8** |
| **BiLSTM** | 9,761 | 0.1549 | 0.8159 | 0.7640 | 0.8743 | 0.8494 | 0.7812 | 0.8285 | 0.9113 | 0.6715 | 1432 / 386 / 48 / 492 | 21.877 | 2,059.7 |
| **LSTM** | 4,897 | 0.0891 | 0.7973 | 0.7524 | 0.8713 | 0.8425 | 0.7645 | 0.8121 | 0.8833 | 0.5899 | 1380 / 438 / 40 / 500 | **4.846** | 3,365.2 |
| **GRU** | 3,905 | 0.0777 | 0.7511 | 0.7194 | 0.8507 | 0.8054 | 0.7193 | 0.7705 | 0.8121 | 0.4614 | 1282 / 536 / 51 / 489 | 7.651 | 2,637.5 |

All saved `.keras` weights in `saved_models/baselines/` were verified to reload identically (`0.0` max probability difference against training-restored weights). Supporting ROC, PR, confusion matrix, and training curves are saved under `experiments/plots/`.

![ROC Curves on Held-Out Test Set](../experiments/plots/roc_curves.png)

---

## 6. Comparative Discussion and Gap Analysis

1. **Spatial Convolution vs. Sequential Recurrence:** On 201-bin phase-folded curves, `1D CNN` outperforms all recurrent baselines by `+0.0968` to `+0.1587` Macro-F1 and `+0.2195` to `+0.4296` PR-AUC while achieving `18,714.8 samples/s` batched throughput (`9.09×` faster than `BiLSTM`). Unidirectional `LSTM` and `GRU` suffer temporal forgetting across ~90–100 out-of-transit bins following the central dip, while `BiLSTM` captures bidirectional ingress/egress symmetry at the cost of `21.877 ms/sample` CPU latency.
2. **Why Accuracy Alone Misleads:** GRU's `0.7511` accuracy appears moderate, yet its `PC` precision is only `0.4771` (`536` false positives vs `489` true positives, `PR-AUC = 0.4614`), failing to improve over the majority-class baseline (`77.10%` Non-PC). Multi-metric reporting exposes this false-positive burden clearly.
3. **Astrophysical False Positive (`AFP`) Bottleneck:** Class weights prevented minority recall collapse (`90.56%–92.78%` PC recall across all models), yet `176` of `1D CNN`'s `182` false positives (`96.7%`) are `AFP`s rather than `NTP`s (`6`). A shallow 2-layer CNN with uniform `GlobalAveragePooling1D` and standard weighted BCE struggles to separate V-shaped eclipsing binaries from U-shaped planetary transits and misses `39` shallow `PC`s (`7.2%`).

---

## 7. Limitations and Week 2 Direction

Week 1 baselines are constrained by (i) relying solely on the 201-bin `local_view` without global full-orbit secondary-eclipse context or auxiliary TCE metadata, (ii) shallow 2-block convolutional depth with uncalibrated weighted BCE, and (iii) CPU-only training/benchmarking hardware. Guided directly by the observed `AFP` false-positive gap and literature findings (Xie et al., 2025; Hernàndez-Carnerero et al., 2025), **Week 2 (`v2.0-lab4`)** will investigate a custom **Residual SE-Attention 1D CNN** trained with **Focal Loss** and controlled 4-variant ablation on this identical locked test split.
