# Baseline Gap Analysis Report (Lab Assignment 3)

**Project:** ExoDetect — Deep Learning-Based Exoplanet Candidate Detection  
**Evaluation Split:** Locked Group-Disjoint Held-Out Test Set (`N = 2,358`, `1,480` unique `kepid`s, `540 PC` / `1,818 Non-PC`, threshold `0.5`, `0` overlap with Train/Val)  
**Source Artifacts:** [experiments/lab3_baselines_table.csv](file:///E:/7th%20Semester/ANN%20%26%20Deep%20Learning/ExoDetect%20Project/experiments/lab3_baselines_table.csv), [saved_models/weights_manifest.json](file:///E:/7th%20Semester/ANN%20%26%20Deep%20Learning/ExoDetect%20Project/saved_models/weights_manifest.json)

---

## 1. Observed Validation & Held-Out Test Benchmark Summary

| Model | Params | Size (MB) | Best Val Epoch | Best Val Loss | Test Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | PC Prec | PC Recall | ROC-AUC | PR-AUC | Single Latency (ms) | Batch Throughput (samples/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1D CNN** | 12,609 | 0.1863 | 34 | 0.2212 | **0.9063** | **0.8551** | **0.9138** | **0.8780** | **0.9098** | **0.7335** | **0.9278** | **0.9666** | **0.8910** | 9.611 ± 1.337 | **18,714.8** |
| **BiLSTM** | 9,761 | 0.1549 | 12 | 0.3663 | 0.8159 | 0.7640 | 0.8494 | 0.7812 | 0.8285 | 0.5604 | 0.9111 | 0.9113 | 0.6715 | 21.877 ± 0.582 | 2,059.7 |
| **LSTM** | 4,897 | 0.0891 | 3 | 0.4177 | 0.7973 | 0.7524 | 0.8425 | 0.7645 | 0.8121 | 0.5330 | 0.9259 | 0.8833 | 0.5899 | **4.846 ± 0.771** | 3,365.2 |
| **GRU** | 3,905 | 0.0777 | 5 | 0.4257 | 0.7511 | 0.7194 | 0.8054 | 0.7193 | 0.7705 | 0.4771 | 0.9056 | 0.8121 | 0.4614 | 7.651 ± 0.985 | 2,637.5 |

### Confusion Matrix & False-Positive Subtype Breakdown (Held-Out Test Set)

| Model | TN | FP (Total) | FP from `AFP` | FP from `NTP` | FN (Missed `PC`) | TP |
|---|---:|---:|---:|---:|---:|---:|
| **1D CNN** | 1,636 | **182** | 176 (96.7%) | 6 (3.3%) | **39** (7.2%) | **501** |
| **BiLSTM** | 1,432 | 386 | 353 (91.5%) | 33 (8.5%) | 48 (8.9%) | 492 |
| **LSTM** | 1,380 | 438 | 409 (93.4%) | 29 (6.6%) | 40 (7.4%) | 500 |
| **GRU** | 1,282 | 536 | 515 (96.1%) | 21 (3.9%) | 51 (9.4%) | 489 |

---

## 2. Diagnosed Gaps & Failure Modes

### Gap 1 — Severe Precision Collapse on Recurrent Baselines (`GRU`, `LSTM`, `BiLSTM`)
Because training applied balanced class weights (`w_0 = 0.648`, `w_1 = 2.184`), none of the four models suffered minority-class recall collapse (`PC Recall = 90.56%–92.78%`). However, under class-weighted Binary Cross-Entropy on noisy 201-bin curves, all three recurrent architectures produced heavy false-positive over-triggering:
- **GRU** misclassified `536` out of `1,818` negatives as Planet Candidates (`PC Precision = 0.4771`, `PR-AUC = 0.4614`), performing worse than naive accuracy suggests (`0.7511` accuracy vs `0.7710` majority prevalence!). Relying on accuracy alone would conceal that GRU's precision-recall balance is poor (`Macro-F1 = 0.7193`).
- **LSTM** (`PC Precision = 0.5330`, `FP = 438`, `PR-AUC = 0.5899`) and **BiLSTM** (`PC Precision = 0.5604`, `FP = 386`, `PR-AUC = 0.6715`) improved ranking (`ROC-AUC = 0.8833` and `0.9113`) but still flagged over 21% of negative events as candidates.

### Gap 2 — Astrophysical False Positives (`AFP`) Dominate Even the Strongest Baseline (`1D CNN`)
While **1D CNN** leads every discrimination metric (`Macro-F1 = 0.8780`, `ROC-AUC = 0.9666`, `PR-AUC = 0.8910`), its `PC` precision (`0.7335`) remains notably lower than its `PC` recall (`0.9278`):
- Out of `182` false positives on the test set, **176 (`96.7%`) are `AFP`s** (Astrophysical False Positives such as eclipsing binaries) while only `6` (`3.3%`) are `NTP`s.
- **Root cause 1 (Loss Calibration):** Weighted BCE assigns uniform gradient weight to all negative samples, letting abundant easy `NTP` curves dominate early updates without focusing gradient capacity on hard `AFP` vs. `PC` transit-morphology boundaries.
- **Root cause 2 (Architectural Bottleneck):** The baseline 1D CNN contains only two sequential convolutional layers followed immediately by `GlobalAveragePooling1D`. Averaging uniformly across all 50 spatial positions dilutes subtle ingress/egress slope cues (steep V-shaped eclipsing binaries vs. flat-bottomed U-shaped planetary transits) and gives every feature channel equal weight regardless of transit relevance.
- Meanwhile, `39` true `PC`s (`7.2%` FN rate) were missed, likely representing shallower, lower-SNR, or noisy transits where a shallow 2-layer CNN lacked multi-scale feature depth.

### Gap 3 — Unidirectional Temporal Forgetting & Optimization Instability (`LSTM` / `GRU`)
In [training_history.png](file:///E:/7th%20Semester/ANN%20%26%20Deep%20Learning/ExoDetect%20Project/experiments/plots/training_history.png):
- **LSTM** achieved its lowest validation loss at **Epoch 3** (`0.4177`), then spiked sharply to `val_loss = 0.6634` (`train_loss = 0.6884`) at Epoch 5 before early stopping at Epoch 10.
- **GRU** peaked at **Epoch 5** (`val_loss = 0.4257`) and steadily degraded upward (`val_loss = 0.6893` at Epoch 11).
- Unidirectional RNNs process bins `0 -> 200` sequentially and retain only the final hidden state at bin `200`, forcing transit morphology observed around bins `90–110` to survive ~90–100 noisy out-of-transit steps.
- **BiLSTM** confirms this diagnosis: scanning both `0 -> 200` and `200 -> 0` delayed divergence to Epoch 12 (`val_loss = 0.3663`) and raised test `Macro-F1` (`0.7812` vs `0.7645`/`0.7193`) and `PR-AUC` (`0.6715`), though it still lagged `1D CNN` by `0.0968` Macro-F1 and `0.2195` PR-AUC.

### Gap 4 — Computational Cost & Inference Throughput Trade-Off
- **Batched Throughput:** `1D CNN` processes `18,714.8 samples/s` on CPU—**9.09× faster** than `BiLSTM` (`2,059.7 samples/s`), `7.10×` faster than `GRU` (`2,637.5/s`), and `5.56×` faster than `LSTM` (`3,365.2/s`)—because 1D convolutions parallelize across all 201 timesteps rather than unrolling sequentially.
- **Single-Sample Latency:** `LSTM` (`4.846 ms`) and `GRU` (`7.651 ms`) show lower single-sample call overhead than `1D CNN` (`9.611 ms`), whereas `BiLSTM` is **2.28× slower** (`21.877 ms/sample`) and took `240.28 s` to train just 19 epochs (vs `88.33 s` for 41 epochs of `1D CNN`).

---

## 3. Recommended Week 2 Architecture Strategy (Not Implemented in Week 1)

These empirical gaps directly justify the planned Week 2 **Residual SE-Attention 1D CNN** with **Focal Loss**:

1. **Convolutional Backbone Over Sequential RNNs:** Keep convolutional processing to retain parallel speed (`<10 ms` CPU single-sample latency, high throughput) and local translation-invariant dip extraction without 201-step recurrent forgetting.
2. **Residual Skip Connections (Structural Enhancement 1):** Enable deeper multi-scale convolutional feature extraction without gradient degradation, preserving fine ingress/egress shape distinctions between `PC` U-shaped transits and `AFP` V-shaped eclipses (consistent with Xie et al., 2025).
3. **Squeeze-and-Excitation (SE) Channel Attention (Structural Enhancement 2):** Replace uniform channel weighting before global pooling with adaptive channel recalibration, amplifying transit-specific filter responses and suppressing out-of-transit stellar noise (consistent with Xie et al., 2025; Hernàndez-Carnerero et al., 2025).
4. **Focal Loss (Training Enhancement):** Down-weight easy majority `NTP` negatives so optimization focuses directly on reducing the **`176` hard `AFP` false positives** and recovering the `39` missed `PC` candidates, directly targeting higher `PC Precision`, `Macro-F1`, and `PR-AUC`.
