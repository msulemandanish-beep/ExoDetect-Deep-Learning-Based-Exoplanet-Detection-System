# ExoDetect — Project Defense & Viva Preparation Guide

**Course:** AIC380 — Artificial Neural Networks & Deep Learning (Fall 2026)  
**Institution:** COMSATS University Islamabad, Attock Campus  
**Instructor:** Maryam Bibi  
**Scope:** End-to-End Academic Defense Reference (Week 1 Baselines, Week 2 Proposed Model & Explainability, Week 3 Streamlit Web Application)

> **Core Scientific Statement:** ExoDetect performs **automated candidate triage** ($P(\text{PC} \mid \mathbf{x}) \in [0, 1]$) on preprocessed NASA Kepler DR24 phase-folded light curves. A `Planet Candidate (PC)` prediction prioritizes targets for astrophysical follow-up and **does not** confirm an exoplanet.

---

## 1. Project Overview & Three-Week Evolution

ExoDetect screens periodic brightness dips (**Threshold Crossing Events / TCEs**) detected in NASA Kepler Q1–Q17 DR24 photometry to separate genuine transit candidates from eclipsing binaries and stellar/instrumental noise:

| Phase | Milestone | Key Deliverables |
|---|---|---|
| **Week 1 (`v1.0-lab3`)** | Data pipeline & baseline benchmarking | Literature survey (`2024–2026`), TFRecord audit, star-disjoint splitting, weighted-BCE **1D CNN, LSTM, GRU, BiLSTM** baselines, and Gap Analysis (`reports/gap_analysis.md`). |
| **Week 2 (`v2.0-lab4`)** | Custom deep architecture, ablations & interpretation | Custom **Residual SE-Attention 1D CNN** (`36,825` params), serialized `BinaryFocalLoss(gamma=2.0, alpha=0.75)`, leakage-free CPU training, 4-variant validation ablation, locked 6-model test evaluation, 5-case failure audit, training-only **DeepSHAP**, and standalone `ModelPredictor` CLI/API. |
| **Week 3 (`week3-terminal`)** | Interactive Streamlit demonstration system | Clean `services/` + `components/` + 4-page `pages/` architecture supporting live 5-model inference, CSV validation without silent rescaling, button-triggered Live DeepSHAP (Proposed CNN only), archived SHAP exploration, and full benchmark dashboards. |

---

## 2. Dataset & Class Mapping (`src/data_pipeline.py`)

- **Source:** NASA Kepler Q1–Q17 DR24 TCE Catalog formatted into Google Research **AstroNet** `local_view` TFRecord shards (`10` shards; Shallue & Vanderburg, 2018).
- **Input Representation:** Each sample is a phase-folded 1D brightness sequence around transit midpoint with shape **`(201, 1)`** (`float32`), centered so transit occurs near bins `80–120` (center index `100`).
- **Dataset Size & Hygiene:** `15,737` usable TCE records spanning `9,865` unique `kepid` host stars (`0` missing, wrong-length, `NaN`, `Inf`, or zero-variance rows rejected).
- **Binary Label Formulation:**
  - **Class `1` (`PC` — Planet Candidate):** `3,600` records (`22.88%`)
  - **Class `0` (`Non-PC` = `AFP` + `NTP`):** `9,596 AFP` (`60.98%`) + `2,541 NTP` (`16.15%`) = `12,137` records (`77.12%`)
  - **`AFP`** (Astrophysical False Positive): mostly eclipsing binaries mimicking transit dips.
  - **`NTP`** (Non-Transiting Phenomenon): stellar variability, instrumental glitches, or background artifacts.

---

## 3. Preprocessing & Leakage Prevention (High-Priority Viva Topic)

### Why Did We Replace AstroNet's Original Split?
- Multiple planets/TCEs often orbit the same host star (`kepid`).
- AstroNet's original random split shared **`849` stars** between train/val, **`851` stars** between train/test, and **`151` stars** between val/test.
- **Risk:** If curves from star `X` appear in both train and test sets, the model can memorize stellar noise/rotation harmonics instead of learning generalizable transit morphology (**target-star data leakage**).

### How ExoDetect Fixed It (`saved_models/preprocessors/split_indices.npz`)
- Sorted all `15,737` records deterministically by `(kepid, tce_plnt_num)`.
- Applied **`StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`** grouped strictly by `kepid`, combining folds into:
  - **Train (`train_idx`):** `11,021` samples (`70.03%`, `6,905` unique stars, `22.89% PC`)
  - **Validation (`val_idx`):** `2,358` samples (`14.98%`, `1,480` unique stars, `22.77% PC`)
  - **Test (`test_idx`, Locked):** `2,358` samples (`14.98%`, `1,480` unique stars, `22.90% PC`, `540 PC` / `1,446 AFP` / `372 NTP`)
- **Verified Overlap:** `0` shared `kepid` values between any two partitions.

### Why Is `use_secondary_scaler: false`?
- Every AstroNet `local_view` curve is already normalized **per curve** around out-of-transit baseline (`median = 0.0`) and normalized transit depth (`min = -1.0`).
- Applying an extra global `StandardScaler` or `MinMaxScaler` across curves would distort that physical transit-depth scale and destroy zero-baseline invariance.
- Therefore, `services/input_validator.py` and `src/inference.py` preserve input scale verbatim and **reject** unscaled raw fluxes instead of silently rescaling them.

---

## 4. Assignment 3 Baseline Models & Why CNN Outperformed RNNs

All four baselines were trained on CPU (`batch_size=32`, `Adam(lr=0.001, clipnorm=1.0)`, max `50` epochs, `EarlyStopping(patience=7)`, weighted BCE `{0: 0.648447, 1: 2.184106}`):

| Baseline | Params | Test Acc | Macro-F1 | PC Prec | PC Rec | ROC-AUC | PR-AUC | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1D CNN** | 12,609 | 0.9063 | 0.8780 | 0.7335 | 0.9278 | 0.9666 | 0.8910 | Strongest baseline; extracts local ingress/egress/bottom shapes directly. |
| **BiLSTM** | 9,761 | 0.8159 | 0.7812 | 0.5604 | 0.9111 | 0.9113 | 0.6715 | Bidirectional context improves on LSTM/GRU but trails 1D CNN. |
| **LSTM** | 4,897 | 0.7973 | 0.7645 | 0.5330 | 0.9259 | 0.8833 | 0.5899 | High false-positive rate (`438` FPs); compresses 201 steps into 32D state. |
| **GRU** | 3,905 | 0.7511 | 0.7193 | 0.4771 | 0.9056 | 0.8121 | 0.4614 | Weakest precision/PR-AUC (`536` FPs). |

- **Viva Explanation:** In a phase-folded local view, the diagnostic information is **spatially localized** (ingress/egress steepness, U-shaped vs V-shaped core `[80–120]`, and flanking flatness). Translation-invariant `Conv1D` filters capture those sharp morphological slopes cleanly, whereas sequential 32-unit RNNs struggle with gradient/state bottlenecking over 201 steps and run ~`5–10x` slower per batch on CPU.

---

## 5. Proposed Architecture & Binary Focal Loss (`src/proposed_model.py`)

### Structural Design (`exodetect_res_se_cnn`, `36,825` Parameters)
1. **Stem (`Conv1D(32, k=5) + BatchNorm + ReLU`):** Maps `(None, 201, 1) -> (None, 201, 32)`.
2. **Residual Block 1 (`32 ch, k=5`) + Identity Skip (`res1_add`):** Two `Conv1D+BN` layers summed with unmodified stem features to stabilize gradients and preserve coarse dip geometry.
3. **Squeeze-and-Excitation (SE) Block 1 (`r=4`):** `GlobalAveragePooling1D -> Dense(8, relu) -> Dense(32, sigmoid)` learns channel-wise attention weights multiplied across time steps.
4. **Downsampling:** `MaxPooling1D(2) -> (None, 100, 32)`.
5. **Residual Block 2 (`64 ch, k=3`) + Projection Skip (`1x1 Conv1D(64) + BN`):** Expands channel capacity from `32 -> 64` while matching shortcut dimensions without `Lambda` layers (guaranteeing clean Keras 3 serialization).
6. **SE Block 2 (`r=4`) + `MaxPooling1D(2)`:** Outputs `(None, 50, 64)`.
7. **Classification Head:** `GlobalAveragePooling1D -> Dense(32, relu) -> Dropout(0.3) -> Dense(1, sigmoid)`.

### Binary Focal Loss Configuration
$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log(p_t), \quad \gamma = 2.0,\ \alpha = 0.75$$
- **Why $\gamma = 2.0$?** Down-weights well-classified easy negatives (`NTP` spikes / flat curves) so gradient updates focus on hard boundary TCEs (`PC` vs U/V-borderline `AFP`).
- **Why $\alpha = 0.75$ and `class_weight = None`?** Positive `PC` prevalence is `22.89%` (negative rate `0.7711`), so `alpha = 0.75` handles positive-class emphasis directly without stacking old balanced `class_weight` multipliers.
- **Stage 3 Result:** Trained `10` epochs (`80.2 s` CPU, strictly on `train_idx`/`val_idx`), restoring **Epoch 3** (`val_loss = 0.023731`, `Val PC Recall = 0.9367`, `Val PR-AUC = 0.8837`).

---

## 6. Controlled Ablation Study & Honest Result Interpretation

Four single-factor variants were trained sequentially under identical seed (`42`), `Adam(lr=0.001, clipnorm=1.0)`, `batch_size=32`, and `class_weight=None` on `val_idx` (`N=2,358`):

| Variant | Res | SE | Loss | Best Ep | Val Loss | Val Macro-F1 | Val PC Prec | Val PC Rec | Val PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **A — Full Proposed** (`full_res_se_focal`) | Yes | Yes | Focal | 3 | 0.023731 | 0.8710 | 0.7135 | **0.9367** | 0.8837 |
| **B — Without SE** (`no_se_focal`) | Yes | No | Focal | 11 | **0.021732** | **0.8846** | 0.7598 | 0.9069 | **0.8955** |
| **C — Without Residual** (`no_residual_focal`) | No | Yes | Focal | 6 | 0.022126 | 0.8761 | 0.7329 | 0.9199 | 0.8812 |
| **D — BCE Loss** (`full_res_se_bce`) | Yes | Yes | BCE | 3 | 0.212133 | 0.8807 | **0.7754** | 0.8678 | 0.8812 |

### How to Defend This Result Honestly in Viva
- **Did SE improve overall F1/PR-AUC?** No — removing SE (`Variant B: no_se_focal`) kept training longer (`Epoch 11` vs `3`) and achieved stronger validation `Macro-F1` (`0.8846`) and test `Macro-F1` (`0.8854`) / `PR-AUC` (`0.8982`).
- **What did the Designated Proposed model (`Residual SE-CNN`) achieve?** It achieved the **highest held-out `PC Recall` (`0.9500`, catching `513/540` test planets — only `27` missed PCs vs `39` for CNN and `47` for No-SE)**, making it aggressive for recall-critical first-pass screening while incurring more `AFP` false alarms (`225` FP: `218 AFP` + `7 NTP`) at fixed threshold `0.50`.
- **Why Focal Loss vs Unweighted BCE?** Replacing Focal Loss with BCE (`Variant D`) dropped `PC Recall` by `6.89` percentage points on validation (`0.9367 -> 0.8678`) and reduced `ROC-AUC` and `PR-AUC`.
- **Methodological Integrity:** We preserved the Stage 3 checkpoint as our designated model and reported `Supplementary: No SE` separately rather than silently swapping checkpoints after observing test scores.

---

## 7. Evaluation Metrics & Test-Set Provenance Disclosure

- **Why PR-AUC and Macro-F1 Matter More Than Raw Accuracy:** Because `77.12%` of records are `Non-PC`, predicting all negatives yields `77.10%` accuracy on test (`test_idx` positive rate `22.90%`). `PR-AUC` evaluates precision-recall tradeoffs specifically on the minority `PC` class (`+1` positive), and `Macro-F1` weights minority `PC` and majority `Non-PC` equally.
- **Latency vs Throughput Reporting:**
  - Single-sample forward pass latency (`Proposed CNN`): **`36.051 ms/sample`** (live Streamlit cold/single rerun typically `~95–171 ms` including UI overhead; standalone CLI `69.252 ms`).
  - Batched throughput: **`6,780.4 samples/sec`**. Always keep single-sample interactive latency distinct from batched throughput.
- **Mandatory Test-Set Provenance Disclosure:** Week 1 baseline metrics (`experiments/lab3_baselines_table.csv`) were evaluated on `test_idx` per Lab 3 requirements, and [`reports/gap_analysis.md`](reports/gap_analysis.md) guided Week 2's high-level architecture selection (`Residual SE-CNN + Focal Loss`). All Week 2 weight training, stopping decisions, and ablations touched only `train_idx` and `val_idx`, and Stage 5 evaluated frozen checkpoints once at `threshold = 0.50` without test tuning; however, Stage 5 cannot be described as an untouched blind test because Week 1 test metrics influenced initial Week 2 motivation.

---

## 8. SHAP Explainability (`src/explainability.py`)

- **Explainer Selection:** **`shap.DeepExplainer`** (`shap==0.51.0`) was selected over `GradientExplainer(nsamples=400)` because:
  1. Max additivity error $\max |f(\mathbf{x}) - (\mathbb{E}[f(X_{\text{bg}})] + \sum \phi_i)| = \mathbf{6.88 \times 10^{-8}}$ (vs. `4.19e-02` for `GradientExplainer`).
  2. Exact deterministic repeatability (`0.0` run-to-run difference).
  3. Fast CPU runtime (`3.387 s` for 5 test cases; `~1.0–1.9 s` live in Streamlit).
- **Training-Only Background:** `50` stratified curves strictly from `train_idx` (`seed=42`, archived in `assets/shap_background_50.npy`), yielding `E[f(X_bg)] = 0.338802`. Validation and test curves are **never** included in background data.
- **Interpretation:** Positive SHAP values push output probability *above* `0.3388` toward `PC`; negative values push *below* toward `Non-PC`. SHAP describes local sensitivity of the trained network relative to the background—it **does not prove physical exoplanet causation**.
- **Scope Restriction:** Live DeepSHAP in Page 2 is optional (explicit button trigger, never auto-run) and disabled for `LSTM`, `GRU`, `BiLSTM`, and Week 1 `1D CNN` so users do not wait unnecessarily on CPU or rely on unsupported recurrent attributions.

---

## 9. Streamlit Application Architecture & Runtime Workflow

1. **Startup (`app.py`):** Applies clean light-mode academic CSS (`.streamlit/config.toml` + `components/sidebar.py`) and registers the 4 pages cleanly via `st.navigation`.
2. **Checkpoint Caching (`services/model_loader.py`):** Discovers all 5 selectable checkpoints (`proposed`, `cnn`, `lstm`, `gru`, `bilstm`) from `saved_models/weights_manifest.json` without silent fallback if missing, and caches loaded `ModelPredictor` / Keras instances with `@st.cache_resource`.
3. **Strict Input Hygiene (`services/input_validator.py`):** Accepts either archived sample `.npy` or unambiguous UTF-8 CSV (`1x201` row or `201x1` column, optional header); validates finite length `201` and AstroNet scale (`median ~ 0`, `min ~ -1`); rejects invalid shapes/scales cleanly.
4. **State-Safe Inference (`pages/2_Exoplanet_Detection.py`):** Keys cached prediction results by `f"{model_key}:{curve_sha256_prefix}"` so switching models or inputs never leaves stale predictions from an earlier model on screen.
5. **Scientific Transparency (`pages/3` & `pages/4`):** Reads directly from verified Week 1–2 experiment files (`experiments/*.csv`, `saved_models/weights_manifest.json`, `reports/figures/lab4_architecture.png`), displaying the `Supplementary: No SE` row separately from baselines/proposed and prominently surfacing the Provenance Disclosure and Screening Disclaimer.

---

## 10. Quick Mock Viva Q&A Bank

1. **Q: Why did you regroup AstroNet's split by `kepid`?**  
   *A:* AstroNet's default split shared `849` stars train/val and `851` train/test. Regrouping by `kepid` with `StratifiedGroupKFold` reduced cross-split star overlap to zero while keeping positive PC class balance near `22.9%` across `11,021 / 2,358 / 2,358`.
2. **Q: Why didn't you apply `StandardScaler` on the light curves?**  
   *A:* AstroNet `local_view` curves are already per-curve normalized (`median = 0.0`, `min = -1.0`). A global scaler across samples would distort transit depth and break baseline invariance.
3. **Q: Why did Week 2 use `BinaryFocalLoss(gamma=2.0, alpha=0.75)` with `class_weight=None`?**  
   *A:* `gamma=2.0` focuses optimization on hard boundary transits vs mimics by down-weighting easy negatives, while `alpha=0.75` already reflects the `77.11%` negative rate, so keeping Week 1 `class_weight` would over-weight the loss.
4. **Q: Your Proposed `Residual SE CNN` has lower Macro-F1 (`0.8648`) than `No SE` (`0.8854`) and Week 1 `1D CNN` (`0.8780`). Why?**  
   *A:* `Residual SE CNN` stopped early at Epoch 3 and maximized **`PC Recall` (`0.9500` — fewest missed candidates: `27` FNs)**, whereas removing SE allowed deeper training through Epoch 11 with higher precision (`225` vs `157` FPs). Reporting both transparently demonstrates empirical ablation rigor.
5. **Q: Why is DeepSHAP disabled for `LSTM`, `GRU`, and `BiLSTM` in the web app?**  
   *A:* Recurrent unrolled graph ops in Keras/TF cause compatibility/stability and CPU latency issues with `shap.DeepExplainer`; live DeepSHAP is scoped strictly to the verified `exodetect_res_se_cnn` model and computed only on button click (~`1–2 s` CPU).
6. **Q: Can ExoDetect confirm an exoplanet from a user-uploaded CSV?**  
   *A:* No. It only assigns a candidate screening probability `P(PC | x)` assuming the CSV already matches AstroNet's `201`-point phase-folded `local_view` normalization.
