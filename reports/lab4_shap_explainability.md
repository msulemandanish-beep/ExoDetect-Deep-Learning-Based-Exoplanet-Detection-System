# Lab 4 SHAP Explainability Report — Designated Proposed Model

**Model Explained:** `exodetect_res_se_cnn` (`saved_models/proposed/best_model.keras`, designated Stage 3 proposed model)  
**Source Module:** [`src/explainability.py`](../src/explainability.py)  
**Explainer & Version:** `shap.DeepExplainer` (`shap==0.51.0`, TensorFlow `2.22.0` / Keras `3.16.0`, NumPy `2.4.6`, Python `3.11.7`)  
**Output Scale:** Sigmoid probability `P(PC) ∈ [0, 1]` (`base_value = E[f(X_bg)] = 0.338802`)  
**Saved Data:** [`experiments/shap/shap_case_results.csv`](../experiments/shap/shap_case_results.csv), [`experiments/shap/shap_case_results.json`](../experiments/shap/shap_case_results.json), [`experiments/shap/shap_summary.json`](../experiments/shap/shap_summary.json)

---

## 1. Explainer Selection & Environment Compatibility

Both gradient-based Keras explainers were empirically benchmarked on the loaded `saved_models/proposed/best_model.keras` (`36,825` parameters, residual skips, SE attention `Multiply` blocks, `BatchNormalization`, `(batch, 201, 1)` input) using 50 background samples on CPU:

| Explainer | CPU Time (5 cases) | Repeatability Diff | Max Additivity Error `|(E[f] + Σ SHAP) − f(x)|` | Cross-Method Agreement | Selected |
|---|---:|---:|---:|---|---:|
| **`shap.DeepExplainer`** | `3.524 s` (`3.387 s` final run) | **`0.0`** (deterministic) | **`4.68 × 10⁻⁸`** (`6.88 × 10⁻⁸` on test cases) | Pearson `0.79–0.92` vs. GradientExplainer | **Yes** |
| **`shap.GradientExplainer`** (`nsamples=400`) | `1.735 s` | `0.0` (with fixed seed `42`) | `4.19 × 10⁻²` (Monte Carlo integration noise) | Reference comparison | No (higher variance) |

`shap.DeepExplainer` was selected because it propagates exact DeepLIFT rescale attributions across every residual, convolutional, and Squeeze-and-Excitation layer without Monte Carlo integration noise (`max_additivity_error = 6.88 × 10⁻⁸`), yields bit-exact repeatability (`0.0`), and executes on 5 cases in `3.39 s` on CPU.

*(Non-fatal runtime notices: `shap==0.51.0` emits a legacy TensorFlow `> 2.4.0` notice in `deep_tf.py` and a single-input list-wrapping `UserWarning` from Keras `functional.py`, neither of which affects forward values or additivity.)*

---

## 2. Training-Only Background Dataset Selection

To avoid any validation or test leakage into SHAP attribution baselines:
- **Source partition:** Strictly the locked training split (`train_idx`, `N = 11,021`); zero overlap with `val_idx` or `test_idx`.
- **Sampling scheme:** Deterministic stratified random sample (`seed = 42`) preserving training prevalence (`50` total: `11 PC` and `39 Non-PC`).
- **Expected baseline output (`E[f(X_bg)]`):** `0.338802`.
- All 50 exact `dataset_index` and `kepid` identifiers are archived in [`experiments/shap/shap_summary.json`](../experiments/shap/shap_summary.json).

---

## 3. Representative Test Cases & Quantitative SHAP Summaries

All five cases use distinct Kepler targets selected deterministically from Stage 5 held-out predictions (`threshold = 0.5`; `TP/TN/FP/FN` counts verified identical to Stage 5):

| Case | Role | Test Pos | Dataset Idx | `kepid` | Raw Disp. | Actual -> Pred | `P(PC)` | `Σ SHAP` | Additivity Err | Central `[80–120]` `|SHAP|` | Top `+` Bin (`SHAP`) | Top `−` Bin (`SHAP`) |
|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|---|
| **1** | **TP** | 1426 | 9886 | `8613535` | `PC` | `PC` -> `PC` | `0.830559` | `+0.491757` | `6.88e-08` | `37.53%` | `110` (`+0.0135`) | `113` (`-0.0039`) |
| **2** | **TN** | 1007 | 7123 | `7199037` | `NTP` | `Non-PC` -> `Non-PC` | `0.000000` | `-0.338802` | `3.96e-09` | `5.10%` | `166` (`+0.0060`) | `151` (`-0.0159`) |
| **3** | **FP** | 1986 | 13383 | `10485250` | `AFP` | `Non-PC` -> `PC` | `0.782667` | `+0.443865` | `6.76e-09` | `39.49%` | `90` (`+0.0123`) | `81` (`-0.0035`) |
| **4** | **FN** | 1573 | 10882 | `9153823` | `PC` | `PC` -> `Non-PC` | `0.031758` | `-0.307044` | `1.98e-09` | `13.37%` | `2` (`+0.0044`) | `125` (`-0.0082`) |
| **5** | **Near-0.5** | 1766 | 12040 | `9719636` | `AFP` | `Non-PC` -> `Non-PC` | `0.499872` | `+0.161071` | `4.69e-09` | **`63.42%`** | `100` (`+0.0109`) | `111` (`-0.0077`) |

*(Note: Because attributions are computed directly on the sigmoid probability output scale, positive SHAP values push `P(PC)` toward the `PC` class and negative SHAP values push `P(PC)` toward `Non-PC`, summing linearly from `0.338802` to each model output.)*

---

## 4. Behavioral Interpretation Across Cases

1. **Case 1 (True Positive, `KIC 8613535`):** The model assigns positive contributions (`positive_shap_sum = +0.4992`) concentrated on the central dip and ingress/egress transitions (`37.5%` inside bins `80–120`, peak at egress bin `110` `+0.0135` and ingress bins `90, 93` `+0.0126, +0.0108`), raising `P(PC)` to `0.8306`.
2. **Case 2 (True Negative, `KIC 7199037`, `NTP`):** Exhibits a large positive flux excursion reaching `~+10.5` across bins `120–200`. Correspondingly, **`87.5%` of total `|SHAP|`** lies in right-flank bins `121–200` (`negative_shap_sum = -0.3770`, strong negative peaks at bins `151, 135, 164`), suppressing `P(PC)` completely to `0.0000`.
3. **Case 3 (False Positive, `KIC 10485250`, `AFP` — Stage 5 Failure Case 1):** Shows a centered box-like dip (`-1.0`) whose SHAP distribution mirrors Case 1 (`39.5%` inside `[80–120]`, positive peaks at bins `90, 93, 115`). Without global full-orbit secondary-eclipse context, the network assigns `P(PC) = 0.7827` (`FP`).
4. **Case 4 (False Negative, `KIC 9153823`, `PC` — Stage 5 Failure Case 4):** Displays a steep monotonic linear baseline trend (`+1.9` at bin `0` down to `-1.0` near bin `100`). Rather than scoring the central dip strongly, **`86.6%` of `|SHAP|`** comes from flanking baseline slopes (`42.8%` in `[0–79]` and `43.9%` in `[121–200]`), yielding `Σ SHAP = -0.3070` (`P(PC) = 0.0318`).
5. **Case 5 (Near-Threshold `P(PC) = 0.499872`, `KIC 9719636`, `AFP`):** A sharp, quiet curve concentrates **`63.4%` of `|SHAP|`** tightly in `[80–120]` (`47.9%` in core `[90–110]`), with positive dip core bins (`100, 102, 94`) opposed by sharper negative wall/shoulder attributions at bins `111` (`-0.0077`), `110` (`-0.0031`), and `90` (`-0.0027`), balancing practically on the `0.5` boundary (`0.4999`).

### Visualizations
- Combined comparison: [`experiments/shap/plots/shap_cases_comparison.png`](../experiments/shap/plots/shap_cases_comparison.png)
- Summary phase concentration & heatmap: [`experiments/shap/plots/shap_summary_patterns.png`](../experiments/shap/plots/shap_summary_patterns.png)
- Individual case profiles: [`shap_case_1_TP_kepid_8613535.png`](../experiments/shap/plots/shap_case_1_TP_kepid_8613535.png), [`shap_case_2_TN_kepid_7199037.png`](../experiments/shap/plots/shap_case_2_TN_kepid_7199037.png), [`shap_case_3_FP_kepid_10485250.png`](../experiments/shap/plots/shap_case_3_FP_kepid_10485250.png), [`shap_case_4_FN_kepid_9153823.png`](../experiments/shap/plots/shap_case_4_FN_kepid_9153823.png), [`shap_case_5_NearThreshold_kepid_9719636.png`](../experiments/shap/plots/shap_case_5_NearThreshold_kepid_9719636.png)

---

## 5. Mandatory Scientific Limitations & Disclosure

- **Not causal proof:** SHAP quantifies feature-attribution sensitivity of the trained `exodetect_res_se_cnn` function; it **does not** establish physical astronomical causation.
- **Local scope:** Attributions are local to these five selected `201`-bin light curves and the specific 50-curve stratified training background (`seed = 42`, `E[f] = 0.338802`).
- **Not planetary confirmation:** High positive SHAP contributions over a central dip **do not** prove an object is a real planet without independent astrophysical validation (as illustrated directly by False Positive Case 3 `KIC 10485250`, disposition `AFP`).
- **Training & development-history disclosure:** The model was trained strictly on the locked `train`/`val` partitions (`11,021` / `2,358`). However, as documented in the Stage 5A provenance audit, Week 1 baseline test metrics (`lab3_baselines_table.csv`) informed the high-level Week 2 architectural direction (`Residual SE-Attention 1D CNN + Focal Loss`) via the required Lab Assignment 3 Gap Analysis (`reports/gap_analysis.md`). SHAP explainability **does not remove or resolve** that test-informed model-family design caveat.
