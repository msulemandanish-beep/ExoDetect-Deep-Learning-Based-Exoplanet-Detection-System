"""Page 4 — Academic documentation, methodology, architecture, limitations & references."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.sidebar import apply_exodetect_theme, render_page_header, render_sidebar
from components.visualizations import render_saved_figure
from services.results_service import (
    list_available_visualizations,
    load_ablation_results,
    load_dataset_statistics,
    load_shap_archive,
    load_test_results,
    load_weights_manifest,
)


def main() -> None:
    apply_exodetect_theme()
    render_sidebar()

    render_page_header(
        title="About & Documentation",
        subtitle="Academic Reference, Dataset Partitioning, Methodology, Architecture, Limitations & Citations",
    )

    ds = load_dataset_statistics()
    manifest = load_weights_manifest()
    test_df = load_test_results()
    ablation_df = load_ablation_results()
    shap_arch = load_shap_archive()
    vis = list_available_visualizations()

    audit = ds.get("audit", {})
    raw_counts = audit.get("raw_label_counts", {})
    splits = ds.get("splits", {})
    overlap = ds.get("split_strategy", {}).get("verified_kepid_overlap", {})

    # 1. Project Introduction
    st.subheader("1. Project Introduction")
    st.write(
        "**ExoDetect** is an academic deep-learning screening system developed for AIC380 (Artificial "
        "Neural Networks & Deep Learning, Fall 2026) at COMSATS University Islamabad, Attock Campus. "
        "Large transit missions such as NASA's Kepler telescope generate thousands of periodic "
        "Threshold Crossing Events (TCEs) that require automated candidate prioritization so astronomers "
        "can focus follow-up observations on likely planetary transits rather than stellar eclipsing binaries "
        "or instrumental noise. Phase-folded local light curves isolate the exact transit window around zero "
        "phase, allowing neural sequence and convolutional models to examine ingress slope, bottom flatness, "
        "and flanking flux stability consistently across stars."
    )

    # 2. Dataset & Leakage-Free Splits
    st.subheader("2. Dataset & Group-Disjoint Splitting")
    st.markdown(
        f"- **Dataset Source:** {ds.get('dataset_name', 'NASA Kepler DR24 / AstroNet')}\n"
        f"- **Usable Records:** `{int(audit.get('total_usable_records', 0)):,}` TCEs across "
        f"`{int(audit.get('unique_kepids_total', 0)):,}` unique `kepid` stars (`0` NaN/Inf/zero-variance drops)\n"
        f"- **Input Representation:** `(batch_size, 201, 1)` `float32` — `201`-bin phase-folded `local_view`, "
        "already normalized per curve in AstroNet (`median = 0.0`, `min = -1.0`; `use_secondary_scaler: false`)\n"
        f"- **Binary Label Mapping:** Class `1` = `PC` (`{int(raw_counts.get('PC', 0)):,}`, `22.88%`) vs. "
        f"Class `0` = `AFP` (`{int(raw_counts.get('AFP', 0)):,}`) + `NTP` (`{int(raw_counts.get('NTP', 0)):,}`) "
        f"(`{int(audit.get('binary_label_counts', {}).get('0_NonPC', 0)):,}`, `77.12%`)\n"
        f"- **Leakage Resolution (`seed = {ds.get('random_seed', 42)}`):** Re-split via "
        "`StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` grouped by `kepid`, resolving "
        "original AstroNet cross-split star leakage (`849` train/val, `851` train/test, `151` val/test)."
    )

    split_rows = []
    for key, label in (("train", "Train (train_idx)"), ("val", "Validation (val_idx)"), ("test", "Test (test_idx, Locked)")):
        sp = splits.get(key, {})
        split_rows.append(
            {
                "Partition": label,
                "Samples": int(sp.get("count", 0)),
                "Unique Kepler IDs": int(sp.get("unique_kepids", 0)),
                "Positive PC": int(sp.get("positive_pc", 0)),
                "Negative Non-PC": int(sp.get("negative_non_pc", 0)),
                "Positive Rate": f"{float(sp.get('positive_rate', 0.0)):.2%}",
            }
        )
    st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)
    st.caption(
        f"Verified cross-partition kepid overlap: train/val={overlap.get('train_val', 0)}, "
        f"train/test={overlap.get('train_test', 0)}, val/test={overlap.get('val_test', 0)}."
    )

    # 3. Complete 11-Step Methodology
    st.subheader("3. Complete Project Methodology")
    steps = [
        "Dataset collection from NASA Kepler DR24 / Google AstroNet TFRecord shards.",
        "Data verification auditing missing features, length mismatches, non-finite values, and zero-variance curves.",
        "Preprocessing preserving AstroNet's per-curve normalization (median=0.0, min=-1.0; no distorting secondary scaler).",
        "Leakage-free group-stratified splitting by Kepler ID (`kepid`) with seed 42.",
        "Baseline model development (1D CNN, LSTM, GRU, BiLSTM) using weighted Binary Cross-Entropy.",
        "Proposed custom architecture design combining Residual skips, Squeeze-and-Excitation (SE) attention, and Binary Focal Loss.",
        "Leakage-free proposed model training strictly on train and validation partitions (`EarlyStopping` on `val_loss`).",
        "Controlled single-factor ablation experiments isolating SE attention, residual connections, and Binary Focal Loss.",
        "Unified held-out test evaluation on locked unseen stars using threshold 0.5.",
        "SHAP explainability using training-only background (`DeepExplainer`) and five-case error analysis.",
        "Standalone inference decoupling (`src/inference.py` and Week 3 Streamlit UI) requiring zero retraining.",
    ]
    st.markdown("\n".join(f"{i}. {text}" for i, text in enumerate(steps, start=1)))

    # 4. Assignment 3 Summary
    st.subheader("4. Assignment 3 (Week 1 — Release `v1.0-lab3`): Baselines")
    st.write(
        "Four sequence and convolutional baselines were trained on CPU (`batch_size=32`, `Adam lr=0.001`, "
        "`clipnorm=1.0`, balanced `class_weight`, `EarlyStopping patience=7`). Baseline artifacts remain frozen."
    )
    baseline_rows = []
    for b_key, b_meta in manifest.get("baselines", {}).items():
        te = b_meta.get("test_evaluation", {})
        baseline_rows.append(
            {
                "Baseline": b_meta.get("model_name", b_key),
                "Parameters": int(b_meta.get("total_params", 0)),
                "Best Val Epoch": int(b_meta.get("best_val_epoch", 0)),
                "Test Accuracy": round(float(te.get("accuracy", 0.0)), 4),
                "Test Macro-F1": round(float(te.get("macro_f1", 0.0)), 4),
                "Test ROC-AUC": round(float(te.get("roc_auc", 0.0)), 4),
                "Test PR-AUC": round(float(te.get("pr_auc", 0.0)), 4),
            }
        )
    st.dataframe(pd.DataFrame(baseline_rows), width="stretch", hide_index=True)

    # 5. Assignment 4 Summary
    st.subheader("5. Assignment 4 (Week 2 — Release `v2.0-lab4`): Proposed Model, Ablations & SHAP")
    prop_meta = manifest.get("proposed", {})
    prop_test = prop_meta.get("test_evaluation", {})
    supp_rows = test_df[test_df["model_key"] == "no_se_focal"]
    supp_f1 = float(supp_rows.iloc[0]["macro_f1"]) if len(supp_rows) else None
    supp_pr = float(supp_rows.iloc[0]["pr_auc"]) if len(supp_rows) else None

    st.markdown(
        f"- **Proposed Architecture:** `exodetect_res_se_cnn` (`{int(prop_meta.get('total_params', 0)):,}` total params: "
        f"`{int(prop_meta.get('trainable_params', 0)):,}` trainable + `{int(prop_meta.get('non_trainable_params', 0)):,}` "
        "non-trainable BatchNorm stats), built from pure built-in Keras layers for reliable `.keras` serialization.\n"
        "- **Binary Focal Loss:** Custom serialized `BinaryFocalLoss(gamma=2.0, alpha=0.75)`. The positive-class "
        "focal-loss weight (`alpha = 0.75`) was selected near the training negative-class prevalence (`0.7711`); "
        "Stage 3 therefore disabled the previous balanced class weights (`use_class_weights: false`) to avoid applying additional weighting.\n"
        f"- **Stage 5 Test Summary:** The designated `Proposed Residual SE CNN` achieved **`{float(prop_test.get('pc_recall', 0.0)):.4f}` "
        f"Test PC Recall** (`513/540` detected), `{float(prop_test.get('macro_f1', 0.0)):.4f}` Macro-F1, and `{float(prop_test.get('pr_auc', 0.0)):.4f}` "
        "PR-AUC—outperforming all recurrent baselines while scoring slightly below the Week 1 `1D CNN` (`0.8780` Macro-F1) at fixed threshold `0.5`. "
        + (
            f"Separately labelled `Supplementary: No SE` from the `{len(ablation_df)}`-variant ablation study achieved "
            f"`{supp_f1:.4f}` Macro-F1 and `{supp_pr:.4f}` PR-AUC on the same test set.\n"
            if supp_f1 is not None
            else "\n"
        )
        + f"- **SHAP Explainability (`{shap_arch['summary']['explainer']['method']}`):** Uses `{shap_arch['summary']['background_dataset']['size']}` "
        f"training-only curves (`E[f(X_bg)] = {shap_arch['summary']['explainer']['base_value']:.6f}`, "
        f"max additivity error `{shap_arch['summary']['explainer']['max_additivity_error']:.2e}`) across 5 representative held-out cases."
    )

    # 6. Architecture Diagram
    st.subheader("6. Proposed Model Architecture")
    arch_col1, arch_col2 = st.columns([1.25, 1.0], gap="large")
    with arch_col1:
        render_saved_figure(
            vis.get("architecture_diagram"),
            caption="Layer-verified diagram of ExoDetect Residual SE-Attention 1D CNN (36,825 parameters).",
        )
    with arch_col2:
        st.markdown(
            "**Architectural Blocks:**\n"
            "1. **Stem (`Conv1D(32, k=5) + BN + ReLU`):** Initial transit motif extraction `(None, 201, 32)`.\n"
            "2. **Residual Block 1 + Identity Skip (`32 ch, k=5`):** Two Conv1D+BN layers summed via a direct identity shortcut.\n"
            "3. **SE Block 1 (`r = 4`) + `MaxPool(2)`:** Global average pooling -> bottleneck `Dense(8)->Dense(32)` gating -> `(None, 100, 32)`.\n"
            "4. **Residual Block 2 + 1x1 Projection Skip (`64 ch, k=3`):** Channel expansion uses a `1x1 Conv1D(64)+BN` projection path.\n"
            "5. **SE Block 2 (`r = 4`) + `MaxPool(2)`:** Recalibrates 64 feature maps before downsampling to `(None, 50, 64)`.\n"
            "6. **Classification Head:** `GlobalAveragePooling1D -> Dense(32, ReLU) -> Dropout(0.3) -> Dense(1, Sigmoid)`."
        )

    # 7. Technologies
    st.subheader("7. Project Technology Stack")
    tech_df = pd.DataFrame(
        [
            {"Component": "Web Application UI", "Technology": "Streamlit 1.68.0 (Python 3.11.7)"},
            {"Component": "Deep Learning Framework", "Technology": "TensorFlow 2.22.0 / Keras 3.16.0 (CPU execution)"},
            {"Component": "Numerical & Tabular Processing", "Technology": "NumPy 2.4.6, Pandas 3.1.2, PyYAML 6.0.4"},
            {"Component": "Evaluation & Metrics", "Technology": "Scikit-learn 1.9.1"},
            {"Component": "Visualization & Explainability", "Technology": "Matplotlib 3.11.2, SHAP 0.51.0"},
            {"Component": "Automated QA & Testing", "Technology": "Pytest 9.2.0"},
        ]
    )
    st.dataframe(tech_df, width="stretch", hide_index=True)

    # 8. Mandatory Limitations & Disclosures
    st.subheader("8. Methodological & Scientific Limitations")
    st.warning(
        "**Test-Set Provenance Disclosure:** Per Lab Assignment 3 requirements, Week 1 baseline metrics "
        "(`experiments/lab3_baselines_table.csv`) were evaluated on `test_idx`, and the resulting Gap Analysis "
        "informed the high-level Week 2 architectural direction. Week 2 weight updates, early stopping (`Epoch 3`), "
        "and ablation comparisons used training and validation data strictly, with zero test tuning or threshold optimization. "
        "Nevertheless, Week 2 test results should not be interpreted as a completely untouched blind evaluation."
    )
    st.markdown(
        "- **Candidate Screening Only:** Model outputs are screening probabilities `P(PC | x)` and **do not** confirm physical exoplanets.\n"
        "- **Training Distribution Dependence:** Trained strictly on NASA Kepler Q1-Q17 DR24 `201`-bin local views (`15,737` TCEs); "
        "deep eclipsing binaries (`AFP`) without secondary-eclipse full-orbit context (`global_view`) remain challenging.\n"
        "- **Strict Input Format Contract:** Uploaded CSVs must represent pre-folded, AstroNet-normalized `201`-bin flux curves "
        "(`median ~ 0.0`, `min ~ -1.0`). Raw full-orbit stellar flux cannot be rescaled automatically.\n"
        "- **Prediction Errors & Local SHAP Scope:** As documented in `experiments/lab4_failure_cases.csv`, models can produce both "
        "false positives (`225`) and false negatives (`27`); DeepSHAP attributions reflect local sensitivity relative to 50 training curves, not physical causation."
    )

    # 9. Verified Project References
    st.subheader("9. References (Verified Project Literature)")
    st.markdown(
        "1. Shallue, C. J., & Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90*. *The Astronomical Journal*, 155(2), 94.\n"
        "2. Hernàndez-Carnerero, À., Sànchez-Marrè, M., & Morales, J. C. (2025). *Additive Attention for Vetting Transiting Exoplanet Candidates*. *The Astronomical Journal*, 170(1), 21. DOI: `10.3847/1538-3881/add2f1`.\n"
        "3. Xie, D., Wang, Y., Liu, F., & Sun, W. (2025). *Deep Learning to Classify Exoplanet Light Curves in Kepler and TESS*. *Research in Astronomy and Astrophysics*, 25(10), 104004. DOI: `10.1088/1674-4527/adf70e`.\n"
        "4. Waghumbare, A., Palgun, T., Bhore, Y., & Mondal, M. (2026). *Astro-DBA: An interpretable dual-view DenseNet-BiLSTM architecture for exoplanet transit detection*. *Experimental Astronomy*, 62(1), 8. DOI: `10.1007/s10686-026-10069-5`.\n"
        "5. Miller, N., Lucas, P. W., Sun, Y., Guo, Z., Cooper, W. J., & Morris, C. (2024). *The verification of periodicity with the use of recurrent neural networks*. *RAS Techniques and Instruments*, 3(1), 224–233. DOI: `10.1093/rasti/rzae015`.\n"
        "6. Iglesias Álvarez, S., Díez Alonso, E., Sánchez Rodríguez, M. L., Rodríguez Rodríguez, J., Pérez Fernández, S., & de Cos Juez, F. J. (2024). *Computing Transiting Exoplanet Parameters with 1D Convolutional Neural Networks*. *Axioms*, 13(2), 83. DOI: `10.3390/axioms13020083`.\n"
        "7. Wang, J. (2025). *Training a convolutional neural network for exoplanet classification with transit photometry data*. *Scientific Reports*, 15(1), 15408. DOI: `10.1038/s41598-025-98935-8`.\n"
        "8. Internal Repository Reports: `reports/literature_review.md`, `reports/gap_analysis.md`, `reports/lab3_report.pdf`, `reports/lab4_architecture.md`, `reports/lab4_shap_explainability.md`, `reports/lab4_inference.md`, `reports/lab4_report.pdf`."
    )


main()
