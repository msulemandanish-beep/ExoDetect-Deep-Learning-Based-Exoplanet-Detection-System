"""Page 3 — Evaluation Benchmarks, Ablations, Failure Analysis, Dataset Stats & Architecture."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from components.charts import (
    plot_class_distribution,
    plot_efficiency_comparison,
    plot_metric_comparison_bars,
    plot_single_confusion_matrix,
)
from components.metrics import render_kpi_strip
from components.sidebar import apply_exodetect_theme, render_page_header, render_sidebar
from components.visualizations import render_saved_figure
from services.results_service import (
    list_available_visualizations,
    load_ablation_histories,
    load_ablation_results,
    load_dataset_statistics,
    load_failure_cases,
    load_proposed_history,
    load_test_results,
)
from src import resolve_path


def main() -> None:
    apply_exodetect_theme()
    render_sidebar()

    render_page_header(
        title="Analytics & Benchmarks",
        subtitle="Held-Out Test Results, Controlled Ablation Study, Failure Audit, Dataset Metadata & Model Architecture",
    )

    test_df = load_test_results()
    ablation_df = load_ablation_results()
    prop_hist_df = load_proposed_history()
    ab_hists = load_ablation_histories()
    failure_df = load_failure_cases()
    ds = load_dataset_statistics()
    vis = list_available_visualizations()

    # Role labelling helper clarity for UI tables
    role_map = {
        "baseline": "Assignment 3 Baseline",
        "proposed": "Designated Proposed (Assignment 4)",
        "supplementary_ablation": "Supplementary Ablation (No SE)",
    }
    test_display = test_df.copy()
    test_display["category"] = test_display["role"].map(lambda r: role_map.get(str(r), str(r)))

    # Top-line verified numbers
    cnn_row = test_df[test_df["model_key"] == "cnn"].iloc[0]
    prop_row = test_df[test_df["model_key"] == "proposed"].iloc[0]
    supp_row = test_df[test_df["model_key"] == "no_se_focal"].iloc[0]

    render_kpi_strip(
        [
            {
                "label": "Proposed Res-SE CNN Recall",
                "value": f"{float(prop_row['pc_recall']):.4f}",
                "caption": f"{int(prop_row['tp'])}/540 test PCs detected (highest)",
            },
            {
                "label": "Proposed Macro-F1 / PR-AUC",
                "value": f"{float(prop_row['macro_f1']):.4f} / {float(prop_row['pr_auc']):.4f}",
                "caption": f"{int(prop_row['total_params']):,} params | {float(prop_row['single_latency_ms']):.2f} ms",
            },
            {
                "label": "1D CNN Baseline (Week 1)",
                "value": f"{float(cnn_row['macro_f1']):.4f} / {float(cnn_row['pr_auc']):.4f}",
                "caption": f"Macro-F1 / PR-AUC ({int(cnn_row['total_params']):,} params)",
            },
            {
                "label": "Supplementary: No SE",
                "value": f"{float(supp_row['macro_f1']):.4f} / {float(supp_row['pr_auc']):.4f}",
                "caption": "Ablation variant (kept separate from designated)",
            },
        ]
    )

    st.info(
        "**Test-Set Provenance Disclosure:** Week 1 baseline test metrics (`experiments/lab3_baselines_table.csv`) "
        "guided high-level Week 2 architecture design. All Week 2 weight fitting, early stopping, and controlled "
        "ablation comparisons used training and validation data strictly, and final test evaluation ran once at "
        "threshold `0.50` without test tuning. Metrics remain archived from `experiments/lab4_test_results.csv`."
    )

    tab_bench, tab_plots, tab_ablation, tab_failures, tab_data_arch = st.tabs(
        [
            "Held-Out Test Comparison",
            "ROC, PR & Confusion Matrices",
            "Controlled Ablation Study",
            "Five-Case Failure Audit",
            "Dataset Stats & Architecture",
        ]
    )

    # TAB 1: Unified Test Benchmarks
    with tab_bench:
        st.subheader("Unified Held-Out Test Comparison (`test_idx`, N = 2,358, Threshold = 0.50)")
        st.write(
            "Comparison across all four frozen **Assignment 3 baselines** (`1D CNN`, `LSTM`, `GRU`, `BiLSTM`), "
            "the **designated Assignment 4 Proposed Residual SE CNN**, and the separately labelled "
            "**Supplementary: No SE** ablation variant."
        )

        cols_to_show = [
            "model_name",
            "category",
            "total_params",
            "params_m",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "pc_precision",
            "pc_recall",
            "roc_auc",
            "pr_auc",
            "tn",
            "fp",
            "fn",
            "tp",
            "single_latency_ms",
            "batch_throughput_sps",
        ]
        st.dataframe(test_display[[c for c in cols_to_show if c in test_display.columns]], width="stretch", hide_index=True)

        metric_choices = {
            "macro_f1": "Macro-F1 Score",
            "pr_auc": "Precision-Recall AUC (PR-AUC)",
            "roc_auc": "ROC-AUC",
            "accuracy": "Accuracy (Threshold = 0.50)",
            "pc_recall": "Planet Candidate Recall",
            "pc_precision": "Planet Candidate Precision",
        }
        chosen_metric = st.selectbox(
            "Select Benchmark Metric Chart",
            options=list(metric_choices.keys()),
            format_func=lambda k: metric_choices[k],
            key="analytics_metric_select",
        )
        fig_bar = plot_metric_comparison_bars(
            test_display,
            metric_col=chosen_metric,
            title=f"Held-Out Test Comparison — {metric_choices[chosen_metric]}",
            ylabel=metric_choices[chosen_metric],
        )
        st.pyplot(fig_bar, width="stretch")
        plt.close(fig_bar)

        st.markdown("**Parameter Count & CPU Latency Profile**")
        fig_eff = plot_efficiency_comparison(test_display)
        st.pyplot(fig_eff, width="stretch")
        plt.close(fig_eff)
        st.caption(
            "Legend: Navy = Designated Proposed (`Residual SE CNN`), Slate = Assignment 3 Baselines, "
            "Teal = Supplementary Ablation (`No SE`). Latencies reflect single-sample CPU execution (ms/sample), "
            "distinct from batched throughput (samples/sec)."
        )

    # TAB 2: ROC, PR, Confusion Matrices
    with tab_plots:
        st.subheader("ROC Curves, Precision-Recall Curves & Confusion Matrices")
        c_roc, c_pr = st.columns(2, gap="medium")
        with c_roc:
            render_saved_figure(
                vis.get("test_roc_curves"),
                caption="Held-out test ROC curves across all six evaluated models (`test_idx`, N=2,358).",
            )
        with c_pr:
            render_saved_figure(
                vis.get("test_precision_recall_curves"),
                caption="Held-out test Precision-Recall curves (positive class = PC).",
            )

        render_saved_figure(
            vis.get("test_confusion_matrices"),
            caption="All six confusion matrices at fixed decision threshold 0.50 (`experiments/plots/lab4_test_confusion_matrices.png`).",
        )

        st.markdown("**Individual Model Confusion Matrix (Exact Archived Test Counts)**")
        cm_model_name = st.selectbox(
            "Select Model Confusion Matrix",
            options=test_display["model_name"].tolist(),
            index=4 if len(test_display) >= 5 else 0,
            key="analytics_cm_select",
        )
        cm_row = test_display[test_display["model_name"] == cm_model_name].iloc[0]
        c_cm_plot, c_cm_stats = st.columns([1.0, 1.2], gap="large")
        with c_cm_plot:
            fig_cm = plot_single_confusion_matrix(
                tn=int(cm_row["tn"]),
                fp=int(cm_row["fp"]),
                fn=int(cm_row["fn"]),
                tp=int(cm_row["tp"]),
                model_name=str(cm_row["model_name"]),
            )
            st.pyplot(fig_cm, width="content")
            plt.close(fig_cm)
        with c_cm_stats:
            st.markdown(
                f"- **Role:** `{cm_row['category']}`\n"
                f"- **True Positives (PC correctly detected):** `{int(cm_row['tp']):,}`\n"
                f"- **True Negatives (Non-PC rejected):** `{int(cm_row['tn']):,}`\n"
                f"- **False Positives (`AFP` + `NTP` false alarms):** `{int(cm_row['fp']):,}` "
                f"(`AFP = {int(cm_row['fp_afp']):,}`, `NTP = {int(cm_row['fp_ntp']):,}`)\n"
                f"- **False Negatives (Missed PCs):** `{int(cm_row['fn']):,}`\n"
                f"- **PC Precision / Recall / F1:** `{float(cm_row['pc_precision']):.4f}` / "
                f"`{float(cm_row['pc_recall']):.4f}` / `{float(cm_row['pc_f1']):.4f}`"
            )

        c_m, c_e = st.columns(2, gap="medium")
        with c_m:
            render_saved_figure(
                vis.get("test_metrics_comparison"),
                caption="Archived multi-metric test overview chart.",
            )
        with c_e:
            render_saved_figure(
                vis.get("test_efficiency_comparison"),
                caption="Archived latency, throughput, and parameter efficiency comparison.",
            )

    # TAB 3: Controlled Ablation Study
    with tab_ablation:
        st.subheader("Stage 4 Controlled Ablation Study (`val_idx`, N = 2,358, `class_weight = None`)")
        st.write(
            "Four single-factor variants were trained sequentially under identical seeds (`42`), optimizer "
            "(`Adam lr=0.001`, `clipnorm=1.0`), batch size (`32`), and validation stopping rules:\n"
            "- **Variant A (`full_res_se_focal`):** Full Proposed model with Residual + SE + Focal Loss.\n"
            "- **Variant B (`no_se_focal`):** Removes Squeeze-and-Excitation gating to isolate channel attention.\n"
            "- **Variant C (`no_residual_focal`):** Removes residual identity and 1x1 projection skips.\n"
            "- **Variant D (`full_res_se_bce`):** Replaces Binary Focal Loss with unweighted Binary Cross-Entropy."
        )

        ab_cols = [
            "variant_name",
            "residual_enabled",
            "se_enabled",
            "loss_function",
            "total_params",
            "best_epoch",
            "best_val_loss",
            "val_accuracy",
            "val_macro_f1",
            "val_pc_precision",
            "val_pc_recall",
            "val_roc_auc",
            "val_pr_auc",
            "training_duration_sec",
        ]
        st.dataframe(ablation_df[[c for c in ab_cols if c in ablation_df.columns]], width="stretch", hide_index=True)

        st.markdown(
            "**Measured Ablation Conclusions:** Removing SE (`no_se_focal`) increased validation `Macro-F1` "
            "from `0.8710` to `0.8846` and `PR-AUC` from `0.8837` to `0.8955` (and continued improving through "
            "Epoch 11 vs. Epoch 3), whereas the full SE-enabled configuration produced higher validation `PC Recall` "
            "(`0.9367` vs. `0.9069`). Removing residual connections (`no_residual_focal`) reduced `PR-AUC` (`0.8812`). "
            "Replacing Focal Loss with unweighted BCE (`full_res_se_bce`) lowered both `ROC-AUC` (`0.9632`) and "
            "`PR-AUC` (`0.8812`) and reduced `PC Recall` (`0.8678`) while increasing `PC Precision` (`0.7754`)."
        )

        c_ab1, c_ab2 = st.columns(2, gap="medium")
        with c_ab1:
            render_saved_figure(
                vis.get("ablation_comparison"),
                caption="Validation metrics and delta relative to Full Proposed (`experiments/plots/lab4_ablation_comparison.png`).",
            )
        with c_ab2:
            render_saved_figure(
                vis.get("proposed_history"),
                caption=f"Stage 3 training & validation history (`{len(prop_hist_df)}` epochs completed; best checkpoint Epoch 3).",
            )

        if ab_hists:
            chosen_hist = st.selectbox(
                "Inspect Archived Ablation Epoch History",
                options=list(ab_hists.keys()),
                key="analytics_ab_hist_select",
            )
            st.dataframe(ab_hists[chosen_hist], width="stretch", hide_index=True)

    # TAB 4: Five-Case Failure Audit
    with tab_failures:
        st.subheader("Deterministic Five-Case Held-Out Failure Audit (Proposed Model)")
        fail_cols = [
            "case_number",
            "kepid",
            "raw_disposition",
            "actual_class",
            "predicted_class",
            "predicted_pc_prob",
            "error_type",
            "failure_reason",
        ]
        st.dataframe(failure_df[[c for c in fail_cols if c in failure_df.columns]], width="stretch", hide_index=True)

        fail_idx = st.selectbox(
            "Inspect Archived Failure Case Plot",
            options=list(range(len(failure_df))),
            format_func=lambda i: (
                f"Case {int(failure_df.iloc[i]['case_number'])}: KIC {int(failure_df.iloc[i]['kepid'])} "
                f"({failure_df.iloc[i]['raw_disposition']} — {failure_df.iloc[i]['error_type']}, "
                f"P={float(failure_df.iloc[i]['predicted_pc_prob']):.4f})"
            ),
            key="analytics_failure_select",
        )
        sel_fail = failure_df.iloc[fail_idx]
        plot_rel = str(sel_fail.get("plot_path", ""))
        plot_abs = resolve_path(plot_rel) if plot_rel else None
        render_saved_figure(
            plot_abs,
            caption=f"Failure Case {int(sel_fail['case_number'])}: KIC {int(sel_fail['kepid'])} ({sel_fail['error_type']})",
        )

    # TAB 5: Dataset Statistics & Model Architecture
    with tab_data_arch:
        st.subheader("Locked Kepler DR24 Dataset Statistics (`data_manifest.json`)")
        audit = ds.get("audit", {})
        splits = ds.get("splits", {})
        overlap = ds.get("split_strategy", {}).get("verified_kepid_overlap", {})

        render_kpi_strip(
            [
                {"label": "Total Valid TCEs", "value": f"{int(audit.get('total_usable_records', 0)):,}", "caption": f"Dropped: {int(audit.get('total_dropped', 0))}"},
                {"label": "Unique Kepler Stars", "value": f"{int(audit.get('unique_kepids_total', 0)):,}", "caption": "Group-stratified by kepid"},
                {"label": "Train / Val / Test", "value": f"{splits['train']['count']:,} / {splits['val']['count']:,} / {splits['test']['count']:,}", "caption": "70% / 15% / 15% target split"},
                {"label": "Cross-Split Overlap", "value": str(sum(int(v) for v in overlap.values())), "caption": "Verified zero shared stars"},
            ]
        )

        c_dist, c_curves = st.columns(2, gap="medium")
        with c_dist:
            fig_dist = plot_class_distribution(audit.get("raw_label_counts", {}))
            st.pyplot(fig_dist, width="stretch")
            plt.close(fig_dist)
        with c_curves:
            render_saved_figure(
                vis.get("sample_light_curves"),
                caption="Archived representative Kepler DR24 local-view light curves (`experiments/plots/sample_light_curves.png`).",
            )

        st.divider()
        st.subheader("Proposed Model Architecture (`exodetect_res_se_cnn` — 36,825 Parameters)")
        c_arch_img, c_arch_desc = st.columns([1.2, 1.0], gap="large")
        with c_arch_img:
            render_saved_figure(
                vis.get("architecture_diagram"),
                caption="Exact tensor dimensions and residual/SE connections from `reports/figures/lab4_architecture.png`.",
            )
        with c_arch_desc:
            st.markdown(
                "**How the Network Processes a 201-Point Transit Curve:**\n"
                "- **Convolutional Feature Extraction:** `Conv1D(32, k=5)` and `Conv1D(64, k=3)` scan neighboring "
                "phase bins to detect transit ingress/egress edges and flat vs. V-shaped bottoms.\n"
                "- **Residual Connections:** Direct skip paths (`res1_add` identity at 32 channels; `1x1 Conv1D + BN` "
                "projection at 32->64 channels) preserve coarse flux shape and improve gradient flow.\n"
                "- **Squeeze-and-Excitation (SE) Attention:** `GlobalAveragePooling1D` summarizes each feature channel "
                "across the 201-bin window and learns per-channel weights (`Dense(C/4)->Dense(C)`) before scaling channels.\n"
                "- **Classification Output:** Global temporal average pooling feeds `Dense(32, ReLU) -> Dropout(0.3) "
                "-> Dense(1, Sigmoid)` outputting calibrated screening probability `P(PC | x)`."
            )


main()
