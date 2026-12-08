"""Unified held-out test evaluation and five-case failure analysis for ExoDetect (Stage 5).

Evaluates the four frozen Week 1 baselines, the designated Stage 3 proposed model,
and the top validation ablation variant (`no_se_focal`) on the exact locked test
split without retraining, threshold tuning, or leakage.
"""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_recall_curve, roc_curve

from src import PROJECT_ROOT, load_config, resolve_path, set_global_seed
from src.baselines import count_model_parameters
from src.data_pipeline import preprocess_local_views
from src.metrics import (
    compute_classification_metrics,
    measure_inference_latency,
    predict_probabilities,
)
from src.proposed_model import load_proposed_model


def _to_repo_relative(path: Path) -> str:
    if path.is_relative_to(PROJECT_ROOT):
        return path.relative_to(PROJECT_ROOT).as_posix()
    return str(path)


def _compute_device_label() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    return f"GPU ({len(gpus)} device)" if gpus else "CPU"


def get_unified_model_specs(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return ordered checkpoint specifications for all six Stage 5 models."""
    cfg = cfg or load_config()
    outputs = cfg["outputs"]
    baselines_dir = resolve_path(outputs["baselines_dir"])
    proposed_dir = resolve_path(outputs.get("proposed_dir", "saved_models/proposed"))
    ablations_dir = resolve_path(outputs.get("ablations_dir", "saved_models/ablations"))

    return [
        {
            "model_key": "cnn",
            "display_name": "1D CNN",
            "role": "baseline",
            "is_supplementary": False,
            "manifest_section": "baselines",
            "manifest_key": "cnn",
            "checkpoint_path": baselines_dir / "cnn_best.keras",
        },
        {
            "model_key": "lstm",
            "display_name": "LSTM",
            "role": "baseline",
            "is_supplementary": False,
            "manifest_section": "baselines",
            "manifest_key": "lstm",
            "checkpoint_path": baselines_dir / "lstm_best.keras",
        },
        {
            "model_key": "gru",
            "display_name": "GRU",
            "role": "baseline",
            "is_supplementary": False,
            "manifest_section": "baselines",
            "manifest_key": "gru",
            "checkpoint_path": baselines_dir / "gru_best.keras",
        },
        {
            "model_key": "bilstm",
            "display_name": "BiLSTM",
            "role": "baseline",
            "is_supplementary": False,
            "manifest_section": "baselines",
            "manifest_key": "bilstm",
            "checkpoint_path": baselines_dir / "bilstm_best.keras",
        },
        {
            "model_key": "proposed",
            "display_name": "Proposed Residual SE CNN",
            "role": "proposed",
            "is_supplementary": False,
            "manifest_section": "proposed",
            "manifest_key": None,
            "checkpoint_path": proposed_dir / "best_model.keras",
        },
        {
            "model_key": "no_se_focal",
            "display_name": "Supplementary: No SE",
            "role": "supplementary_ablation",
            "is_supplementary": True,
            "manifest_section": "ablations",
            "manifest_key": "no_se_focal",
            "checkpoint_path": ablations_dir / "no_se_focal.keras",
        },
    ]


def load_locked_test_split(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load the exact locked held-out test split and verify zero star-ID leakage."""
    cfg = cfg or load_config()
    cache_path = resolve_path(cfg["data"]["processed_dir"]) / "exoplanet_local_view.npz"
    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    split_path = prep_dir / "split_indices.npz"
    manifest_path = prep_dir / "data_manifest.json"

    for required in (cache_path, split_path, manifest_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Required locked dataset/split artifact missing: {required}"
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(split_path, allow_pickle=False) as splits:
        train_idx = np.array(splits["train_idx"], dtype=np.int64)
        val_idx = np.array(splits["val_idx"], dtype=np.int64)
        test_idx = np.array(splits["test_idx"], dtype=np.int64)
        train_kepids = np.array(splits["train_kepids"], dtype=np.int64)
        val_kepids = np.array(splits["val_kepids"], dtype=np.int64)
        test_kepids = np.array(splits["test_kepids"], dtype=np.int64)
        raw_labels_test = np.array(splits["raw_labels_test"], dtype=str)

    if (set(train_idx.tolist()) & set(test_idx.tolist())) or (
        set(val_idx.tolist()) & set(test_idx.tolist())
    ):
        raise RuntimeError("Row index leakage detected involving locked test_idx.")

    train_k = set(train_kepids.tolist())
    val_k = set(val_kepids.tolist())
    test_k = set(test_kepids.tolist())
    overlap_tr_va = len(train_k & val_k)
    overlap_tr_te = len(train_k & test_k)
    overlap_va_te = len(val_k & test_k)
    if overlap_tr_va or overlap_tr_te or overlap_va_te:
        raise RuntimeError(
            f"Target kepid leakage detected: train_val={overlap_tr_va}, "
            f"train_test={overlap_tr_te}, val_test={overlap_va_te}."
        )

    with np.load(cache_path, allow_pickle=False) as data:
        X_all = data["X"]
        y_all = data["y"]
        X_test_raw = X_all[test_idx]
        y_test = np.array(y_all[test_idx], dtype=np.int32)

    input_len = int(cfg["data"]["input_length"])
    channels = int(cfg["data"]["num_channels"])
    X_test = preprocess_local_views(X_test_raw, input_len, channels)

    test_meta = manifest.get("splits", {}).get("test")
    if test_meta is not None:
        if len(y_test) != int(test_meta["count"]):
            raise RuntimeError(
                f"Test count mismatch: got {len(y_test)}, expected {test_meta['count']}."
            )
        if int(np.sum(y_test == 1)) != int(test_meta["positive_pc"]):
            raise RuntimeError(
                f"Test PC count mismatch: got {int(np.sum(y_test == 1))}, expected {test_meta['positive_pc']}."
            )

    return {
        "X_test": X_test,
        "y_test": y_test,
        "test_idx": test_idx,
        "test_kepids": test_kepids,
        "raw_labels_test": raw_labels_test,
        "unique_test_kepids": len(test_k),
        "verified_kepid_overlap": {
            "train_val": overlap_tr_va,
            "train_test": overlap_tr_te,
            "val_test": overlap_va_te,
        },
        "data_manifest": manifest,
    }


def _get_manifest_entry(
    manifest: dict[str, Any], section: str, key: str | None
) -> dict[str, Any]:
    if key is None:
        return dict(manifest.get(section, {}))
    return dict(manifest.get(section, {}).get(key, {}))


def select_failure_cases(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    raw_labels: np.ndarray | None,
    test_kepids: np.ndarray,
    test_idx: np.ndarray,
    X_test: np.ndarray,
    threshold: float = 0.5,
    max_cases: int = 5,
    target_fp: int = 3,
    target_fn: int = 2,
) -> dict[str, Any]:
    """Deterministically select five distinct-kepid misclassified test samples."""
    y_true_arr = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred_arr = (y_prob_arr >= float(threshold)).astype(np.int32)

    fp_positions = np.where((y_true_arr == 0) & (y_pred_arr == 1))[0].tolist()
    fn_positions = np.where((y_true_arr == 1) & (y_pred_arr == 0))[0].tolist()

    # Deterministic highest-error-margin ranking with dataset index tie-breaker.
    fp_sorted = sorted(fp_positions, key=lambda i: (-float(y_prob_arr[i]), int(test_idx[i])))
    fn_sorted = sorted(fn_positions, key=lambda i: (float(y_prob_arr[i]), int(test_idx[i])))

    selected: list[tuple[int, str]] = []
    seen_kepids: set[int] = set()
    seen_pos: set[int] = set()

    def _take(candidates: list[int], err_type: str, limit: int, require_new_kepid: bool) -> None:
        taken = 0
        for pos in candidates:
            if len(selected) >= max_cases or taken >= limit:
                break
            kepid = int(test_kepids[pos])
            if pos in seen_pos:
                continue
            if require_new_kepid and kepid in seen_kepids:
                continue
            selected.append((pos, err_type))
            seen_kepids.add(kepid)
            seen_pos.add(pos)
            taken += 1

    # Pass 1: quota per error type with distinct kepids.
    _take(fp_sorted, "False Positive", target_fp, require_new_kepid=True)
    _take(fn_sorted, "False Negative", target_fn, require_new_kepid=True)

    # Pass 2: backfill up to max_cases while still preferring distinct kepids.
    if len(selected) < max_cases:
        _take(fp_sorted, "False Positive", max_cases - len(selected), require_new_kepid=True)
    if len(selected) < max_cases:
        _take(fn_sorted, "False Negative", max_cases - len(selected), require_new_kepid=True)

    # Pass 3: only if fewer than max_cases distinct kepids failed across the entire test set.
    if len(selected) < max_cases:
        _take(fp_sorted, "False Positive", max_cases - len(selected), require_new_kepid=False)
    if len(selected) < max_cases:
        _take(fn_sorted, "False Negative", max_cases - len(selected), require_new_kepid=False)

    records: list[dict[str, Any]] = []
    for case_num, (pos, err_type) in enumerate(selected, start=1):
        prob = float(y_prob_arr[pos])
        actual_lbl = int(y_true_arr[pos])
        pred_lbl = int(y_pred_arr[pos])
        raw_disp = str(raw_labels[pos]) if raw_labels is not None else ("PC" if actual_lbl == 1 else "Non-PC")
        kepid = int(test_kepids[pos])
        ds_idx = int(test_idx[pos])
        curve = X_test[pos, :, 0]
        confidence = prob if pred_lbl == 1 else (1.0 - prob)
        actual_cls = "PC" if actual_lbl == 1 else "Non-PC"
        pred_cls = "PC" if pred_lbl == 1 else "Non-PC"

        min_flux = float(np.min(curve))
        median_flux = float(np.median(curve))
        std_flux = float(np.std(curve))
        center_min = float(np.min(curve[90:111]))

        if err_type == "False Positive":
            reason = (
                f"Actual {actual_cls} (disposition {raw_disp}) exceeded the {threshold:.1f} decision "
                f"threshold with P(PC)={prob:.4f}; curve exhibits center-window dip min={center_min:.3f} "
                f"and overall std={std_flux:.3f}, triggering a false positive."
            )
        else:
            reason = (
                f"Actual {actual_cls} (disposition {raw_disp}) scored P(PC)={prob:.4f} < {threshold:.1f} "
                f"threshold (predicted {pred_cls}, confidence={confidence:.4f}); curve has min={min_flux:.3f}, "
                f"center-window min={center_min:.3f}, and std={std_flux:.3f}, resulting in a missed candidate."
            )

        records.append(
            {
                "case_number": case_num,
                "test_position": int(pos),
                "dataset_index": ds_idx,
                "kepid": kepid,
                "raw_disposition": raw_disp,
                "actual_label": actual_lbl,
                "actual_class": actual_cls,
                "predicted_label": pred_lbl,
                "predicted_class": pred_cls,
                "predicted_pc_prob": round(prob, 6),
                "confidence": round(confidence, 6),
                "error_type": err_type,
                "min_flux": round(min_flux, 6),
                "median_flux": round(median_flux, 6),
                "std_flux": round(std_flux, 6),
                "center_window_min_flux": round(center_min, 6),
                "failure_reason": reason,
            }
        )

    return {
        "total_fp_available": len(fp_positions),
        "total_fn_available": len(fn_positions),
        "distinct_kepids_selected": len({r["kepid"] for r in records}),
        "cases": records,
    }


def plot_failure_cases(
    cases: list[dict[str, Any]],
    X_test: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    """Save individual 201-point light-curve visualizations for each selected failure case."""
    output_dir.mkdir(parents=True, exist_ok=True)
    phase_bins = np.arange(X_test.shape[1])
    paths: list[Path] = []

    for rec in cases:
        pos = int(rec["test_position"])
        curve = X_test[pos, :, 0]
        err_tag = "FP" if rec["error_type"] == "False Positive" else "FN"
        filename = f"case_{rec['case_number']}_{err_tag}_kepid_{rec['kepid']}.png"
        out_path = output_dir / filename
        rec["plot_path"] = _to_repo_relative(out_path)

        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        line_color = "#b91c1c" if err_tag == "FP" else "#1d4ed8"
        ax.plot(phase_bins, curve, color=line_color, linewidth=1.6, label="Normalized Local View")
        ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axvline(100, color="#0f766e", linestyle=":", linewidth=1.2, alpha=0.8, label="Mid-Transit Center (bin 100)")

        ax.set_title(
            f"Failure Case {rec['case_number']} — {rec['error_type']} | KIC {rec['kepid']}\n"
            f"Actual: {rec['actual_class']} ({rec['raw_disposition']}) | "
            f"Predicted: {rec['predicted_class']} | P(PC) = {rec['predicted_pc_prob']:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Phase-Folded Local-View Bin Index (0–200)")
        ax.set_ylabel("Normalized Relative Flux")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(out_path)

    return paths


def _short_labels(df: pd.DataFrame) -> list[str]:
    mapping = {
        "cnn": "1D CNN",
        "lstm": "LSTM",
        "gru": "GRU",
        "bilstm": "BiLSTM",
        "proposed": "Proposed\nRes-SE CNN",
        "no_se_focal": "Ablation\nNo SE",
    }
    return [mapping.get(k, name) for k, name in zip(df["model_key"], df["model_name"])]


def plot_unified_test_visualizations(
    df: pd.DataFrame,
    eval_results: list[dict[str, Any]],
    y_test: np.ndarray,
    plots_dir: Path,
) -> dict[str, Path]:
    """Generate the unified comparison plots under experiments/plots/."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    x_labels = _short_labels(df)
    palette = ["#475569", "#64748b", "#94a3b8", "#334155", "#15803d", "#2563eb"]
    curve_styles = [
        ("#2563eb", "--", 1.8),
        ("#d97706", "-.", 1.8),
        ("#7c3aed", ":", 1.9),
        ("#db2777", (0, (3, 1, 1, 1)), 1.8),
        ("#15803d", "-", 2.6),
        ("#0f766e", "--", 2.2),
    ]

    # 1. Unified Metrics Comparison (full 0..1.18 scale, zero truncated axes)
    metrics_path = plots_dir / "lab4_test_metrics_comparison.png"
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    metric_cols = [
        ("accuracy", "Accuracy", "#1d4ed8"),
        ("macro_f1", "Macro-F1", "#15803d"),
        ("pc_precision", "PC Precision", "#d97706"),
        ("pc_recall", "PC Recall", "#7e22ce"),
        ("roc_auc", "ROC-AUC", "#0f766e"),
        ("pr_auc", "PR-AUC", "#b91c1c"),
    ]
    x = np.arange(len(df))
    w = 0.80 / len(metric_cols)
    for idx, (col, label, color) in enumerate(metric_cols):
        vals = df[col].to_numpy(dtype=float)
        offset = (idx - (len(metric_cols) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w * 0.9, label=label, color=color, edgecolor="#1f2937", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Held-Out Test Score (Full 0–1 Scale)")
    ax.set_title("Held-Out Test Set Performance Across Baselines, Proposed Model, and No-SE Ablation (N = 2,358)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=6, fontsize=8.4, frameon=True)
    fig.tight_layout()
    fig.savefig(metrics_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrices (2 x 3 grid for all 6 models)
    cm_path = plots_dir / "lab4_test_confusion_matrices.png"
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.0))
    flat_axes = axes.flatten()
    classes = ["Non-PC (0)", "PC (1)"]
    for ax, res in zip(flat_axes, eval_results):
        cm = res["confusion_matrix"]
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        thresh = cm.max() / 2.0
        row_sums = cm.sum(axis=1, keepdims=True)
        for i in range(2):
            for j in range(2):
                pct = (cm[i, j] / row_sums[i, 0] * 100.0) if row_sums[i, 0] else 0.0
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=9.8,
                    fontweight="bold",
                )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=classes,
            yticklabels=classes,
            xlabel="Predicted Label",
            ylabel="True Label",
            title=f"{res['model_name']}\n(Macro-F1={res['macro_f1']:.4f}, PR-AUC={res['pr_auc']:.4f})",
        )
    for ax in flat_axes[len(eval_results):]:
        ax.axis("off")
    fig.suptitle("Confusion Matrices on Locked Held-Out Test Split (N = 2,358, Threshold = 0.5)", fontsize=13.0, y=0.995)
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. ROC Curves
    roc_path = plots_dir / "lab4_test_roc_curves.png"
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    for res, (color, ls, lw) in zip(eval_results, curve_styles):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{res['model_name']} (ROC-AUC = {res['roc_auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.55, label="Random Chance (0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (PC Recall)")
    ax.set_title("Held-Out Test Set ROC Curves — All Six Models")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Precision-Recall Curves
    pr_path = plots_dir / "lab4_test_precision_recall_curves.png"
    prevalence = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    for res, (color, ls, lw) in zip(eval_results, curve_styles):
        prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
        ax.plot(
            rec,
            prec,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{res['model_name']} (PR-AUC = {res['pr_auc']:.4f})",
        )
    ax.axhline(
        prevalence,
        color="black",
        linestyle="--",
        linewidth=1.0,
        alpha=0.55,
        label=f"No-Skill Prevalence ({prevalence:.4f})",
    )
    ax.set_xlabel("Recall (Planet Candidate)")
    ax.set_ylabel("Precision (Planet Candidate)")
    ax.set_title("Held-Out Test Set Precision-Recall Curves — All Six Models")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Efficiency Comparison (Parameters, Single Latency, Batch Throughput)
    eff_path = plots_dir / "lab4_test_efficiency_comparison.png"
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    eff_specs = [
        ("total_params", "Total Parameters", "Trainable + Non-Trainable Params", palette, "{:,}"),
        ("single_latency_ms", "Latency (ms / sample)", "CPU Single-Sample Latency (Lower = Faster)", palette, "{:.2f}"),
        ("batch_throughput_sps", "Throughput (samples / sec)", "CPU Batched Throughput (Higher = Faster)", palette, "{:,.0f}"),
    ]
    for ax, (col, ylabel, title, cols, fmt) in zip(axes, eff_specs):
        vals = df[col].to_numpy(dtype=float)
        yerr = df["single_latency_std_ms"].to_numpy(dtype=float) if col == "single_latency_ms" else None
        bars = ax.bar(
            x,
            vals,
            yerr=yerr,
            capsize=3.5 if yerr is not None else 0,
            color=cols[: len(df)],
            width=0.62,
            edgecolor="#1f2937",
            linewidth=0.7,
        )
        max_v = max(vals) if len(vals) else 1.0
        ax.set_ylim(0.0, max_v * 1.22)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.0, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.0)
        ax.grid(axis="y", alpha=0.25)
        for bar, v in zip(bars, vals):
            txt = fmt.format(int(round(v))) if fmt == "{:,}" else fmt.format(v)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                float(v) + max_v * 0.03,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
    fig.suptitle("CPU Efficiency & Model Complexity Comparison (Warm-Up Excluded)", fontsize=12.0, y=1.02)
    fig.tight_layout()
    fig.savefig(eff_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "metrics_comparison": metrics_path,
        "confusion_matrices": cm_path,
        "roc_curves": roc_path,
        "pr_curves": pr_path,
        "efficiency_comparison": eff_path,
    }


def _update_manifest_with_test_metrics(
    manifest_path: Path,
    specs: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    test_summary: dict[str, Any],
) -> dict[str, Any]:
    """Attach held-out test metrics safely without modifying existing train/val entries."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for spec, row in zip(specs, rows):
        section = spec["manifest_section"]
        key = spec["manifest_key"]
        if key is None:
            target = manifest.setdefault(section, {})
        else:
            target = manifest.setdefault(section, {}).setdefault(key, {})

        target["test_evaluation"] = {
            "evaluated_at_utc": test_summary["evaluated_at_utc"],
            "test_samples": test_summary["test_samples"],
            "threshold": test_summary["threshold"],
            "accuracy": row["accuracy"],
            "macro_precision": row["macro_precision"],
            "macro_recall": row["macro_recall"],
            "macro_f1": row["macro_f1"],
            "weighted_precision": row["weighted_precision"],
            "weighted_recall": row["weighted_recall"],
            "weighted_f1": row["weighted_f1"],
            "pc_precision": row["pc_precision"],
            "pc_recall": row["pc_recall"],
            "pc_f1": row["pc_f1"],
            "roc_auc": row["roc_auc"],
            "pr_auc": row["pr_auc"],
            "tn": row["tn"],
            "fp": row["fp"],
            "fn": row["fn"],
            "tp": row["tp"],
            "fp_afp": row["fp_afp"],
            "fp_ntp": row["fp_ntp"],
            "single_latency_ms": row["single_latency_ms"],
            "single_latency_std_ms": row["single_latency_std_ms"],
            "batch_throughput_sps": row["batch_throughput_sps"],
        }

    manifest["test_evaluation_summary"] = test_summary
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_unified_evaluation(
    cfg: dict[str, Any] | None = None,
    test_split: dict[str, Any] | None = None,
    model_specs: list[dict[str, Any]] | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute the one-shot unified evaluation and 5-case failure audit."""
    cfg = cfg or load_config()
    set_global_seed(int(cfg["project"]["seed"]), enable_tf=True)
    test_split = test_split or load_locked_test_split(cfg)
    specs = model_specs or get_unified_model_specs(cfg)

    X_test = test_split["X_test"]
    y_test = test_split["y_test"]
    raw_labels_test = test_split.get("raw_labels_test")
    test_kepids = test_split["test_kepids"]
    test_idx = test_split["test_idx"]

    train_cfg = cfg["training"]
    threshold = float(train_cfg.get("prediction_threshold", 0.5))
    batch_size = int(train_cfg["batch_size"])
    warmup_runs = int(train_cfg.get("latency_warmup_runs", 10))
    benchmark_runs = int(train_cfg.get("latency_benchmark_runs", 100))

    manifest_path = resolve_path(cfg["outputs"]["weights_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    rows: list[dict[str, Any]] = []
    eval_results: list[dict[str, Any]] = []
    proposed_probs: np.ndarray | None = None

    for spec in specs:
        ckpt_path = Path(spec["checkpoint_path"])
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Required model checkpoint missing: {ckpt_path}")

        tf.keras.backend.clear_session()
        model = load_proposed_model(ckpt_path, compile_model=True)
        if tuple(model.input_shape) != (None, int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])):
            raise ValueError(f"Unexpected input shape for {ckpt_path}: {model.input_shape}")
        if tuple(model.output_shape) != (None, 1):
            raise ValueError(f"Unexpected output shape for {ckpt_path}: {model.output_shape}")

        y_prob = predict_probabilities(model, X_test, batch_size=batch_size)
        if not (np.all(np.isfinite(y_prob)) and np.all((y_prob >= 0.0) & (y_prob <= 1.0))):
            raise ValueError(f"Non-finite or out-of-range predictions for {spec['model_key']}.")

        cls_metrics = compute_classification_metrics(y_test, y_prob, threshold=threshold)
        lat_metrics = measure_inference_latency(
            model,
            X_test,
            warmup_runs=warmup_runs,
            benchmark_runs=benchmark_runs,
            batch_size=batch_size,
        )
        params = count_model_parameters(model)
        file_bytes = ckpt_path.stat().st_size

        fp_afp = fp_ntp = 0
        if raw_labels_test is not None:
            y_pred = (y_prob >= threshold).astype(np.int32)
            fp_afp = int(np.sum((y_pred == 1) & (raw_labels_test == "AFP")))
            fp_ntp = int(np.sum((y_pred == 1) & (raw_labels_test == "NTP")))

        m_entry = _get_manifest_entry(manifest, spec["manifest_section"], spec["manifest_key"])
        row = {
            "model_key": spec["model_key"],
            "model_name": spec["display_name"],
            "role": spec["role"],
            "is_supplementary": bool(spec["is_supplementary"]),
            "checkpoint_path": _to_repo_relative(ckpt_path),
            "total_params": params["total_params"],
            "trainable_params": params["trainable_params"],
            "params_m": round(params["total_params"] / 1_000_000.0, 6),
            "checkpoint_size_mb": round(file_bytes / (1024 * 1024), 4),
            "val_epoch": m_entry.get("best_val_epoch"),
            "val_loss": m_entry.get("best_val_loss"),
            "val_accuracy": m_entry.get("best_val_accuracy"),
            "val_macro_f1": m_entry.get("best_val_macro_f1"),
            "val_auc": m_entry.get("best_val_auc"),
            "val_pr_auc": m_entry.get("best_val_pr_auc"),
            "accuracy": round(cls_metrics["accuracy"], 6),
            "macro_precision": round(cls_metrics["macro_precision"], 6),
            "macro_recall": round(cls_metrics["macro_recall"], 6),
            "macro_f1": round(cls_metrics["macro_f1"], 6),
            "weighted_precision": round(cls_metrics["weighted_precision"], 6),
            "weighted_recall": round(cls_metrics["weighted_recall"], 6),
            "weighted_f1": round(cls_metrics["weighted_f1"], 6),
            "pc_precision": round(cls_metrics["pc_precision"], 6),
            "pc_recall": round(cls_metrics["pc_recall"], 6),
            "pc_f1": round(cls_metrics["pc_f1"], 6),
            "roc_auc": round(cls_metrics["roc_auc"], 6),
            "pr_auc": round(cls_metrics["pr_auc"], 6),
            "tn": cls_metrics["tn"],
            "fp": cls_metrics["fp"],
            "fn": cls_metrics["fn"],
            "tp": cls_metrics["tp"],
            "fp_afp": fp_afp,
            "fp_ntp": fp_ntp,
            "single_latency_ms": round(lat_metrics["single_latency_ms"], 3),
            "single_latency_std_ms": round(lat_metrics["single_latency_std_ms"], 3),
            "batch_throughput_sps": round(lat_metrics["batch_throughput_sps"], 1),
        }
        rows.append(row)
        eval_results.append(
            {
                **row,
                "y_prob": y_prob,
                "confusion_matrix": cls_metrics["confusion_matrix"],
            }
        )
        if spec["model_key"] == "proposed":
            proposed_probs = y_prob

        del model
        tf.keras.backend.clear_session()
        gc.collect()

    df = pd.DataFrame(rows)
    results_csv_path = resolve_path(cfg["outputs"].get("test_results_csv", "experiments/lab4_test_results.csv"))
    results_json_path = resolve_path(cfg["outputs"].get("test_results_json", "experiments/lab4_test_results.json"))
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_csv_path, index=False)

    # Five-case failure audit strictly from designated Stage 3 proposed model.
    if proposed_probs is None:
        raise RuntimeError("Designated proposed model was not evaluated; cannot perform failure audit.")
    failure_audit = select_failure_cases(
        y_true=y_test,
        y_prob=proposed_probs,
        raw_labels=raw_labels_test,
        test_kepids=test_kepids,
        test_idx=test_idx,
        X_test=X_test,
        threshold=threshold,
        max_cases=5,
        target_fp=3,
        target_fn=2,
    )
    failure_dir = resolve_path(cfg["outputs"].get("failure_cases_dir", "experiments/failure_cases"))
    failure_csv_path = resolve_path(cfg["outputs"].get("failure_cases_csv", "experiments/lab4_failure_cases.csv"))
    for rec in failure_audit["cases"]:
        rec.setdefault("plot_path", None)
    if generate_plots:
        plot_failure_cases(failure_audit["cases"], X_test=X_test, output_dir=failure_dir)
    failure_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(failure_audit["cases"]).to_csv(failure_csv_path, index=False)

    plots: dict[str, Path] = {}
    if generate_plots:
        plots_dir = resolve_path(cfg["outputs"]["plots_dir"])
        plots = plot_unified_test_visualizations(
            df=df,
            eval_results=eval_results,
            y_test=y_test,
            plots_dir=plots_dir,
        )

    evaluated_at = datetime.now(timezone.utc).isoformat()
    test_summary = {
        "evaluated_at_utc": evaluated_at,
        "device": _compute_device_label(),
        "split_id": test_split["data_manifest"].get("split_id"),
        "test_samples": int(len(y_test)),
        "unique_test_kepids": int(test_split["unique_test_kepids"]),
        "test_pc_count": int(np.sum(y_test == 1)),
        "test_non_pc_count": int(np.sum(y_test == 0)),
        "verified_kepid_overlap": test_split["verified_kepid_overlap"],
        "threshold": threshold,
        "latency_measurement_protocol": {
            "device": _compute_device_label(),
            "model_loading_excluded": True,
            "warmup_runs": warmup_runs,
            "single_sample_repetitions": benchmark_runs,
            "batch_size": batch_size,
            "full_test_batch_passes": 5,
            "method": "@tf.function(reduce_retracing=True) direct model(inputs, training=False) call",
        },
        "evaluated_model_keys": [spec["model_key"] for spec in specs],
        "results_csv": _to_repo_relative(results_csv_path),
        "failure_cases_csv": _to_repo_relative(failure_csv_path),
    }

    json_payload = {
        "evaluation_summary": test_summary,
        "models": rows,
        "failure_audit_summary": {
            "target_model": "proposed",
            "total_fp_available": failure_audit["total_fp_available"],
            "total_fn_available": failure_audit["total_fn_available"],
            "distinct_kepids_selected": failure_audit["distinct_kepids_selected"],
            "selection_rule": (
                "Deterministic highest-margin errors: up to 3 False Positives (P(PC) descending) "
                "and 2 False Negatives (P(PC) ascending), preferring distinct kepid targets."
            ),
            "cases": failure_audit["cases"],
        },
        "plots": {k: _to_repo_relative(v) for k, v in plots.items()},
    }
    results_json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    _update_manifest_with_test_metrics(
        manifest_path=manifest_path,
        specs=specs,
        rows=rows,
        test_summary=test_summary,
    )

    return {
        "results_df": df,
        "results_csv_path": str(results_csv_path),
        "results_json_path": str(results_json_path),
        "failure_cases_csv_path": str(failure_csv_path),
        "failure_audit": failure_audit,
        "plots": {k: str(v) for k, v in plots.items()},
        "test_summary": test_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation.")
    args = parser.parse_args()

    cfg = load_config()
    out = run_unified_evaluation(cfg=cfg, generate_plots=not args.no_plots)
    df = out["results_df"]
    print("\n=== Unified Held-Out Test Set Evaluation (N=2358, Threshold=0.5) ===")
    cols = [
        "model_name",
        "total_params",
        "accuracy",
        "macro_f1",
        "pc_precision",
        "pc_recall",
        "roc_auc",
        "pr_auc",
        "single_latency_ms",
        "batch_throughput_sps",
    ]
    print(df[cols].to_string(index=False))
    print(f"\nSaved test results CSV: {out['results_csv_path']}")
    print(f"Saved test results JSON: {out['results_json_path']}")
    print(f"Saved failure cases CSV: {out['failure_cases_csv_path']}")


if __name__ == "__main__":
    main()
