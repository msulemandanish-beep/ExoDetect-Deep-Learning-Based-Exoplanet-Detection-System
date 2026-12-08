"""Shared multi-metric evaluation and benchmarking module for ExoDetect."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import load_config, resolve_path, set_global_seed
from src.baselines import BASELINE_DISPLAY_NAMES, count_model_parameters, load_keras_model
from src.data_pipeline import load_dataset_splits


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute multi-metric binary classification scores from predicted probabilities."""
    y_true_arr = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred = (y_prob_arr >= float(threshold)).astype(np.int32)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    unique_classes = np.unique(y_true_arr)
    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if len(unique_classes) == 2
        else float("nan")
    )
    pr_auc = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if len(unique_classes) == 2
        else float("nan")
    )

    pc_prec = float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    pc_rec = float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    pc_f1 = float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0))

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "macro_precision": float(precision_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true_arr, y_pred, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "weighted_recall": float(recall_score(y_true_arr, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_arr, y_pred, average="weighted", zero_division=0)),
        "pc_precision": pc_prec,
        "pc_recall": pc_rec,
        "pc_f1": pc_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm,
    }


def measure_inference_latency(
    model: tf.keras.Model,
    X_sample: np.ndarray,
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
    batch_size: int = 32,
) -> dict[str, float]:
    """Measure warm-up-excluded single-sample latency and batch throughput using direct model calls."""
    single_tensor = tf.convert_to_tensor(X_sample[:1], dtype=tf.float32)

    @tf.function(reduce_retracing=True)
    def _infer(inputs: tf.Tensor) -> tf.Tensor:
        return model(inputs, training=False)

    for _ in range(max(1, warmup_runs)):
        _ = _infer(single_tensor).numpy()

    single_times_ms: list[float] = []
    for _ in range(max(1, benchmark_runs)):
        t0 = time.perf_counter()
        _ = _infer(single_tensor).numpy()
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Measure batch throughput across the test tensor after warm-up.
    batch_tensor = tf.convert_to_tensor(X_sample, dtype=tf.float32)
    n_samples = int(X_sample.shape[0])
    _ = _infer(batch_tensor[: min(batch_size, n_samples)]).numpy()

    batch_runs = 5
    batch_durations: list[float] = []
    for _ in range(batch_runs):
        t0 = time.perf_counter()
        for start in range(0, n_samples, batch_size):
            _ = _infer(batch_tensor[start : start + batch_size]).numpy()
        batch_durations.append(time.perf_counter() - t0)

    mean_batch_sec = float(np.mean(batch_durations))
    return {
        "single_latency_ms": float(np.mean(single_times_ms)),
        "single_latency_std_ms": float(np.std(single_times_ms)),
        "batch_throughput_sps": float(n_samples / mean_batch_sec) if mean_batch_sec > 0 else float("nan"),
        "batch_latency_ms_per_sample": float((mean_batch_sec * 1000.0) / n_samples),
    }


def predict_probabilities(
    model: tf.keras.Model,
    X: np.ndarray,
    batch_size: int = 32,
) -> np.ndarray:
    """Run direct batched forward pass without retraining or predict() overhead."""
    tensor = tf.convert_to_tensor(X, dtype=tf.float32)
    outputs = [
        model(tensor[start : start + batch_size], training=False).numpy()
        for start in range(0, len(X), batch_size)
    ]
    return np.concatenate(outputs, axis=0).reshape(-1)


def _plot_bar_metric(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
    color: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(df["model_name"], df[metric_col], color=color, width=0.55, edgecolor="#222222")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, df[metric_col]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            float(val) + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Non-PC (0)", "PC (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=f"Confusion Matrix — {model_name} (Test Set)",
    )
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
                fontsize=10.5,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_and_pr_curves(
    eval_results: list[dict[str, Any]],
    y_test: np.ndarray,
    plots_dir: Path,
) -> None:
    colors = ["#1b7837", "#2166ac", "#d95f02", "#7570b3", "#e7298a"]

    # ROC curves
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    for res, color in zip(eval_results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.0,
            label=f"{res['model_name']} (ROC-AUC = {res['roc_auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Random Chance (0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (PC Recall)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves — Held-Out Test Set")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Precision-Recall curves
    baseline_prevalence = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    for res, color in zip(eval_results, colors):
        prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
        ax.plot(
            rec,
            prec,
            color=color,
            linewidth=2.0,
            label=f"{res['model_name']} (PR-AUC = {res['pr_auc']:.4f})",
        )
    ax.axhline(
        baseline_prevalence,
        color="black",
        linestyle="--",
        linewidth=1.0,
        alpha=0.6,
        label=f"No-Skill Prevalence ({baseline_prevalence:.3f})",
    )
    ax.set_xlabel("Recall (Planet Candidate)")
    ax.set_ylabel("Precision (Planet Candidate)")
    ax.set_title("Precision-Recall Curves — Held-Out Test Set")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / "precision_recall_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_inference_performance(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    bars0 = axes[0].bar(
        df["model_name"],
        df["single_latency_ms"],
        yerr=df["single_latency_std_ms"],
        capsize=4,
        color="#2b8cbe",
        width=0.55,
        edgecolor="#222222",
    )
    axes[0].set_ylabel("Latency (ms / sample)")
    axes[0].set_title("Single-Sample Inference Latency (Lower is Better)")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars0, df["single_latency_ms"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            float(val) + 0.4,
            f"{val:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    bars1 = axes[1].bar(
        df["model_name"],
        df["batch_throughput_sps"],
        color="#41ab5d",
        width=0.55,
        edgecolor="#222222",
    )
    axes[1].set_ylabel("Throughput (samples / sec)")
    axes[1].set_title("Batched Inference Throughput (Higher is Better)")
    axes[1].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars1, df["batch_throughput_sps"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            float(val) + max(df["batch_throughput_sps"]) * 0.02,
            f"{val:.0f}/s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle("Baseline Inference Performance on CPU", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_saved_models(
    model_specs: list[tuple[str, str, Path]] | None = None,
    cfg: dict[str, Any] | None = None,
    splits: dict[str, Any] | None = None,
    generate_plots: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate saved .keras models on the locked held-out test set and write artifacts."""
    cfg = cfg or load_config()
    set_global_seed(int(cfg["project"]["seed"]), enable_tf=True)
    splits = splits or load_dataset_splits(cfg)

    X_test, y_test = splits["X_test"], splits["y_test"]
    raw_labels_test = splits.get("raw_labels_test")
    train_cfg = cfg["training"]
    threshold = float(train_cfg.get("prediction_threshold", 0.5))
    batch_size = int(train_cfg["batch_size"])
    warmup_runs = int(train_cfg.get("latency_warmup_runs", 10))
    benchmark_runs = int(train_cfg.get("latency_benchmark_runs", 100))

    baselines_dir = resolve_path(cfg["outputs"]["baselines_dir"])
    manifest_path = resolve_path(cfg["outputs"]["weights_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    if model_specs is None:
        model_specs = [
            (key, BASELINE_DISPLAY_NAMES[key], baselines_dir / f"{key}_best.keras")
            for key in ("cnn", "lstm", "gru", "bilstm")
        ]

    eval_results: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for key, display_name, weight_path in model_specs:
        model = load_keras_model(weight_path)
        y_prob = predict_probabilities(model, X_test, batch_size=batch_size)
        cls_metrics = compute_classification_metrics(y_test, y_prob, threshold=threshold)
        lat_metrics = measure_inference_latency(
            model,
            X_test,
            warmup_runs=warmup_runs,
            benchmark_runs=benchmark_runs,
            batch_size=batch_size,
        )
        params = count_model_parameters(model)
        size_mb = weight_path.stat().st_size / (1024 * 1024)

        manifest_entry = manifest.get("baselines", {}).get(key, {})

        # Optional AFP vs NTP false-positive breakdown on test set
        fp_afp = fp_ntp = 0
        if raw_labels_test is not None:
            y_pred = (y_prob >= threshold).astype(np.int32)
            fp_afp = int(np.sum((y_pred == 1) & (raw_labels_test == "AFP")))
            fp_ntp = int(np.sum((y_pred == 1) & (raw_labels_test == "NTP")))

        row = {
            "model_key": key,
            "model_name": display_name,
            "total_params": params["total_params"],
            "params_m": round(params["total_params"] / 1_000_000.0, 6),
            "model_size_mb": round(size_mb, 4),
            "best_val_epoch": manifest_entry.get("best_val_epoch"),
            "best_val_loss": manifest_entry.get("best_val_loss"),
            "accuracy": round(cls_metrics["accuracy"], 4),
            "macro_precision": round(cls_metrics["macro_precision"], 4),
            "weighted_precision": round(cls_metrics["weighted_precision"], 4),
            "macro_recall": round(cls_metrics["macro_recall"], 4),
            "weighted_recall": round(cls_metrics["weighted_recall"], 4),
            "macro_f1": round(cls_metrics["macro_f1"], 4),
            "weighted_f1": round(cls_metrics["weighted_f1"], 4),
            "pc_precision": round(cls_metrics["pc_precision"], 4),
            "pc_recall": round(cls_metrics["pc_recall"], 4),
            "pc_f1": round(cls_metrics["pc_f1"], 4),
            "roc_auc": round(cls_metrics["roc_auc"], 4),
            "pr_auc": round(cls_metrics["pr_auc"], 4),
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

    df = pd.DataFrame(rows)
    table_path = resolve_path(cfg["outputs"]["metrics_table"])
    table_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(table_path, index=False)

    if generate_plots:
        plots_dir = resolve_path(cfg["outputs"]["plots_dir"])
        plots_dir.mkdir(parents=True, exist_ok=True)
        _plot_bar_metric(
            df,
            "accuracy",
            "Held-Out Test Accuracy Comparison",
            "Accuracy",
            plots_dir / "accuracy_comparison.png",
            "#4c72b0",
        )
        _plot_bar_metric(
            df,
            "macro_f1",
            "Held-Out Test Macro-F1 Comparison",
            "Macro-F1 Score",
            plots_dir / "macro_f1_comparison.png",
            "#dd8452",
        )
        for res in eval_results:
            _plot_confusion_matrix(
                res["confusion_matrix"],
                res["model_name"],
                plots_dir / f"confusion_matrix_{res['model_key']}.png",
            )
        _plot_roc_and_pr_curves(eval_results, y_test, plots_dir)
        _plot_inference_performance(df, plots_dir / "inference_performance.png")

    return df, eval_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation.")
    args = parser.parse_args()

    cfg = load_config()
    df, _ = evaluate_saved_models(cfg=cfg, generate_plots=not args.no_plots)
    print("\n=== Held-Out Test Set Benchmark (N=2358, Threshold=0.5) ===")
    display_cols = [
        "model_name",
        "total_params",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "roc_auc",
        "pr_auc",
        "single_latency_ms",
        "batch_throughput_sps",
    ]
    print(df[display_cols].to_string(index=False))
    print(f"\nSaved metrics table to: {resolve_path(cfg['outputs']['metrics_table'])}")


if __name__ == "__main__":
    main()
