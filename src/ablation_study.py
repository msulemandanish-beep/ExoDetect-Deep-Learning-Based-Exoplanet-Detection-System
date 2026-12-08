"""Controlled sequential ablation study for ExoDetect Week 2 (Stage 4).

Isolates the individual validation contributions of Residual connections,
Squeeze-and-Excitation (SE) channel attention, and Binary Focal Loss on the
locked training/validation splits without accessing the held-out test split.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src import load_config, resolve_path, set_global_seed
from src.metrics import compute_classification_metrics
from src.proposed_model import (
    BinaryFocalLoss,
    build_focal_loss,
    build_proposed_model_from_config,
    count_model_parameters,
    load_proposed_model,
)
from src.train_proposed import (
    _compute_device_label,
    _to_repo_relative,
    load_train_val_splits,
    resolve_proposed_training_config,
)


def get_ablation_variants(cfg: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Return ordered controlled ablation variant specs from centralized config."""
    cfg = cfg or load_config()
    variants = cfg.get("ablation", {}).get("variants", {})
    if not variants:
        raise ValueError("Missing ablation.variants configuration in config.yaml.")
    return {key: dict(spec) for key, spec in variants.items()}


def _build_loss_for_variant(use_focal_loss: bool, cfg: dict[str, Any]) -> tuple[tf.keras.losses.Loss, dict[str, Any]]:
    if use_focal_loss:
        loss_fn = build_focal_loss(cfg)
        meta = {
            "name": "BinaryFocalLoss",
            "gamma": loss_fn.gamma,
            "alpha": loss_fn.alpha,
            "from_logits": loss_fn.from_logits,
        }
        return loss_fn, meta
    loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
    meta = {
        "name": "BinaryCrossentropy",
        "from_logits": False,
    }
    return loss_fn, meta


def update_ablation_weights_manifest(
    manifest_path: Path,
    variant_key: str,
    variant_entry: dict[str, Any],
    cfg: dict[str, Any],
    data_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Update weights_manifest.json['ablations'][variant_key] preserving baselines and proposed."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}

    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    manifest.setdefault("project", cfg["project"]["name"])
    manifest.setdefault("version", cfg["project"]["version"])
    manifest.setdefault("dataset_split_id", data_manifest.get("split_id"))
    manifest.setdefault("random_seed", int(cfg["project"]["seed"]))
    manifest.setdefault(
        "input_shape",
        [int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])],
    )
    manifest.setdefault("class_map", {k: int(v) for k, v in cfg["data"]["class_map"].items()})
    manifest.setdefault(
        "preprocessors",
        {
            "class_map": _to_repo_relative(prep_dir / "class_map.json"),
            "split_indices": _to_repo_relative(prep_dir / "split_indices.npz"),
            "data_manifest": _to_repo_relative(prep_dir / "data_manifest.json"),
            "scaler": None,
        },
    )
    manifest.setdefault("ablations", {})
    manifest["ablations"][variant_key] = variant_entry

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _loss_display_name(use_focal_loss: bool, loss_meta: dict[str, Any]) -> str:
    if use_focal_loss:
        return f"BinaryFocalLoss(gamma={loss_meta['gamma']}, alpha={loss_meta['alpha']})"
    return "BinaryCrossentropy()"


def plot_ablation_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot unbiased full-scale validation metrics and deltas relative to Variant A."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("val_accuracy", "Accuracy"),
        ("val_macro_f1", "Macro-F1"),
        ("val_pc_precision", "PC Precision"),
        ("val_pc_recall", "PC Recall"),
        ("val_roc_auc", "ROC-AUC"),
        ("val_pr_auc", "PR-AUC"),
    ]
    labels = results_df["short_label"].tolist() if "short_label" in results_df.columns else results_df["variant_name"].tolist()
    colors = ["#1b7837", "#2166ac", "#d95f02", "#7570b3"]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2))

    # Panel A: Grouped Validation Performance (0..1.08 scale to avoid misleading truncation)
    x = np.arange(len(metrics))
    n_var = len(results_df)
    width = 0.76 / max(n_var, 1)
    for idx, row in enumerate(results_df.itertuples(index=False)):
        vals = [float(getattr(row, col)) for col, _ in metrics]
        offset = (idx - (n_var - 1) / 2.0) * width
        bars = axes[0].bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=labels[idx],
            color=colors[idx % len(colors)],
            edgecolor="#222222",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m[1] for m in metrics], rotation=15)
    axes[0].set_ylim(0.0, 1.24)
    axes[0].set_ylabel("Validation Score (Full 0–1 Scale)")
    axes[0].set_title("Validation Performance Across Ablation Variants")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True)

    # Panel B: Metric Deltas Relative to Full Variant A
    ref_row = results_df.iloc[0]
    non_ref = results_df.iloc[1:]
    if len(non_ref) > 0:
        x_b = np.arange(len(metrics))
        m_var = len(non_ref)
        w_b = 0.72 / max(m_var, 1)
        all_deltas: list[float] = []
        for idx, row in enumerate(non_ref.itertuples(index=False), start=1):
            deltas = [float(getattr(row, col)) - float(ref_row[col]) for col, _ in metrics]
            all_deltas.extend(deltas)
            offset = ((idx - 1) - (m_var - 1) / 2.0) * w_b
            bars = axes[1].bar(
                x_b + offset,
                deltas,
                width=w_b * 0.92,
                label=f"{labels[idx]} - {labels[0]}",
                color=colors[idx % len(colors)],
                edgecolor="#222222",
                linewidth=0.6,
            )
            for bar, dv in zip(bars, deltas):
                va = "bottom" if dv >= 0 else "top"
                pad = 0.0015 if dv >= 0 else -0.0015
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    dv + pad,
                    f"{dv:+.3f}",
                    ha="center",
                    va=va,
                    fontsize=7.2,
                    rotation=90,
                )
        max_abs = max(max((abs(d) for d in all_deltas), default=0.05), 0.025)
        axes[1].set_ylim(-max_abs * 1.45, max_abs * 1.45)
        axes[1].axhline(0.0, color="#111827", linewidth=1.0, linestyle="--")
        axes[1].set_xticks(x_b)
        axes[1].set_xticklabels([m[1] for m in metrics], rotation=15)
        axes[1].set_ylabel("Validation Metric Delta vs. Variant A")
        axes[1].set_title("Component Impact (Delta Relative to Full Proposed Model)")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].legend(loc="best", fontsize=8.0)
    else:
        axes[1].axis("off")

    fig.suptitle(
        "ExoDetect Controlled Ablation Study — Validation Comparison (N = 2,358)",
        fontsize=12.5,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_single_ablation_variant(
    variant_key: str,
    variant_spec: dict[str, Any],
    cfg: dict[str, Any],
    train_val_data: dict[str, Any],
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Train, validate, save, reload-verify, and log one ablation variant sequentially."""
    seed = int(cfg["project"]["seed"])
    train_cfg = resolve_proposed_training_config(cfg)
    if bool(cfg.get("ablation", {}).get("use_class_weights", False)):
        raise ValueError("Controlled ablation requires use_class_weights=False across all four variants.")

    ablations_dir = resolve_path(cfg["outputs"].get("ablations_dir", "saved_models/ablations"))
    histories_dir = resolve_path(cfg["outputs"].get("ablation_histories_dir", "experiments/ablation_histories"))
    manifest_path = resolve_path(cfg["outputs"]["weights_manifest"])
    ablations_dir.mkdir(parents=True, exist_ok=True)
    histories_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ablations_dir / str(variant_spec["checkpoint_name"])
    hist_csv_path = histories_dir / f"{variant_key}_history.csv"
    summary_json_path = histories_dir / f"{variant_key}_summary.json"

    if skip_existing and ckpt_path.exists() and hist_csv_path.exists() and summary_json_path.exists():
        print(f"Skipping ablation variant '{variant_key}' (existing checkpoint & summary found).", flush=True)
        return json.loads(summary_json_path.read_text(encoding="utf-8"))

    X_train = train_val_data["X_train"]
    y_train = train_val_data["y_train"]
    X_val = train_val_data["X_val"]
    y_val = train_val_data["y_val"]
    data_manifest = train_val_data["manifest"]

    use_residual = bool(variant_spec["use_residual"])
    use_se = bool(variant_spec["use_se"])
    use_focal_loss = bool(variant_spec["use_focal_loss"])

    tf.keras.backend.clear_session()
    set_global_seed(seed, enable_tf=True)

    model = build_proposed_model_from_config(
        cfg,
        use_residual=use_residual,
        use_se=use_se,
        name=f"ablation_{variant_key}",
    )
    loss_fn, loss_meta = _build_loss_for_variant(use_focal_loss=use_focal_loss, cfg=cfg)

    lr = float(train_cfg.get("learning_rate", 0.001))
    clipnorm = train_cfg.get("clipnorm", 1.0)
    batch_size = int(train_cfg.get("batch_size", 32))
    max_epochs = int(train_cfg.get("max_epochs", 50))
    patience = int(train_cfg.get("early_stopping_patience", 7))
    monitor = str(train_cfg.get("early_stopping_monitor", "val_loss"))
    threshold = float(train_cfg.get("prediction_threshold", 0.5))

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=lr,
        clipnorm=float(clipnorm) if clipnorm is not None else None,
    )
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor=monitor,
            save_best_only=True,
            verbose=1,
        ),
    ]

    device_label = _compute_device_label()
    loss_desc = _loss_display_name(use_focal_loss, loss_meta)
    print(
        f"\n=== Ablation Variant [{variant_key}]: {variant_spec['label']} on {device_label} ===",
        flush=True,
    )
    print(
        f"use_residual={use_residual} | use_se={use_se} | loss={loss_desc} | class_weight=None",
        flush=True,
    )

    t_start = time.perf_counter()
    fit_history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=max_epochs,
        batch_size=batch_size,
        class_weight=None,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )
    duration_sec = round(time.perf_counter() - t_start, 2)

    hist_dict = {k: [float(v) for v in vals] for k, vals in fit_history.history.items()}
    epochs_completed = len(hist_dict["val_loss"])
    history_df = pd.DataFrame(hist_dict)
    history_df.insert(0, "epoch", np.arange(1, epochs_completed + 1, dtype=np.int32))
    history_df.to_csv(hist_csv_path, index=False)

    best_idx = int(np.argmin(hist_dict["val_loss"]))
    best_epoch = best_idx + 1

    val_probs_mem = model.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1)
    reloaded = load_proposed_model(ckpt_path, compile_model=True)
    if use_focal_loss and not isinstance(reloaded.loss, BinaryFocalLoss):
        raise RuntimeError(f"Expected BinaryFocalLoss for {variant_key}, got {type(reloaded.loss)}.")
    if not use_focal_loss and not isinstance(reloaded.loss, tf.keras.losses.BinaryCrossentropy):
        raise RuntimeError(f"Expected BinaryCrossentropy for {variant_key}, got {type(reloaded.loss)}.")

    val_probs_reload = reloaded.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1)
    reload_max_diff = float(np.max(np.abs(val_probs_mem - val_probs_reload)))
    if reload_max_diff > 1e-4:
        raise RuntimeError(
            f"Reloaded ablation checkpoint {ckpt_path} differed by {reload_max_diff:.6e}."
        )

    val_metrics = compute_classification_metrics(y_val, val_probs_reload, threshold=threshold)
    params = count_model_parameters(reloaded)
    file_bytes = ckpt_path.stat().st_size
    size_mb = round(file_bytes / (1024 * 1024), 4)
    size_kb = round(file_bytes / 1024, 2)
    trained_at = datetime.now(timezone.utc).isoformat()

    row_summary = {
        "variant_key": variant_key,
        "variant_name": str(variant_spec["label"]),
        "short_label": str(variant_spec.get("short_label", variant_key)),
        "residual_enabled": use_residual,
        "se_enabled": use_se,
        "removed_component": str(variant_spec.get("removed_component", "")),
        "loss_function": loss_desc,
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "non_trainable_params": params["non_trainable_params"],
        "epochs_completed": epochs_completed,
        "best_epoch": best_epoch,
        "best_val_loss": round(hist_dict["val_loss"][best_idx], 6),
        "final_val_loss": round(hist_dict["val_loss"][-1], 6),
        "val_accuracy": round(val_metrics["accuracy"], 6),
        "val_macro_precision": round(val_metrics["macro_precision"], 6),
        "val_macro_recall": round(val_metrics["macro_recall"], 6),
        "val_macro_f1": round(val_metrics["macro_f1"], 6),
        "val_pc_precision": round(val_metrics["pc_precision"], 6),
        "val_pc_recall": round(val_metrics["pc_recall"], 6),
        "val_roc_auc": round(val_metrics["roc_auc"], 6),
        "val_pr_auc": round(val_metrics["pr_auc"], 6),
        "training_duration_sec": duration_sec,
        "checkpoint_size_mb": size_mb,
        "checkpoint_size_kb": size_kb,
        "checkpoint_path": _to_repo_relative(ckpt_path),
        "history_csv_path": _to_repo_relative(hist_csv_path),
        "reload_max_abs_diff": reload_max_diff,
        "trained_at_utc": trained_at,
    }
    summary_json_path.write_text(json.dumps(row_summary, indent=2), encoding="utf-8")

    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    manifest_entry = {
        "variant_key": variant_key,
        "model_name": str(variant_spec["label"]),
        "model_type": "Ablation Study Variant",
        "architecture": reloaded.name,
        "use_residual": use_residual,
        "use_se": use_se,
        "removed_component": str(variant_spec.get("removed_component", "")),
        "filename": ckpt_path.name,
        "relative_path": _to_repo_relative(ckpt_path),
        "history_csv_path": _to_repo_relative(hist_csv_path),
        "framework": "tensorflow/keras",
        "framework_version": tf.__version__,
        "input_shape": [int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])],
        "output_shape": [1],
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "non_trainable_params": params["non_trainable_params"],
        "file_size_mb": size_mb,
        "file_size_kb": size_kb,
        "epochs_completed": epochs_completed,
        "best_val_epoch": best_epoch,
        "best_train_loss": round(hist_dict["loss"][best_idx], 6),
        "best_val_loss": row_summary["best_val_loss"],
        "best_val_accuracy": row_summary["val_accuracy"],
        "best_val_precision_macro": row_summary["val_macro_precision"],
        "best_val_recall_macro": row_summary["val_macro_recall"],
        "best_val_macro_f1": row_summary["val_macro_f1"],
        "best_val_pc_precision": row_summary["val_pc_precision"],
        "best_val_pc_recall": row_summary["val_pc_recall"],
        "best_val_auc": row_summary["val_roc_auc"],
        "best_val_pr_auc": row_summary["val_pr_auc"],
        "training_duration_sec": duration_sec,
        "trained_at_utc": trained_at,
        "reload_verified": True,
        "reload_max_abs_diff": reload_max_diff,
        "random_seed": seed,
        "split_id": data_manifest.get("split_id"),
        "preprocessors": {
            "class_map": _to_repo_relative(prep_dir / "class_map.json"),
            "split_indices": _to_repo_relative(prep_dir / "split_indices.npz"),
            "data_manifest": _to_repo_relative(prep_dir / "data_manifest.json"),
            "scaler": None,
        },
        "loss_config": loss_meta,
        "training_config": {
            "optimizer": str(train_cfg.get("optimizer", "adam")),
            "learning_rate": lr,
            "clipnorm": float(clipnorm) if clipnorm is not None else None,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "early_stopping_monitor": monitor,
            "prediction_threshold": threshold,
            "use_class_weights": False,
            "class_weights_applied": None,
            "device": device_label,
        },
    }
    update_ablation_weights_manifest(manifest_path, variant_key, manifest_entry, cfg, data_manifest)

    print(
        f"Finished {variant_key}: epochs={epochs_completed}, best_epoch={best_epoch}, "
        f"best_val_loss={row_summary['best_val_loss']:.4f}, val_acc={row_summary['val_accuracy']:.4f}, "
        f"val_macro_f1={row_summary['val_macro_f1']:.4f}, val_pr_auc={row_summary['val_pr_auc']:.4f}, "
        f"time={duration_sec:.1f}s",
        flush=True,
    )

    del model, reloaded
    tf.keras.backend.clear_session()
    gc.collect()
    return row_summary


def compare_stage3_with_variant_a(
    cfg: dict[str, Any],
    train_val_data: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare Stage 3 best_model.keras vs Variant A checkpoint on validation data only."""
    proposed_path = resolve_path(cfg["outputs"].get("proposed_dir", "saved_models/proposed")) / "best_model.keras"
    variant_a_ckpt = (
        resolve_path(cfg["outputs"].get("ablations_dir", "saved_models/ablations"))
        / "full_res_se_focal.keras"
    )
    if not (proposed_path.exists() and variant_a_ckpt.exists()):
        return None

    X_val = train_val_data["X_val"]
    y_val = train_val_data["y_val"]
    train_cfg = resolve_proposed_training_config(cfg)
    batch_size = int(train_cfg.get("batch_size", 32))
    threshold = float(train_cfg.get("prediction_threshold", 0.5))

    m_stage3 = load_proposed_model(proposed_path, compile_model=True)
    m_var_a = load_proposed_model(variant_a_ckpt, compile_model=True)

    p_stage3 = m_stage3.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1)
    p_var_a = m_var_a.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1)

    max_diff = float(np.max(np.abs(p_stage3 - p_var_a)))
    mean_diff = float(np.mean(np.abs(p_stage3 - p_var_a)))
    pred_agree = float(np.mean((p_stage3 >= threshold) == (p_var_a >= threshold)))

    m3 = compute_classification_metrics(y_val, p_stage3, threshold=threshold)
    ma = compute_classification_metrics(y_val, p_var_a, threshold=threshold)

    del m_stage3, m_var_a
    tf.keras.backend.clear_session()
    gc.collect()

    return {
        "max_abs_prob_diff": max_diff,
        "mean_abs_prob_diff": mean_diff,
        "label_agreement_rate": pred_agree,
        "stage3_val_macro_f1": round(m3["macro_f1"], 6),
        "variant_a_val_macro_f1": round(ma["macro_f1"], 6),
        "stage3_val_pr_auc": round(m3["pr_auc"], 6),
        "variant_a_val_pr_auc": round(ma["pr_auc"], 6),
    }


def run_ablation_study(
    cfg: dict[str, Any] | None = None,
    train_val_data: dict[str, Any] | None = None,
    variant_keys: list[str] | None = None,
    skip_existing: bool = False,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run all four controlled ablation variants sequentially and persist results."""
    cfg = cfg or load_config()
    variants = get_ablation_variants(cfg)
    selected_keys = variant_keys or list(variants.keys())
    for key in selected_keys:
        if key not in variants:
            raise ValueError(f"Unknown ablation variant '{key}'. Choose from {list(variants.keys())}.")

    train_val_data = train_val_data or load_train_val_splits(cfg)
    results_csv_path = resolve_path(
        cfg["outputs"].get("ablation_results_csv", "experiments/lab4_ablation_results.csv")
    )
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    plots_dir = resolve_path(cfg["outputs"].get("plots_dir", "experiments/plots"))
    comparison_plot_path = plots_dir / "lab4_ablation_comparison.png"

    rows: list[dict[str, Any]] = []
    for key in selected_keys:
        row = run_single_ablation_variant(
            variant_key=key,
            variant_spec=variants[key],
            cfg=cfg,
            train_val_data=train_val_data,
            skip_existing=skip_existing,
        )
        rows.append(row)
        # Save partial progress after each completed variant (resource safety).
        partial_df = pd.DataFrame(rows)
        partial_df.to_csv(results_csv_path, index=False)

    results_df = pd.DataFrame(rows)
    if generate_plots and len(results_df) > 0:
        plot_ablation_comparison(results_df, comparison_plot_path)

    stage3_cmp = None
    if "full_res_se_focal" in selected_keys:
        stage3_cmp = compare_stage3_with_variant_a(cfg, train_val_data)

    return {
        "results_df": results_df,
        "results_csv_path": str(results_csv_path),
        "comparison_plot_path": str(comparison_plot_path) if generate_plots else None,
        "stage3_comparison": stage3_cmp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Optional single variant key to run; default runs all variants sequentially.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing checkpoint and summary JSON when already present.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating lab4_ablation_comparison.png.",
    )
    args = parser.parse_args()

    cfg = load_config()
    variant_keys = [args.variant] if args.variant else None
    out = run_ablation_study(
        cfg=cfg,
        variant_keys=variant_keys,
        skip_existing=args.skip_existing,
        generate_plots=not args.no_plots,
    )
    print(f"\nSaved ablation results table: {out['results_csv_path']}", flush=True)
    if out["comparison_plot_path"]:
        print(f"Saved ablation comparison plot: {out['comparison_plot_path']}", flush=True)
    if out["stage3_comparison"]:
        print(f"Stage 3 vs Variant A validation comparison: {out['stage3_comparison']}", flush=True)


if __name__ == "__main__":
    main()
