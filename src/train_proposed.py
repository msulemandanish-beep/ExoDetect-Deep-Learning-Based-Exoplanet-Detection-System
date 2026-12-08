"""Training pipeline for ExoDetect Week 2 Proposed Residual SE-Attention 1D CNN.

Trains `exodetect_res_se_cnn` strictly on the locked training and validation
splits without loading or evaluating the held-out test split.
"""

from __future__ import annotations

import argparse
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

from src import PROJECT_ROOT, load_config, resolve_path, set_global_seed
from src.data_pipeline import preprocess_local_views
from src.metrics import compute_classification_metrics
from src.proposed_model import (
    BinaryFocalLoss,
    build_focal_loss,
    build_proposed_model_from_config,
    count_model_parameters,
    load_proposed_model,
)


def _to_repo_relative(path: Path) -> str:
    if path.is_relative_to(PROJECT_ROOT):
        return path.relative_to(PROJECT_ROOT).as_posix()
    return str(path)


def _compute_device_label() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    return f"GPU ({len(gpus)} device)" if gpus else "CPU"


def resolve_proposed_training_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge Week 1 base training settings with Week 2 proposed_training settings."""
    merged = dict(cfg.get("training", {}))
    merged.update(cfg.get("proposed_training", {}))
    return merged


def load_train_val_splits(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load ONLY locked training and validation partitions without accessing test split."""
    cfg = cfg or load_config()
    cache_path = resolve_path(cfg["data"]["processed_dir"]) / "exoplanet_local_view.npz"
    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    split_path = prep_dir / "split_indices.npz"
    manifest_path = prep_dir / "data_manifest.json"

    for required in (cache_path, split_path, manifest_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Required locked preprocessing artifact missing: {required}. "
                "Do not regenerate splits inside Week 2 training."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(split_path, allow_pickle=False) as splits:
        train_idx = np.array(splits["train_idx"], dtype=np.int64)
        val_idx = np.array(splits["val_idx"], dtype=np.int64)
        train_kepids = np.array(splits["train_kepids"], dtype=np.int64)
        val_kepids = np.array(splits["val_kepids"], dtype=np.int64)

    overlap_idx = set(train_idx.tolist()) & set(val_idx.tolist())
    if overlap_idx:
        raise RuntimeError(f"Index leakage detected between train and val: {len(overlap_idx)} rows.")

    overlap_kepids = set(train_kepids.tolist()) & set(val_kepids.tolist())
    if overlap_kepids:
        raise RuntimeError(
            f"Target kepid leakage detected between train and val: {len(overlap_kepids)} stars."
        )

    with np.load(cache_path, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"]
        X_train_raw = X[train_idx]
        y_train = np.array(y[train_idx], dtype=np.int32)
        X_val_raw = X[val_idx]
        y_val = np.array(y[val_idx], dtype=np.int32)

    input_len = int(cfg["data"]["input_length"])
    channels = int(cfg["data"]["num_channels"])
    X_train = preprocess_local_views(X_train_raw, input_len, channels)
    X_val = preprocess_local_views(X_val_raw, input_len, channels)

    splits_meta = manifest.get("splits", {})
    if "train" in splits_meta and len(X_train) != int(splits_meta["train"]["count"]):
        raise RuntimeError(
            f"Train count mismatch: got {len(X_train)}, expected {splits_meta['train']['count']}."
        )
    if "val" in splits_meta and len(X_val) != int(splits_meta["val"]["count"]):
        raise RuntimeError(
            f"Validation count mismatch: got {len(X_val)}, expected {splits_meta['val']['count']}."
        )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "kepids_train": train_kepids,
        "kepids_val": val_kepids,
        "manifest": manifest,
    }


def plot_proposed_training_curves(
    history_df: pd.DataFrame,
    best_epoch: int,
    plots_dir: Path,
) -> dict[str, Path]:
    """Generate loss, accuracy, and combined training history plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"].to_numpy()
    best_row = history_df.loc[history_df["epoch"] == best_epoch].iloc[0]

    # 1. Focal Loss Plot
    loss_path = plots_dir / "lab4_proposed_loss.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(epochs, history_df["loss"], label="Train Focal Loss", color="#1d4ed8", linewidth=2.0)
    ax.plot(
        epochs,
        history_df["val_loss"],
        label="Validation Focal Loss",
        color="#d97706",
        linestyle="--",
        linewidth=2.0,
    )
    ax.axvline(
        best_epoch,
        color="#15803d",
        linestyle=":",
        linewidth=1.5,
        label=f"Best Epoch ({best_epoch}: val={best_row['val_loss']:.4f})",
    )
    ax.scatter([best_epoch], [float(best_row["val_loss"])], color="#15803d", zorder=5, s=45)
    ax.set_title("Proposed Model Training vs Validation Focal Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Focal Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Accuracy Plot
    acc_path = plots_dir / "lab4_proposed_accuracy.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(epochs, history_df["accuracy"], label="Train Accuracy", color="#1d4ed8", linewidth=2.0)
    ax.plot(
        epochs,
        history_df["val_accuracy"],
        label="Validation Accuracy",
        color="#d97706",
        linestyle="--",
        linewidth=2.0,
    )
    ax.axvline(
        best_epoch,
        color="#15803d",
        linestyle=":",
        linewidth=1.5,
        label=f"Best Epoch ({best_epoch}: val={best_row['val_accuracy']:.4f})",
    )
    ax.scatter([best_epoch], [float(best_row["val_accuracy"])], color="#15803d", zorder=5, s=45)
    ax.set_title("Proposed Model Training vs Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Accuracy")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Combined Training Overview (Loss, Accuracy, Val AUCs)
    overview_path = plots_dir / "lab4_proposed_history.png"
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    axes[0].plot(epochs, history_df["loss"], label="Train", color="#1d4ed8", linewidth=1.8)
    axes[0].plot(epochs, history_df["val_loss"], label="Val", color="#d97706", linestyle="--", linewidth=1.8)
    axes[0].axvline(best_epoch, color="#15803d", linestyle=":", linewidth=1.4)
    axes[0].set_title("Focal Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(epochs, history_df["accuracy"], label="Train", color="#1d4ed8", linewidth=1.8)
    axes[1].plot(epochs, history_df["val_accuracy"], label="Val", color="#d97706", linestyle="--", linewidth=1.8)
    axes[1].axvline(best_epoch, color="#15803d", linestyle=":", linewidth=1.4)
    axes[1].set_title("Binary Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)

    if "val_auc" in history_df.columns and "val_pr_auc" in history_df.columns:
        axes[2].plot(epochs, history_df["val_auc"], label="Val ROC-AUC", color="#7e22ce", linewidth=1.8)
        axes[2].plot(
            epochs,
            history_df["val_pr_auc"],
            label="Val PR-AUC",
            color="#0f766e",
            linestyle="-.",
            linewidth=1.8,
        )
        axes[2].axvline(best_epoch, color="#15803d", linestyle=":", linewidth=1.4, label=f"Best ({best_epoch})")
        axes[2].set_title("Validation Ranking Metrics")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("AUC")
        axes[2].grid(alpha=0.25)
        axes[2].legend(fontsize=8.5)
    else:
        axes[2].axis("off")

    fig.suptitle("ExoDetect Proposed Model (exodetect_res_se_cnn) Training History", fontsize=12.0, y=1.02)
    fig.tight_layout()
    fig.savefig(overview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "loss_plot": loss_path,
        "accuracy_plot": acc_path,
        "overview_plot": overview_path,
    }


def update_proposed_weights_manifest(
    manifest_path: Path,
    proposed_entry: dict[str, Any],
    cfg: dict[str, Any],
    data_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Add or update the 'proposed' section in weights_manifest.json preserving baselines."""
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
    manifest.setdefault(
        "class_map",
        {k: int(v) for k, v in cfg["data"]["class_map"].items()},
    )
    manifest.setdefault(
        "preprocessors",
        {
            "class_map": _to_repo_relative(prep_dir / "class_map.json"),
            "split_indices": _to_repo_relative(prep_dir / "split_indices.npz"),
            "data_manifest": _to_repo_relative(prep_dir / "data_manifest.json"),
            "scaler": None,
        },
    )
    manifest["proposed"] = proposed_entry

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def train_proposed_model(
    cfg: dict[str, Any] | None = None,
    train_val_data: dict[str, Any] | None = None,
    skip_existing: bool = False,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Train the full proposed Residual SE-Attention 1D CNN on train/val splits."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    train_cfg = resolve_proposed_training_config(cfg)
    p_cfg = cfg.get("proposed_model", {})

    proposed_dir = resolve_path(cfg["outputs"].get("proposed_dir", "saved_models/proposed"))
    proposed_dir.mkdir(parents=True, exist_ok=True)
    best_path = proposed_dir / "best_model.keras"
    history_csv_path = resolve_path(
        cfg["outputs"].get("proposed_history_csv", "experiments/lab4_proposed_history.csv")
    )
    history_csv_path.parent.mkdir(parents=True, exist_ok=True)
    plots_dir = resolve_path(cfg["outputs"].get("plots_dir", "experiments/plots"))
    manifest_path = resolve_path(cfg["outputs"]["weights_manifest"])

    if skip_existing and best_path.exists() and history_csv_path.exists():
        print(f"Skipping proposed training (existing artifacts at {best_path}).", flush=True)
        hist_df = pd.read_csv(history_csv_path)
        best_idx = int(hist_df["val_loss"].idxmin())
        best_epoch = int(hist_df.loc[best_idx, "epoch"])
        return {
            "skipped": True,
            "checkpoint_path": str(best_path),
            "history_csv_path": str(history_csv_path),
            "epochs_completed": int(len(hist_df)),
            "best_val_epoch": best_epoch,
            "best_val_loss": float(hist_df.loc[best_idx, "val_loss"]),
        }

    train_val_data = train_val_data or load_train_val_splits(cfg)
    X_train = train_val_data["X_train"]
    y_train = train_val_data["y_train"]
    X_val = train_val_data["X_val"]
    y_val = train_val_data["y_val"]
    data_manifest = train_val_data["manifest"]

    tf.keras.backend.clear_session()
    set_global_seed(seed, enable_tf=True)

    # Full proposed architecture strictly uses use_residual=True, use_se=True.
    model = build_proposed_model_from_config(cfg, use_residual=True, use_se=True)
    loss_fn = build_focal_loss(cfg)

    lr = float(train_cfg.get("learning_rate", 0.001))
    clipnorm = train_cfg.get("clipnorm", 1.0)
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

    use_class_weights = bool(
        train_cfg.get("use_class_weights", cfg.get("focal_loss", {}).get("use_class_weights", False))
    )
    if use_class_weights:
        raise ValueError(
            "Focal-loss training for proposed model must NOT double-apply balanced class_weight "
            "(BinaryFocalLoss alpha already handles class imbalance)."
        )

    monitor = str(train_cfg.get("early_stopping_monitor", "val_loss"))
    patience = int(train_cfg.get("early_stopping_patience", 7))
    batch_size = int(train_cfg.get("batch_size", 32))
    max_epochs = int(train_cfg.get("max_epochs", 50))
    threshold = float(train_cfg.get("prediction_threshold", 0.5))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_path),
            monitor=monitor,
            save_best_only=True,
            verbose=1,
        ),
    ]

    device_label = _compute_device_label()
    print(
        f"\n=== Training Proposed Model: {p_cfg.get('display_name', 'Residual SE-Attention CNN')} "
        f"({model.name}) on {device_label} ===",
        flush=True,
    )
    print(
        f"Train samples: {len(X_train)} | Val samples: {len(X_val)} | "
        f"Loss: BinaryFocalLoss(gamma={loss_fn.gamma}, alpha={loss_fn.alpha}) | class_weight=None",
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
    history_df.to_csv(history_csv_path, index=False)

    best_idx = int(np.argmin(hist_dict["val_loss"]))
    best_epoch = best_idx + 1

    # Verify saved checkpoint reproduces restored validation probabilities cleanly.
    val_probs_mem = model.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1)
    reloaded = load_proposed_model(best_path, compile_model=True)
    if not isinstance(reloaded.loss, BinaryFocalLoss):
        raise RuntimeError(f"Expected BinaryFocalLoss on reload, got {type(reloaded.loss)}.")
    val_probs_reload = reloaded.predict(X_val, batch_size=batch_size, verbose=0).reshape(-1)
    reload_max_diff = float(np.max(np.abs(val_probs_mem - val_probs_reload)))
    if reload_max_diff > 1e-4:
        raise RuntimeError(
            f"Reloaded checkpoint {best_path} differed from best in-memory weights by {reload_max_diff:.6e}."
        )

    val_metrics = compute_classification_metrics(y_val, val_probs_reload, threshold=threshold)
    params = count_model_parameters(reloaded)
    file_bytes = best_path.stat().st_size
    trained_at = datetime.now(timezone.utc).isoformat()

    plots: dict[str, Path] = {}
    if generate_plots:
        plots = plot_proposed_training_curves(
            history_df=history_df,
            best_epoch=best_epoch,
            plots_dir=plots_dir,
        )

    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    manifest_entry = {
        "model_key": "proposed",
        "model_name": str(p_cfg.get("display_name", "Residual SE-Attention CNN")),
        "model_type": "Residual SE-Attention 1D CNN",
        "architecture": reloaded.name,
        "architecture_description": (
            "1D Conv stem + two two-layer Residual Conv1D blocks (identity skip at 32ch, "
            "1x1 projection skip at 64ch) + Squeeze-and-Excitation channel attention + GAP + Dense head"
        ),
        "filename": best_path.name,
        "relative_path": _to_repo_relative(best_path),
        "history_csv_path": _to_repo_relative(history_csv_path),
        "framework": "tensorflow/keras",
        "framework_version": tf.__version__,
        "input_shape": [int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])],
        "output_shape": [1],
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "non_trainable_params": params["non_trainable_params"],
        "file_size_mb": round(file_bytes / (1024 * 1024), 4),
        "file_size_kb": round(file_bytes / 1024, 2),
        "epochs_completed": epochs_completed,
        "best_val_epoch": best_epoch,
        "best_train_loss": round(hist_dict["loss"][best_idx], 6),
        "best_val_loss": round(hist_dict["val_loss"][best_idx], 6),
        "final_train_loss": round(hist_dict["loss"][-1], 6),
        "final_val_loss": round(hist_dict["val_loss"][-1], 6),
        "best_train_accuracy": round(hist_dict["accuracy"][best_idx], 6),
        "best_val_accuracy": round(val_metrics["accuracy"], 6),
        "best_val_precision_macro": round(val_metrics["macro_precision"], 6),
        "best_val_recall_macro": round(val_metrics["macro_recall"], 6),
        "best_val_macro_f1": round(val_metrics["macro_f1"], 6),
        "best_val_pc_precision": round(val_metrics["pc_precision"], 6),
        "best_val_pc_recall": round(val_metrics["pc_recall"], 6),
        "best_val_auc": round(val_metrics["roc_auc"], 6),
        "best_val_pr_auc": round(val_metrics["pr_auc"], 6),
        "training_duration_sec": duration_sec,
        "trained_at_utc": trained_at,
        "reload_verified": True,
        "reload_max_abs_diff": reload_max_diff,
        "random_seed": seed,
        "split_id": data_manifest.get("split_id"),
        "class_map": {k: int(v) for k, v in cfg["data"]["class_map"].items()},
        "preprocessors": {
            "class_map": _to_repo_relative(prep_dir / "class_map.json"),
            "split_indices": _to_repo_relative(prep_dir / "split_indices.npz"),
            "data_manifest": _to_repo_relative(prep_dir / "data_manifest.json"),
            "scaler": None,
        },
        "loss_config": {
            "name": "BinaryFocalLoss",
            "gamma": loss_fn.gamma,
            "alpha": loss_fn.alpha,
            "from_logits": loss_fn.from_logits,
        },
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
    update_proposed_weights_manifest(manifest_path, manifest_entry, cfg, data_manifest)

    print(
        f"Finished Proposed Model: epochs={epochs_completed}, best_epoch={best_epoch}, "
        f"best_val_loss={manifest_entry['best_val_loss']:.4f}, "
        f"val_acc={manifest_entry['best_val_accuracy']:.4f}, "
        f"val_macro_f1={manifest_entry['best_val_macro_f1']:.4f}, "
        f"val_auc={manifest_entry['best_val_auc']:.4f}, "
        f"val_pr_auc={manifest_entry['best_val_pr_auc']:.4f}, "
        f"time={duration_sec:.1f}s",
        flush=True,
    )

    del model, reloaded
    tf.keras.backend.clear_session()

    return {
        "skipped": False,
        "checkpoint_path": str(best_path),
        "history_csv_path": str(history_csv_path),
        "plots": {k: str(v) for k, v in plots.items()},
        "manifest_entry": manifest_entry,
        "history": hist_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training if best_model.keras and lab4_proposed_history.csv already exist.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating training curve PNG plots.",
    )
    args = parser.parse_args()

    cfg = load_config()
    train_proposed_model(
        cfg=cfg,
        skip_existing=args.skip_existing,
        generate_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()
