"""Training pipeline for all four Week 1 baseline architectures."""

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
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from src import PROJECT_ROOT, load_config, resolve_path, set_global_seed
from src.baselines import (
    BASELINE_BUILDERS,
    BASELINE_DISPLAY_NAMES,
    build_baseline_model,
    count_model_parameters,
    load_keras_model,
)
from src.data_pipeline import load_dataset_splits


def _to_repo_relative(path: Path) -> str:
    if path.is_relative_to(PROJECT_ROOT):
        return path.relative_to(PROJECT_ROOT).as_posix()
    return str(path)


def _compute_device_label() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    return f"GPU ({len(gpus)} device)" if gpus else "CPU"


def update_weights_manifest(
    manifest_path: Path,
    model_key: str,
    model_entry: dict[str, Any],
    cfg: dict[str, Any],
    data_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Insert or update one baseline entry inside saved_models/weights_manifest.json."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}

    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    manifest["project"] = cfg["project"]["name"]
    manifest["version"] = cfg["project"]["version"]
    manifest["dataset_split_id"] = data_manifest.get("split_id")
    manifest["random_seed"] = int(cfg["project"]["seed"])
    manifest["input_shape"] = [
        int(cfg["data"]["input_length"]),
        int(cfg["data"]["num_channels"]),
    ]
    manifest["class_map"] = {k: int(v) for k, v in cfg["data"]["class_map"].items()}
    manifest["preprocessors"] = {
        "class_map": _to_repo_relative(prep_dir / "class_map.json"),
        "split_indices": _to_repo_relative(prep_dir / "split_indices.npz"),
        "data_manifest": _to_repo_relative(prep_dir / "data_manifest.json"),
        "scaler": None,
    }
    manifest.setdefault("baselines", {})
    manifest["baselines"][model_key] = model_entry

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def plot_training_histories(
    baselines_dir: Path,
    output_path: Path,
    model_keys: list[str] | None = None,
) -> Path | None:
    """Plot training vs validation loss curves for all available trained baselines."""
    keys = model_keys or list(BASELINE_BUILDERS.keys())
    histories: list[tuple[str, dict[str, Any]]] = []
    for key in keys:
        hist_file = baselines_dir / f"{key}_history.json"
        if hist_file.exists():
            histories.append((key, json.loads(hist_file.read_text(encoding="utf-8"))))

    if not histories:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_models = len(histories)
    ncols = 2 if n_models > 1 else 1
    nrows = (n_models + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 4.0 * nrows), squeeze=False)
    flat_axes = axes.flatten()

    for ax, (key, payload) in zip(flat_axes, histories):
        hist = payload["history"]
        epochs = np.arange(1, len(hist["loss"]) + 1)
        best_epoch = int(payload["best_val_epoch"])
        best_val_loss = float(payload["best_val_loss"])

        ax.plot(epochs, hist["loss"], label="Train Loss", color="#1f77b4", linewidth=1.8)
        ax.plot(epochs, hist["val_loss"], label="Val Loss", color="#d95f02", linestyle="--", linewidth=1.8)
        ax.axvline(best_epoch, color="#2ca02c", linestyle=":", linewidth=1.4, label=f"Best Epoch ({best_epoch})")
        ax.scatter([best_epoch], [best_val_loss], color="#2ca02c", zorder=5, s=40)
        ax.set_title(
            f"{BASELINE_DISPLAY_NAMES.get(key, key)} (Val AUC={payload['best_val_auc']:.3f}, "
            f"Val F1={payload['best_val_macro_f1']:.3f})",
            fontsize=10.5,
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary Cross-Entropy Loss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    for ax in flat_axes[n_models:]:
        ax.axis("off")

    fig.suptitle("Baseline Training and Validation Loss Curves", fontsize=12.5, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def train_single_baseline(
    model_name: str,
    cfg: dict[str, Any] | None = None,
    splits: dict[str, Any] | None = None,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Train one baseline model on the locked train/val splits and record manifest."""
    key = model_name.lower()
    if key not in BASELINE_BUILDERS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(BASELINE_BUILDERS)}.")

    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    train_cfg = cfg["training"]

    baselines_dir = resolve_path(cfg["outputs"]["baselines_dir"])
    baselines_dir.mkdir(parents=True, exist_ok=True)
    best_path = baselines_dir / f"{key}_best.keras"
    history_path = baselines_dir / f"{key}_history.json"
    manifest_path = resolve_path(cfg["outputs"]["weights_manifest"])

    if skip_existing and best_path.exists() and history_path.exists():
        print(f"Skipping {key} (checkpoint and history already exist at {best_path}).")
        return json.loads(history_path.read_text(encoding="utf-8"))

    splits = splits or load_dataset_splits(cfg)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    class_weights = splits["class_weights"]
    data_manifest = splits["manifest"]

    tf.keras.backend.clear_session()
    set_global_seed(seed, enable_tf=True)

    model = build_baseline_model(key, cfg=cfg)
    lr = float(train_cfg["learning_rate"])
    clipnorm = train_cfg.get("clipnorm")
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=lr,
        clipnorm=float(clipnorm) if clipnorm is not None else None,
    )
    model.compile(
        optimizer=optimizer,
        loss=train_cfg["loss"],
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )

    patience = int(train_cfg["early_stopping_patience"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=train_cfg["early_stopping_monitor"],
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_path),
            monitor=train_cfg["early_stopping_monitor"],
            save_best_only=True,
            verbose=1,
        ),
    ]

    print(f"\n=== Training Baseline: {BASELINE_DISPLAY_NAMES[key]} ({model.name}) on {_compute_device_label()} ===", flush=True)
    t_start = time.perf_counter()
    fit_history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=int(train_cfg["max_epochs"]),
        batch_size=int(train_cfg["batch_size"]),
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )
    duration_sec = round(time.perf_counter() - t_start, 2)

    hist_dict = {
        metric: [float(v) for v in vals] for metric, vals in fit_history.history.items()
    }
    best_idx = int(np.argmin(hist_dict["val_loss"]))
    best_epoch = best_idx + 1
    epochs_completed = len(hist_dict["val_loss"])

    # Verify saved .keras checkpoint reloads cleanly and reproduces validation probabilities.
    val_probs_mem = model.predict(X_val, batch_size=int(train_cfg["batch_size"]), verbose=0).reshape(-1)
    reloaded = load_keras_model(best_path)
    val_probs_reload = reloaded.predict(X_val, batch_size=int(train_cfg["batch_size"]), verbose=0).reshape(-1)
    reload_max_diff = float(np.max(np.abs(val_probs_mem - val_probs_reload)))
    if reload_max_diff > 1e-4:
        raise RuntimeError(
            f"Reloaded checkpoint {best_path} differed from in-memory best model by {reload_max_diff:.6f}."
        )

    threshold = float(train_cfg.get("prediction_threshold", 0.5))
    val_preds = (val_probs_reload >= threshold).astype(np.int32)
    best_val_accuracy_reloaded = round(float(accuracy_score(y_val, val_preds)), 6)
    best_val_macro_f1 = round(float(f1_score(y_val, val_preds, average="macro", zero_division=0)), 6)

    params = count_model_parameters(reloaded)
    file_bytes = best_path.stat().st_size

    history_payload = {
        "model_key": key,
        "model_name": BASELINE_DISPLAY_NAMES[key],
        "architecture": reloaded.name,
        "epochs_completed": epochs_completed,
        "best_val_epoch": best_epoch,
        "best_train_loss": round(hist_dict["loss"][best_idx], 6),
        "best_val_loss": round(hist_dict["val_loss"][best_idx], 6),
        "best_train_accuracy": round(hist_dict["accuracy"][best_idx], 6),
        "best_val_accuracy": best_val_accuracy_reloaded,
        "best_val_auc": round(hist_dict["val_auc"][best_idx], 6),
        "best_val_pr_auc": round(hist_dict["val_pr_auc"][best_idx], 6),
        "best_val_macro_f1": best_val_macro_f1,
        "training_duration_sec": duration_sec,
        "reload_max_abs_diff": reload_max_diff,
        "history": hist_dict,
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    manifest_entry = {
        "model_name": BASELINE_DISPLAY_NAMES[key],
        "architecture": reloaded.name,
        "filename": best_path.name,
        "relative_path": _to_repo_relative(best_path),
        "history_path": _to_repo_relative(history_path),
        "framework": "tensorflow/keras",
        "framework_version": tf.__version__,
        "total_params": params["total_params"],
        "trainable_params": params["trainable_params"],
        "non_trainable_params": params["non_trainable_params"],
        "file_size_mb": round(file_bytes / (1024 * 1024), 4),
        "file_size_kb": round(file_bytes / 1024, 2),
        "epochs_completed": epochs_completed,
        "best_val_epoch": best_epoch,
        "best_train_loss": history_payload["best_train_loss"],
        "best_val_loss": history_payload["best_val_loss"],
        "best_val_accuracy": best_val_accuracy_reloaded,
        "best_val_auc": history_payload["best_val_auc"],
        "best_val_pr_auc": history_payload["best_val_pr_auc"],
        "best_val_macro_f1": best_val_macro_f1,
        "training_duration_sec": duration_sec,
        "reload_verified": True,
        "reload_max_abs_diff": reload_max_diff,
        "input_shape": [int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])],
        "class_map": {k: int(v) for k, v in cfg["data"]["class_map"].items()},
        "random_seed": seed,
        "split_id": data_manifest.get("split_id"),
        "training_config": {
            "optimizer": train_cfg["optimizer"],
            "learning_rate": lr,
            "clipnorm": float(clipnorm) if clipnorm is not None else None,
            "loss": train_cfg["loss"],
            "batch_size": int(train_cfg["batch_size"]),
            "max_epochs": int(train_cfg["max_epochs"]),
            "early_stopping_patience": patience,
            "class_weights": {str(k): v for k, v in class_weights.items()},
            "device": _compute_device_label(),
        },
    }
    update_weights_manifest(manifest_path, key, manifest_entry, cfg, data_manifest)

    print(
        f"Finished {BASELINE_DISPLAY_NAMES[key]}: epochs={epochs_completed}, "
        f"best_epoch={best_epoch}, val_loss={history_payload['best_val_loss']:.4f}, "
        f"val_acc={best_val_accuracy_reloaded:.4f}, val_macro_f1={best_val_macro_f1:.4f}, "
        f"val_auc={history_payload['best_val_auc']:.4f}, time={duration_sec:.1f}s",
        flush=True,
    )
    return history_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--model",
        type=str,
        choices=list(BASELINE_BUILDERS.keys()),
        help="Train a single baseline model.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Train all four baseline models sequentially (default).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip models whose checkpoint and history already exist.",
    )
    args = parser.parse_args()

    cfg = load_config()
    splits = load_dataset_splits(cfg)
    targets = [args.model] if args.model else list(BASELINE_BUILDERS.keys())

    for model_key in targets:
        train_single_baseline(
            model_name=model_key,
            cfg=cfg,
            splits=splits,
            skip_existing=args.skip_existing,
        )

    plot_path = plot_training_histories(
        baselines_dir=resolve_path(cfg["outputs"]["baselines_dir"]),
        output_path=resolve_path(cfg["outputs"]["plots_dir"]) / "training_history.png",
    )
    if plot_path:
        print(f"Saved training history plot: {plot_path}", flush=True)


if __name__ == "__main__":
    main()
