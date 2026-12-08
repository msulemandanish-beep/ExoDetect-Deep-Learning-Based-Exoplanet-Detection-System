"""Modular, leakage-free Kepler AstroNet data loading and preprocessing pipeline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from src import PROJECT_ROOT, load_config, resolve_path, set_global_seed


def _to_manifest_path(path: Path) -> str:
    """Return a clean POSIX path relative to PROJECT_ROOT when inside the repo."""
    if path.is_relative_to(PROJECT_ROOT):
        return path.relative_to(PROJECT_ROOT).as_posix()
    return str(path)


def validate_and_reshape_views(
    views: np.ndarray | list[Any],
    expected_length: int = 201,
    num_channels: int = 1,
) -> np.ndarray:
    """Validate finite 201-point light curves and enforce (N, 201, 1) float32 shape."""
    arr = np.asarray(views, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != expected_length:
            raise ValueError(f"Expected length {expected_length}, got {arr.shape}.")
        arr = arr.reshape(1, expected_length, num_channels)
    elif arr.ndim == 2:
        if arr.shape[1] != expected_length:
            raise ValueError(f"Expected shape (N, {expected_length}), got {arr.shape}.")
        arr = arr.reshape(arr.shape[0], expected_length, num_channels)
    elif arr.ndim == 3:
        if arr.shape[1:] != (expected_length, num_channels):
            raise ValueError(
                f"Expected shape (N, {expected_length}, {num_channels}), got {arr.shape}."
            )
    else:
        raise ValueError(f"Expected 1D, 2D, or 3D light-curve array, got shape {arr.shape}.")

    if arr.shape[0] == 0:
        raise ValueError("Light-curve batch is empty.")
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.all(np.isfinite(arr), axis=(1, 2))))
        raise ValueError(f"Found {bad} sample(s) containing NaN or infinite flux values.")
    return arr


def preprocess_local_views(
    views: np.ndarray | list[Any],
    expected_length: int = 201,
    num_channels: int = 1,
) -> np.ndarray:
    """Apply consistent shape and finite checks on AstroNet pre-normalized local views."""
    # AstroNet TFRecords already store per-TCE median=0, min=-1 normalized local views.
    return validate_and_reshape_views(
        views, expected_length=expected_length, num_channels=num_channels
    )


def compute_kepid_overlap(kepids: np.ndarray, partitions: np.ndarray) -> dict[str, int]:
    """Audit unique Kepler target ID overlap across partition labels."""
    by_part = {
        part: set(kepids[partitions == part].tolist())
        for part in ("train", "val", "test")
    }
    return {
        "train_val": len(by_part["train"] & by_part["val"]),
        "train_test": len(by_part["train"] & by_part["test"]),
        "val_test": len(by_part["val"] & by_part["test"]),
    }


def _decode_bytes_feature(feat: Any) -> str | None:
    kind = feat.WhichOneof("kind")
    if kind == "bytes_list" and feat.bytes_list.value:
        return feat.bytes_list.value[0].decode("utf-8", errors="replace").strip()
    return None


def load_astronet_records(
    raw_dir: Path,
    shard_names: list[str],
    class_map: dict[str, int],
    view_feature: str = "local_view",
    label_feature: str = "av_training_set",
    group_feature: str = "kepid",
    event_feature: str = "tce_plnt_num",
    expected_length: int = 201,
) -> dict[str, Any]:
    """Load, filter, validate, and canonically sort TFRecord observations."""
    import tensorflow as tf

    missing = [name for name in shard_names if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw TFRecord shard(s) in {raw_dir}: {missing}. "
            "Run: python scripts/download_dataset.py"
        )

    views: list[np.ndarray] = []
    y_list: list[int] = []
    raw_labels: list[str] = []
    kepids: list[int] = []
    plnt_nums: list[int] = []
    orig_parts: list[str] = []

    dropped = Counter()
    total_raw = 0

    for shard in sorted(shard_names):
        part = "train" if shard.startswith("train") else ("val" if shard.startswith("val") else "test")
        for raw_rec in tf.data.TFRecordDataset(str(raw_dir / shard)):
            total_raw += 1
            ex = tf.train.Example.FromString(raw_rec.numpy())
            feats = ex.features.feature

            label_str = _decode_bytes_feature(feats[label_feature]) if label_feature in feats else None
            if not label_str or label_str not in class_map:
                dropped[f"invalid_or_unknown_label:{label_str or 'MISSING'}"] += 1
                continue

            if group_feature not in feats or not feats[group_feature].int64_list.value:
                dropped["missing_kepid"] += 1
                continue
            kepid = int(feats[group_feature].int64_list.value[0])

            pnum = (
                int(feats[event_feature].int64_list.value[0])
                if event_feature in feats and feats[event_feature].int64_list.value
                else -1
            )

            if view_feature not in feats:
                dropped["missing_local_view"] += 1
                continue
            curve = np.asarray(feats[view_feature].float_list.value, dtype=np.float32)
            if curve.shape != (expected_length,):
                dropped["invalid_view_length"] += 1
                continue
            if not np.all(np.isfinite(curve)):
                dropped["non_finite_flux"] += 1
                continue
            if float(np.std(curve)) == 0.0:
                dropped["zero_variance_curve"] += 1
                continue

            views.append(curve)
            y_list.append(int(class_map[label_str]))
            raw_labels.append(label_str)
            kepids.append(kepid)
            plnt_nums.append(pnum)
            orig_parts.append(part)

    if not views:
        raise RuntimeError(f"No valid observations found in {raw_dir}.")

    # Sort canonically by (kepid, tce_plnt_num) so split indices are OS-independent.
    kepids_arr = np.asarray(kepids, dtype=np.int64)
    pnums_arr = np.asarray(plnt_nums, dtype=np.int64)
    order = np.lexsort((pnums_arr, kepids_arr))

    X = validate_and_reshape_views(np.stack(views, axis=0)[order], expected_length=expected_length)
    y = np.asarray(y_list, dtype=np.int32)[order]
    raw_labels_arr = np.asarray(raw_labels)[order]
    kepids_arr = kepids_arr[order]
    pnums_arr = pnums_arr[order]
    orig_parts_arr = np.asarray(orig_parts)[order]

    return {
        "X": X,
        "y": y,
        "raw_labels": raw_labels_arr,
        "kepids": kepids_arr,
        "tce_plnt_nums": pnums_arr,
        "orig_partitions": orig_parts_arr,
        "audit": {
            "total_raw_records": total_raw,
            "total_usable_records": int(len(y)),
            "dropped_records": dict(dropped),
            "total_dropped": int(sum(dropped.values())),
            "raw_label_counts": dict(Counter(raw_labels_arr.tolist())),
            "binary_label_counts": {"1_PC": int((y == 1).sum()), "0_NonPC": int((y == 0).sum())},
            "unique_kepids_total": int(len(np.unique(kepids_arr))),
            "original_partition_counts": dict(Counter(orig_parts_arr.tolist())),
            "original_kepid_overlap": compute_kepid_overlap(kepids_arr, orig_parts_arr),
        },
    }


def create_group_stratified_split(
    y: np.ndarray,
    kepids: np.ndarray,
    split_ratios: dict[str, float],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a deterministic, group-disjoint stratified Train/Val/Test index split."""
    n_groups = int(len(np.unique(kepids)))
    min_class = int(min(np.sum(y == 0), np.sum(y == 1)))
    if n_groups < 3 or min_class < 3:
        raise ValueError(
            f"Need at least 3 unique kepid groups and 3 samples per class, got groups={n_groups}, min_class={min_class}."
        )

    # 20 folds maps directly to 14/3/3 = 70%/15%/15%; cap cleanly for tiny test fixtures.
    n_splits = min(20, n_groups, min_class)
    n_val = max(1, round(n_splits * float(split_ratios["val"])))
    n_test = max(1, round(n_splits * float(split_ratios["test"])))
    n_train = n_splits - n_val - n_test
    if n_train < 1:
        n_train = 1
        n_val = max(1, (n_splits - 1) // 2)
        n_test = n_splits - n_train - n_val

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [fold_idx for _, fold_idx in sgkf.split(np.zeros(len(y)), y, groups=kepids)]

    train_idx = np.sort(np.concatenate(folds[:n_train])).astype(np.int64)
    val_idx = np.sort(np.concatenate(folds[n_train : n_train + n_val])).astype(np.int64)
    test_idx = np.sort(np.concatenate(folds[n_train + n_val :])).astype(np.int64)

    part_labels = np.empty(len(y), dtype=object)
    part_labels[train_idx] = "train"
    part_labels[val_idx] = "val"
    part_labels[test_idx] = "test"
    overlap = compute_kepid_overlap(kepids, part_labels)
    if any(overlap.values()):
        raise RuntimeError(f"Group leakage detected after splitting: {overlap}")

    return train_idx, val_idx, test_idx


def compute_balanced_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights strictly from training labels."""
    classes = np.array([0, 1], dtype=np.int32)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(cls): round(float(w), 6) for cls, w in zip(classes, weights)}


def _split_summary(
    y: np.ndarray,
    raw_labels: np.ndarray,
    kepids: np.ndarray,
    idx: np.ndarray,
) -> dict[str, Any]:
    y_sub = y[idx]
    return {
        "count": int(len(idx)),
        "unique_kepids": int(len(np.unique(kepids[idx]))),
        "positive_pc": int((y_sub == 1).sum()),
        "negative_non_pc": int((y_sub == 0).sum()),
        "positive_rate": round(float(np.mean(y_sub)), 4),
        "raw_label_counts": dict(Counter(raw_labels[idx].tolist())),
    }


def plot_representative_light_curves(
    X_train: np.ndarray,
    raw_labels_train: np.ndarray,
    kepids_train: np.ndarray,
    pnums_train: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot representative training local-view curves for PC, AFP, and NTP classes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    phase_bins = np.arange(X_train.shape[1])

    specs = [
        ("PC", "Planet Candidate (PC, Label = 1)", "#1b7837"),
        ("AFP", "Astrophysical False Positive (AFP, Label = 0)", "#d95f02"),
        ("NTP", "Non-Transiting Phenomenon (NTP, Label = 0)", "#7570b3"),
    ]
    for ax, (cls_name, title, color) in zip(axes, specs):
        matches = np.where(raw_labels_train == cls_name)[0]
        if len(matches) == 0:
            continue
        clean = [int(i) for i in matches if float(np.max(X_train[i])) <= 1.5]
        idx = clean[0] if clean else int(matches[0])
        curve = X_train[idx, :, 0]
        ax.plot(phase_bins, curve, color=color, linewidth=1.6)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_title(f"{title} — KIC {kepids_train[idx]} (TCE {pnums_train[idx]})", fontsize=10.5)
        ax.set_ylabel("Normalized Flux")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Phase-Folded Local View Bin Index (0–200, Transit Centered at Bin 100)")
    fig.suptitle("Representative Kepler DR24 Local-View Light Curves (Training Split)", fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def prepare_dataset(cfg: dict[str, Any] | None = None, generate_plot: bool = True) -> dict[str, Any]:
    """Run the complete Week 1 leakage-free dataset pipeline and serialize artifacts."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed, enable_tf=False)

    data_cfg = cfg["data"]
    raw_dir = resolve_path(data_cfg["raw_dir"])
    processed_dir = resolve_path(data_cfg["processed_dir"])
    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    plots_dir = resolve_path(cfg["outputs"]["plots_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_astronet_records(
        raw_dir=raw_dir,
        shard_names=list(cfg["dataset_source"]["shards"].keys()),
        class_map=data_cfg["class_map"],
        view_feature=data_cfg["view_feature"],
        label_feature=data_cfg["label_feature"],
        group_feature=data_cfg["group_feature"],
        expected_length=int(data_cfg["input_length"]),
    )

    X = loaded["X"]
    y = loaded["y"]
    kepids = loaded["kepids"]
    pnums = loaded["tce_plnt_nums"]
    raw_labels = loaded["raw_labels"]

    train_idx, val_idx, test_idx = create_group_stratified_split(
        y=y,
        kepids=kepids,
        split_ratios=data_cfg["split_ratios"],
        seed=seed,
    )

    X_train = preprocess_local_views(
        X[train_idx],
        expected_length=int(data_cfg["input_length"]),
        num_channels=int(data_cfg["num_channels"]),
    )
    X_val = preprocess_local_views(
        X[val_idx],
        expected_length=int(data_cfg["input_length"]),
        num_channels=int(data_cfg["num_channels"]),
    )
    X_test = preprocess_local_views(
        X[test_idx],
        expected_length=int(data_cfg["input_length"]),
        num_channels=int(data_cfg["num_channels"]),
    )
    class_weights = compute_balanced_class_weights(y[train_idx])

    # Save cached arrays for fast, deterministic loading across training & evaluation.
    cache_path = processed_dir / "exoplanet_local_view.npz"
    np.savez_compressed(
        cache_path,
        X=X,
        y=y,
        kepids=kepids,
        tce_plnt_nums=pnums,
        raw_labels=raw_labels,
    )

    # Save locked split indices and group IDs for Week 1 & Week 2 parity.
    split_path = prep_dir / "split_indices.npz"
    np.savez_compressed(
        split_path,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_kepids=kepids[train_idx],
        val_kepids=kepids[val_idx],
        test_kepids=kepids[test_idx],
        y_train=y[train_idx],
        y_val=y[val_idx],
        y_test=y[test_idx],
        raw_labels_train=raw_labels[train_idx],
        raw_labels_val=raw_labels[val_idx],
        raw_labels_test=raw_labels[test_idx],
    )

    class_map_payload = {
        "raw_to_binary": {k: int(v) for k, v in data_cfg["class_map"].items()},
        "binary_names": {
            "1": "Planet Candidate (PC)",
            "0": "Non-Planet / False Positive (AFP/NTP)",
        },
        "positive_label": 1,
        "negative_label": 0,
    }
    class_map_path = prep_dir / "class_map.json"
    class_map_path.write_text(json.dumps(class_map_payload, indent=2), encoding="utf-8")

    # Compute training-only feature statistics (no validation/test data touched).
    train_stats = {
        "mean": round(float(np.mean(X_train)), 6),
        "std": round(float(np.std(X_train)), 6),
        "min": round(float(np.min(X_train)), 6),
        "max": round(float(np.max(X_train)), 6),
        "median_of_medians": round(float(np.median(np.median(X_train[:, :, 0], axis=1))), 6),
        "median_of_mins": round(float(np.median(np.min(X_train[:, :, 0], axis=1))), 6),
    }

    manifest = {
        "dataset_name": cfg["dataset_source"]["name"],
        "split_id": f"kepler_dr24_local_view_group_stratified_seed{seed}",
        "random_seed": seed,
        "feature_shape": [int(data_cfg["input_length"]), int(data_cfg["num_channels"])],
        "dtype": "float32",
        "preprocessing": {
            "astronet_pre_normalized": True,
            "astronet_normalization_rule": "per_curve_median_zero_min_minus_one",
            "use_secondary_scaler": bool(data_cfg["use_secondary_scaler"]),
            "secondary_scaler_artifact": None,
            "justification": (
                "Each AstroNet local_view curve is already centered at median=0.0 and scaled "
                "to min=-1.0; adding a global scaler would distort baseline zero-flux alignment."
            ),
            "train_only_flux_stats": train_stats,
        },
        "audit": loaded["audit"],
        "split_strategy": {
            "method": "StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)",
            "group_column": data_cfg["group_feature"],
            "target_ratios": data_cfg["split_ratios"],
            "new_split_reason": (
                "Original AstroNet TFRecord partitions share kepid targets across splits "
                f"(train_val={loaded['audit']['original_kepid_overlap']['train_val']}, "
                f"train_test={loaded['audit']['original_kepid_overlap']['train_test']}, "
                f"val_test={loaded['audit']['original_kepid_overlap']['val_test']})."
            ),
            "verified_kepid_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        },
        "splits": {
            "train": _split_summary(y, raw_labels, kepids, train_idx),
            "val": _split_summary(y, raw_labels, kepids, val_idx),
            "test": _split_summary(y, raw_labels, kepids, test_idx),
        },
        "train_class_weights": {str(k): v for k, v in class_weights.items()},
        "artifacts": {
            "processed_cache": _to_manifest_path(cache_path),
            "split_indices": _to_manifest_path(split_path),
            "class_map": _to_manifest_path(class_map_path),
        },
    }
    manifest_path = prep_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    plot_path = None
    if generate_plot:
        plot_path = plot_representative_light_curves(
            X_train=X_train,
            raw_labels_train=raw_labels[train_idx],
            kepids_train=kepids[train_idx],
            pnums_train=pnums[train_idx],
            output_path=plots_dir / "sample_light_curves.png",
        )

    return {
        "X_train": X_train,
        "y_train": y[train_idx],
        "X_val": X_val,
        "y_val": y[val_idx],
        "X_test": X_test,
        "y_test": y[test_idx],
        "kepids_train": kepids[train_idx],
        "kepids_val": kepids[val_idx],
        "kepids_test": kepids[test_idx],
        "raw_labels_test": raw_labels[test_idx],
        "class_weights": class_weights,
        "manifest": manifest,
        "plot_path": str(plot_path) if plot_path else None,
    }


def load_dataset_splits(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load saved leakage-free Train/Val/Test splits, building them first if missing."""
    cfg = cfg or load_config()
    cache_path = resolve_path(cfg["data"]["processed_dir"]) / "exoplanet_local_view.npz"
    split_path = resolve_path(cfg["outputs"]["preprocessors_dir"]) / "split_indices.npz"
    manifest_path = resolve_path(cfg["outputs"]["preprocessors_dir"]) / "data_manifest.json"

    if not (cache_path.exists() and split_path.exists() and manifest_path.exists()):
        return prepare_dataset(cfg)

    data = np.load(cache_path, allow_pickle=False)
    splits = np.load(split_path, allow_pickle=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    X = data["X"]
    y = data["y"]
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    input_len = int(cfg["data"]["input_length"])
    channels = int(cfg["data"]["num_channels"])
    X_train = preprocess_local_views(X[train_idx], input_len, channels)
    X_val = preprocess_local_views(X[val_idx], input_len, channels)
    X_test = preprocess_local_views(X[test_idx], input_len, channels)

    y_train = y[train_idx]
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y[val_idx],
        "X_test": X_test,
        "y_test": y[test_idx],
        "kepids_train": splits["train_kepids"],
        "kepids_val": splits["val_kepids"],
        "kepids_test": splits["test_kepids"],
        "raw_labels_test": splits["raw_labels_test"],
        "class_weights": compute_balanced_class_weights(y_train),
        "manifest": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true", help="Skip sample light-curve plotting.")
    args = parser.parse_args()

    cfg = load_config()
    result = prepare_dataset(cfg=cfg, generate_plot=not args.no_plot)
    m = result["manifest"]
    print("=== ExoDetect Data Pipeline Summary ===")
    print(f"Usable records: {m['audit']['total_usable_records']} (dropped: {m['audit']['total_dropped']})")
    print(f"Original kepid overlap: {m['audit']['original_kepid_overlap']}")
    print(f"New split kepid overlap: {m['split_strategy']['verified_kepid_overlap']}")
    for split_name in ("train", "val", "test"):
        s = m["splits"][split_name]
        print(
            f"  {split_name.upper():5s}: {s['count']:5d} samples | "
            f"{s['unique_kepids']:4d} kepids | PC={s['positive_pc']} ({s['positive_rate']*100:.2f}%)"
        )
    print(f"Train class weights: {m['train_class_weights']}")
    if result["plot_path"]:
        print(f"Saved sample plot: {result['plot_path']}")


if __name__ == "__main__":
    main()
