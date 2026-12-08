"""Verify downloaded AstroNet TFRecord shards, record schemas, and target overlap."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import load_config, resolve_path


def _decode_feature_value(feat: Any) -> Any:
    """Extract a scalar or array value from a tensorflow.train.Feature proto."""
    kind = feat.WhichOneof("kind")
    if kind == "bytes_list":
        vals = [v.decode("utf-8", errors="replace") for v in feat.bytes_list.value]
        return vals[0] if len(vals) == 1 else vals
    if kind == "int64_list":
        vals = list(feat.int64_list.value)
        return vals[0] if len(vals) == 1 else vals
    if kind == "float_list":
        return list(feat.float_list.value)
    return None


def inspect_tfrecord_shards(
    raw_dir: Path,
    shard_names: list[str],
    view_feature: str = "local_view",
    label_feature: str = "av_training_set",
    group_feature: str = "kepid",
    expected_length: int = 201,
) -> dict[str, Any]:
    """Read TFRecord shards and return structural, label, numerical, and overlap stats."""
    import tensorflow as tf

    missing = [name for name in shard_names if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing shard(s) in {raw_dir}: {missing}")

    partition_kepids: dict[str, set[int]] = defaultdict(set)
    label_counts: Counter[str] = Counter()
    shard_counts: dict[str, int] = {}
    feature_types: dict[str, str] = {}
    invalid_length_count = 0
    non_finite_count = 0
    missing_label_count = 0
    total_records = 0

    for name in shard_names:
        path = raw_dir / name
        partition = "train" if name.startswith("train") else ("val" if name.startswith("val") else "test")
        count = 0
        for raw_record in tf.data.TFRecordDataset(str(path)):
            example = tf.train.Example.FromString(raw_record.numpy())
            feats = example.features.feature
            count += 1
            total_records += 1

            if not feature_types:
                feature_types = {k: v.WhichOneof("kind") or "empty" for k, v in feats.items()}

            label_val = _decode_feature_value(feats[label_feature]) if label_feature in feats else None
            if label_val is None or label_val == "":
                missing_label_count += 1
            else:
                label_counts[str(label_val)] += 1

            if group_feature in feats and feats[group_feature].int64_list.value:
                partition_kepids[partition].add(int(feats[group_feature].int64_list.value[0]))

            view = np.asarray(feats[view_feature].float_list.value, dtype=np.float32) if view_feature in feats else np.array([])
            if view.shape != (expected_length,):
                invalid_length_count += 1
            elif not np.all(np.isfinite(view)):
                non_finite_count += 1

        shard_counts[name] = count

    overlap = {
        "train_val": len(partition_kepids["train"] & partition_kepids["val"]),
        "train_test": len(partition_kepids["train"] & partition_kepids["test"]),
        "val_test": len(partition_kepids["val"] & partition_kepids["test"]),
    }

    return {
        "total_records": total_records,
        "shard_counts": shard_counts,
        "feature_types": feature_types,
        "label_counts": dict(label_counts),
        "missing_label_count": missing_label_count,
        "invalid_length_count": invalid_length_count,
        "non_finite_count": non_finite_count,
        "unique_kepids_per_partition": {k: len(v) for k, v in partition_kepids.items()},
        "kepid_overlap": overlap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=None, help="Directory holding TFRecord shards.")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = args.raw_dir or resolve_path(cfg["data"]["raw_dir"])
    shards = list(cfg["dataset_source"]["shards"].keys())

    try:
        summary = inspect_tfrecord_shards(
            raw_dir=raw_dir,
            shard_names=shards,
            view_feature=cfg["data"]["view_feature"],
            label_feature=cfg["data"]["label_feature"],
            group_feature=cfg["data"]["group_feature"],
            expected_length=cfg["data"]["input_length"],
        )
    except FileNotFoundError as exc:
        print(f"[DATASET NOT READY] {exc}")
        print("Run: python scripts/download_dataset.py")
        sys.exit(1)

    print("=== AstroNet TFRecord Dataset Verification ===")
    print(f"Total records: {summary['total_records']}")
    print(f"Label counts: {summary['label_counts']}")
    print(f"Missing labels: {summary['missing_label_count']}")
    print(f"Invalid {cfg['data']['view_feature']} length: {summary['invalid_length_count']}")
    print(f"Non-finite values: {summary['non_finite_count']}")
    print(f"Unique {cfg['data']['group_feature']} per original partition: {summary['unique_kepids_per_partition']}")
    print(f"Target star (kepid) overlap across original partitions: {summary['kepid_overlap']}")
    print("Feature schema:")
    for key in sorted(summary["feature_types"]):
        print(f"  - {key}: {summary['feature_types'][key]}")


if __name__ == "__main__":
    main()
