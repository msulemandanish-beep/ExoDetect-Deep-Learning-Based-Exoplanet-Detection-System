"""Stage 1 foundation tests for configuration, reproducibility, and dataset scripts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from scripts.download_dataset import is_valid_tfrecord_header
from scripts.verify_dataset import inspect_tfrecord_shards
from src import PROJECT_ROOT, load_config, resolve_path, set_global_seed


def test_config_schema_and_defaults() -> None:
    cfg = load_config()
    assert cfg["project"]["seed"] == 42
    assert cfg["data"]["input_length"] == 201
    assert cfg["data"]["num_channels"] == 1
    assert cfg["data"]["class_map"] == {"PC": 1, "AFP": 0, "NTP": 0}
    ratios = cfg["data"]["split_ratios"]
    assert math.isclose(ratios["train"] + ratios["val"] + ratios["test"], 1.0, rel_tol=1e-6)
    assert len(cfg["dataset_source"]["shards"]) == 10


def test_resolve_path_relative_and_absolute() -> None:
    rel = resolve_path("configs/config.yaml")
    assert rel == PROJECT_ROOT / "configs" / "config.yaml"
    assert rel.exists()
    assert resolve_path(rel) == rel


def test_set_global_seed_numpy_reproducible() -> None:
    set_global_seed(42, enable_tf=False)
    a = np.random.rand(5)
    set_global_seed(42, enable_tf=False)
    b = np.random.rand(5)
    np.testing.assert_array_equal(a, b)


def test_tfrecord_header_validation(tmp_path: Path) -> None:
    html_file = tmp_path / "bad.tfrecord"
    html_file.write_bytes(b"<!DOCTYPE html><html><body>Error</body></html>")
    assert not is_valid_tfrecord_header(html_file)

    tiny_file = tmp_path / "tiny.tfrecord"
    tiny_file.write_bytes(b"1234")
    assert not is_valid_tfrecord_header(tiny_file)


def test_inspect_tfrecord_shards_on_fixture(tmp_path: Path) -> None:
    tf = pytest.importorskip("tensorflow")

    def make_example(kepid: int, label: str, vals: list[float]) -> bytes:
        ex = tf.train.Example(
            features=tf.train.Features(
                feature={
                    "kepid": tf.train.Feature(int64_list=tf.train.Int64List(value=[kepid])),
                    "av_training_set": tf.train.Feature(
                        bytes_list=tf.train.BytesList(value=[label.encode("utf-8")])
                    ),
                    "local_view": tf.train.Feature(float_list=tf.train.FloatList(value=vals)),
                }
            )
        )
        return ex.SerializeToString()

    train_path = tmp_path / "train-00000-of-00001"
    val_path = tmp_path / "val-00000-of-00001"
    test_path = tmp_path / "test-00000-of-00001"

    valid_curve = [0.0] * 201
    with tf.io.TFRecordWriter(str(train_path)) as w:
        w.write(make_example(1001, "PC", valid_curve))
        w.write(make_example(1002, "AFP", valid_curve))
    with tf.io.TFRecordWriter(str(val_path)) as w:
        w.write(make_example(1001, "NTP", valid_curve))  # deliberate kepid overlap
    with tf.io.TFRecordWriter(str(test_path)) as w:
        w.write(make_example(1003, "PC", valid_curve))

    assert is_valid_tfrecord_header(train_path)
    summary = inspect_tfrecord_shards(
        raw_dir=tmp_path,
        shard_names=[train_path.name, val_path.name, test_path.name],
    )
    assert summary["total_records"] == 4
    assert summary["label_counts"] == {"PC": 2, "AFP": 1, "NTP": 1}
    assert summary["invalid_length_count"] == 0
    assert summary["non_finite_count"] == 0
    assert summary["kepid_overlap"]["train_val"] == 1
    assert summary["kepid_overlap"]["train_test"] == 0
