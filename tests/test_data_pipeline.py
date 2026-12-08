"""Stage 2 tests for leakage-free dataset loading, validation, splitting, and reload."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import load_config
from src.data_pipeline import (
    compute_balanced_class_weights,
    create_group_stratified_split,
    load_astronet_records,
    load_dataset_splits,
    prepare_dataset,
    preprocess_local_views,
    validate_and_reshape_views,
)


def _write_tfrecord_fixture(raw_dir: Path) -> list[str]:
    tf = pytest.importorskip("tensorflow")
    rng = np.random.default_rng(42)

    def make_curve(dip: bool) -> list[float]:
        x = rng.normal(0.0, 0.05, size=201).astype(np.float32)
        if dip:
            x[95:106] -= 1.0
        else:
            x[90:112] -= 0.4
        x -= np.median(x)
        x /= np.abs(np.min(x))
        return x.tolist()

    def make_ex(kepid: int, pnum: int, label: str, vals: list[float]) -> bytes:
        return tf.train.Example(
            features=tf.train.Features(
                feature={
                    "kepid": tf.train.Feature(int64_list=tf.train.Int64List(value=[kepid])),
                    "tce_plnt_num": tf.train.Feature(int64_list=tf.train.Int64List(value=[pnum])),
                    "av_training_set": tf.train.Feature(
                        bytes_list=tf.train.BytesList(value=[label.encode("utf-8")])
                    ),
                    "local_view": tf.train.Feature(float_list=tf.train.FloatList(value=vals)),
                }
            )
        ).SerializeToString()

    shards = ["train-00000-of-00001", "val-00000-of-00001", "test-00000-of-00001"]
    writers = [tf.io.TFRecordWriter(str(raw_dir / s)) for s in shards]
    try:
        # 25 stars across original partitions with deliberate kepid overlap + multi-TCE stars
        for idx in range(30):
            kepid = 10000 + (idx % 22)
            pnum = 1 + (idx // 22)
            label = "PC" if idx % 3 == 0 else ("AFP" if idx % 3 == 1 else "NTP")
            writers[idx % 3].write(make_ex(kepid, pnum, label, make_curve(label == "PC")))

        # Invalid records that must be filtered out cleanly
        writers[0].write(make_ex(99991, 1, "UNK", make_curve(False)))
        writers[0].write(make_ex(99992, 1, "PC", [0.0] * 100))  # wrong length
        bad_nan = make_curve(False)
        bad_nan[10] = float("nan")
        writers[1].write(make_ex(99993, 1, "AFP", bad_nan))
        writers[2].write(make_ex(99994, 1, "NTP", [0.0] * 201))  # zero variance
    finally:
        for w in writers:
            w.close()
    return shards


def test_validate_and_reshape_views() -> None:
    single = np.linspace(-1.0, 0.2, 201)
    out1 = validate_and_reshape_views(single)
    assert out1.shape == (1, 201, 1)
    assert out1.dtype == np.float32

    batch = np.zeros((4, 201), dtype=np.float64)
    out2 = preprocess_local_views(batch)
    assert out2.shape == (4, 201, 1)
    assert out2.dtype == np.float32

    with pytest.raises(ValueError):
        validate_and_reshape_views(np.zeros((2, 100)))
    with pytest.raises(ValueError):
        bad = np.zeros((2, 201))
        bad[0, 5] = np.inf
        validate_and_reshape_views(bad)


def test_load_filter_and_group_split_leakage_free(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    shards = _write_tfrecord_fixture(raw_dir)
    class_map = {"PC": 1, "AFP": 0, "NTP": 0}

    loaded = load_astronet_records(raw_dir=raw_dir, shard_names=shards, class_map=class_map)
    assert loaded["X"].shape == (30, 201, 1)
    assert loaded["audit"]["total_raw_records"] == 34
    assert loaded["audit"]["total_dropped"] == 4
    assert any(loaded["audit"]["original_kepid_overlap"].values())

    train_idx, val_idx, test_idx = create_group_stratified_split(
        loaded["y"], loaded["kepids"], {"train": 0.70, "val": 0.15, "test": 0.15}, seed=42
    )
    assert len(train_idx) + len(val_idx) + len(test_idx) == 30
    k_train = set(loaded["kepids"][train_idx].tolist())
    k_val = set(loaded["kepids"][val_idx].tolist())
    k_test = set(loaded["kepids"][test_idx].tolist())
    assert not (k_train & k_val)
    assert not (k_train & k_test)
    assert not (k_val & k_test)

    # Reproducibility check with identical seed
    t2, v2, te2 = create_group_stratified_split(
        loaded["y"], loaded["kepids"], {"train": 0.70, "val": 0.15, "test": 0.15}, seed=42
    )
    np.testing.assert_array_equal(train_idx, t2)
    np.testing.assert_array_equal(val_idx, v2)
    np.testing.assert_array_equal(test_idx, te2)


def test_prepare_and_reload_pipeline_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    shards = _write_tfrecord_fixture(raw_dir)

    cfg = load_config()
    cfg["data"]["raw_dir"] = str(raw_dir)
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["preprocessors_dir"] = str(tmp_path / "preprocessors")
    cfg["outputs"]["plots_dir"] = str(tmp_path / "plots")
    cfg["dataset_source"]["shards"] = {s: "fixture" for s in shards}

    built = prepare_dataset(cfg=cfg, generate_plot=True)
    reloaded = load_dataset_splits(cfg=cfg)

    np.testing.assert_array_equal(built["X_train"], reloaded["X_train"])
    np.testing.assert_array_equal(built["X_test"], reloaded["X_test"])
    np.testing.assert_array_equal(built["y_test"], reloaded["y_test"])

    prep_dir = Path(cfg["outputs"]["preprocessors_dir"])
    assert (prep_dir / "class_map.json").exists()
    assert (prep_dir / "split_indices.npz").exists()
    assert (prep_dir / "data_manifest.json").exists()
    assert not (prep_dir / "scaler.pkl").exists()
    assert Path(built["plot_path"]).exists()

    manifest = json.loads((prep_dir / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_strategy"]["verified_kepid_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    weights = compute_balanced_class_weights(built["y_train"])
    assert set(weights.keys()) == {0, 1}
