"""Stage 1 unit tests for services/results_service.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from services.results_service import (
    list_available_visualizations,
    load_ablation_histories,
    load_ablation_results,
    load_dataset_statistics,
    load_failure_cases,
    load_proposed_history,
    load_shap_archive,
    load_test_results,
    load_weights_manifest,
)


def test_load_test_and_ablation_results_match_locked_artifacts() -> None:
    df_test = load_test_results()
    assert len(df_test) == 6
    assert set(df_test["model_name"]) == {
        "1D CNN",
        "LSTM",
        "GRU",
        "BiLSTM",
        "Proposed Residual SE CNN",
        "Supplementary: No SE",
    }
    prop_row = df_test[df_test["model_key"] == "proposed"].iloc[0]
    assert pytest.approx(prop_row["pc_recall"], abs=1e-4) == 0.9500
    assert pytest.approx(prop_row["macro_f1"], abs=1e-4) == 0.8648

    df_ab = load_ablation_results()
    assert len(df_ab) == 4
    assert list(df_ab["variant_key"]) == [
        "full_res_se_focal",
        "no_se_focal",
        "no_residual_focal",
        "full_res_se_bce",
    ]

    df_fail = load_failure_cases()
    assert len(df_fail) == 5

    df_prop_hist = load_proposed_history()
    assert len(df_prop_hist) == 10

    ab_hists = load_ablation_histories()
    assert set(ab_hists) == {
        "full_res_se_focal",
        "no_se_focal",
        "no_residual_focal",
        "full_res_se_bce",
    }


def test_load_dataset_manifest_weights_and_shap_archive() -> None:
    ds = load_dataset_statistics()
    assert ds["audit"]["total_usable_records"] == 15737
    assert ds["audit"]["unique_kepids_total"] == 9865
    assert ds["splits"]["train"]["count"] == 11021
    assert ds["splits"]["val"]["count"] == 2358
    assert ds["splits"]["test"]["count"] == 2358
    assert ds["split_strategy"]["verified_kepid_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    wm = load_weights_manifest()
    assert "baselines" in wm and "proposed" in wm and "ablations" in wm

    shap_arch = load_shap_archive()
    assert len(shap_arch["cases_df"]) == 5
    assert shap_arch["summary"]["background_dataset"]["size"] == 50
    assert shap_arch["plots"]["comparison_plot"].is_file()
    assert shap_arch["plots"]["summary_plot"].is_file()
    assert len(shap_arch["plots"]["individual_plots"]) == 5

    vis = list_available_visualizations()
    assert vis["architecture_diagram"].is_file()
    assert vis["test_confusion_matrices"].is_file()
    assert vis["ablation_comparison"].is_file()


def test_missing_artifacts_raise_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_test_results(base_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_ablation_results(base_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_dataset_statistics(base_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_shap_archive(base_dir=tmp_path)
