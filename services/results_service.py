"""Read-only service layer loading saved Assignment 3 & 4 evaluation, ablation, and SHAP artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import PROJECT_ROOT, load_config, resolve_path


def _resolve_repo_file(rel_or_abs: str | Path, base_dir: Path | None = None) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (base_dir / p) if base_dir is not None else resolve_path(p)


def load_test_results(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load saved unified held-out test metrics from experiments/lab4_test_results.csv."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    rel = cfg.get("outputs", {}).get("test_results_csv", "experiments/lab4_test_results.csv")
    path = _resolve_repo_file(rel, root)
    if not path.is_file():
        raise FileNotFoundError(f"Test evaluation CSV not found: {path}")
    return pd.read_csv(path)


def load_ablation_results(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load Stage 4 controlled ablation metrics from experiments/lab4_ablation_results.csv."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    rel = cfg.get("outputs", {}).get("ablation_results_csv", "experiments/lab4_ablation_results.csv")
    path = _resolve_repo_file(rel, root)
    if not path.is_file():
        raise FileNotFoundError(f"Ablation results CSV not found: {path}")
    return pd.read_csv(path)


def load_proposed_history(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load Stage 3 training/validation epoch history for Proposed Residual SE-Attention CNN."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    rel = cfg.get("outputs", {}).get("proposed_history_csv", "experiments/lab4_proposed_history.csv")
    path = _resolve_repo_file(rel, root)
    if not path.is_file():
        raise FileNotFoundError(f"Proposed training history CSV not found: {path}")
    return pd.read_csv(path)


def load_ablation_histories(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load per-variant Stage 4 training history CSVs cleanly without retraining."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    rel_dir = cfg.get("outputs", {}).get("ablation_histories_dir", "experiments/ablation_histories")
    hist_dir = _resolve_repo_file(rel_dir, root)
    if not hist_dir.is_dir():
        return {}

    histories: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(hist_dir.glob("*_history.csv")):
        variant_key = csv_path.name.removesuffix("_history.csv")
        histories[variant_key] = pd.read_csv(csv_path)
    return histories


def load_failure_cases(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load the deterministic Stage 5 five-case held-out failure analysis table."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    rel = cfg.get("outputs", {}).get("failure_cases_csv", "experiments/lab4_failure_cases.csv")
    path = _resolve_repo_file(rel, root)
    if not path.is_file():
        raise FileNotFoundError(f"Failure-cases CSV not found: {path}")
    return pd.read_csv(path)


def load_weights_manifest(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load saved_models/weights_manifest.json read-only."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    rel = cfg.get("outputs", {}).get("weights_manifest", "saved_models/weights_manifest.json")
    path = _resolve_repo_file(rel, root)
    if not path.is_file():
        raise FileNotFoundError(f"Weights manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset_statistics(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load locked Kepler DR24 dataset stats & split counts directly from manifests."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    prep_dir = _resolve_repo_file(
        cfg.get("outputs", {}).get("preprocessors_dir", "saved_models/preprocessors"),
        root,
    )
    manifest_path = prep_dir / "data_manifest.json"
    class_map_path = prep_dir / "class_map.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    class_map = (
        json.loads(class_map_path.read_text(encoding="utf-8"))
        if class_map_path.is_file()
        else {"raw_to_binary": {"PC": 1, "AFP": 0, "NTP": 0}}
    )
    return {
        "dataset_name": manifest.get("dataset_name"),
        "split_id": manifest.get("split_id"),
        "random_seed": manifest.get("random_seed"),
        "feature_shape": manifest.get("feature_shape"),
        "dtype": manifest.get("dtype"),
        "preprocessing": manifest.get("preprocessing", {}),
        "audit": manifest.get("audit", {}),
        "split_strategy": manifest.get("split_strategy", {}),
        "splits": manifest.get("splits", {}),
        "train_class_weights": manifest.get("train_class_weights", {}),
        "class_map": class_map,
    }


def load_shap_archive(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load archived Stage 6 DeepSHAP summary, case metrics, curves, and plots."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else None
    outputs = cfg.get("outputs", {})

    summary_path = _resolve_repo_file(outputs.get("shap_summary_json", "experiments/shap/shap_summary.json"), root)
    case_csv_path = _resolve_repo_file(
        outputs.get("shap_case_results_csv", "experiments/shap/shap_case_results.csv"), root
    )
    case_json_path = _resolve_repo_file(
        outputs.get("shap_case_results_json", "experiments/shap/shap_case_results.json"), root
    )
    plots_dir = _resolve_repo_file(outputs.get("shap_plots_dir", "experiments/shap/plots"), root)

    for req in (summary_path, case_csv_path):
        if not req.is_file():
            raise FileNotFoundError(f"Archived SHAP artifact missing: {req}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cases_df = pd.read_csv(case_csv_path)
    cases_json = (
        json.loads(case_json_path.read_text(encoding="utf-8")) if case_json_path.is_file() else {}
    )

    resolved_plots: dict[str, Any] = {}
    outputs_meta = summary.get("outputs", {})
    for key in ("comparison_plot", "summary_plot"):
        if key in outputs_meta:
            p = _resolve_repo_file(outputs_meta[key], root)
            if p.is_file():
                resolved_plots[key] = p

    indiv_list: list[Path] = []
    for item in outputs_meta.get("individual_plots", []):
        p = _resolve_repo_file(item, root)
        if p.is_file():
            indiv_list.append(p)
    if not indiv_list and plots_dir.is_dir():
        indiv_list = sorted(plots_dir.glob("shap_case_*.png"))
    resolved_plots["individual_plots"] = indiv_list

    return {
        "summary": summary,
        "cases_df": cases_df,
        "cases_json": cases_json,
        "plots": resolved_plots,
    }


def list_available_visualizations(
    cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Return a clean mapping of existing verified figure/plot paths without inventing missing assets."""
    cfg = cfg or load_config()
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    outputs = cfg.get("outputs", {})
    plots_dir = _resolve_repo_file(outputs.get("plots_dir", "experiments/plots"), root)
    figures_dir = _resolve_repo_file(outputs.get("figures_dir", "reports/figures"), root)
    shap_plots_dir = _resolve_repo_file(outputs.get("shap_plots_dir", "experiments/shap/plots"), root)

    candidates = {
        "architecture_diagram": figures_dir / "lab4_architecture.png",
        "sample_light_curves": plots_dir / "sample_light_curves.png",
        "proposed_history": plots_dir / "lab4_proposed_history.png",
        "ablation_comparison": plots_dir / "lab4_ablation_comparison.png",
        "test_metrics_comparison": plots_dir / "lab4_test_metrics_comparison.png",
        "test_confusion_matrices": plots_dir / "lab4_test_confusion_matrices.png",
        "test_roc_curves": plots_dir / "lab4_test_roc_curves.png",
        "test_precision_recall_curves": plots_dir / "lab4_test_precision_recall_curves.png",
        "test_efficiency_comparison": plots_dir / "lab4_test_efficiency_comparison.png",
        "shap_cases_comparison": shap_plots_dir / "shap_cases_comparison.png",
        "shap_summary_patterns": shap_plots_dir / "shap_summary_patterns.png",
    }
    return {k: p for k, p in candidates.items() if p.is_file()}
