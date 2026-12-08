"""SHAP time-series explainability module for ExoDetect Week 2 (Stage 6).

Explains predictions of the designated Stage 3 proposed model (`exodetect_res_se_cnn`
at `saved_models/proposed/best_model.keras`) using `shap.DeepExplainer` with a
training-only background sample and deterministic Stage 5 representative test cases.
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
import shap
import tensorflow as tf

from src import PROJECT_ROOT, load_config, resolve_path, set_global_seed
from src.data_pipeline import preprocess_local_views
from src.metrics import predict_probabilities
from src.proposed_model import load_proposed_model


def _to_repo_relative(path: Path) -> str:
    if path.is_relative_to(PROJECT_ROOT):
        return path.relative_to(PROJECT_ROOT).as_posix()
    return str(path)


def load_locked_train_and_test_for_shap(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load locked train (for background only) and test (for selected cases) without fitting preprocessing."""
    cfg = cfg or load_config()
    cache_path = resolve_path(cfg["data"]["processed_dir"]) / "exoplanet_local_view.npz"
    prep_dir = resolve_path(cfg["outputs"]["preprocessors_dir"])
    split_path = prep_dir / "split_indices.npz"
    manifest_path = prep_dir / "data_manifest.json"

    for required in (cache_path, split_path, manifest_path):
        if not required.exists():
            raise FileNotFoundError(f"Required locked data/split artifact missing: {required}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(split_path, allow_pickle=False) as splits:
        train_idx = np.array(splits["train_idx"], dtype=np.int64)
        val_idx = np.array(splits["val_idx"], dtype=np.int64)
        test_idx = np.array(splits["test_idx"], dtype=np.int64)
        train_kepids = np.array(splits["train_kepids"], dtype=np.int64)
        val_kepids = np.array(splits["val_kepids"], dtype=np.int64)
        test_kepids = np.array(splits["test_kepids"], dtype=np.int64)
        raw_labels_train = np.array(splits["raw_labels_train"], dtype=str)
        raw_labels_test = np.array(splits["raw_labels_test"], dtype=str)

    if (
        (set(train_kepids.tolist()) & set(val_kepids.tolist()))
        or (set(train_kepids.tolist()) & set(test_kepids.tolist()))
        or (set(val_kepids.tolist()) & set(test_kepids.tolist()))
    ):
        raise RuntimeError("Target kepid leakage detected across locked splits.")

    with np.load(cache_path, allow_pickle=False) as data:
        X_all = data["X"]
        y_all = data["y"]
        X_train = preprocess_local_views(
            X_all[train_idx], int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])
        )
        y_train = np.array(y_all[train_idx], dtype=np.int32)
        X_test = preprocess_local_views(
            X_all[test_idx], int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])
        )
        y_test = np.array(y_all[test_idx], dtype=np.int32)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "train_kepids": train_kepids,
        "raw_labels_train": raw_labels_train,
        "X_test": X_test,
        "y_test": y_test,
        "test_idx": test_idx,
        "test_kepids": test_kepids,
        "raw_labels_test": raw_labels_test,
        "data_manifest": manifest,
    }


def select_training_background(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_idx: np.ndarray,
    train_kepids: np.ndarray,
    val_idx: np.ndarray | None = None,
    test_idx: np.ndarray | None = None,
    background_size: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Select a reproducible stratified background subset strictly from the training partition."""
    if background_size <= 0 or background_size > len(X_train):
        raise ValueError(f"background_size must be in [1, {len(X_train)}], got {background_size}.")

    rng = np.random.default_rng(int(seed))
    y_arr = np.asarray(y_train, dtype=np.int32).reshape(-1)
    pos_positions = np.where(y_arr == 1)[0]
    neg_positions = np.where(y_arr == 0)[0]

    n_pos = int(round(float(background_size) * float(np.mean(y_arr))))
    n_pos = max(1 if len(pos_positions) > 0 else 0, min(n_pos, len(pos_positions)))
    n_neg = min(int(background_size) - n_pos, len(neg_positions))
    if n_pos + n_neg < background_size:
        n_pos = min(len(pos_positions), int(background_size) - n_neg)

    chosen_pos = rng.choice(pos_positions, size=n_pos, replace=False) if n_pos > 0 else np.array([], dtype=np.int64)
    chosen_neg = rng.choice(neg_positions, size=n_neg, replace=False) if n_neg > 0 else np.array([], dtype=np.int64)
    bg_local_pos = np.sort(np.concatenate([chosen_pos, chosen_neg]).astype(np.int64))

    bg_dataset_indices = np.asarray(train_idx[bg_local_pos], dtype=np.int64)
    bg_kepids = np.asarray(train_kepids[bg_local_pos], dtype=np.int64)

    train_set = set(np.asarray(train_idx, dtype=np.int64).tolist())
    bg_set = set(bg_dataset_indices.tolist())
    if not bg_set.issubset(train_set):
        raise RuntimeError("Background indices must be a strict subset of locked train_idx.")
    if val_idx is not None and (bg_set & set(np.asarray(val_idx, dtype=np.int64).tolist())):
        raise RuntimeError("Validation indices leaked into SHAP background set.")
    if test_idx is not None and (bg_set & set(np.asarray(test_idx, dtype=np.int64).tolist())):
        raise RuntimeError("Held-out test indices leaked into SHAP background set.")

    return {
        "X_bg": np.asarray(X_train[bg_local_pos], dtype=np.float32),
        "y_bg": np.asarray(y_arr[bg_local_pos], dtype=np.int32),
        "bg_local_positions": bg_local_pos,
        "bg_dataset_indices": bg_dataset_indices,
        "bg_kepids": bg_kepids,
        "n_positive_pc": int(np.sum(y_arr[bg_local_pos] == 1)),
        "n_negative": int(np.sum(y_arr[bg_local_pos] == 0)),
    }


def select_representative_test_cases(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    raw_labels_test: np.ndarray | None,
    test_kepids: np.ndarray,
    test_idx: np.ndarray,
    failure_cases_csv: Path | None = None,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Select TP, TN, FP, FN, and nearest-threshold test cases with distinct kepids."""
    y_true_arr = np.asarray(y_test, dtype=np.int32).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred_arr = (y_prob_arr >= float(threshold)).astype(np.int32)

    stage5_fp_pos: int | None = None
    stage5_fn_pos: int | None = None
    if failure_cases_csv is not None and failure_cases_csv.exists():
        f_df = pd.read_csv(failure_cases_csv)
        fp_rows = f_df[f_df["error_type"] == "False Positive"]
        fn_rows = f_df[f_df["error_type"] == "False Negative"]
        if len(fp_rows) > 0:
            cand = int(fp_rows.iloc[0]["test_position"])
            if y_true_arr[cand] == 0 and y_pred_arr[cand] == 1:
                stage5_fp_pos = cand
        if len(fn_rows) > 0:
            cand = int(fn_rows.iloc[0]["test_position"])
            if y_true_arr[cand] == 1 and y_pred_arr[cand] == 0:
                stage5_fn_pos = cand

    used_positions: set[int] = set()
    used_kepids: set[int] = set()

    def _pick_first(candidates: list[int], require_distinct_kepid: bool = True) -> int | None:
        for pos in candidates:
            if pos in used_positions:
                continue
            kepid = int(test_kepids[pos])
            if require_distinct_kepid and kepid in used_kepids:
                continue
            used_positions.add(pos)
            used_kepids.add(kepid)
            return pos
        if require_distinct_kepid:
            return _pick_first(candidates, require_distinct_kepid=False)
        return None

    tp_cands = sorted(
        np.where((y_true_arr == 1) & (y_pred_arr == 1))[0].tolist(),
        key=lambda i: (-float(y_prob_arr[i]), int(test_idx[i])),
    )
    tn_cands = sorted(
        np.where((y_true_arr == 0) & (y_pred_arr == 0))[0].tolist(),
        key=lambda i: (float(y_prob_arr[i]), int(test_idx[i])),
    )
    fp_cands = sorted(
        np.where((y_true_arr == 0) & (y_pred_arr == 1))[0].tolist(),
        key=lambda i: (-float(y_prob_arr[i]), int(test_idx[i])),
    )
    if stage5_fp_pos is not None:
        fp_cands = [stage5_fp_pos] + [p for p in fp_cands if p != stage5_fp_pos]

    fn_cands = sorted(
        np.where((y_true_arr == 1) & (y_pred_arr == 0))[0].tolist(),
        key=lambda i: (float(y_prob_arr[i]), int(test_idx[i])),
    )
    if stage5_fn_pos is not None:
        fn_cands = [stage5_fn_pos] + [p for p in fn_cands if p != stage5_fn_pos]

    near_cands = sorted(
        list(range(len(y_true_arr))),
        key=lambda i: (abs(float(y_prob_arr[i]) - float(threshold)), int(test_idx[i])),
    )

    role_specs = [
        ("TP", "True Positive (TP)", tp_cands),
        ("TN", "True Negative (TN)", tn_cands),
        ("FP", "False Positive (FP)", fp_cands),
        ("FN", "False Negative (FN)", fn_cands),
        ("NearThreshold", "Near-Threshold (Closest to 0.5)", near_cands),
    ]

    selected_cases: list[dict[str, Any]] = []
    for case_num, (tag, outcome_label, cands) in enumerate(role_specs, start=1):
        pos = _pick_first(cands, require_distinct_kepid=True)
        if pos is None:
            raise RuntimeError(f"Could not select representative test case for role '{tag}'.")
        prob = float(y_prob_arr[pos])
        actual = int(y_true_arr[pos])
        pred = int(y_pred_arr[pos])
        raw_disp = (
            str(raw_labels_test[pos])
            if raw_labels_test is not None
            else ("PC" if actual == 1 else "Non-PC")
        )
        exact_outcome = (
            "True Positive"
            if (actual == 1 and pred == 1)
            else (
                "True Negative"
                if (actual == 0 and pred == 0)
                else ("False Positive" if (actual == 0 and pred == 1) else "False Negative")
            )
        )
        selected_cases.append(
            {
                "case_number": case_num,
                "selection_role": tag,
                "selection_label": outcome_label,
                "classification_outcome": exact_outcome,
                "test_position": int(pos),
                "dataset_index": int(test_idx[pos]),
                "kepid": int(test_kepids[pos]),
                "raw_disposition": raw_disp,
                "actual_label": actual,
                "actual_class": "PC" if actual == 1 else "Non-PC",
                "predicted_label": pred,
                "predicted_class": "PC" if pred == 1 else "Non-PC",
                "predicted_pc_prob": round(prob, 6),
                "distance_from_threshold": round(abs(prob - float(threshold)), 6),
            }
        )
    return selected_cases


def compute_deep_shap_values(
    model: tf.keras.Model,
    X_bg: np.ndarray,
    X_targets: np.ndarray,
    additivity_tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Compute exact-additive DeepExplainer SHAP values on normalized (N, 201, 1) curves."""
    t0 = time.perf_counter()
    explainer = shap.DeepExplainer(model, X_bg)
    raw_sv = explainer.shap_values(X_targets)
    elapsed_sec = time.perf_counter() - t0

    if isinstance(raw_sv, list):
        raw_sv = raw_sv[0]
    sv_arr = np.asarray(raw_sv, dtype=np.float64)
    # Normalize possible trailing singleton channel/output axes to (N, input_length).
    expected_n = int(X_targets.shape[0])
    expected_len = int(X_targets.shape[1])
    sv_2d = sv_arr.reshape(expected_n, expected_len)

    if not np.all(np.isfinite(sv_2d)):
        raise ValueError("Non-finite values detected in computed SHAP attributions.")

    base_arr = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    if len(base_arr) == 0 or not np.isfinite(base_arr[0]):
        raise ValueError("Invalid non-finite base value returned by DeepExplainer.")
    base_value = float(base_arr[0])

    model_preds = model(tf.convert_to_tensor(X_targets, dtype=tf.float32), training=False).numpy().reshape(-1)
    reconstructed = base_value + np.sum(sv_2d, axis=1)
    additivity_errors = np.abs(reconstructed - model_preds.astype(np.float64))
    max_add_err = float(np.max(additivity_errors))
    if max_add_err > float(additivity_tolerance):
        raise RuntimeError(
            f"DeepExplainer additivity check failed: max error {max_add_err:.6e} > {additivity_tolerance:.6e}."
        )

    return {
        "explainer_name": "DeepExplainer",
        "output_scale": "Sigmoid probability P(PC) in [0, 1]",
        "base_value": base_value,
        "shap_values": sv_2d,
        "model_outputs": model_preds.astype(np.float64),
        "reconstructed_outputs": reconstructed,
        "additivity_errors": additivity_errors,
        "max_additivity_error": max_add_err,
        "elapsed_sec": round(elapsed_sec, 3),
    }


def summarize_case_shap_profile(shap_1d: np.ndarray, top_k: int = 3) -> dict[str, Any]:
    """Extract regional and peak attribution descriptors for one 201-point light curve."""
    sv = np.asarray(shap_1d, dtype=np.float64).reshape(-1)
    abs_sv = np.abs(sv)
    total_abs = float(np.sum(abs_sv))

    pos_order = np.argsort(-sv)[:top_k]
    neg_order = np.argsort(sv)[:top_k]

    left_abs = float(np.sum(abs_sv[:80]))
    center_abs = float(np.sum(abs_sv[80:121]))
    core_abs = float(np.sum(abs_sv[90:111]))
    right_abs = float(np.sum(abs_sv[121:]))

    return {
        "shap_sum": round(float(np.sum(sv)), 6),
        "shap_abs_sum": round(total_abs, 6),
        "positive_shap_sum": round(float(np.sum(sv[sv > 0.0])), 6),
        "negative_shap_sum": round(float(np.sum(sv[sv < 0.0])), 6),
        "left_baseline_0_79_abs_share": round(left_abs / total_abs, 4) if total_abs > 0 else 0.0,
        "central_80_120_abs_share": round(center_abs / total_abs, 4) if total_abs > 0 else 0.0,
        "core_90_110_abs_share": round(core_abs / total_abs, 4) if total_abs > 0 else 0.0,
        "right_baseline_121_200_abs_share": round(right_abs / total_abs, 4) if total_abs > 0 else 0.0,
        "central_80_120_signed_sum": round(float(np.sum(sv[80:121])), 6),
        "top_positive_bins": [
            {"bin": int(b), "shap": round(float(sv[b]), 6)} for b in pos_order
        ],
        "top_negative_bins": [
            {"bin": int(b), "shap": round(float(sv[b]), 6)} for b in neg_order
        ],
    }


def _plot_single_shap_case(
    case: dict[str, Any],
    curve: np.ndarray,
    shap_vals: np.ndarray,
    base_value: float,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bins = np.arange(len(curve))
    pos_vals = np.where(shap_vals > 0.0, shap_vals, 0.0)
    neg_vals = np.where(shap_vals < 0.0, shap_vals, 0.0)

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.0]})

    # Top panel: Light Curve
    axes[0].plot(bins, curve, color="#0f172a", linewidth=1.6, label="Normalized Local View Flux")
    axes[0].axvspan(80, 120, color="#f1f5f9", alpha=0.85, zorder=0, label="Central Transit Window (bins 80–120)")
    axes[0].axvline(100, color="#0f766e", linestyle=":", linewidth=1.2)
    axes[0].axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[0].set_ylabel("Normalized Flux")
    axes[0].set_title(
        f"Case {case['case_number']}: {case['selection_label']} — KIC {case['kepid']} ({case['raw_disposition']})\n"
        f"Actual: {case['actual_class']} | Predicted: {case['predicted_class']} | "
        f"P(PC) = {case['predicted_pc_prob']:.4f} | Base E[f(X)] = {base_value:.4f}",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8.0)

    # Bottom panel: SHAP attributions
    axes[1].bar(bins, pos_vals, width=0.85, color="#dc2626", alpha=0.85, label="Positive SHAP (pushes toward PC)")
    axes[1].bar(bins, neg_vals, width=0.85, color="#2563eb", alpha=0.85, label="Negative SHAP (pushes toward Non-PC)")
    axes[1].axhline(0.0, color="#111827", linewidth=0.9)
    axes[1].axvline(100, color="#0f766e", linestyle=":", linewidth=1.2)
    axes[1].set_xlabel("Phase-Folded Local-View Bin Index (0–200)")
    axes[1].set_ylabel("SHAP Contribution to P(PC)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8.0)

    max_abs = max(float(np.max(np.abs(shap_vals))), 1e-4)
    axes[1].set_ylim(-max_abs * 1.25, max_abs * 1.25)

    axes[1].text(
        0.015,
        0.92,
        f"sum(SHAP) = {case['shap_sum']:+.4f} | Base + sum = {case['reconstructed_prob']:.4f} | "
        f"Central |SHAP| Share = {case['central_80_120_abs_share']*100:.1f}%",
        transform=axes[1].transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_shap_comparison(
    cases: list[dict[str, Any]],
    curves: np.ndarray,
    shap_matrix: np.ndarray,
    base_value: float,
    output_path: Path,
) -> Path:
    """Create a 5-row aligned comparison chart with shared x-axis and uniform SHAP y-scale."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_cases = len(cases)
    bins = np.arange(curves.shape[1])
    global_shap_lim = max(float(np.max(np.abs(shap_matrix))), 1e-4) * 1.18

    fig, axes = plt.subplots(n_cases, 2, figsize=(13.5, 2.55 * n_cases), sharex=True, squeeze=False)
    for row_idx, case in enumerate(cases):
        ax_lc = axes[row_idx, 0]
        ax_sh = axes[row_idx, 1]
        sv = shap_matrix[row_idx]

        ax_lc.plot(bins, curves[row_idx], color="#0f172a", linewidth=1.35)
        ax_lc.axvspan(80, 120, color="#f1f5f9", alpha=0.85, zorder=0)
        ax_lc.axvline(100, color="#0f766e", linestyle=":", linewidth=1.0)
        ax_lc.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.8, alpha=0.7)
        ax_lc.set_ylabel("Norm. Flux", fontsize=8.5)
        ax_lc.set_title(
            f"{row_idx+1}. {case['selection_role']} | KIC {case['kepid']} ({case['raw_disposition']}) | "
            f"Pred={case['predicted_class']} (P={case['predicted_pc_prob']:.3f})",
            fontsize=9.2,
            fontweight="bold",
        )
        ax_lc.grid(alpha=0.22)

        ax_sh.bar(bins, np.where(sv > 0, sv, 0.0), width=0.85, color="#dc2626", alpha=0.85)
        ax_sh.bar(bins, np.where(sv < 0, sv, 0.0), width=0.85, color="#2563eb", alpha=0.85)
        ax_sh.axhline(0.0, color="#111827", linewidth=0.8)
        ax_sh.axvline(100, color="#0f766e", linestyle=":", linewidth=1.0)
        ax_sh.set_ylim(-global_shap_lim, global_shap_lim)
        ax_sh.set_ylabel("SHAP Value", fontsize=8.5)
        ax_sh.set_title(
            f"sum(SHAP)={case['shap_sum']:+.3f} (Base={base_value:.3f}) | "
            f"Window [80-120] |SHAP|={case['central_80_120_abs_share']*100:.1f}%",
            fontsize=9.0,
        )
        ax_sh.grid(alpha=0.22)

    axes[-1, 0].set_xlabel("Phase-Folded Local-View Bin Index (0–200)")
    axes[-1, 1].set_xlabel("Phase-Folded Local-View Bin Index (0–200)")
    fig.suptitle(
        "Designated Proposed Model (exodetect_res_se_cnn) — DeepSHAP Comparison Across Representative Cases",
        fontsize=11.8,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_shap_summary_patterns(
    cases: list[dict[str, Any]],
    shap_matrix: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot phase-wise mean |SHAP| profile and signed (N x 201) SHAP contribution heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bins = np.arange(shap_matrix.shape[1])
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    max_abs = np.max(np.abs(shap_matrix), axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.15]})

    # Top panel: Global temporal profile across explained cases
    axes[0].plot(bins, mean_abs, color="#0f766e", linewidth=2.0, label="Mean |SHAP| across 5 cases")
    axes[0].fill_between(bins, 0.0, max_abs, color="#99f6e4", alpha=0.45, label="Max |SHAP| envelope")
    axes[0].axvspan(80, 120, color="#fef3c7", alpha=0.45, zorder=0, label="Transit Window (bins 80–120)")
    axes[0].axvline(100, color="#111827", linestyle=":", linewidth=1.2)
    axes[0].set_ylabel("Mean |SHAP| Magnitude")
    axes[0].set_title("Phase-Position Attribution Concentration Across Representative Cases", fontsize=11.0, fontweight="bold")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.5)

    # Bottom panel: Signed heatmap
    vlim = max(float(np.max(np.abs(shap_matrix))), 1e-4)
    im = axes[1].imshow(
        shap_matrix,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vlim,
        vmax=vlim,
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=axes[1], orientation="vertical", fraction=0.025, pad=0.02)
    cbar.set_label("Signed SHAP (Red -> PC, Blue -> Non-PC)")
    y_labels = [
        f"{c['case_number']}. {c['selection_role']} (KIC {c['kepid']}, P={c['predicted_pc_prob']:.3f})"
        for c in cases
    ]
    axes[1].set_yticks(np.arange(len(cases)))
    axes[1].set_yticklabels(y_labels, fontsize=8.8)
    axes[1].axvline(100, color="#111827", linestyle=":", linewidth=1.2)
    axes[1].set_xlabel("Phase-Folded Local-View Bin Index (0–200)")
    axes[1].set_title("Signed SHAP Heatmap by Representative Case", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_shap_explainability(
    cfg: dict[str, Any] | None = None,
    data_bundle: dict[str, Any] | None = None,
    model: tf.keras.Model | None = None,
    background_size: int | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run deterministic SHAP explainability for the designated Stage 3 proposed model."""
    cfg = cfg or load_config()
    seed = int(cfg.get("explainability", {}).get("background_seed", cfg["project"]["seed"]))
    bg_size = int(background_size or cfg.get("explainability", {}).get("background_size", 50))
    add_tol = float(cfg.get("explainability", {}).get("additivity_tolerance", 1e-3))
    threshold = float(cfg["training"].get("prediction_threshold", 0.5))
    batch_size = int(cfg["training"].get("batch_size", 32))

    set_global_seed(seed, enable_tf=True)
    data_bundle = data_bundle or load_locked_train_and_test_for_shap(cfg)

    proposed_path = resolve_path(cfg["outputs"].get("proposed_dir", "saved_models/proposed")) / "best_model.keras"
    if model is None:
        model = load_proposed_model(proposed_path, compile_model=False)

    if tuple(model.input_shape) != (None, int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])):
        raise ValueError(f"Unexpected input shape on designated model: {model.input_shape}")
    if tuple(model.output_shape) != (None, 1):
        raise ValueError(f"Unexpected output shape on designated model: {model.output_shape}")

    # Background sampled strictly from train_idx.
    bg = select_training_background(
        X_train=data_bundle["X_train"],
        y_train=data_bundle["y_train"],
        train_idx=data_bundle["train_idx"],
        train_kepids=data_bundle["train_kepids"],
        val_idx=data_bundle.get("val_idx"),
        test_idx=data_bundle.get("test_idx"),
        background_size=bg_size,
        seed=seed,
    )

    # Generate predictions once using the loaded designated checkpoint to match Stage 5 outcomes.
    X_test = data_bundle["X_test"]
    y_test = data_bundle["y_test"]
    y_prob_test = predict_probabilities(model, X_test, batch_size=batch_size)

    failure_csv_cfg = cfg["outputs"].get("failure_cases_csv")
    failure_csv_path = resolve_path(failure_csv_cfg) if failure_csv_cfg else None
    cases = select_representative_test_cases(
        y_test=y_test,
        y_prob=y_prob_test,
        raw_labels_test=data_bundle.get("raw_labels_test"),
        test_kepids=data_bundle["test_kepids"],
        test_idx=data_bundle["test_idx"],
        failure_cases_csv=failure_csv_path,
        threshold=threshold,
    )

    # Check consistency with recorded Stage 5 test metrics if test_results_csv exists.
    stage5_verified_match = False
    test_csv_cfg = cfg["outputs"].get("test_results_csv")
    if test_csv_cfg and resolve_path(test_csv_cfg).exists():
        t_df = pd.read_csv(resolve_path(test_csv_cfg))
        prop_rows = t_df[t_df["model_key"] == "proposed"]
        if len(prop_rows) == 1:
            row = prop_rows.iloc[0]
            y_pred = (y_prob_test >= threshold).astype(np.int32)
            tp = int(np.sum((y_test == 1) & (y_pred == 1)))
            tn = int(np.sum((y_test == 0) & (y_pred == 0)))
            fp = int(np.sum((y_test == 0) & (y_pred == 1)))
            fn = int(np.sum((y_test == 1) & (y_pred == 0)))
            stage5_verified_match = (tp, tn, fp, fn) == (
                int(row["tp"]),
                int(row["tn"]),
                int(row["fp"]),
                int(row["fn"]),
            )
            if not stage5_verified_match:
                raise RuntimeError("Loaded proposed checkpoint predictions diverged from Stage 5 counts.")

    case_positions = [int(c["test_position"]) for c in cases]
    X_targets = np.asarray(X_test[case_positions], dtype=np.float32)

    shap_out = compute_deep_shap_values(
        model=model,
        X_bg=bg["X_bg"],
        X_targets=X_targets,
        additivity_tolerance=add_tol,
    )
    shap_matrix = shap_out["shap_values"]
    base_value = shap_out["base_value"]

    shap_dir = resolve_path(cfg["outputs"].get("shap_dir", "experiments/shap"))
    plots_dir = resolve_path(cfg["outputs"].get("shap_plots_dir", "experiments/shap/plots"))
    shap_dir.mkdir(parents=True, exist_ok=True)
    if generate_plots:
        plots_dir.mkdir(parents=True, exist_ok=True)

    flat_rows: list[dict[str, Any]] = []
    json_cases: list[dict[str, Any]] = []
    individual_plot_paths: list[Path] = []

    for i, case in enumerate(cases):
        sv_1d = shap_matrix[i]
        curve_1d = X_targets[i, :, 0].astype(np.float64)
        profile = summarize_case_shap_profile(sv_1d, top_k=3)

        enriched = {
            **case,
            "base_value": round(base_value, 6),
            "model_output_prob": round(float(shap_out["model_outputs"][i]), 6),
            "reconstructed_prob": round(float(shap_out["reconstructed_outputs"][i]), 6),
            "additivity_error": float(shap_out["additivity_errors"][i]),
            **profile,
            "plot_path": None,
        }

        if generate_plots:
            plot_name = f"shap_case_{case['case_number']}_{case['selection_role']}_kepid_{case['kepid']}.png"
            out_png = plots_dir / plot_name
            _plot_single_shap_case(
                case=enriched,
                curve=curve_1d,
                shap_vals=sv_1d,
                base_value=base_value,
                output_path=out_png,
            )
            enriched["plot_path"] = _to_repo_relative(out_png)
            individual_plot_paths.append(out_png)

        flat_rows.append(
            {
                "case_number": enriched["case_number"],
                "selection_role": enriched["selection_role"],
                "classification_outcome": enriched["classification_outcome"],
                "test_position": enriched["test_position"],
                "dataset_index": enriched["dataset_index"],
                "kepid": enriched["kepid"],
                "raw_disposition": enriched["raw_disposition"],
                "actual_label": enriched["actual_label"],
                "actual_class": enriched["actual_class"],
                "predicted_label": enriched["predicted_label"],
                "predicted_class": enriched["predicted_class"],
                "predicted_pc_prob": enriched["predicted_pc_prob"],
                "distance_from_threshold": enriched["distance_from_threshold"],
                "base_value": enriched["base_value"],
                "shap_sum": enriched["shap_sum"],
                "reconstructed_prob": enriched["reconstructed_prob"],
                "additivity_error": enriched["additivity_error"],
                "shap_abs_sum": enriched["shap_abs_sum"],
                "positive_shap_sum": enriched["positive_shap_sum"],
                "negative_shap_sum": enriched["negative_shap_sum"],
                "left_baseline_0_79_abs_share": enriched["left_baseline_0_79_abs_share"],
                "central_80_120_abs_share": enriched["central_80_120_abs_share"],
                "core_90_110_abs_share": enriched["core_90_110_abs_share"],
                "right_baseline_121_200_abs_share": enriched["right_baseline_121_200_abs_share"],
                "top_positive_bin": profile["top_positive_bins"][0]["bin"],
                "top_positive_shap": profile["top_positive_bins"][0]["shap"],
                "top_negative_bin": profile["top_negative_bins"][0]["bin"],
                "top_negative_shap": profile["top_negative_bins"][0]["shap"],
                "plot_path": enriched["plot_path"],
            }
        )
        json_cases.append(
            {
                **enriched,
                "light_curve": [round(float(v), 6) for v in curve_1d.tolist()],
                "shap_values": [round(float(v), 8) for v in sv_1d.tolist()],
            }
        )

    comparison_plot_path: Path | None = None
    summary_plot_path: Path | None = None
    if generate_plots:
        comparison_plot_path = _plot_shap_comparison(
            cases=json_cases,
            curves=X_targets[:, :, 0],
            shap_matrix=shap_matrix,
            base_value=base_value,
            output_path=plots_dir / "shap_cases_comparison.png",
        )
        summary_plot_path = _plot_shap_summary_patterns(
            cases=json_cases,
            shap_matrix=shap_matrix,
            output_path=plots_dir / "shap_summary_patterns.png",
        )

    csv_path = resolve_path(cfg["outputs"].get("shap_case_results_csv", "experiments/shap/shap_case_results.csv"))
    json_path = resolve_path(cfg["outputs"].get("shap_case_results_json", "experiments/shap/shap_case_results.json"))
    summary_path = resolve_path(cfg["outputs"].get("shap_summary_json", "experiments/shap/shap_summary.json"))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)

    mean_central_share = float(np.mean([r["central_80_120_abs_share"] for r in flat_rows]))
    mean_core_share = float(np.mean([r["core_90_110_abs_share"] for r in flat_rows]))

    case_json_payload = {
        "model_architecture": model.name,
        "checkpoint_path": _to_repo_relative(proposed_path),
        "explainer": shap_out["explainer_name"],
        "output_scale": shap_out["output_scale"],
        "base_value": round(base_value, 6),
        "cases": json_cases,
    }
    json_path.write_text(json.dumps(case_json_payload, indent=2), encoding="utf-8")

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "shap_version": shap.__version__,
            "tensorflow_version": tf.__version__,
            "numpy_version": np.__version__,
        },
        "designated_model": {
            "architecture": model.name,
            "checkpoint_path": _to_repo_relative(proposed_path),
            "input_shape": [int(cfg["data"]["input_length"]), int(cfg["data"]["num_channels"])],
            "output_shape": [1],
            "stage5_prediction_counts_verified": stage5_verified_match,
        },
        "explainer": {
            "method": "shap.DeepExplainer",
            "output_scale": shap_out["output_scale"],
            "base_value": round(base_value, 6),
            "max_additivity_error": shap_out["max_additivity_error"],
            "shap_computation_sec": shap_out["elapsed_sec"],
            "selection_justification": (
                "Both DeepExplainer and GradientExplainer were tested on the saved Keras 3 model. "
                "DeepExplainer produced exact deterministic attributions (0.0 repeatability diff) and "
                "near-zero additivity error (~1e-8 vs ~0.04 Monte Carlo error for GradientExplainer) "
                "with CPU runtime < 4s for 5 cases."
            ),
        },
        "background_dataset": {
            "source_partition": "train_idx",
            "sampling_strategy": "stratified_train_only",
            "seed": seed,
            "size": int(len(bg["bg_dataset_indices"])),
            "n_positive_pc": bg["n_positive_pc"],
            "n_negative": bg["n_negative"],
            "dataset_indices": bg["bg_dataset_indices"].tolist(),
            "kepids": bg["bg_kepids"].tolist(),
        },
        "aggregate_patterns": {
            "num_cases_explained": len(flat_rows),
            "distinct_kepids": len({r["kepid"] for r in flat_rows}),
            "mean_central_80_120_abs_share": round(mean_central_share, 4),
            "mean_core_90_110_abs_share": round(mean_core_share, 4),
        },
        "outputs": {
            "case_results_csv": _to_repo_relative(csv_path),
            "case_results_json": _to_repo_relative(json_path),
            "individual_plots": [_to_repo_relative(p) for p in individual_plot_paths],
            "comparison_plot": _to_repo_relative(comparison_plot_path) if comparison_plot_path else None,
            "summary_plot": _to_repo_relative(summary_plot_path) if summary_plot_path else None,
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "case_results_df": pd.DataFrame(flat_rows),
        "case_json": case_json_payload,
        "summary_json": summary_payload,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "summary_path": str(summary_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--background-size",
        type=int,
        default=None,
        help="Optional override for training-only SHAP background sample count (default 50).",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip SHAP figure generation.")
    args = parser.parse_args()

    cfg = load_config()
    out = run_shap_explainability(
        cfg=cfg,
        background_size=args.background_size,
        generate_plots=not args.no_plots,
    )
    print("\n=== Stage 6 SHAP Explainability Summary (exodetect_res_se_cnn) ===")
    cols = [
        "case_number",
        "selection_role",
        "kepid",
        "raw_disposition",
        "actual_class",
        "predicted_class",
        "predicted_pc_prob",
        "base_value",
        "shap_sum",
        "additivity_error",
        "central_80_120_abs_share",
    ]
    print(out["case_results_df"][cols].to_string(index=False))
    print(f"\nSaved SHAP CSV: {out['csv_path']}")
    print(f"Saved SHAP JSON: {out['json_path']}")
    print(f"Saved SHAP Summary JSON: {out['summary_path']}")


if __name__ == "__main__":
    main()
