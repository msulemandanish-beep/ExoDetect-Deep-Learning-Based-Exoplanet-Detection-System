"""Scientific Matplotlib light-curve, SHAP, and benchmark chart components for ExoDetect."""

from __future__ import annotations

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_light_curve_chart(
    curve_1d: np.ndarray,
    title: str = "Phase-Folded Local-View Light Curve",
    highlight_center_window: bool = True,
) -> matplotlib.figure.Figure:
    """Render a publication-clean 201-bin Kepler local-view flux plot."""
    y = np.asarray(curve_1d, dtype=np.float32).reshape(-1)
    x = np.arange(len(y))

    fig, ax = plt.subplots(figsize=(8.6, 3.3), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    if highlight_center_window and len(y) == 201:
        ax.axvspan(80, 120, color="#dbeafe", alpha=0.45, label="Central Transit Window (Bins 80-120)")

    ax.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.9, label="Zero Median Baseline")
    ax.plot(x, y, color="#1e3a8a", linewidth=1.45, label="Normalized Flux")
    ax.scatter(x, y, color="#1d4ed8", s=10, alpha=0.75, zorder=3)

    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
    ax.set_xlabel("Phase-Folded Observation Bin Index (0-200)", fontsize=9.2, color="#334155")
    ax.set_ylabel("Normalized Flux (median=0, min=-1)", fontsize=9.2, color="#334155")
    ax.set_xlim(0, max(1, len(y) - 1))
    ax.grid(True, linestyle=":", alpha=0.45, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout()
    return fig


def plot_shap_attribution_chart(
    curve_1d: np.ndarray,
    shap_values: np.ndarray | list[float],
    title: str = "Live DeepSHAP Feature Attribution Profile (Proposed CNN)",
) -> matplotlib.figure.Figure:
    """Plot the 201-point light curve aligned vertically with signed DeepSHAP attributions."""
    flux = np.asarray(curve_1d, dtype=np.float32).reshape(-1)
    sv = np.asarray(shap_values, dtype=np.float64).reshape(-1)
    bins = np.arange(len(flux))

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(9.2, 5.2),
        dpi=140,
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 1.05]},
    )
    fig.patch.set_facecolor("#ffffff")

    for ax in (ax_top, ax_bot):
        ax.set_facecolor("#ffffff")
        ax.axvspan(80, 120, color="#eff6ff", alpha=0.65, zorder=0)
        ax.grid(True, linestyle=":", alpha=0.45, color="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_top.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax_top.plot(bins, flux, color="#1e3a8a", linewidth=1.45, label="Normalized Flux")
    ax_top.set_ylabel("Flux (norm.)", fontsize=9.0, color="#334155")
    ax_top.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
    ax_top.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    pos_sv = np.where(sv > 0.0, sv, 0.0)
    neg_sv = np.where(sv < 0.0, sv, 0.0)
    ax_bot.axhline(0.0, color="#475569", linewidth=0.9)
    ax_bot.bar(bins, pos_sv, width=0.85, color="#15803d", alpha=0.85, label="Positive SHAP (+ toward PC)")
    ax_bot.bar(bins, neg_sv, width=0.85, color="#b91c1c", alpha=0.85, label="Negative SHAP (- toward Non-PC)")
    ax_bot.set_ylabel("SHAP Contribution", fontsize=9.0, color="#334155")
    ax_bot.set_xlabel("Phase-Folded Observation Bin Index (0-200)", fontsize=9.2, color="#334155")
    ax_bot.set_xlim(0, max(1, len(flux) - 1))
    ax_bot.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    return fig


def _role_bar_colors(df: pd.DataFrame) -> list[str]:
    colors: list[str] = []
    for _, row in df.iterrows():
        role = str(row.get("role", "baseline"))
        if role == "proposed":
            colors.append("#1e3a8a")
        elif role == "supplementary_ablation":
            colors.append("#0f766e")
        else:
            colors.append("#64748b")
    return colors


def plot_metric_comparison_bars(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
) -> matplotlib.figure.Figure:
    """Render clean bar chart distinguishing Baselines, Designated Proposed, and Supplementary."""
    fig, ax = plt.subplots(figsize=(8.0, 3.9), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    names = df["model_name"].tolist()
    vals = df[metric_col].astype(float).tolist()
    colors = _role_bar_colors(df)

    bars = ax.bar(names, vals, color=colors, width=0.56, edgecolor="#0f172a", linewidth=0.7)
    ax.set_ylim(0.0, min(1.08, max(vals) * 1.16 if vals else 1.0))
    ax.set_ylabel(ylabel, fontsize=9.0, color="#334155")
    ax.set_title(title, fontsize=10.3, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.2, rotation=15)

    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    return fig


def plot_efficiency_comparison(df: pd.DataFrame) -> matplotlib.figure.Figure:
    """Render two-panel Parameter Count and Single-Sample CPU Latency bar comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    names = df["model_name"].tolist()
    params = df["total_params"].astype(int).tolist()
    latencies = df["single_latency_ms"].astype(float).tolist()
    colors = _role_bar_colors(df)

    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.8, rotation=18)

    b1 = ax1.bar(names, params, color=colors, width=0.55, edgecolor="#0f172a", linewidth=0.7)
    ax1.set_title("Model Parameter Count", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax1.set_ylabel("Total Parameters", fontsize=8.8, color="#334155")
    ax1.set_ylim(0, max(params) * 1.18 if params else 1)
    for bar, v in zip(b1, params):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, v + max(params) * 0.02, f"{v:,}", ha="center", va="bottom", fontsize=7.8)

    b2 = ax2.bar(names, latencies, color=colors, width=0.55, edgecolor="#0f172a", linewidth=0.7)
    ax2.set_title("Single-Sample CPU Inference Latency", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax2.set_ylabel("Latency (ms / sample)", fontsize=8.8, color="#334155")
    ax2.set_ylim(0, max(latencies) * 1.18 if latencies else 1)
    for bar, v in zip(b2, latencies):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + max(latencies) * 0.02, f"{v:.2f} ms", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    return fig


def plot_single_confusion_matrix(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    model_name: str,
) -> matplotlib.figure.Figure:
    """Render an individual confusion matrix from archived held-out test counts."""
    cm = np.array([[int(tn), int(fp)], [int(fn), int(tp)]], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Non-PC (0)", "PC (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title=f"Confusion Matrix — {model_name}",
    )
    thresh = cm.max() / 2.0
    row_sums = cm.sum(axis=1)
    for i in range(2):
        for j in range(2):
            pct = (100.0 * cm[i, j] / row_sums[i]) if row_sums[i] > 0 else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "#0f172a",
            )

    fig.tight_layout()
    return fig


def plot_class_distribution(raw_counts: dict[str, int]) -> matplotlib.figure.Figure:
    """Plot the verified raw disposition distribution across NASA Kepler DR24 TCEs."""
    classes = ["PC", "AFP", "NTP"]
    counts = [int(raw_counts.get(k, 0)) for k in classes]
    labels = ["PC (Label 1)", "AFP (Label 0)", "NTP (Label 0)"]
    colors = ["#1e3a8a", "#64748b", "#94a3b8"]

    fig, ax = plt.subplots(figsize=(6.4, 3.5), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="#0f172a", linewidth=0.7)
    ax.set_title("Kepler DR24 Raw Disposition Distribution (N = 15,737)", fontsize=10.2, fontweight="bold", color="#0f172a")
    ax.set_ylabel("Number of TCEs", fontsize=9.0, color="#334155")
    ax.set_ylim(0, max(counts) * 1.16 if counts else 1)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    total = max(1, sum(counts))
    for bar, v in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(counts) * 0.02,
            f"{v:,} ({100.0 * v / total:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    return fig
