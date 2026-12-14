"""Light-curve and simplified signal-attribution visualizations for ExoDetect."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np


def plot_light_curve_chart(
    curve_1d: np.ndarray,
    title: str = "Phase-Folded Light Curve",
    highlight_center_window: bool = True,
) -> matplotlib.figure.Figure:
    """Plot a 201-point normalized stellar brightness curve clearly."""
    flux = np.asarray(curve_1d, dtype=np.float32).reshape(-1)
    steps = np.arange(len(flux))

    fig, ax = plt.subplots(figsize=(8.8, 3.35), dpi=140, constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    if highlight_center_window and len(flux) == 201:
        ax.axvspan(80, 120, color="#dbeafe", alpha=0.48, label="Expected Transit Window (Steps 80-120)")

    ax.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.95, label="Baseline Brightness (0.0)")
    ax.plot(steps, flux, color="#1e3a8a", linewidth=1.5, label="Normalized Brightness")
    ax.scatter(steps, flux, color="#2563eb", s=10, alpha=0.72, zorder=3)

    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
    ax.set_xlabel("Observation Step Along Transit Window (0-200)", fontsize=9.2, color="#334155")
    ax.set_ylabel("Relative Brightness (Normalized)", fontsize=9.2, color="#334155")
    ax.set_xlim(0, max(1, len(flux) - 1))
    ax.grid(True, linestyle=":", alpha=0.45, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    return fig


def plot_signal_explanation_chart(
    curve_1d: np.ndarray,
    attributions: np.ndarray | list[float],
    title: str = "Regions Influencing the Transit Signal Score",
) -> matplotlib.figure.Figure:
    """Plot the brightness curve aligned above per-step supporting/opposing influences."""
    flux = np.asarray(curve_1d, dtype=np.float32).reshape(-1)
    attr = np.asarray(attributions, dtype=np.float64).reshape(-1)
    steps = np.arange(len(flux))

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(9.0, 5.0),
        dpi=140,
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 1.08]},
    )
    fig.patch.set_facecolor("#ffffff")

    for ax in (ax_top, ax_bot):
        ax.set_facecolor("#ffffff")
        ax.axvspan(80, 120, color="#eff6ff", alpha=0.65, zorder=0)
        ax.grid(True, linestyle=":", alpha=0.45, color="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_top.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax_top.plot(steps, flux, color="#1e3a8a", linewidth=1.5, label="Normalized Brightness")
    ax_top.set_ylabel("Brightness", fontsize=9.0, color="#334155")
    ax_top.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
    ax_top.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    pos_attr = np.where(attr > 0.0, attr, 0.0)
    neg_attr = np.where(attr < 0.0, attr, 0.0)
    ax_bot.axhline(0.0, color="#475569", linewidth=0.9)
    ax_bot.bar(steps, pos_attr, width=0.85, color="#15803d", alpha=0.85, label="Pushes Toward Planet Signal")
    ax_bot.bar(steps, neg_attr, width=0.85, color="#b91c1c", alpha=0.85, label="Pushes Toward Other Signal")
    ax_bot.set_ylabel("Signal Influence", fontsize=9.0, color="#334155")
    ax_bot.set_xlabel("Observation Step Along Transit Window (0-200)", fontsize=9.2, color="#334155")
    ax_bot.set_xlim(0, max(1, len(flux) - 1))
    ax_bot.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    return fig
