"""Figures for the report and the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display in CI or on a server

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import auc, roc_curve
from sklearn.pipeline import Pipeline

INK = "#1f2d3d"
ACCENT = "#2f6f9f"
WARN = "#b4453a"
GRID = "#d8dee6"


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def roc_plot(
    labels: NDArray[np.int64], scores: NDArray[np.float64], path: Path, label: str
) -> Path:
    fpr, tpr, _ = roc_curve(labels, scores)
    auc_value = float(auc(fpr, tpr))
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=160)
    ax.plot(
        fpr, tpr, color=ACCENT, linewidth=2, label=f"{label}  (AUC {auc_value:.3f})"
    )
    ax.plot([0, 1], [0, 1], color=GRID, linestyle="--", linewidth=1.2, label="chance")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    _style(ax, "Out-of-fold ROC curve", "False positive rate", "True positive rate")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def calibration_plot(
    labels: NDArray[np.int64], scores: NDArray[np.float64], path: Path
) -> Path:
    prob_true, prob_pred = calibration_curve(
        labels, scores, n_bins=8, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=160)
    ax.plot([0, 1], [0, 1], color=GRID, linestyle="--", linewidth=1.2, label="perfect")
    ax.plot(prob_pred, prob_true, color=ACCENT, marker="o", linewidth=2, label="model")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    _style(
        ax,
        "Calibration (8 quantile bins)",
        "Predicted P(investment grade)",
        "Observed share",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def rating_distribution_plot(frame: pd.DataFrame, path: Path) -> Path:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=160)

    counts = (
        frame["Rating"]
        .value_counts()
        .reindex(
            frame.drop_duplicates("Rating").sort_values("rating_ordinal")["Rating"]
        )
    )
    left.bar(range(len(counts)), counts.values, color=ACCENT)
    left.set_xticks(range(len(counts)))
    left.set_xticklabels(list(counts.index), rotation=90, fontsize=7)
    _style(left, "Ratings in the sample", "S&P grade", "Rows")

    by_year = frame.groupby("year")["is_investment_grade"].agg(["size", "mean"])
    right.plot(by_year.index, by_year["mean"], color=ACCENT, marker="o", linewidth=2)
    right.set_ylim(0, 1)
    _style(right, "Investment-grade share by year", "Year", "Share rated IG")
    for year, row in by_year.iterrows():
        right.annotate(
            f"{row['size']:.0f}",
            (year, row["mean"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7,
            color=INK,
        )
    right.text(
        0.01,
        0.03,
        "labels = rows in that year",
        transform=right.transAxes,
        fontsize=7,
        color=INK,
    )

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def importance_plot(
    model: Pipeline,
    X: pd.DataFrame,
    y: NDArray[np.int64],
    path: Path,
    n_repeats: int = 5,
    seed: int = 0,
) -> Path:
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=seed, scoring="roc_auc"
    )
    order = np.argsort(result.importances_mean)
    names = [X.columns[i] for i in order]
    means = result.importances_mean[order]
    stds = result.importances_std[order]

    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=160)
    ax.barh(
        range(len(names)), means, xerr=stds, color=ACCENT, error_kw={"ecolor": GRID}
    )
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    _style(
        ax,
        "Permutation importance on holdout (AUC drop)",
        "Drop in ROC AUC when shuffled",
        "",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
