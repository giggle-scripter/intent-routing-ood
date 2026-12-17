"""Reusable OOD plots. Callers decide when and where to save figures."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import ArrayLike
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.calibration import reliability_bins


def _axes(ax: Axes | None) -> Axes:
    return plt.subplots()[1] if ax is None else ax


def plot_score_distribution(
    scores: ArrayLike,
    is_ood: ArrayLike,
    *,
    threshold: float,
    title: str,
    ax: Axes | None = None,
) -> Axes:
    """Plot score histograms with each group's bin counts normalized by its own size."""
    ax = _axes(ax)
    values, truth = np.asarray(scores), np.asarray(is_ood, dtype=bool)
    for label, subset in (("Known", values[~truth]), ("OOD", values[truth])):
        if subset.size:
            ax.hist(subset, bins=np.linspace(0, 1, 21), weights=np.ones(len(subset)) / len(subset),
                    alpha=0.5, label=label)
    ax.axvline(threshold, linestyle="--", color="black", label="Threshold")
    ax.set(title=title, xlabel="OOD score", ylabel="Fraction within group")
    ax.legend()
    return ax


def plot_roc_curve(
    scores: ArrayLike, is_ood: ArrayLike, *, label: str, ax: Axes | None = None
) -> Axes:
    """Plot an empirical ROC curve with OOD as the positive class."""
    ax = _axes(ax)
    truth, values = np.asarray(is_ood, dtype=bool), np.asarray(scores)
    if np.unique(truth).size != 2:
        raise ValueError("ROC requires known and OOD samples")
    fpr, tpr, _ = roc_curve(truth, values, drop_intermediate=False)
    ax.plot(fpr, tpr, label=f"{label} (AUROC {roc_auc_score(truth, values):.3f})")
    ax.set(xlabel="False positive rate", ylabel="OOD true positive rate", title="OOD ROC curve")
    ax.legend()
    return ax


def plot_pr_curve(
    scores: ArrayLike, is_ood: ArrayLike, *, label: str, ax: Axes | None = None
) -> Axes:
    """Plot OOD precision-recall and the split's OOD prevalence reference."""
    ax = _axes(ax)
    truth, values = np.asarray(is_ood, dtype=bool), np.asarray(scores)
    if np.unique(truth).size != 2:
        raise ValueError("Precision-recall requires known and OOD samples")
    precision, recall, _ = precision_recall_curve(truth, values)
    ax.plot(recall, precision, label=f"{label} (AP {average_precision_score(truth, values):.3f})")
    ax.axhline(truth.mean(), linestyle="--", color="gray", label="OOD prevalence")
    ax.set(xlabel="OOD recall", ylabel="OOD precision", title="OOD precision-recall")
    ax.legend()
    return ax


def plot_threshold_sweep(
    sweep: pd.DataFrame, *, threshold: float, title: str, ax: Axes | None = None
) -> Axes:
    """Show how OOD F1 and known rejection vary over candidate thresholds."""
    ax = _axes(ax)
    ax.plot(sweep["threshold"], sweep["ood_f1"], label="OOD F1")
    ax.plot(sweep["threshold"], sweep["known_rejection_rate"], label="Known rejection rate")
    ax.axvline(threshold, linestyle="--", color="black", label="Selected threshold")
    ax.set(title=title, xlabel="Threshold", ylabel="Rate")
    ax.legend()
    return ax


def plot_confusion_matrix(
    counts: Mapping[str, int], *, title: str, ax: Axes | None = None
) -> Axes:
    """Plot the OOD confusion matrix in known/OOD order."""
    ax = _axes(ax)
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    ConfusionMatrixDisplay(matrix, display_labels=("Known", "OOD")).plot(ax=ax)
    ax.set_title(title)
    return ax


def plot_reliability(
    raw: ArrayLike,
    correct: ArrayLike,
    calibrated: ArrayLike | None = None,
    *,
    n_bins: int = 15,
    ax: Axes | None = None,
) -> Axes:
    """Plot top-label reliability for known examples using only non-empty bins."""
    ax = _axes(ax)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for label, confidence in (("Raw", raw), ("Calibrated", calibrated)):
        if confidence is not None:
            _, mean, accuracy = reliability_bins(confidence, correct, n_bins)
            ax.plot(mean, accuracy, marker="o", label=label)
    ax.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="Mean top-label confidence", ylabel="Accuracy",
        title=f"Known validation reliability ({n_bins} bins)",
    )
    ax.legend()
    return ax


def plot_confidence_distribution(
    raw: ArrayLike,
    calibrated: ArrayLike | None = None,
    *,
    title: str,
    ax: Axes | None = None,
) -> Axes:
    """Compare raw and calibrated top-label confidence within one validation group."""
    ax = _axes(ax)
    for label, confidence in (("Raw", raw), ("Calibrated", calibrated)):
        if confidence is not None and len(confidence):
            values = np.asarray(confidence)
            ax.hist(values, bins=np.linspace(0, 1, 21), weights=np.ones(len(values)) / len(values),
                    alpha=0.5, label=label)
    ax.set(title=title, xlabel="Top-label confidence", ylabel="Fraction within group")
    ax.legend()
    return ax
