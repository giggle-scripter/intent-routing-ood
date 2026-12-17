"""Validation reports for the classical OOD experiments."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

BASELINE_METHODS = ("msp", "entropy", "margin")
BASELINE_FIGURES = (
    "score_distribution", "roc_curve", "pr_curve", "threshold_sweep", "confusion_matrix",
)


def select_best_baseline_method(detectors: Mapping[str, Any]) -> str:
    """Rank fitted baselines by validation F1, then known rejection and method order."""
    scores = {method: detectors[method]["validation_metrics"]["ood"] for method in BASELINE_METHODS}
    return max(
        BASELINE_METHODS,
        key=lambda method: (scores[method]["ood_f1"], -scores[method]["known_rejection_rate"]),
    )


def select_validation_errors(
    predictions: pd.DataFrame, source: pd.DataFrame, *, limit: int = 5
) -> pd.DataFrame:
    """Pick representative validation errors for each method with an OOD score."""
    if limit < 1 or not predictions["split"].eq("validation").all():
        raise ValueError("Error analysis requires validation predictions and a positive limit")
    labels = source[["split", "sample_id", "text", "true_label_name", "predicted_label_name"]]
    scored = predictions.loc[predictions["method"].isin(BASELINE_METHODS)]
    rows = scored.merge(labels, on=["split", "sample_id"], how="left", validate="many_to_one")
    columns = [
        "split", "method", "sample_id", "text", "true_label_name", "predicted_label_name",
        "raw_confidence", "ood_score", "threshold", "error_type",
    ]
    examples = []
    for _, method_rows in rows.groupby("method", sort=True):
        is_ood = method_rows["is_ood"]
        rejected = method_rows["predicted_ood"]
        correct_intent = method_rows["true_label"].eq(method_rows["predicted_label"])
        known_rejected = ~is_ood & rejected
        groups = (
            ("known_rejected", known_rejected, "ood_score"),
            ("ood_accepted", is_ood & ~rejected, "raw_confidence"),
            ("correct_known_rejected", known_rejected & correct_intent, "ood_score"),
            ("accepted_known_misclassified", ~is_ood & ~rejected & ~correct_intent,
             "raw_confidence"),
        )
        for error_type, mask, priority in groups:
            selected = method_rows.loc[mask].sort_values(
                [priority, "sample_id"], ascending=[False, True]
            ).head(limit)
            examples.append(selected.assign(error_type=error_type)[columns])
    return pd.concat(examples, ignore_index=True) if examples else pd.DataFrame(columns=columns)


def save_baseline_figures(
    predictions: pd.DataFrame,
    sweep: pd.DataFrame,
    detectors: Mapping[str, Any],
    output_dir: Path,
) -> None:
    """Save validation figures using the shared plots and the fitted detector outputs."""
    from matplotlib.figure import Figure

    from src.plot_ood import (
        plot_confusion_matrix,
        plot_pr_curve,
        plot_roc_curve,
        plot_score_distribution,
        plot_threshold_sweep,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        name: Figure(figsize=(14, 4), layout="constrained") for name in BASELINE_FIGURES[:-1]
    }
    axes = {name: figure.subplots(1, len(BASELINE_METHODS)) for name, figure in figures.items()}
    for index, method in enumerate(BASELINE_METHODS):
        rows = predictions.loc[predictions["method"].eq(method)]
        scores, is_ood = rows["ood_score"], rows["is_ood"]
        threshold = detectors[method]["threshold"]
        title = f"B-{method.upper()}"
        plot_score_distribution(
            scores, is_ood, threshold=threshold, title=title, ax=axes["score_distribution"][index]
        )
        plot_roc_curve(scores, is_ood, label=title, ax=axes["roc_curve"][index])
        plot_pr_curve(scores, is_ood, label=title, ax=axes["pr_curve"][index])
        plot_threshold_sweep(
            sweep.loc[sweep["method"].eq(method)], threshold=threshold, title=title,
            ax=axes["threshold_sweep"][index],
        )

    confusion = Figure(figsize=(5, 4), layout="constrained")
    plot_confusion_matrix(
        detectors["msp"]["validation_metrics"]["ood"],
        title="B-MSP confusion matrix", ax=confusion.subplots(),
    )
    figures["confusion_matrix"] = confusion
    for name, figure in figures.items():
        figure.suptitle("Logistic Regression · validation")
        figure.savefig(output_dir / f"baseline_ood_{name}.png", dpi=150)
