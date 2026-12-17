"""Reporting helpers shared by the two OOD experiments."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

OOD_FIGURES = (
    "score_distribution", "roc_curve", "pr_curve", "threshold_sweep", "confusion_matrix",
)


def select_best_method(detectors: Mapping[str, Any], preference: Sequence[str]) -> str:
    """Rank fitted methods by validation OOD F1, known rejection, then preference order."""
    ood_metrics = {name: entry["validation_metrics"]["ood"] for name, entry in detectors.items()}
    return max(
        (name for name in preference if name in ood_metrics),
        key=lambda name: (ood_metrics[name]["ood_f1"], -ood_metrics[name]["known_rejection_rate"]),
    )


def select_validation_errors(
    predictions: pd.DataFrame,
    source: pd.DataFrame,
    *,
    include_intent_errors: bool = False,
    limit: int = 5,
) -> pd.DataFrame:
    """Select representative validation errors with a stable sample-ID tie break."""
    if limit < 1 or not predictions["split"].eq("validation").all():
        raise ValueError("Error analysis requires validation predictions and a positive limit")
    labels = source[["split", "sample_id", "text", "true_label_name", "predicted_label_name"]]
    scored = predictions.loc[predictions["ood_score"].notna()]
    rows = scored.merge(labels, on=["split", "sample_id"], how="left", validate="many_to_one")
    columns = [
        "split", "method", "sample_id", "text", "true_label_name", "predicted_label_name",
        "raw_confidence", "ood_score", "threshold", "error_type",
    ]
    rows["confidence"] = rows["raw_confidence"]
    if "calibrated_confidence" in rows:
        columns.insert(7, "calibrated_confidence")
        rows["confidence"] = rows["calibrated_confidence"].fillna(rows["raw_confidence"])
    examples = []
    for _, method_rows in rows.groupby("method", sort=True):
        is_ood = method_rows["is_ood"]
        rejected = method_rows["predicted_ood"]
        known_rejected = ~is_ood & rejected
        groups = [
            ("known_rejected", known_rejected, "ood_score"),
            ("ood_accepted", is_ood & ~rejected, "confidence"),
        ]
        if include_intent_errors:
            correct = method_rows["true_label"].eq(method_rows["predicted_label"])
            groups.extend([
                ("correct_known_rejected", known_rejected & correct, "ood_score"),
                ("accepted_known_misclassified", ~is_ood & ~rejected & ~correct, "confidence"),
            ])
        for error_type, mask, priority in groups:
            selected = method_rows.loc[mask].sort_values(
                [priority, "sample_id"], ascending=[False, True]
            ).head(limit)
            examples.append(selected.assign(error_type=error_type)[columns])
    return pd.concat(examples, ignore_index=True) if examples else pd.DataFrame(columns=columns)


def save_detector_figures(
    predictions: pd.DataFrame,
    sweep: pd.DataFrame,
    detectors: Mapping[str, Any],
    output_dir: Path,
    *,
    prefix: str,
    title: str,
    method_titles: Mapping[str, str],
    confusion_methods: Sequence[str],
) -> None:
    """Save common figures for all scored methods and the requested confusion matrices."""
    from matplotlib.figure import Figure

    from src.plot_ood import (
        plot_confusion_matrix,
        plot_pr_curve,
        plot_roc_curve,
        plot_score_distribution,
        plot_threshold_sweep,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    scored = [name for name in method_titles if name in detectors and name != "closed"]
    figure_width = max(5, 14 * len(scored) / 3)
    figures = {
        name: Figure(figsize=(figure_width, 4), layout="constrained") for name in OOD_FIGURES[:-1]
    }
    axes = {
        name: figure.subplots(1, len(scored), squeeze=False)[0] for name, figure in figures.items()
    }
    for index, method in enumerate(scored):
        rows = predictions.loc[predictions["method"].eq(method)]
        scores, is_ood = rows["ood_score"], rows["is_ood"]
        threshold = detectors[method]["threshold"]
        label = method_titles[method]
        plot_score_distribution(
            scores, is_ood, threshold=threshold, title=label, ax=axes["score_distribution"][index]
        )
        plot_roc_curve(scores, is_ood, label=label, ax=axes["roc_curve"][index])
        plot_pr_curve(scores, is_ood, label=label, ax=axes["pr_curve"][index])
        plot_threshold_sweep(
            sweep.loc[sweep["method"].eq(method)], threshold=threshold, title=label,
            ax=axes["threshold_sweep"][index],
        )

    confusion = Figure(figsize=(5 * len(confusion_methods), 4), layout="constrained")
    panels = confusion.subplots(1, len(confusion_methods), squeeze=False)[0]
    for method, panel in zip(confusion_methods, panels, strict=True):
        plot_confusion_matrix(
            detectors[method]["validation_metrics"]["ood"],
            title=f"{method_titles[method]} confusion matrix", ax=panel,
        )
    figures["confusion_matrix"] = confusion
    for name, figure in figures.items():
        figure.suptitle(title)
        figure.savefig(output_dir / f"{prefix}_{name}.png", dpi=150)
