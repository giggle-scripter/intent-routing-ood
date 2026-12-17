"""Validation reports for the classical OOD experiments."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src import ood_reports

BASELINE_METHODS = ("msp", "entropy", "margin")


def select_best_baseline_method(detectors: Mapping[str, Any]) -> str:
    """Rank fitted baselines by validation F1, then known rejection and method order."""
    return ood_reports.select_best_method(detectors, BASELINE_METHODS)


def select_validation_errors(
    predictions: pd.DataFrame, source: pd.DataFrame, *, limit: int = 5
) -> pd.DataFrame:
    """Pick representative validation errors for each method with an OOD score."""
    return ood_reports.select_validation_errors(
        predictions, source, include_intent_errors=True, limit=limit
    )


def save_baseline_figures(
    predictions: pd.DataFrame,
    sweep: pd.DataFrame,
    detectors: Mapping[str, Any],
    output_dir: Path,
) -> None:
    """Save validation figures using the shared plots and the fitted detector outputs."""
    ood_reports.save_detector_figures(
        predictions, sweep, detectors, output_dir, prefix="baseline_ood",
        title="Logistic Regression · validation",
        method_titles={name: f"B-{name.upper()}" for name in BASELINE_METHODS},
        confusion_methods=("msp",),
    )
