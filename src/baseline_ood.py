"""Thiết lập báo cáo validation cho Logistic Regression."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src import ood_reports

BASELINE_METHODS = ("msp", "entropy", "margin")


def select_best_baseline_method(detectors: Mapping[str, Any]) -> str:
    return ood_reports.select_best_method(detectors, BASELINE_METHODS)


def select_validation_errors(
    predictions: pd.DataFrame, source: pd.DataFrame, *, limit: int = 5
) -> pd.DataFrame:
    return ood_reports.select_validation_errors(
        predictions, source, include_intent_errors=True, limit=limit
    )


def save_baseline_figures(
    predictions: pd.DataFrame,
    sweep: pd.DataFrame,
    detectors: Mapping[str, Any],
    output_dir: Path,
) -> None:
    ood_reports.save_detector_figures(
        predictions, sweep, detectors, output_dir, prefix="baseline_ood",
        title="Logistic Regression · validation",
        method_titles={name: f"B-{name.upper()}" for name in BASELINE_METHODS},
        confusion_methods=("msp",),
    )
