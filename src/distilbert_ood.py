"""Đối chiếu handoff M4 và phân tích validation của DistilBERT."""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ood_artifacts import PredictionArtifacts
from src.ood_reports import save_detector_figures

DISTILBERT_METHODS = ("msp", "entropy", "margin", "temperature_scaled_msp")
DISTILBERT_CONFIDENCE_FIGURES = (
    "distilbert_reliability_diagram.png", "distilbert_confidence_distribution.png",
)
MSP_DECISIONS = ("corrected", "degraded", "unchanged_correct", "unchanged_incorrect")


def verify_distilbert_handoff(
    artifacts: PredictionArtifacts,
    metadata: Mapping[str, Any],
    history: object,
    label_mapping: Mapping[str, Any],
    known_validation: Mapping[str, float | int],
) -> dict[str, Any]:
    """Đối chiếu thứ tự lớp và checkpoint thắng theo macro F1 trong lịch sử M4."""
    if artifacts.model != "distilbert" or artifacts.split != "validation":
        raise ValueError("M4 comparison requires DistilBERT validation artifacts")
    weights_hash = metadata.get("weights_sha256")
    if not isinstance(weights_hash, str) or weights_hash.lower() != artifacts.checkpoint_sha256:
        raise ValueError("M4 metadata checkpoint SHA-256 differs from the verified handoff")
    if (
        metadata.get("smoke") is not False or metadata.get("selection_metric") != "macro_f1"
        or metadata.get("n_val") != known_validation["n_samples"]
    ):
        raise ValueError("M4 metadata must describe a full known-validation macro F1 selection")
    classes = artifacts.class_ids.tolist()
    column_by_label = {str(label): i for i, label in enumerate(classes)}
    label_by_column = {str(i): label for i, label in enumerate(classes)}
    if (
        label_mapping.get("class_ids") != classes
        or label_mapping.get("oos_label_id") != artifacts.oos_label_id
        or label_mapping.get("known_label_id_to_classifier_id") != column_by_label
        or label_mapping.get("classifier_id_to_label_id") != label_by_column
        or metadata.get("known_label_id_to_classifier_id") != column_by_label
        or metadata.get("classifier_id_to_label_id") != label_by_column
    ):
        raise ValueError("DistilBERT label mapping does not match the export class order")

    if not isinstance(history, list):
        raise ValueError("M4 training history must be a list of training and evaluation records")
    evaluations = [row for row in history if isinstance(row, dict) and "eval_macro_f1" in row]
    if not evaluations or any(
        type(row["eval_macro_f1"]) not in (int, float) or not np.isfinite(row["eval_macro_f1"])
        for row in evaluations
    ):
        raise ValueError("M4 training history is missing finite validation macro F1 values")
    checkpoint = metadata.get("best_checkpoint_path")
    match = (
        re.search(r"(?:^|[/\\])checkpoint-(\d+)$", checkpoint)
        if isinstance(checkpoint, str) else None
    )
    if match is None:
        raise ValueError("M4 metadata does not identify the selected training checkpoint step")
    step = int(match[1])
    selected = [row for row in evaluations if row.get("global_step") == step]
    best_f1 = max(row["eval_macro_f1"] for row in evaluations)
    epoch = metadata.get("best_epoch")
    if (
        type(epoch) not in (float, int) or not np.isfinite(epoch)
        or len(selected) != 1 or selected[0].get("epoch") != epoch
        or selected[0]["eval_macro_f1"] != best_f1 or metadata.get("best_metric") != best_f1
        or not np.isclose(best_f1, known_validation["macro_f1"], rtol=0, atol=1e-10)
    ):
        raise ValueError("M4 macro F1 and training history do not match the best checkpoint")
    accuracy = selected[0].get("eval_accuracy")
    if type(accuracy) not in (float, int) or not np.isclose(
        accuracy, known_validation["accuracy"], rtol=0, atol=1e-10
    ):
        raise ValueError("M4 training history accuracy does not match the validation export")
    return {
        "selection_metric": "macro_f1", "best_checkpoint_path": checkpoint,
        "best_epoch": epoch, "best_step": step, "best_metric": best_f1,
    }


def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None


def summarize_confidence(
    artifacts: PredictionArtifacts,
    known_validation: Mapping[str, float | int],
    raw_calibration: Mapping[str, float | None],
) -> dict[str, Any]:
    frame = artifacts.frame
    confidence = artifacts.probabilities.max(axis=1)
    known = ~frame["is_ood"].to_numpy()
    correct = frame["true_label"].eq(frame["predicted_label"]).to_numpy()
    ood = confidence[~known]
    percentiles = {"p25": 25, "median": 50, "p75": 75, "p90": 90, "p95": 95}
    quantiles = [None] * len(percentiles)
    if ood.size:
        quantiles = np.percentile(ood, list(percentiles.values())).tolist()
    return {
        "known": {
            **known_validation, **raw_calibration,
            "mean_confidence": _mean(confidence[known]),
            "mean_confidence_correct": _mean(confidence[known & correct]),
            "mean_confidence_incorrect": _mean(confidence[known & ~correct]),
        },
        "ood": {
            "n_samples": int(ood.size), "mean_confidence": _mean(ood),
            **dict(zip(percentiles, quantiles, strict=True)),
        },
    }


def compare_msp_decisions(predictions: pd.DataFrame) -> pd.DataFrame:
    """So quyết định OOD trên cùng mẫu, với ngưỡng riêng của mỗi MSP."""
    keys = ["split", "sample_id", "is_ood"]
    values = ["ood_score", "threshold", "predicted_ood"]
    columns = keys + [f"{prefix}_{name}" for prefix in ("raw", "calibrated") for name in values]
    if not predictions["split"].eq("validation").all():
        raise ValueError("MSP decision comparison requires validation predictions")
    decision_columns = keys + values
    calibrated = predictions.loc[
        predictions["method"].eq("temperature_scaled_msp"), decision_columns
    ]
    if calibrated.empty:
        return pd.DataFrame(columns=columns + ["comparison"])
    raw = predictions.loc[predictions["method"].eq("msp"), decision_columns]
    raw = raw.rename(columns={name: f"raw_{name}" for name in values})
    calibrated = calibrated.rename(columns={name: f"calibrated_{name}" for name in values})
    paired = raw.merge(calibrated, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all():
        raise ValueError("Raw and calibrated MSP must describe the same validation samples")
    raw_correct = paired["raw_predicted_ood"].eq(paired["is_ood"])
    calibrated_correct = paired["calibrated_predicted_ood"].eq(paired["is_ood"])
    corrected = ~raw_correct & calibrated_correct
    degraded = raw_correct & ~calibrated_correct
    paired["comparison"] = np.select(
        [corrected, degraded, raw_correct],
        MSP_DECISIONS[:3], default=MSP_DECISIONS[3],
    )
    return paired[columns + ["comparison"]].sort_values("sample_id", ignore_index=True)


def save_distilbert_figures(
    artifacts: PredictionArtifacts,
    predictions: pd.DataFrame,
    sweep: pd.DataFrame,
    detectors: Mapping[str, Any],
    output_dir: Path,
    *,
    n_bins: int,
) -> None:
    """Reliability chỉ đo trên known, còn phân phối confidence có cả OOS."""
    from matplotlib.figure import Figure

    from src.plot_ood import plot_confidence_distribution, plot_reliability

    titles = {
        "closed": "D-Closed", "msp": "D-MSP", "entropy": "D-Entropy", "margin": "D-Margin",
        "temperature_scaled_msp": "D-TS-MSP",
    }
    save_detector_figures(
        predictions, sweep, detectors, output_dir, prefix="distilbert_ood",
        title="DistilBERT · validation", method_titles=titles,
        confusion_methods=tuple(name for name in titles if name in detectors),
    )
    frame = artifacts.frame
    raw = artifacts.probabilities.max(axis=1)
    known = ~frame["is_ood"].to_numpy()
    correct = frame["true_label"].eq(frame["predicted_label"]).to_numpy()
    calibrated_rows = predictions.loc[predictions["method"].eq("temperature_scaled_msp")]
    calibrated = None
    if not calibrated_rows.empty:
        calibrated = calibrated_rows.set_index("sample_id")["calibrated_confidence"].reindex(
            artifacts.sample_ids
        ).to_numpy()

    reliability = Figure(figsize=(6, 5), layout="constrained")
    plot_reliability(
        raw[known], correct[known], None if calibrated is None else calibrated[known],
        n_bins=n_bins, ax=reliability.subplots(),
    )
    confidence = Figure(figsize=(10, 4), layout="constrained")
    known_ax, ood_ax = confidence.subplots(1, 2)
    panels = ((known, "Known validation", known_ax), (~known, "OOS validation", ood_ax))
    for mask, title, ax in panels:
        plot_confidence_distribution(
            raw[mask], None if calibrated is None else calibrated[mask], title=title, ax=ax,
        )
    figures = (reliability, confidence)
    for filename, figure in zip(DISTILBERT_CONFIDENCE_FIGURES, figures, strict=True):
        figure.suptitle("DistilBERT · validation")
        figure.savefig(output_dir / filename, dpi=150)
