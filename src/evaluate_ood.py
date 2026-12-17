"""Fit OOD detectors on validation or evaluate their frozen parameters on test."""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from src.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    multiclass_nll,
)
from src.data import load_clinc150
from src.distilbert_ood import (
    DISTILBERT_CONFIDENCE_FIGURES,
    DISTILBERT_METHODS,
    MSP_DECISIONS,
    compare_msp_decisions,
    save_distilbert_figures,
    summarize_confidence,
    verify_distilbert_handoff,
)
from src.ood_artifacts import (
    PredictionArtifacts,
    load_predictions,
    read_json_object,
    validate_probabilities,
)
from src.ood_reports import OOD_FIGURES, select_best_method, select_validation_errors

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG = _PROJECT_ROOT / "configs" / "ood.yaml"
_METHODS = ("msp", "entropy", "margin")


def _selection_protocol() -> dict[str, Any]:
    return {
        "split": "validation", "criterion": "ood_f1", "score_direction": "higher_is_ood",
        "reject_rule": ">=", "tie_breakers": ["lower_known_rejection_rate", "higher_threshold"],
    }


def msp_score(probabilities: ArrayLike) -> NDArray[np.float64]:
    """Return one minus maximum class probability."""
    return 1.0 - validate_probabilities(probabilities).max(axis=1)


def entropy_score(probabilities: ArrayLike) -> NDArray[np.float64]:
    """Return predictive entropy normalized by log(number of classes)."""
    probs = validate_probabilities(probabilities)
    log_probs = np.zeros_like(probs)
    np.log(probs, out=log_probs, where=probs > 0)
    entropy = -(probs * log_probs).sum(axis=1) / np.log(probs.shape[1])
    return np.clip(entropy, 0, 1)


def margin_score(probabilities: ArrayLike) -> NDArray[np.float64]:
    """Return one minus the gap between the two largest probabilities."""
    probs = validate_probabilities(probabilities)
    top_two = np.partition(probs, -2, axis=1)[:, -2:]
    return 1.0 - (top_two[:, 1] - top_two[:, 0])


def compute_ood_scores(probabilities: ArrayLike, method: str) -> NDArray[np.float64]:
    """Compute a detector score where larger values indicate stronger OOD evidence."""
    if method == "msp":
        return msp_score(probabilities)
    if method == "entropy":
        return entropy_score(probabilities)
    if method == "margin":
        return margin_score(probabilities)
    raise ValueError(f"Unsupported OOD scoring method: {method!r}")


def _score_vector(scores: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(scores)
    if (
        values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
    ):
        raise ValueError("scores must be a non-empty vector of finite numbers in [0, 1]")
    return values.astype(np.float64, copy=False)


def _boolean_vector(values: ArrayLike, size: int, name: str) -> NDArray[np.bool_]:
    flags = np.asarray(values)
    if flags.shape != (size,) or flags.dtype.kind != "b":
        raise ValueError(f"{name} must be a boolean vector of length {size}")
    return flags


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def apply_threshold(scores: ArrayLike, threshold: float) -> NDArray[np.bool_]:
    """Reject scores at or above the saved threshold, including exact equality."""
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.integer, np.floating))
        or not np.isfinite(threshold)
    ):
        raise ValueError("threshold must be a finite number")
    return _score_vector(scores) >= np.float64(threshold)


def _fpr_target(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError("fpr_target must be in (0, 1]")
    return float(value)


def evaluate_ood(
    scores: ArrayLike, is_ood: ArrayLike, threshold: float, *, fpr_target: float = 0.95
) -> dict[str, int | float | None]:
    """Measure OOD detection with OOD as the positive class."""
    target = _fpr_target(fpr_target)
    values = _score_vector(scores)
    truth = _boolean_vector(is_ood, len(values), "is_ood")
    rejected = apply_threshold(values, threshold)
    return _binary_metrics(truth, rejected, values, target)


def _binary_metrics(
    truth: NDArray[np.bool_],
    rejected: NDArray[np.bool_],
    scores: NDArray[np.float64] | None = None,
    target: float = 0.95,
) -> dict[str, int | float | None]:
    tp = int(np.count_nonzero(truth & rejected))
    tn = int(np.count_nonzero(~truth & ~rejected))
    fp = int(np.count_nonzero(~truth & rejected))
    fn = int(np.count_nonzero(truth & ~rejected))
    auroc = aupr_out = fpr_at_target = None
    if scores is not None and tp + fn and tn + fp:
        auroc = float(roc_auc_score(truth, scores))
        aupr_out = float(average_precision_score(truth, scores))
        fpr, tpr, _ = roc_curve(truth, scores, drop_intermediate=False)
        fpr_at_target = float(fpr[tpr >= target].min())
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "ood_precision": _ratio(tp, tp + fp),
        "ood_recall": _ratio(tp, tp + fn),
        "ood_f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "ood_accuracy": _ratio(tp + tn, len(truth)),
        "known_rejection_rate": _ratio(fp, tn + fp),
        "known_acceptance_rate": _ratio(tn, tn + fp),
        "ood_acceptance_rate": _ratio(fn, tp + fn),
        "auroc": auroc, "aupr_out": aupr_out, "fpr_at_target": fpr_at_target,
        "fpr95": fpr_at_target if target == 0.95 else None,
    }


def select_threshold(
    scores: ArrayLike, is_ood: ArrayLike, *, fpr_target: float = 0.95
) -> dict[str, Any]:
    """Sweep exact score boundaries and maximize validation OOD F1."""
    values = _score_vector(scores)
    truth = _boolean_vector(is_ood, len(values), "is_ood")
    n_ood = int(truth.sum())
    n_known = len(truth) - n_ood
    if not n_ood or not n_known:
        raise ValueError("Threshold fitting requires known and OOD validation examples")

    order = np.argsort(values, kind="stable")
    distinct, first = np.unique(values[order], return_index=True)
    thresholds = np.append(distinct, np.nextafter(distinct[-1], np.inf))
    first = np.append(first, len(values))
    # The prefix before a threshold is accepted. Ties stay together on the rejected side.
    accepted_ood = np.append(0, np.cumsum(truth[order]))[first]
    fn, tn = accepted_ood, first - accepted_ood
    tp, fp = n_ood - fn, n_known - tn
    f1 = 2 * tp / (2 * tp + fp + fn)
    known_rejection = fp / n_known
    winner = np.lexsort((-thresholds, known_rejection, -f1))[0]
    threshold = float(thresholds[winner])
    sweep = pd.DataFrame({
        "threshold": thresholds, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "ood_recall": tp / n_ood,
        "ood_f1": f1,
        "known_rejection_rate": known_rejection,
    })
    return {
        "threshold": threshold,
        "metrics": evaluate_ood(values, truth, threshold, fpr_target=fpr_target),
        "candidate_count": len(sweep),
        "sweep": sweep,
    }


def evaluate_routing(
    true_labels: ArrayLike,
    predicted_labels: ArrayLike,
    rejected: ArrayLike,
    oos_label_id: int,
    class_ids: ArrayLike,
) -> dict[str, Any]:
    """Calculate classification and routing metrics in original label-ID space."""
    truth, predictions, classes = map(np.asarray, (true_labels, predicted_labels, class_ids))
    if (
        truth.ndim != 1 or not truth.size or predictions.shape != truth.shape
        or truth.dtype.kind not in "iu" or predictions.dtype.kind not in "iu"
        or classes.ndim != 1 or classes.size < 2 or classes.dtype.kind not in "iu"
        or np.unique(classes).size != classes.size or oos_label_id in classes
    ):
        raise ValueError("Routing requires aligned integer labels and unique known class IDs")
    reject = _boolean_vector(rejected, len(truth), "rejected")
    known = truth != oos_label_id
    if not np.isin(truth[known], classes).all() or not np.isin(predictions, classes).all():
        raise ValueError("Routing labels do not match the original known class IDs")
    accepted_known = known & ~reject
    correctly_routed_known = int(np.count_nonzero(accepted_known & (truth == predictions)))
    n_known = int(known.sum())
    final_labels = np.where(reject, oos_label_id, predictions)
    known_correct = int(np.count_nonzero(truth[known] == predictions[known]))
    known_f1 = None
    if n_known:
        known_f1 = float(f1_score(
            truth[known], predictions[known], labels=classes, average="macro", zero_division=0
        ))
    return {
        "known_classification_accuracy": _ratio(known_correct, n_known),
        "known_classification_macro_f1": known_f1,
        "known_acceptance_rate": _ratio(int(accepted_known.sum()), n_known),
        "accepted_known_accuracy": _ratio(correctly_routed_known, int(accepted_known.sum())),
        "correct_known_routing_rate": _ratio(correctly_routed_known, n_known),
        "end_to_end_routing_accuracy": float(np.mean(final_labels == truth)),
        "coverage": float(np.mean(~reject)),
        "final_labels": final_labels,
    }


def load_config(path: str | Path = _DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the shared OOD settings used for validation fitting."""
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("OOD configuration must be a YAML mapping")
    methods = config.get("scoring_methods")
    if (
        not isinstance(methods, list) or not methods
        or any(method not in _METHODS for method in methods)
        or len(set(methods)) != len(methods) or "msp" not in methods
    ):
        raise ValueError("scoring_methods must be unique supported methods and include msp")
    if (
        config.get("threshold_selection") != "validation_ood_f1"
        or config.get("reject_rule") != ">="
    ):
        raise ValueError("Use validation OOD F1 for threshold selection and score >= threshold")
    _fpr_target(config.get("fpr_target"))
    calibration = config.get("calibration")
    if (
        not isinstance(calibration, dict) or calibration.get("method") != "temperature_scaling"
        or calibration.get("ece_bins") != 15 or type(calibration.get("ece_bins")) is not int
    ):
        raise ValueError("Calibration settings must specify temperature_scaling and 15 ECE bins")
    bounds = calibration.get("temperature_bounds")
    if (
        not isinstance(bounds, list) or len(bounds) != 2
        or any(type(bound) not in (int, float) or not np.isfinite(bound) for bound in bounds)
        or not 0 < bounds[0] < 1 < bounds[1]
    ):
        raise ValueError("Temperature bounds must be finite, positive, and straddle 1")
    return config


def _identity(artifacts: PredictionArtifacts) -> dict[str, Any]:
    dataset = artifacts.dataset
    return {
        "model": artifacts.model, "checkpoint_sha256": artifacts.checkpoint_sha256,
        "dataset": {
            "name": dataset["name"], "config": dataset["config"],
            "split_fingerprints": dict(dataset["split_fingerprints"]),
        },
        "class_ids": artifacts.class_ids.tolist(),
        "oos_label_id": artifacts.oos_label_id,
    }


def _routing_outputs(
    artifacts: PredictionArtifacts,
    probabilities: NDArray[np.float64],
    scores: NDArray[np.float64] | None,
    threshold: float | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = artifacts.frame
    if scores is None:
        rejected = np.zeros(len(frame), dtype=bool)
    else:
        rejected = apply_threshold(scores, threshold)
    predictions = artifacts.class_ids[probabilities.argmax(axis=1)]
    routing = evaluate_routing(
        frame["true_label"], predictions, rejected, artifacts.oos_label_id, artifacts.class_ids
    )
    final_labels = routing.pop("final_labels")
    rows = frame[["split", "sample_id", "true_label", "is_ood"]].copy()
    rows["predicted_label"] = predictions
    rows["raw_confidence"] = frame["confidence"]
    rows["ood_score"] = np.nan if scores is None else scores
    rows["threshold"] = np.nan if threshold is None else threshold
    rows["predicted_ood"] = rejected
    rows["final_label"] = final_labels
    return routing, rows


def _closed_reference(artifacts: PredictionArtifacts) -> tuple[dict[str, Any], pd.DataFrame]:
    """Measure the accept-all reference, which has no ranking score or threshold."""
    routing, rows = _routing_outputs(artifacts, artifacts.probabilities, None, None)
    binary = _binary_metrics(rows["is_ood"].to_numpy(), rows["predicted_ood"].to_numpy())
    return {"ood": binary, "routing": routing}, rows


def verify_baseline_metrics(
    artifacts: PredictionArtifacts, m2_metrics: Mapping[str, Any]
) -> dict[str, float | int]:
    """Compare known-validation classification metrics to the reported M2 results."""
    if artifacts.model != "baseline" or artifacts.split != "validation":
        raise ValueError("M2 comparison requires baseline validation artifacts")
    return _verify_known_metrics(artifacts, m2_metrics, source="M2")


def _verify_known_metrics(
    artifacts: PredictionArtifacts, classifier_metrics: Mapping[str, Any], *, source: str
) -> dict[str, float | int]:
    metrics, rows = _closed_reference(artifacts)
    routing = metrics["routing"]
    actual = {
        "n_samples": int((~rows["is_ood"]).sum()),
        "accuracy": routing["known_classification_accuracy"],
        "macro_f1": routing["known_classification_macro_f1"],
    }
    expected = classifier_metrics.get("validation")
    if not isinstance(expected, dict) or expected.get("n_samples") != actual["n_samples"]:
        raise ValueError(f"{source} metrics do not record the same known validation sample count")
    for metric in ("accuracy", "macro_f1"):
        reported = expected.get(metric)
        if (
            type(reported) not in (int, float) or actual[metric] is None
            or not np.isclose(actual[metric], reported, rtol=0, atol=1e-10)
        ):
            raise ValueError(f"Known validation {metric} does not match the {source} metrics")
    return actual


def _known_calibration_metrics(
    artifacts: PredictionArtifacts,
    probabilities: NDArray[np.float64],
    temperature: float,
    bins: int,
) -> dict[str, float | None]:
    known = ~artifacts.frame["is_ood"].to_numpy()
    if not known.any():
        return {"nll": None, "ece": None}
    logits = artifacts.logits
    if logits is None:
        raise ValueError("Temperature scaling requires raw logits")
    labels, classes = artifacts.frame.loc[known, "true_label"], artifacts.class_ids
    return {
        "nll": multiclass_nll(logits[known], labels, classes, temperature),
        "ece": expected_calibration_error(probabilities[known], labels, classes, bins),
    }


def _calibrated_probabilities(
    artifacts: PredictionArtifacts, temperature: float
) -> NDArray[np.float64]:
    if artifacts.logits is None:
        raise ValueError("Temperature scaling requires raw logits")
    probabilities = validate_probabilities(apply_temperature(artifacts.logits, temperature))
    if not np.array_equal(probabilities.argmax(axis=1), artifacts.probabilities.argmax(axis=1)):
        raise ValueError("Temperature scaling changed a top-1 label; inspect raw score ties")
    return probabilities


def _fit_validation_temperature(
    artifacts: PredictionArtifacts,
    config: Mapping[str, Any],
    raw_calibration: Mapping[str, float | None],
) -> tuple[dict[str, Any], NDArray[np.float64] | None, dict[str, float | None] | None]:
    logits = artifacts.logits
    if logits is None:
        raise ValueError("Temperature scaling requires raw logits")
    known = ~artifacts.frame["is_ood"].to_numpy()
    bins = config["ece_bins"]
    fit = dict(fit_temperature(
        logits[known], artifacts.frame.loc[known, "true_label"], artifacts.class_ids,
        bounds=tuple(config["temperature_bounds"]),
    ))
    fit.update({
        "fit_split": "validation", "n_fit": int(known.sum()), "known_only": True,
        "optimization_method": "bounded_log_temperature", "optimization_success": fit["success"],
        "ece_bins": bins, "ece_before": raw_calibration["ece"], "ece_after": None,
    })
    if not fit["success"]:
        return fit, None, None
    temperature = fit["temperature"]
    try:
        calibrated = _calibrated_probabilities(artifacts, temperature)
        after = _known_calibration_metrics(artifacts, calibrated, temperature, bins)
    except ValueError as error:
        fit.update(success=False, temperature=None, nll_after=None, message=str(error))
        return fit, None, None
    fit.update(nll_after=after["nll"], ece_after=after["ece"])
    return fit, calibrated, after


def fit_detector(
    artifacts: PredictionArtifacts, config: Mapping[str, Any], *, temperature_scaling: bool = False
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit independent validation thresholds and return frozen config, rows and sweeps."""
    if artifacts.split != "validation":
        raise ValueError("Detector fitting requires validation artifacts")
    methods = config["scoring_methods"]
    baseline = artifacts.model == "baseline"
    if baseline and (set(methods) != set(_METHODS) or temperature_scaling):
        raise ValueError("Baseline fitting requires MSP, entropy, and margin without calibration")
    if not baseline and artifacts.logits is None:
        raise ValueError("DistilBERT fitting requires raw logits")
    detector_inputs = [
        (method, method, artifacts.probabilities, None) for method in methods
    ]
    fpr_target = config["fpr_target"]
    calibration_config = config["calibration"]
    bins = calibration_config["ece_bins"]
    calibration_fit = None
    raw_calibration = calibrated_metrics = None
    if not baseline:
        raw_calibration = _known_calibration_metrics(artifacts, artifacts.probabilities, 1.0, bins)
        if temperature_scaling:
            calibration_fit, calibrated, calibrated_metrics = _fit_validation_temperature(
                artifacts, calibration_config, raw_calibration
            )
            if calibrated is not None:
                detector_inputs.append((
                    "temperature_scaled_msp", "msp", calibrated, calibration_fit["temperature"]
                ))

    closed_metrics, closed_rows = _closed_reference(artifacts)
    detectors = {
        "closed": {
            "scoring_method": None,
            "threshold": None,
            "calibration": {"method": "none", "temperature": None},
            "candidate_count": 0,
            "validation_metrics": closed_metrics,
        },
    }
    predictions, sweeps = [closed_rows.assign(method="closed")], []
    for name, method, probabilities, temperature in detector_inputs:
        scores = compute_ood_scores(probabilities, method)
        selected = select_threshold(scores, artifacts.frame["is_ood"], fpr_target=fpr_target)
        threshold = selected["threshold"]
        routing, rows = _routing_outputs(artifacts, probabilities, scores, threshold)
        metrics = {"ood": selected["metrics"], "routing": routing}
        if name == "msp" and raw_calibration is not None:
            metrics["calibration"] = raw_calibration
        if temperature is not None:
            metrics["calibration"] = calibrated_metrics
            rows["calibrated_confidence"] = probabilities.max(axis=1)
        detectors[name] = {
            "scoring_method": method, "threshold": threshold,
            "calibration": {
                "method": "none" if temperature is None else "temperature_scaling",
                "temperature": temperature,
            },
            "candidate_count": selected["candidate_count"],
            "validation_metrics": metrics,
        }
        predictions.append(rows.assign(method=name))
        sweeps.append(selected["sweep"].assign(method=name))
    preference = _METHODS if baseline else DISTILBERT_METHODS
    frozen = {
        **_identity(artifacts), "schema_version": 1, "selection": _selection_protocol(),
        "fpr_target": fpr_target, "ece_bins": bins, "calibration_fit": calibration_fit,
        "detectors": detectors, "reference_method": "msp",
        "best_validation_method": select_best_method(detectors, preference),
    }
    rows = pd.concat(predictions, ignore_index=True)
    if not baseline and "calibrated_confidence" not in rows:
        rows["calibrated_confidence"] = np.nan
    return frozen, rows, pd.concat(sweeps, ignore_index=True)


def evaluate_detector(
    artifacts: PredictionArtifacts, frozen: Mapping[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate test artifacts with the validated frozen configuration, without fitting."""
    if artifacts.split != "test":
        raise ValueError("Frozen test evaluation requires test artifacts")
    if frozen.get("schema_version") != 1 or frozen.get("selection") != _selection_protocol():
        raise ValueError("Unsupported frozen detector schema or selection convention")
    for field, value in _identity(artifacts).items():
        if frozen.get(field) != value:
            raise ValueError(f"Test artifacts do not match frozen {field}")
    detectors = frozen.get("detectors")
    if not isinstance(detectors, dict) or not detectors:
        raise ValueError("Frozen configuration has no detector entries")
    fpr_target = _fpr_target(frozen.get("fpr_target"))
    bins = frozen.get("ece_bins")
    if type(bins) is not int or bins != 15:
        raise ValueError("Frozen configuration must use 15 ECE bins")

    calibration_fit = frozen.get("calibration_fit")
    summary, predictions = {}, []
    for name, entry in detectors.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("calibration"), dict):
            raise ValueError(f"Invalid frozen detector: {name}")
        calibration = entry["calibration"]
        temperature, mode = calibration.get("temperature"), calibration.get("method")
        if name == "closed":
            if (
                mode != "none" or temperature is not None
                or entry.get("scoring_method") is not None or entry.get("threshold") is not None
            ):
                raise ValueError("Frozen closed reference must accept all samples")
            metrics, rows = _closed_reference(artifacts)
            summary[name] = {"threshold": None, **metrics}
            predictions.append(rows.assign(method=name))
            continue
        probabilities = artifacts.probabilities
        if mode == "temperature_scaling":
            if artifacts.logits is None or type(temperature) not in (float, int):
                raise ValueError("Frozen temperature scaling requires logits and a temperature")
            if (
                not isinstance(calibration_fit, dict) or calibration_fit.get("success") is not True
                or temperature != calibration_fit.get("temperature")
                or calibration_fit.get("fit_split") != "validation"
                or calibration_fit.get("known_only") is not True
                or calibration_fit.get("ece_bins") != bins
            ):
                raise ValueError("Frozen detector temperature does not match the validation fit")
            if name != "temperature_scaled_msp" or entry.get("scoring_method") != "msp":
                raise ValueError("Frozen temperature scaling is supported for calibrated MSP only")
            probabilities = _calibrated_probabilities(artifacts, temperature)
        elif mode != "none" or temperature is not None:
            raise ValueError(f"Invalid frozen calibration for {name}")
        scores = compute_ood_scores(probabilities, entry.get("scoring_method"))
        threshold = entry.get("threshold")
        routing, rows = _routing_outputs(artifacts, probabilities, scores, threshold)
        binary = evaluate_ood(scores, artifacts.frame["is_ood"], threshold, fpr_target=fpr_target)
        metrics = {
            "ood": binary, "routing": routing,
        }
        if mode == "temperature_scaling":
            before = _known_calibration_metrics(artifacts, artifacts.probabilities, 1.0, bins)
            after = _known_calibration_metrics(artifacts, probabilities, temperature, bins)
            metrics["calibration"] = {
                "nll_before": before["nll"], "nll_after": after["nll"],
                "ece_before": before["ece"], "ece_after": after["ece"],
            }
            rows["calibrated_confidence"] = probabilities.max(axis=1)
        summary[name] = {"threshold": entry["threshold"], **metrics}
        predictions.append(rows.assign(method=name))
    return {
        **_identity(artifacts), "split": "test", "fpr_target": fpr_target, "detectors": summary,
        **{
            field: frozen[field]
            for field in ("reference_method", "best_validation_method", "m4_selection")
            if field in frozen
        },
    }, pd.concat(predictions, ignore_index=True)


def _save_result(path: Path, result: dict[str, Any] | pd.DataFrame) -> None:
    """Write a complete result to a temporary file before replacing its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        if isinstance(result, pd.DataFrame):
            result.to_csv(temporary_path, index=False, encoding="utf-8", float_format="%.17g")
        else:
            temporary_path.write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _save_distilbert_reports(
    artifacts: PredictionArtifacts,
    predictions: pd.DataFrame,
    sweep: pd.DataFrame,
    frozen: Mapping[str, Any],
    metrics: dict[str, Any],
    figures_dir: Path,
    calibration_path: Path,
    comparison_path: Path,
) -> None:
    raw = metrics["detectors"]["msp"]["calibration"]
    fit = frozen["calibration_fit"]
    calibration = {
        "model": artifacts.model, "checkpoint_sha256": artifacts.checkpoint_sha256,
        "status": "not_requested" if fit is None else ("success" if fit["success"] else "failed"),
        "temperature": None, "fit_split": None, "n_fit": 0, "known_only": True,
        "optimization_success": None, "success": None, "nll_before": raw["nll"],
        "nll_after": None, "ece_before": raw["ece"], "ece_after": None,
        "ece_bins": frozen["ece_bins"],
    }
    if fit is not None:
        calibration.update(fit)
    comparison = compare_msp_decisions(predictions)
    counts = comparison["comparison"].value_counts()
    metrics["confidence_analysis"] = summarize_confidence(
        artifacts, metrics["known_validation"], raw
    )
    metrics["calibration_ablation"] = {
        "status": calibration["status"], "raw_method": "msp",
        "calibrated_method": "temperature_scaled_msp",
        "comparison": "Binary OOD decisions at independently fitted validation thresholds",
        "decision_counts": None if comparison.empty else {
            name: int(counts.get(name, 0)) for name in MSP_DECISIONS
        },
    }
    save_distilbert_figures(
        artifacts, predictions, sweep, frozen["detectors"], figures_dir, n_bins=frozen["ece_bins"]
    )
    _save_result(calibration_path, calibration)
    _save_result(comparison_path, comparison)


def build_arg_parser() -> argparse.ArgumentParser:
    """Describe verification, validation fitting, and frozen test evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("baseline", "distilbert"))
    parser.add_argument("--mode", required=True, choices=("verify", "fit", "evaluate"))
    parser.add_argument("--csv", type=Path, help="Upstream prediction CSV")
    parser.add_argument("--npz", type=Path, help="Upstream probability/logit NPZ")
    parser.add_argument("--metadata", type=Path, help="Upstream experiment metadata JSON")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint file to hash without loading")
    parser.add_argument("--baseline-metrics", type=Path, help="M2 metrics JSON for validation")
    parser.add_argument("--distilbert-metrics", type=Path, help="M4 metrics JSON for validation")
    parser.add_argument("--training-history", type=Path, help="M4 training history JSON")
    parser.add_argument("--label-mapping", type=Path, help="M4 model label mapping JSON")
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "artifacts" / "results")
    parser.add_argument("--figures-dir", type=Path, help="Directory for validation plots")
    parser.add_argument("--config", type=Path, help="OOD YAML settings for validation fitting")
    parser.add_argument("--frozen-config", type=Path, help="Frozen detector JSON for evaluation")
    parser.add_argument("--temperature-scaling", action="store_true", help="Fit calibrated MSP")
    parser.add_argument("--confirm-test-frozen", action="store_true", help="Allow test evaluation")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Verify the handoff, fit on validation, or evaluate frozen settings on test."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    verifying = args.mode == "verify"
    fitting = args.mode == "fit"
    evaluating = args.mode == "evaluate"
    baseline_validation = args.model == "baseline" and not evaluating
    distilbert_validation = args.model == "distilbert" and not evaluating
    if not evaluating and (args.frozen_config is not None or args.confirm_test_frozen):
        parser.error("--frozen-config and --confirm-test-frozen are only for evaluate")
    if evaluating and not args.confirm_test_frozen:
        parser.error("evaluate requires --confirm-test-frozen")
    if not fitting and (args.config or args.temperature_scaling):
        parser.error("--config and --temperature-scaling are only for fit")
    if args.baseline_metrics is not None and not baseline_validation:
        parser.error("--baseline-metrics is only for baseline validation")
    if not distilbert_validation and (
        args.distilbert_metrics or args.training_history or args.label_mapping
    ):
        parser.error("M4 handoff paths are only for DistilBERT validation")
    if args.figures_dir is not None and not fitting:
        parser.error("--figures-dir is only for fit")
    if args.temperature_scaling and args.model != "distilbert":
        parser.error("--temperature-scaling requires DistilBERT logits")

    split, split_tag = ("test", "test") if evaluating else ("validation", "val")
    model, output = args.model, args.output_dir
    source = _PROJECT_ROOT / "artifacts" / "results"
    models = _PROJECT_ROOT / "artifacts" / "models"
    csv_path = args.csv or source / f"{model}_{split_tag}_predictions.csv"
    npz_path = args.npz or source / f"{model}_{split_tag}_outputs.npz"
    metadata_path = args.metadata or source / f"{model}_metadata.json"
    checkpoint = args.checkpoint or models / (
        "baseline.joblib" if model == "baseline" else "distilbert/model.safetensors"
    )
    prefix = f"{model}_ood"
    frozen_path = args.frozen_config or output / f"{prefix}_config.json"
    inputs = [csv_path, npz_path, metadata_path, checkpoint]
    metrics_path = output / f"{prefix}_{split}_metrics.json"
    prediction_path = output / f"{prefix}_{split}_predictions.csv"
    sweep_path = output / f"{prefix}_threshold_sweep.csv"
    error_path = output / f"{prefix}_validation_errors.csv"
    calibration_path = output / "distilbert_calibration.json"
    comparison_path = output / "distilbert_ood_validation_msp_comparison.csv"
    figures_dir = args.figures_dir or output.parent / "figures"
    outputs = [] if verifying else [metrics_path, prediction_path]
    baseline_metrics_path = args.baseline_metrics or source / "baseline_metrics.json"
    distilbert_metrics_path = args.distilbert_metrics or source / "distilbert_metrics.json"
    history_path = args.training_history or source / "distilbert_training_history.json"
    mapping_path = args.label_mapping or checkpoint.parent / "label_mapping.json"
    if baseline_validation:
        inputs.append(baseline_metrics_path)
    if distilbert_validation:
        inputs.extend((distilbert_metrics_path, history_path, mapping_path))
    if fitting:
        inputs.append(args.config or _DEFAULT_CONFIG)
        outputs.extend((sweep_path, frozen_path, error_path))
        outputs.extend(figures_dir / f"{prefix}_{name}.png" for name in OOD_FIGURES)
        if distilbert_validation:
            outputs.extend((calibration_path, comparison_path))
            outputs.extend(figures_dir / name for name in DISTILBERT_CONFIDENCE_FIGURES)
    elif evaluating:
        inputs.append(frozen_path)
    try:
        input_paths = {path.resolve() for path in inputs}
        if any(path.resolve() in input_paths for path in outputs):
            raise ValueError("An OOD output path would overwrite an input artifact")
        for path in inputs:
            if not path.is_file():
                raise FileNotFoundError(f"Missing input: {path}")
        if fitting:
            config = load_config(args.config or _DEFAULT_CONFIG)
        elif evaluating:
            frozen = read_json_object(frozen_path)
        artifacts = load_predictions(
            csv_path, npz_path, metadata_path, model=model, split=split,
            official_data=load_clinc150(), checkpoint_path=checkpoint,
        )
        if baseline_validation:
            known_validation = verify_baseline_metrics(
                artifacts, read_json_object(baseline_metrics_path)
            )
        if distilbert_validation:
            known_validation = _verify_known_metrics(
                artifacts, read_json_object(distilbert_metrics_path), source="M4"
            )
            m4_selection = verify_distilbert_handoff(
                artifacts, read_json_object(metadata_path),
                json.loads(history_path.read_text(encoding="utf-8")),
                read_json_object(mapping_path), known_validation,
            )
        if verifying:
            report = {
                "checkpoint_sha256": artifacts.checkpoint_sha256,
                "validation_rows": len(artifacts.frame),
                "class_count": len(artifacts.class_ids),
                "known_validation": known_validation,
            }
            if distilbert_validation:
                report["m4_selection"] = m4_selection
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        if fitting:
            frozen, predictions, sweep = fit_detector(
                artifacts, config, temperature_scaling=args.temperature_scaling
            )
            metrics = {
                **_identity(artifacts), "split": split, "fpr_target": frozen["fpr_target"],
                "calibration_fit": frozen["calibration_fit"],
                "known_validation": known_validation,
                "reference_method": frozen["reference_method"],
                "best_validation_method": frozen["best_validation_method"],
                "detectors": {
                    name: {"threshold": entry["threshold"], **entry["validation_metrics"]}
                    for name, entry in frozen["detectors"].items()
                },
            }
            if baseline_validation:
                from src.baseline_ood import save_baseline_figures

                save_baseline_figures(predictions, sweep, frozen["detectors"], figures_dir)
            else:
                frozen["m4_selection"] = metrics["m4_selection"] = m4_selection
                _save_distilbert_reports(
                    artifacts, predictions, sweep, frozen, metrics,
                    figures_dir, calibration_path, comparison_path,
                )
            errors = select_validation_errors(
                predictions, artifacts.frame, include_intent_errors=baseline_validation
            )
            _save_result(error_path, errors)
            _save_result(sweep_path, sweep)
        else:
            metrics, predictions = evaluate_detector(artifacts, frozen)
        _save_result(metrics_path, metrics)
        _save_result(prediction_path, predictions)
        if fitting:
            _save_result(frozen_path, frozen)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Saved {model} {split} metrics to {metrics_path}")


if __name__ == "__main__":
    main()
