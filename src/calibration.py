"""Temperature scaling với ánh xạ ID nhãn gốc sang cột logits."""

from operator import index
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar


class TemperatureFit(TypedDict):
    success: bool
    temperature: float | None
    nll_before: float
    nll_after: float | None
    temperature_bounds: list[float]
    log_tolerance: float
    max_iterations: int
    message: str


def _logit_matrix(logits: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(logits)
    if (
        array.ndim != 2 or array.shape[0] == 0 or array.shape[1] < 2
        or array.dtype.kind != "f" or not np.isfinite(array).all()
    ):
        raise ValueError("logits must be a finite floating-point (N, K) matrix with N > 0, K >= 2")
    return array.astype(np.float64, copy=False)


def _label_columns(
    true_labels: ArrayLike, class_ids: ArrayLike, shape: tuple[int, int]
) -> NDArray[np.intp]:
    labels, classes = np.asarray(true_labels), np.asarray(class_ids)
    if labels.shape != (shape[0],) or labels.dtype.kind not in "iu":
        raise ValueError("true_labels must contain one integer original label ID per row")
    if classes.shape != (shape[1],) or classes.dtype.kind not in "iu":
        raise ValueError("class_ids must contain one integer original label ID per column")
    column_by_id = {label: column for column, label in enumerate(classes.tolist())}
    if len(column_by_id) != len(classes):
        raise ValueError("class_ids must be unique")
    try:
        return np.array([column_by_id[label] for label in labels.tolist()], dtype=np.intp)
    except KeyError as error:
        raise ValueError(f"Original label ID {error.args[0]} is missing from class_ids") from error


def _log_softmax(
    logits: NDArray[np.float64], temperature: float
) -> NDArray[np.float64]:
    if (
        isinstance(temperature, (bool, np.bool_))
        or not isinstance(temperature, (int, float, np.integer, np.floating))
        or not np.isfinite(temperature) or temperature <= 0
    ):
        raise ValueError("temperature must be finite and positive")
    # Trừ max của mỗi dòng trước khi chia để tránh overflow khi T nhỏ.
    with np.errstate(over="ignore"):
        shifted = (logits - logits.max(axis=1, keepdims=True)) / temperature
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def apply_temperature(logits: ArrayLike, temperature: float) -> NDArray[np.float64]:
    return np.exp(_log_softmax(_logit_matrix(logits), temperature))


def multiclass_nll(
    logits: ArrayLike,
    true_labels: ArrayLike,
    class_ids: ArrayLike,
    temperature: float = 1.0,
) -> float:
    """Tính NLL theo ID nhãn gốc thay vì dùng trực tiếp chỉ số cột."""
    array = _logit_matrix(logits)
    columns = _label_columns(true_labels, class_ids, array.shape)
    nll = float(-_log_softmax(array, temperature)[np.arange(len(array)), columns].mean())
    if not np.isfinite(nll):
        raise ValueError("NLL is not finite for the supplied logits and temperature")
    return nll


def fit_temperature(
    logits: ArrayLike,
    true_labels: ArrayLike,
    class_ids: ArrayLike,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> TemperatureFit:
    """Tối ưu log(T) trên known validation để T luôn dương khi đổi lại bằng exp.

    So NLL với mốc T = 1 và giữ giá trị T cho NLL thấp hơn.
    """
    array = _logit_matrix(logits)
    columns = _label_columns(true_labels, class_ids, array.shape)
    lower, upper = bounds
    if not np.isfinite([lower, upper]).all() or not 0 < lower < 1 < upper:
        raise ValueError("Temperature bounds must be finite, positive, and straddle 1")
    row_ids = np.arange(len(array))
    tolerance, max_iterations = 1e-6, 500

    def objective(log_temperature: float) -> float:
        log_probs = _log_softmax(array, float(np.exp(log_temperature)))
        return float(-log_probs[row_ids, columns].mean())

    baseline_nll = objective(0.0)
    if not np.isfinite(baseline_nll):
        raise ValueError("NLL at T=1 is not finite")
    result = minimize_scalar(
        objective,
        bounds=(float(np.log(lower)), float(np.log(upper))),
        method="bounded",
        options={"xatol": tolerance, "maxiter": max_iterations},
    )
    success = bool(result.success and np.isfinite([result.x, result.fun]).all())
    log_temperature = min((float(result.x), 0.0), key=objective) if success else None
    return {
        "success": success,
        "temperature": None if log_temperature is None else float(np.exp(log_temperature)),
        "nll_before": baseline_nll,
        "nll_after": None if log_temperature is None else objective(log_temperature),
        "temperature_bounds": [float(lower), float(upper)],
        "log_tolerance": tolerance,
        "max_iterations": max_iterations,
        "message": str(result.message),
    }


def expected_calibration_error(
    probabilities: ArrayLike,
    true_labels: ArrayLike,
    class_ids: ArrayLike,
    n_bins: int = 15,
) -> float:
    """Tính top-label ECE với các bin bằng nhau, gồm confidence 1 ở bin cuối."""
    probs = np.asarray(probabilities)
    if (
        probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2
        or probs.dtype.kind != "f" or not np.isfinite(probs).all()
        or (probs < 0).any() or (probs > 1).any()
        or not np.allclose(probs.sum(axis=1, dtype=np.float64), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("ECE requires a finite, normalized (N, K) probability matrix")
    columns = _label_columns(true_labels, class_ids, probs.shape)
    predictions = probs.argmax(axis=1)
    counts, confidence, accuracy = reliability_bins(
        probs.max(axis=1), predictions == columns, n_bins
    )
    return float(np.average(np.abs(accuracy - confidence), weights=counts))


def reliability_bins(
    confidence: ArrayLike, correct: ArrayLike, n_bins: int = 15
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
    """Trả số mẫu, confidence trung bình và accuracy cho các bin có mẫu."""
    values, hits = np.asarray(confidence, dtype=np.float64), np.asarray(correct)
    n_bins = index(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if (
        values.ndim != 1 or hits.shape != values.shape or hits.dtype.kind != "b"
        or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
    ):
        raise ValueError("Reliability bins require aligned confidence values and correctness flags")
    bin_id = np.minimum((values * n_bins).astype(np.intp), n_bins - 1)
    counts = np.bincount(bin_id, minlength=n_bins)
    nonempty = counts > 0
    confidence_sum = np.bincount(bin_id, weights=values, minlength=n_bins)
    correct_sum = np.bincount(bin_id, weights=hits, minlength=n_bins)
    return (
        counts[nonempty],
        confidence_sum[nonempty] / counts[nonempty],
        correct_sum[nonempty] / counts[nonempty],
    )
