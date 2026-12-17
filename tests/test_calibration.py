from types import SimpleNamespace

import numpy as np
import pytest

from src import calibration


def test_temperature_scaling_is_stable_and_preserves_argmax():
    logits = np.array([[10000.0, 9998.0, -10000.0], [-10001.0, -10000.0, -10002.0]])
    original = logits.copy()
    raw = calibration.apply_temperature(logits, 1.0)
    scaled = calibration.apply_temperature(logits, 2.0)
    assert np.isfinite(scaled).all()
    np.testing.assert_allclose(scaled.sum(axis=1), 1.0)
    np.testing.assert_array_equal(scaled.argmax(axis=1), logits.argmax(axis=1))
    assert (scaled.max(axis=1) < raw.max(axis=1)).all()
    np.testing.assert_array_equal(logits, original)


@pytest.mark.parametrize("temperature", (0, -1, np.inf, np.nan))
def test_temperature_must_be_finite_and_positive(temperature):
    with pytest.raises(ValueError, match="finite and positive"):
        calibration.apply_temperature([[1.0, 2.0]], temperature)


def test_negative_log_likelihood_uses_original_labels_not_column_indices():
    logits = np.log([[0.25, 0.75], [0.8, 0.2]])
    loss = calibration.multiclass_nll(logits, [4, 9], [9, 4])
    assert loss == pytest.approx(-(np.log(0.75) + np.log(0.8)) / 2)
    with pytest.raises(ValueError, match="missing from class_ids"):
        calibration.multiclass_nll(logits, [27, 9], [9, 4])


def test_temperature_fit_improves_nll_for_overconfident_fixture():
    logits = np.array([[4.0, 0.0], [4.0, 0.0], [0.0, 4.0], [0.0, 4.0]])
    fitted = calibration.fit_temperature(logits, [9, 9, 4, 9], [9, 4])
    assert fitted["success"]
    assert fitted["temperature"] == pytest.approx(4.0 / np.log(3), rel=1e-4)
    assert fitted["nll_after"] < fitted["nll_before"]
    assert fitted["nll_after"] == pytest.approx(
        calibration.multiclass_nll(logits, [9, 9, 4, 9], [9, 4], fitted["temperature"])
    )


def test_failed_optimizer_does_not_report_temperature(monkeypatch):
    failure = SimpleNamespace(success=False, x=0.4, fun=1.0, message="fixture failure")
    monkeypatch.setattr(calibration, "minimize_scalar", lambda *args, **kwargs: failure)
    fitted = calibration.fit_temperature([[1.0, 2.0]], [9], [9, 4])
    assert fitted["success"] is False
    assert fitted["temperature"] is None
    assert fitted["nll_after"] is None
    assert fitted["message"] == "fixture failure"


def test_ece_includes_confidence_one_and_ignores_empty_bins():
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.4]])
    # Final bin: one correct and one wrong at confidence 1; middle bin: correct at 0.6.
    ece = calibration.expected_calibration_error(probs, [9, 9, 9], [9, 4])
    assert ece == pytest.approx((2 * abs(0.5 - 1.0) + abs(1.0 - 0.6)) / 3)

    counts, confidence, accuracy = calibration.reliability_bins(
        [1.0, 1.0, 0.6], [True, False, True]
    )
    assert counts.tolist() == [1, 2]
    np.testing.assert_allclose(confidence, [0.6, 1.0])
    np.testing.assert_allclose(accuracy, [1.0, 0.5])


def test_ece_rejects_non_normalized_probabilities():
    with pytest.raises(ValueError, match="normalized"):
        calibration.expected_calibration_error([[0.9, 0.9]], [9], [9, 4])
