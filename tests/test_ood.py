import hashlib
import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src import evaluate_ood as ood
from src.baseline_ood import select_best_baseline_method, select_validation_errors
from src.calibration import apply_temperature
from src.distilbert_ood import (
    DISTILBERT_METHODS,
    compare_msp_decisions,
    summarize_confidence,
    verify_distilbert_handoff,
)
from src.ood_artifacts import PREDICTION_COLUMNS, load_predictions
from src.ood_reports import select_best_method

OOS_ID = 27
CLASS_IDS = np.array([9, 4])
CHECKPOINT_CONTENT = b"synthetic checkpoint identity"
CHECKPOINT_HASH = hashlib.sha256(CHECKPOINT_CONTENT).hexdigest()


def write_artifacts(tmp_path, split="validation", *, model="baseline"):
    prefix = f"{model}_{split}"
    csv_path = tmp_path / f"{prefix}.csv"
    npz_path = tmp_path / f"{prefix}.npz"
    metadata_path = tmp_path / f"{prefix}.json"
    logits = np.array([[0.0, 2.0], [2.0, 0.0], [0.3, 0.0], [0.0, 0.1]])
    probs = apply_temperature(logits, 1.0)
    frame = pd.DataFrame({
        "split": split,
        "sample_id": [0, 1, 2, 3],
        "text": ["NA", "  text, with spaces  ", "outside", "not a known request"],
        "true_label": [4, 9, OOS_ID, OOS_ID],
        "true_label_name": ["four", "nine", "oos", "oos"],
        "is_ood": [False, False, True, True],
        "predicted_label": [4, 9, 9, 4],
        "predicted_label_name": ["four", "nine", "nine", "four"],
        "confidence": probs.max(axis=1),
    })
    frame.to_csv(csv_path, index=False)
    arrays = {"sample_ids": np.arange(len(frame)), "class_ids": CLASS_IDS, "probabilities": probs}
    if model == "distilbert":
        arrays["logits"] = logits
    np.savez_compressed(npz_path, **arrays)
    fingerprints = {"train": "train-fixture", "validation": "val-fixture", "test": "test-fixture"}
    if model == "baseline":
        metadata = {
            "dataset": {"name": "fixture", "config": "synthetic",
                        "split_fingerprints": fingerprints},
            "checkpoint_sha256": CHECKPOINT_HASH,
            "class_order": CLASS_IDS.tolist(),
            "exports": {split: {"csv": csv_path.name, "npz": npz_path.name, "n_rows": len(frame),
                                "checkpoint_sha256": CHECKPOINT_HASH}},
        }
    else:
        metadata = {
            "dataset_name": "fixture", "dataset_config": "synthetic",
            "dataset_fingerprints": fingerprints, "class_ids": CLASS_IDS.tolist(),
            "weights_sha256": CHECKPOINT_HASH, "oos_label_id": OOS_ID,
        }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return csv_path, npz_path, metadata_path


def load_fixture(tmp_path, split="validation", *, model="baseline"):
    return load_predictions(
        *write_artifacts(tmp_path, split, model=model),
        model=model, split=split, oos_label_id=OOS_ID,
    )


def test_scoring_boundaries_and_formula():
    probs = np.array([[1.0, 0.0], [0.5, 0.5], [0.75, 0.25]])
    before = probs.copy()
    np.testing.assert_allclose(ood.msp_score(probs), [0.0, 0.5, 0.25])
    np.testing.assert_allclose(ood.margin_score(probs), [0.0, 1.0, 0.5])
    entropy = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25)) / np.log(2)
    np.testing.assert_allclose(ood.entropy_score(probs), [0.0, 1.0, entropy])
    np.testing.assert_array_equal(probs, before)
    np.testing.assert_allclose(ood.entropy_score(np.full((1, 3), 1.0 / 3)), [1.0])
    with pytest.raises(ValueError, match="Unsupported"):
        ood.compute_ood_scores(probs, "energy")


@pytest.mark.parametrize(
    "probs", ([[1, 0]], [[np.nan, 1.0]], [[-0.1, 1.1]], [[0.2, 0.2]], [0.2, 0.8], [[1.0]]),
)
def test_invalid_probabilities(probs):
    with pytest.raises(ValueError, match="probabilit"):
        ood.msp_score(probs)


def test_threshold_calculated_example_and_boundaries():
    scores = [0.1, 0.6, 0.4, 0.8]
    truth = [False, False, True, True]
    fitted = ood.select_threshold(scores, truth)
    assert fitted["threshold"] == 0.4
    assert fitted["metrics"]["ood_f1"] == pytest.approx(0.8)
    assert fitted["candidate_count"] == 5
    assert fitted["sweep"]["threshold"].tolist() == [
        0.1, 0.4, 0.6, 0.8, np.nextafter(0.8, np.inf),
    ]
    assert ood.apply_threshold(scores, 0.1).all()
    assert not ood.apply_threshold(scores, np.nextafter(0.8, np.inf)).any()
    assert ood.apply_threshold(scores, 0.4).tolist() == [False, True, True, True]
    with pytest.raises(ValueError, match="requires known and OOD"):
        ood.select_threshold([0.1, 0.5], [False, False])


def test_threshold_ties_use_known_rejections():
    fitted = ood.select_threshold([0.9, 0.8, 0.8, 0.7], [True, False, False, True])
    assert fitted["threshold"] == 0.9
    assert fitted["candidate_count"] == 4
    tied = fitted["sweep"].set_index("threshold")
    assert tied.loc[0.9, "ood_f1"] == tied.loc[0.7, "ood_f1"]
    assert tied.loc[0.9, "known_rejection_rate"] < tied.loc[0.7, "known_rejection_rate"]


def test_binary_metrics_and_undefined_ranking():
    metrics = ood.evaluate_ood([0.1, 0.9, 0.8, 0.2], [False, True, False, True], 0.8)
    assert [metrics[key] for key in ("tp", "tn", "fp", "fn")] == [1, 1, 1, 1]
    for key in ("ood_f1", "ood_precision", "ood_recall", "ood_accuracy", "known_rejection_rate"):
        assert metrics[key] == pytest.approx(0.5)
    assert metrics["auroc"] == pytest.approx(0.75)
    assert metrics["aupr_out"] == pytest.approx((1 + 2 / 3) / 2)
    assert metrics["fpr95"] == pytest.approx(0.5)
    undefined = ood.evaluate_ood([0.1, 0.2], [False, False], 0.5)
    for key in ("ood_precision", "ood_recall", "ood_f1", "auroc", "aupr_out", "fpr95"):
        assert undefined[key] is None


def test_routing_distinguishes_acceptance_and_correct_routing():
    truth, pred = [4, 4, 9, OOS_ID, OOS_ID], [4, 4, 4, 9, 4]
    routing = ood.evaluate_routing(
        truth, pred, [False, True, False, True, False], OOS_ID, CLASS_IDS
    )
    assert routing["known_acceptance_rate"] == pytest.approx(2 / 3)
    assert routing["known_classification_accuracy"] == pytest.approx(2 / 3)
    assert routing["accepted_known_accuracy"] == pytest.approx(1 / 2)
    assert routing["correct_known_routing_rate"] == pytest.approx(1 / 3)
    assert routing["end_to_end_routing_accuracy"] == pytest.approx(2 / 5)
    assert routing["coverage"] == pytest.approx(3 / 5)
    assert routing["final_labels"].tolist() == [4, OOS_ID, 4, OOS_ID, 4]
    rejected = ood.evaluate_routing(truth, pred, [True] * 5, OOS_ID, CLASS_IDS)
    assert rejected["accepted_known_accuracy"] is None


def test_artifact_reader_preserves_text_and_original_ids(tmp_path):
    artifacts = load_fixture(tmp_path)
    assert tuple(artifacts.frame) == PREDICTION_COLUMNS
    assert artifacts.frame["text"].tolist()[:2] == ["NA", "  text, with spaces  "]
    assert artifacts.frame["is_ood"].tolist() == [False, False, True, True]
    assert artifacts.class_ids.tolist() == [9, 4]
    assert artifacts.frame["predicted_label"].tolist() == [4, 9, 9, 4]
    assert artifacts.logits is None


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("is_ood", "not-a-boolean", "CSV is_ood"),
        ("sample_id", 1, "sample IDs"),
        ("predicted_label", 9, "argmax"),
        ("confidence", 0.4, "confidence"),
        ("true_label_name", "wrong name", "consistent mapping"),
    ],
)
def test_rejects_malformed_csv(tmp_path, column, value, message):
    csv, npz, metadata = write_artifacts(tmp_path)
    frame = pd.read_csv(csv, keep_default_na=False)
    if column == "is_ood":
        frame[column] = frame[column].astype(str)
    frame.loc[0, column] = value
    frame.to_csv(csv, index=False)
    with pytest.raises(ValueError, match=message):
        load_predictions(csv, npz, metadata, model="baseline", split="validation", oos_label_id=27)


@pytest.mark.parametrize(
    ("array_name", "value", "message"),
    [
        ("sample_ids", np.array([0, 2, 1, 3]), "sample IDs"),
        ("sample_ids", np.array([0.0, 1.0, 2.0, 3.0]), "integer IDs"),
        ("class_ids", np.array([4, 9]), "metadata column order"),
        ("logits", np.zeros((4, 2)), "softmax"),
    ],
)
def test_rejects_bad_npz_alignment(tmp_path, array_name, value, message):
    csv, npz, metadata = write_artifacts(tmp_path, model="distilbert")
    with np.load(npz, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays[array_name] = value
    np.savez_compressed(npz, **arrays)
    with pytest.raises(ValueError, match=message):
        load_predictions(csv, npz, metadata, model="distilbert", split="validation",
                         oos_label_id=OOS_ID)


def test_rejects_wrong_checkpoint_record(tmp_path):
    csv, npz, metadata_path = write_artifacts(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["exports"]["validation"]["checkpoint_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="export record"):
        load_predictions(csv, npz, metadata_path, model="baseline", split="validation",
                         oos_label_id=OOS_ID)


def test_official_contract_verifies_shared_split_and_local_checkpoint(tmp_path):
    split, count_known, count_ood = "validation", 3000, 100
    classes = np.array([value for value in range(151) if value != OOS_ID])
    predictions = np.resize(classes, count_known + count_ood)
    truth = np.concatenate([predictions[:count_known], np.full(count_ood, OOS_ID)])
    flags = truth == OOS_ID
    names = {value: f"intent-{value}" for value in classes.tolist()} | {OOS_ID: "oos"}
    fingerprints = {"train": "fixture-train", "validation": "fixture-val", "test": "fixture-test"}
    identity = {"name": "clinc/clinc_oos", "config": "plus", "split_fingerprints": fingerprints}
    positions = np.arange(len(truth))
    frame = pd.DataFrame({
        "split": split, "sample_id": positions, "text": [f"fixture-{i}" for i in positions],
        "true_label": truth, "true_label_name": [names[value] for value in truth],
        "is_ood": flags, "predicted_label": predictions,
        "predicted_label_name": [names[value] for value in predictions], "confidence": 1.0,
    })
    csv, npz, metadata = [tmp_path / name for name in ("out.csv", "out.npz", "meta.json")]
    frame.to_csv(csv, index=False)
    np.savez_compressed(
        npz, probabilities=(classes[None, :] == predictions[:, None]).astype(float),
        class_ids=classes, sample_ids=positions,
    )
    metadata.write_text(json.dumps({
        "dataset": identity, "class_order": classes.tolist(), "checkpoint_sha256": CHECKPOINT_HASH,
        "exports": {split: {"csv": csv.name, "npz": npz.name, "n_rows": len(frame),
                            "checkpoint_sha256": CHECKPOINT_HASH}},
    }), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(CHECKPOINT_CONTENT)
    source = frame[["text", "true_label", "true_label_name", "is_ood"]].rename(
        columns={"true_label": "label", "true_label_name": "label_name"}
    )
    data = {
        "dataset_name": identity["name"], "dataset_config": identity["config"],
        "fingerprints": fingerprints, "splits": {split: source},
        "metadata": {"oos_label_id": OOS_ID, "known_intent_label_ids": classes.tolist(),
                     "label_id_to_name": names},
    }
    kwargs = {"model": "baseline", "split": split, "official_data": data,
              "checkpoint_path": checkpoint}
    assert load_predictions(csv, npz, metadata, **kwargs).probabilities.shape == (3100, 150)
    original_fingerprint = data["fingerprints"][split]
    data["fingerprints"][split] = "other-validation-snapshot"
    with pytest.raises(ValueError, match="fingerprints"):
        load_predictions(csv, npz, metadata, **kwargs)
    data["fingerprints"][split] = original_fingerprint
    frame.loc[0, "text"] = "unexpected text"
    frame.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="CSV text does not match"):
        load_predictions(csv, npz, metadata, **kwargs)
    source.loc[0, "text"] = "unexpected text"
    checkpoint.write_bytes(b"replacement checkpoint")
    with pytest.raises(ValueError, match="Local checkpoint SHA-256"):
        load_predictions(csv, npz, metadata, **kwargs)


def test_frozen_threshold_and_evaluation_do_not_refit(tmp_path, monkeypatch):
    validation = load_fixture(tmp_path)
    test = load_fixture(tmp_path, "test")
    frozen, rows, sweep = ood.fit_detector(validation, ood.load_config())
    path = tmp_path / "frozen.json"
    ood._save_result(path, frozen)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["detectors"] == frozen["detectors"]
    assert validation.logits is None
    assert set(sweep["method"]) == {"msp", "entropy", "margin"}
    assert set(rows["method"]) == {"closed", "msp", "entropy", "margin"}
    assert saved["reference_method"] == saved["best_validation_method"] == "msp"
    closed = saved["detectors"]["closed"]
    closed_metrics = closed["validation_metrics"]["ood"]
    assert closed["threshold"] is None
    assert closed_metrics["tn"] == closed_metrics["fn"] == 2
    assert closed_metrics["tp"] == closed_metrics["fp"] == 0
    assert closed_metrics["auroc"] is closed_metrics["aupr_out"] is None
    select = Mock(side_effect=AssertionError("test must not select a threshold"))
    fit = Mock(side_effect=AssertionError("test must not fit a temperature"))
    monkeypatch.setattr(ood, "select_threshold", select)
    monkeypatch.setattr(ood, "fit_temperature", fit)
    summary, predictions = ood.evaluate_detector(test, saved)
    assert len(predictions) == 16
    assert set(predictions["split"]) == {"test"}
    closed_rows = predictions.loc[predictions["method"].eq("closed")]
    assert not closed_rows["predicted_ood"].any()
    assert closed_rows["final_label"].equals(closed_rows["predicted_label"])
    assert closed_rows[["ood_score", "threshold"]].isna().all().all()
    assert summary["best_validation_method"] == "msp"
    assert summary["detectors"]["msp"]["threshold"] == frozen["detectors"]["msp"]["threshold"]
    select.assert_not_called()
    fit.assert_not_called()
    with pytest.raises(ValueError, match="frozen checkpoint_sha256"):
        ood.evaluate_detector(replace(test, checkpoint_sha256="f" * 64), saved)
    with pytest.raises(ValueError, match="frozen dataset"):
        ood.evaluate_detector(replace(test, dataset={**test.dataset, "config": "different"}), saved)


def test_baseline_method_selection_uses_f1_then_rejection_then_fixed_order():
    def detector(f1, rejection):
        return {"validation_metrics": {"ood": {"ood_f1": f1, "known_rejection_rate": rejection}}}

    detectors = {
        "margin": detector(0.7, 0.01),
        "entropy": detector(0.7, 0.01),
        "msp": detector(0.8, 0.02),
    }
    assert select_best_baseline_method(detectors) == "msp"
    detectors["msp"] = detector(0.7, 0.02)
    assert select_best_baseline_method(detectors) == "entropy"
    detectors["msp"] = detector(0.7, 0.01)
    assert select_best_baseline_method(detectors) == "msp"


def test_baseline_verification_rejects_mismatched_m2_metrics(tmp_path):
    validation = load_fixture(tmp_path)
    metrics = {"validation": {"n_samples": 2, "accuracy": 1.0, "macro_f1": 0.5}}
    with pytest.raises(ValueError, match="macro_f1 does not match"):
        ood.verify_baseline_metrics(validation, metrics)
    metrics["validation"]["n_samples"] = 4
    with pytest.raises(ValueError, match="same known validation sample count"):
        ood.verify_baseline_metrics(validation, metrics)


def test_baseline_validation_error_examples_keep_text_and_break_ties_by_id():
    rows = pd.DataFrame({
        "split": "validation",
        "sample_id": [4, 1, 2, 3, 0],
        "method": "msp",
        "is_ood": [False, False, True, False, False],
        "predicted_ood": [True, True, False, False, False],
        "true_label": [4, 9, OOS_ID, 9, 4],
        "predicted_label": [4, 9, 9, 4, 4],
        "raw_confidence": [0.55, 0.55, 0.93, 0.8, 0.9],
        "ood_score": [0.45, 0.45, 0.07, 0.2, 0.1],
        "threshold": 0.3,
    })
    source = rows[["split", "sample_id"]].assign(
        text=["later ID", "  keep whitespace  ", "outside", "ambiguous", "correct"],
        true_label_name=["four", "nine", "oos", "nine", "four"],
        predicted_label_name=["four", "nine", "nine", "four", "four"],
    )
    errors = select_validation_errors(rows, source, limit=1)
    assert errors.set_index("error_type")["sample_id"].to_dict() == {
        "known_rejected": 1, "ood_accepted": 2, "correct_known_rejected": 1,
        "accepted_known_misclassified": 3,
    }
    assert errors.iloc[0]["text"] == "  keep whitespace  "
    assert errors.iloc[1]["true_label_name"] == "oos"
    assert errors.iloc[3]["predicted_label_name"] == "four"
    shuffled = select_validation_errors(rows.iloc[::-1], source, limit=1)
    pd.testing.assert_frame_equal(errors, shuffled)


def test_accept_all_threshold_round_trips_without_rounding(tmp_path):
    threshold = ood.select_threshold([1.0, 1.0], [True, False])["sweep"]["threshold"].iloc[-1]
    config = tmp_path / "threshold.json"
    ood._save_result(config, {"threshold": float(threshold)})
    saved = json.loads(config.read_text(encoding="utf-8"))["threshold"]
    assert saved == np.nextafter(1.0, np.inf)
    assert ood.apply_threshold([1.0], saved).tolist() == [False]


def test_calibrated_workflow_fits_known_only_and_reuses_temperature(tmp_path, monkeypatch):
    validation = load_fixture(tmp_path, model="distilbert")
    test = load_fixture(tmp_path, "test", model="distilbert")
    config = ood.load_config()
    with pytest.raises(ValueError, match="requires raw logits"):
        ood.fit_detector(replace(validation, logits=None), config, temperature_scaling=True)
    with pytest.raises(ValueError, match="requires validation"):
        ood.fit_detector(test, config, temperature_scaling=True)
    fit = Mock(wraps=ood.fit_temperature)
    select = Mock(wraps=ood.select_threshold)
    monkeypatch.setattr(ood, "fit_temperature", fit)
    monkeypatch.setattr(ood, "select_threshold", select)
    original_logits, original_probs = validation.logits.copy(), validation.probabilities.copy()
    frozen, fitted, _ = ood.fit_detector(validation, config, temperature_scaling=True)
    fit.assert_called_once()
    assert select.call_count == 4
    assert fit.call_args.args[0].shape == (2, 2)
    assert fit.call_args.args[1].tolist() == [4, 9]
    assert fit.call_args.args[2].tolist() == [9, 4]
    np.testing.assert_array_equal(validation.logits, original_logits)
    np.testing.assert_array_equal(validation.probabilities, original_probs)
    assert frozen["calibration_fit"]["n_fit"] == 2
    assert frozen["calibration_fit"]["fit_split"] == "validation"
    assert set(frozen["detectors"]) == {"closed", *DISTILBERT_METHODS}
    raw = fitted.loc[fitted["method"].eq("msp")]
    calibrated = fitted.loc[fitted["method"].eq("temperature_scaled_msp")]
    assert raw["predicted_label"].tolist() == calibrated["predicted_label"].tolist()
    assert raw["raw_confidence"].tolist() == calibrated["raw_confidence"].tolist()
    np.testing.assert_array_equal(select.call_args_list[0].args[0], raw["ood_score"])
    np.testing.assert_array_equal(select.call_args_list[-1].args[0], calibrated["ood_score"])
    path = tmp_path / "distilbert_frozen.json"
    ood._save_result(path, frozen)
    frozen = json.loads(path.read_text(encoding="utf-8"))
    fit.reset_mock()
    select.reset_mock()
    summary, rows = ood.evaluate_detector(test, frozen)
    fit.assert_not_called()
    select.assert_not_called()
    before = frozen["detectors"]["temperature_scaled_msp"]
    tested = summary["detectors"]["temperature_scaled_msp"]
    assert tested["threshold"] == before["threshold"]
    assert rows["calibrated_confidence"].notna().sum() == 4
    calibrated_test = rows.loc[rows["method"].eq("temperature_scaled_msp")]
    expected = apply_temperature(test.logits, before["calibration"]["temperature"]).max(axis=1)
    np.testing.assert_allclose(calibrated_test["calibrated_confidence"], expected)
    expected_rejected = 1 - expected >= before["threshold"]
    assert calibrated_test["predicted_ood"].tolist() == expected_rejected.tolist()
    assert set(tested["calibration"]) == {"nll_before", "nll_after", "ece_before", "ece_after"}
    tampered = json.loads(json.dumps(frozen))
    tampered["detectors"]["temperature_scaled_msp"]["calibration"]["temperature"] += 1
    with pytest.raises(ValueError, match="does not match the validation fit"):
        ood.evaluate_detector(test, tampered)


def test_distilbert_requires_logits_in_export(tmp_path):
    csv, npz, metadata = write_artifacts(tmp_path, model="distilbert")
    with np.load(npz, allow_pickle=False) as original:
        arrays = {name: original[name] for name in original.files if name != "logits"}
    np.savez_compressed(npz, **arrays)
    with pytest.raises(ValueError, match="missing raw logits"):
        load_predictions(
            csv, npz, metadata, model="distilbert", split="validation", oos_label_id=OOS_ID
        )


def test_failed_distilbert_calibration_keeps_uncalibrated_methods(tmp_path, monkeypatch):
    validation = load_fixture(tmp_path, model="distilbert")
    failure = {
        "success": False, "temperature": None, "nll_before": 0.2, "nll_after": None,
        "message": "fixture optimizer failure",
    }
    monkeypatch.setattr(ood, "fit_temperature", Mock(return_value=failure))
    frozen, rows, sweep = ood.fit_detector(validation, ood.load_config(), temperature_scaling=True)
    assert set(frozen["detectors"]) == {"closed", "msp", "entropy", "margin"}
    assert set(sweep["method"]) == {"msp", "entropy", "margin"}
    assert frozen["best_validation_method"] == "msp"
    assert frozen["calibration_fit"]["optimization_success"] is False
    assert frozen["calibration_fit"]["temperature"] is None
    assert frozen["calibration_fit"]["ece_before"] is not None
    assert frozen["calibration_fit"]["ece_after"] is None
    assert rows["calibrated_confidence"].isna().all()
    assert compare_msp_decisions(rows).empty


def test_distilbert_method_selection_includes_calibrated_msp_last_on_ties():
    detectors = {name: {"validation_metrics": {"ood": {
        "ood_f1": 0.5, "known_rejection_rate": 0.1,
    }}} for name in DISTILBERT_METHODS}
    scaled = detectors["temperature_scaled_msp"]["validation_metrics"]["ood"]
    assert select_best_method(detectors, DISTILBERT_METHODS) == "msp"
    scaled["known_rejection_rate"] = 0.05
    assert select_best_method(detectors, DISTILBERT_METHODS) == "temperature_scaled_msp"


def test_compare_msp_decisions_uses_binary_ood_truth_and_pairs_sample_ids():
    raw = pd.DataFrame({
        "split": "validation", "sample_id": [0, 1, 2, 3], "is_ood": [True, False, True, False],
        "method": "msp", "ood_score": [0.3, 0.3, 0.8, 0.7], "threshold": 0.5,
        "predicted_ood": [False, False, True, True],
    })
    calibrated = raw.assign(
        method="temperature_scaled_msp", ood_score=[0.7, 0.7, 0.8, 0.8], threshold=0.6,
        predicted_ood=[True, True, True, True],
    ).iloc[::-1]
    paired = compare_msp_decisions(pd.concat([raw, calibrated]))
    assert paired["sample_id"].tolist() == [0, 1, 2, 3]
    assert paired["comparison"].tolist() == [
        "corrected", "degraded", "unchanged_correct", "unchanged_incorrect",
    ]
    assert paired["raw_threshold"].eq(0.5).all()
    assert paired["calibrated_threshold"].eq(0.6).all()
    with pytest.raises(ValueError, match="same validation samples"):
        compare_msp_decisions(pd.concat([raw, calibrated.iloc[1:]]))


def test_confidence_summary_preserves_missing_conditional_statistics(tmp_path):
    validation = load_fixture(tmp_path, model="distilbert")
    artifacts = replace(
        validation, frame=validation.frame.iloc[:2], probabilities=validation.probabilities[:2]
    )
    summary = summarize_confidence(
        artifacts, {"n_samples": 2, "accuracy": 1.0, "macro_f1": 1.0}, {"nll": 0.2, "ece": 0.1}
    )
    assert summary["known"]["mean_confidence_incorrect"] is None
    assert summary["known"]["mean_confidence_correct"] == summary["known"]["mean_confidence"]
    assert summary["ood"] == {
        "n_samples": 0, "mean_confidence": None, "p25": None, "median": None,
        "p75": None, "p90": None, "p95": None,
    }


def test_cli_writes_separate_validation_and_test_results(tmp_path, monkeypatch, capsys):
    sources = {
        split: write_artifacts(tmp_path, split) for split in ("validation", "test")
    }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(CHECKPOINT_CONTENT)
    m2_metrics = tmp_path / "baseline_metrics.json"
    reported = {"n_samples": 2, "accuracy": 1.0, "macro_f1": 1.0}
    m2_metrics.write_text(json.dumps({"validation": reported}), encoding="utf-8")
    results = tmp_path / "results"
    monkeypatch.setattr(ood, "load_clinc150", lambda: None)
    real_load = load_predictions

    def load_synthetic(csv, npz, metadata, *, model, split, **_):
        return real_load(csv, npz, metadata, model=model, split=split, oos_label_id=OOS_ID)

    monkeypatch.setattr(ood, "load_predictions", load_synthetic)

    def cli(mode, split):
        csv, npz, metadata = sources[split]
        return [
            "--model", "baseline", "--mode", mode, "--csv", str(csv), "--npz", str(npz),
            "--metadata", str(metadata), "--checkpoint", str(checkpoint),
            "--output-dir", str(results),
        ]

    baseline_metrics = ["--baseline-metrics", str(m2_metrics)]
    ood.main([*cli("verify", "validation"), *baseline_metrics])
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "checkpoint_sha256": CHECKPOINT_HASH, "validation_rows": 4, "class_count": 2,
        "known_validation": reported,
    }
    assert not results.exists()
    ood.main([*cli("fit", "validation"), *baseline_metrics])
    frozen = results / "baseline_ood_config.json"
    contents = frozen.read_bytes()
    assert (results / "baseline_ood_threshold_sweep.csv").is_file()
    validation = json.loads((results / "baseline_ood_validation_metrics.json").read_text("utf-8"))
    assert validation["known_validation"] == reported
    assert validation["reference_method"] == validation["best_validation_method"] == "msp"
    predictions = pd.read_csv(results / "baseline_ood_validation_predictions.csv")
    assert set(predictions.columns) == {
        "split", "sample_id", "method", "true_label", "predicted_label", "is_ood", "raw_confidence",
        "ood_score", "threshold", "predicted_ood", "final_label",
    }
    errors = pd.read_csv(results / "baseline_ood_validation_errors.csv")
    assert set(errors.columns) == {
        "split", "sample_id", "method", "text", "true_label_name", "predicted_label_name",
        "raw_confidence", "ood_score", "threshold", "error_type",
    }
    assert {path.stem for path in (tmp_path / "figures").glob("*.png")} == {
        "baseline_ood_score_distribution", "baseline_ood_roc_curve", "baseline_ood_pr_curve",
        "baseline_ood_threshold_sweep", "baseline_ood_confusion_matrix",
    }
    ood.main([*cli("evaluate", "test"), "--confirm-test-frozen"])
    assert frozen.read_bytes() == contents
    assert (results / "baseline_ood_test_predictions.csv").is_file()
    summary = json.loads((results / "baseline_ood_test_metrics.json").read_text("utf-8"))
    assert summary["split"] == "test"
    assert set(summary["detectors"]) == {"closed", "msp", "entropy", "margin"}


def test_distilbert_cli_verifies_m4_and_writes_validation_reports(tmp_path, monkeypatch, capsys):
    csv, npz, metadata_path = write_artifacts(tmp_path, model="distilbert")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mapping = {
        "class_ids": [9, 4], "oos_label_id": OOS_ID,
        "known_label_id_to_classifier_id": {"9": 0, "4": 1},
        "classifier_id_to_label_id": {"0": 9, "1": 4},
    }
    metadata.update({
        **mapping, "smoke": False, "selection_metric": "macro_f1", "n_val": 2,
        "best_checkpoint_path": "artifacts\\models\\distilbert_checkpoints\\checkpoint-10",
        "best_epoch": 2.0, "best_metric": 1.0,
    })
    history = [
        {"global_step": 5, "epoch": 1.0, "eval_macro_f1": 0.7, "eval_accuracy": 0.75},
        {"global_step": 10, "epoch": 2.0, "eval_macro_f1": 1.0, "eval_accuracy": 1.0},
    ]
    known = {"n_samples": 2, "accuracy": 1.0, "macro_f1": 1.0}
    metrics_path, history_path, mapping_path = (
        tmp_path / name for name in ("metrics.json", "history.json", "label_mapping.json")
    )
    for path, payload in (
        (metadata_path, metadata), (metrics_path, {"validation": known}),
        (mapping_path, mapping), (history_path, history),
    ):
        path.write_text(json.dumps(payload), encoding="utf-8")
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(CHECKPOINT_CONTENT)
    results = tmp_path / "results"

    def load_synthetic(csv, npz, metadata, *, model, split, **_):
        return load_predictions(csv, npz, metadata, model=model, split=split, oos_label_id=OOS_ID)

    monkeypatch.setattr(ood, "load_clinc150", lambda: None)
    monkeypatch.setattr(ood, "load_predictions", load_synthetic)
    common = [
        "--model", "distilbert", "--csv", str(csv), "--npz", str(npz),
        "--metadata", str(metadata_path), "--checkpoint", str(checkpoint),
        "--distilbert-metrics", str(metrics_path), "--training-history", str(history_path),
        "--output-dir", str(results),
    ]
    ood.main([*common, "--mode", "verify"])
    verification = json.loads(capsys.readouterr().out)
    assert verification["known_validation"] == known
    assert verification["m4_selection"]["best_step"] == 10
    assert not results.exists()

    artifacts = load_synthetic(csv, npz, metadata_path, model="distilbert", split="validation")
    with pytest.raises(ValueError, match="label mapping"):
        bad_mapping = {**mapping, "class_ids": [4, 9]}
        verify_distilbert_handoff(artifacts, metadata, history, bad_mapping, known)
    with pytest.raises(ValueError, match="best checkpoint"):
        wrong_selection = {**metadata, "best_metric": 0.7}
        verify_distilbert_handoff(artifacts, wrong_selection, history, mapping, known)

    ood.main([*common, "--mode", "fit", "--temperature-scaling"])
    frozen = json.loads((results / "distilbert_ood_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((results / "distilbert_ood_validation_metrics.json").read_text("utf-8"))
    calibration = json.loads((results / "distilbert_calibration.json").read_text(encoding="utf-8"))
    assert metrics["m4_selection"] == frozen["m4_selection"] == verification["m4_selection"]
    assert frozen["reference_method"] == "msp"
    assert set(metrics["detectors"]) == {"closed", *DISTILBERT_METHODS}
    assert calibration["status"] == "success"
    frozen_scaled = frozen["detectors"]["temperature_scaled_msp"]
    assert calibration["temperature"] == frozen_scaled["calibration"]["temperature"]
    assert calibration["n_fit"] == 2 and calibration["ece_bins"] == 15
    assert metrics["confidence_analysis"]["known"]["mean_confidence_incorrect"] is None
    assert sum(metrics["calibration_ablation"]["decision_counts"].values()) == 4
    rows = pd.read_csv(results / "distilbert_ood_validation_predictions.csv")
    assert len(rows) == 20 and rows["calibrated_confidence"].notna().sum() == 4
    comparisons = pd.read_csv(results / "distilbert_ood_validation_msp_comparison.csv")
    assert comparisons["sample_id"].tolist() == [0, 1, 2, 3]
    assert (results / "distilbert_ood_threshold_sweep.csv").is_file()
    assert (results / "distilbert_ood_validation_errors.csv").is_file()
    assert {path.stem for path in (tmp_path / "figures").glob("*.png")} == {
        "distilbert_ood_score_distribution", "distilbert_ood_roc_curve", "distilbert_ood_pr_curve",
        "distilbert_ood_threshold_sweep", "distilbert_ood_confusion_matrix",
        "distilbert_reliability_diagram", "distilbert_confidence_distribution",
    }


def test_cli_blocks_test_before_loading_data(monkeypatch):
    load = Mock(side_effect=AssertionError("must not load test"))
    monkeypatch.setattr(ood, "load_clinc150", load)
    with pytest.raises(SystemExit) as raised:
        ood.main(["--mode", "evaluate", "--model", "baseline"])
    assert raised.value.code == 2
    load.assert_not_called()
