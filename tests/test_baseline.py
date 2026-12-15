import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import train_baseline as baseline

_PREDICTION_COLUMNS = [
    "split",
    "sample_id",
    "text",
    "true_label",
    "true_label_name",
    "is_ood",
    "predicted_label",
    "predicted_label_name",
    "confidence",
]


@pytest.fixture
def config():
    return {
        "tfidf": {
            "lowercase": True,
            "ngram_min": 1,
            "ngram_max": 2,
            "min_df": 1,
            "max_features": 1000,
            "sublinear_tf": True,
        },
        "classifier": {
            "type": "logistic_regression",
            "max_iter": 500,
            "solver": "lbfgs",
        },
        "random_seed": 42,
    }


@pytest.fixture
def prepared_data():
    metadata = {
        "label_id_to_name": {0: "balance", 1: "oos", 2: "store_hours"},
        "label_name_to_id": {"balance": 0, "oos": 1, "store_hours": 2},
        "oos_label_id": 1,
        "known_intent_names": ["balance", "store_hours"],
        "known_intent_label_ids": [0, 2],
        "num_known_intents": 2,
        "known_label_id_to_classifier_id": {0: 0, 2: 1},
        "classifier_id_to_label_id": {0: 0, 1: 2},
    }
    split_rows = {
        "train": [
            ("check account balance", 0),
            ("what is my balance", 0),
            ("account funds amount", 0),
            ("store hours today", 2),
            ("when does store open", 2),
            ("store closing time", 2),
            ("oos onlytoken xylophone", 1),
        ],
        "validation": [
            ("check my account balance", 0),
            ("store hours today", 2),
            ("unknown oos xylophone", 1),
        ],
        "test": [
            ("account balance please", 0),
            ("store opening hours", 2),
            ("unseen request xylophone", 1),
        ],
    }
    splits = {}
    for split_name, rows in split_rows.items():
        frame = pd.DataFrame(rows, columns=["text", "label"])
        frame["label_name"] = frame["label"].map(metadata["label_id_to_name"]).astype("string")
        frame["is_ood"] = frame["label"].eq(metadata["oos_label_id"])
        splits[split_name] = frame

    return {
        "dataset_name": "synthetic/intent-fixture",
        "dataset_config": "small",
        "splits": splits,
        "metadata": metadata,
        "fingerprints": {name: f"{name}-original" for name in splits},
    }


def test_pipeline_uses_configured_parameters():
    config = baseline.load_config()
    pipeline = baseline.build_pipeline(config)
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    assert isinstance(pipeline, Pipeline)
    assert pipeline.steps[0][0] == "tfidf"
    assert pipeline.steps[1][0] == "classifier"
    assert vectorizer.lowercase is config["tfidf"]["lowercase"]
    assert vectorizer.ngram_range == (
        config["tfidf"]["ngram_min"],
        config["tfidf"]["ngram_max"],
    )
    assert vectorizer.min_df == config["tfidf"]["min_df"]
    assert vectorizer.max_features == config["tfidf"]["max_features"]
    assert vectorizer.sublinear_tf is config["tfidf"]["sublinear_tf"]
    assert classifier.max_iter == config["classifier"]["max_iter"]
    assert classifier.solver == config["classifier"]["solver"]
    assert classifier.random_state == config["random_seed"]


def test_pipeline_fits_and_predicts_on_synthetic_data(
    prepared_data, config
):
    pipeline, train_time = baseline.train_baseline(prepared_data, config)
    preds = pipeline.predict(["account balance please", "store opening hours"])

    assert isinstance(pipeline, Pipeline)
    assert preds.tolist() == [0, 2]
    assert train_time >= 0


def test_predict_proba_has_one_column_per_class(
    prepared_data, config
):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    probs = pipeline.predict_proba(["account balance", "store hours"])

    assert probs.shape == (2, len(pipeline.named_steps["classifier"].classes_))
    assert probs.shape[1] == 2


def test_predict_proba_rows_sum_to_one(
    prepared_data, config
):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    probs = pipeline.predict_proba(
        ["account balance", "store hours", "another request"]
    )

    np.testing.assert_allclose(probs.sum(axis=1), np.ones(3), atol=1e-12)


def test_probability_columns_follow_classifier_class_order(
    prepared_data, config
):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    texts = ["account balance", "store hours"]
    clf = pipeline.named_steps["classifier"]
    probs = pipeline.predict_proba(texts)
    preds_from_probs = clf.classes_[np.argmax(probs, axis=1)]

    assert clf.classes_.tolist() == [0, 2]
    assert preds_from_probs.tolist() == pipeline.predict(texts).tolist()


def test_training_excludes_oos_from_classifier_and_vocabulary(
    prepared_data, config
):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    clf = pipeline.named_steps["classifier"]
    vocab = pipeline.named_steps["tfidf"].vocabulary_

    assert clf.classes_.tolist() == [0, 2]
    assert "onlytoken" not in vocab
    assert "xylophone" not in vocab


def test_saved_and_loaded_model_has_equivalent_predictions(
    prepared_data, config, monkeypatch, tmp_path
):
    pipeline, train_time = baseline.train_baseline(prepared_data, config)
    model_path = tmp_path / "models" / "baseline.joblib"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", model_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", results_dir)

    baseline.save_results(pipeline, prepared_data, config, train_time)
    loaded = joblib.load(model_path)
    texts = ["account balance please", "store opening hours"]

    assert loaded.predict(texts).tolist() == pipeline.predict(texts).tolist()
    np.testing.assert_allclose(
        loaded.predict_proba(texts), pipeline.predict_proba(texts)
    )
    assert json.loads((results_dir / "baseline_metrics.json").read_text())
    assert json.loads((results_dir / "baseline_metadata.json").read_text())


def test_validation_predictions_have_expected_schema(
    prepared_data, config
):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    validation = prepared_data["splits"]["validation"]
    preds = baseline.build_validation_predictions(
        pipeline, validation, prepared_data["metadata"]
    )

    assert preds.columns.tolist() == _PREDICTION_COLUMNS
    assert preds["split"].eq("validation").all()
    assert preds["sample_id"].tolist() == [0, 1, 2]
    assert preds["text"].tolist() == validation["text"].tolist()
    assert preds["true_label"].tolist() == validation["label"].tolist()
    assert preds["is_ood"].tolist() == [False, False, True]
    assert preds["predicted_label"].isin([0, 2]).all()
    assert preds["confidence"].between(0, 1).all()


def test_classification_metrics_are_computed_correctly():
    class FixedPredictions:
        def predict(self, texts):
            return np.array([0, 2, 2, 2])

    frame = pd.DataFrame(
        {"text": ["a", "b", "c", "d"], "label": [0, 0, 2, 2]}
    )
    metrics = baseline.evaluate_classifier(FixedPredictions(), frame)

    assert metrics["n_samples"] == 4
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(11 / 15)


def test_npz_export_keys_shapes_row_sums_and_pickle_setting(
    prepared_data, config, monkeypatch, tmp_path
):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", tmp_path / "results")
    baseline._RESULTS_DIR.mkdir()

    baseline.export_split(pipeline, prepared_data, "validation")

    csv = pd.read_csv(baseline._RESULTS_DIR / "baseline_val_predictions.csv")
    npz_path = baseline._RESULTS_DIR / "baseline_val_outputs.npz"
    with np.load(npz_path, allow_pickle=False) as outputs:
        assert set(outputs.files) == {"sample_ids", "class_ids", "probabilities"}
        assert outputs["sample_ids"].shape == (3,)
        assert outputs["class_ids"].tolist() == [0, 2]
        assert outputs["probabilities"].shape == (3, 2)
        np.testing.assert_allclose(outputs["probabilities"].sum(axis=1), np.ones(3))
        assert csv["sample_id"].to_numpy().tolist() == outputs["sample_ids"].tolist()


def test_csv_npz_argmax_and_confidence_agree(prepared_data, config, monkeypatch, tmp_path):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", tmp_path / "results")
    baseline._RESULTS_DIR.mkdir()

    baseline.export_split(pipeline, prepared_data, "validation")

    csv = pd.read_csv(baseline._RESULTS_DIR / "baseline_val_predictions.csv")
    with np.load(
        baseline._RESULTS_DIR / "baseline_val_outputs.npz", allow_pickle=False
    ) as outputs:
        probabilities = outputs["probabilities"]
        class_ids = outputs["class_ids"]

    predicted = class_ids[np.argmax(probabilities, axis=1)]
    np.testing.assert_allclose(csv["confidence"].to_numpy(), probabilities.max(axis=1))
    assert csv["predicted_label"].to_numpy().tolist() == predicted.tolist()


def test_export_does_not_fit_and_does_not_overwrite_other_split(
    prepared_data, config, monkeypatch, tmp_path
):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", tmp_path / "baseline.joblib")
    monkeypatch.setattr(baseline, "_RESULTS_DIR", tmp_path / "results")
    baseline._RESULTS_DIR.mkdir()
    joblib.dump(pipeline, baseline._MODEL_PATH)

    def reject_fit(*args, **kwargs):
        raise AssertionError("export called fit")

    monkeypatch.setattr(Pipeline, "fit", reject_fit)
    baseline.export_split(joblib.load(baseline._MODEL_PATH), prepared_data, "validation")
    val_csv = baseline._RESULTS_DIR / "baseline_val_predictions.csv"
    val_snapshot = val_csv.read_bytes()

    baseline.export_split(joblib.load(baseline._MODEL_PATH), prepared_data, "test")

    assert val_csv.read_bytes() == val_snapshot
    assert (baseline._RESULTS_DIR / "baseline_test_predictions.csv").exists()
    assert (baseline._RESULTS_DIR / "baseline_test_outputs.npz").exists()


def test_default_train_mode_does_not_eval_test(prepared_data, config, monkeypatch):
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    calls = []

    monkeypatch.setattr(baseline, "load_config", lambda: config)
    monkeypatch.setattr(baseline, "load_clinc150", lambda: prepared_data)
    monkeypatch.setattr(baseline, "train_baseline", lambda data, config: (pipeline, 1.0))
    monkeypatch.setattr(
        baseline,
        "save_results",
        lambda pipeline, data, config, training_time: calls.append("save"),
    )
    monkeypatch.setattr(baseline, "evaluate_classifier", lambda *args: calls.append("test"))
    monkeypatch.setattr(sys, "argv", ["train_baseline"])

    baseline.main()

    assert calls == ["save"]


@pytest.mark.parametrize("change", ["checkpoint", "test-fingerprint", "unchanged"])
def test_retraining_keeps_test_results_only_for_same_checkpoint_and_snapshot(
    change, prepared_data, config, monkeypatch, tmp_path
):
    model_path = tmp_path / "models" / "baseline.joblib"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", model_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", results_dir)
    monkeypatch.setattr(baseline, "load_config", lambda: config)
    monkeypatch.setattr(baseline, "load_clinc150", lambda: prepared_data)

    first_pipeline, first_train_time = baseline.train_baseline(prepared_data, config)
    baseline.save_results(first_pipeline, prepared_data, config, first_train_time)
    first_sha256 = baseline.checkpoint_sha256()

    monkeypatch.setattr(sys, "argv", ["train_baseline", "--mode", "eval-test"])
    baseline.main()
    test_metrics = json.loads((results_dir / "baseline_metrics.json").read_text())[
        "test"
    ]
    assert test_metrics["checkpoint_sha256"] == first_sha256

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_baseline",
            "--mode",
            "export",
            "--split",
            "test",
            "--confirm-test-frozen",
        ],
    )
    baseline.main()
    old_metadata = json.loads((results_dir / "baseline_metadata.json").read_text())
    assert old_metadata["exports"]["test"]["checkpoint_sha256"] == first_sha256

    retrained_config = config
    if change == "checkpoint":
        retrained_config = {**config, "random_seed": config["random_seed"] + 1}
    elif change == "test-fingerprint":
        prepared_data["fingerprints"]["test"] = "test-changed"
    second_pipeline, second_train_time = baseline.train_baseline(
        prepared_data, retrained_config
    )
    baseline.save_results(
        second_pipeline, prepared_data, retrained_config, second_train_time
    )
    second_sha256 = baseline.checkpoint_sha256()

    new_metrics = json.loads((results_dir / "baseline_metrics.json").read_text())
    new_metadata = json.loads((results_dir / "baseline_metadata.json").read_text())
    assert (second_sha256 != first_sha256) == (change == "checkpoint")
    assert new_metadata["checkpoint_sha256"] == second_sha256
    assert new_metadata["dataset"]["split_fingerprints"] == prepared_data["fingerprints"]
    assert new_metadata["exports"]["validation"]["checkpoint_sha256"] == second_sha256
    if change == "unchanged":
        assert new_metrics["test"] == test_metrics
        assert new_metadata["known_test_evaluation"] == old_metadata["known_test_evaluation"]
        assert new_metadata["exports"]["test"] == old_metadata["exports"]["test"]
    else:
        assert "test" not in new_metrics
        assert "evaluation_date" not in new_metrics
        assert "known_test_evaluation" not in new_metadata
        assert set(new_metadata["exports"]) == {"validation"}


def test_test_export_requires_confirmation_before_loading(
    monkeypatch, capsys
):
    def reject_load(*args, **kwargs):
        raise AssertionError("test export loaded input before confirmation")

    monkeypatch.setattr(baseline, "load_config", reject_load)
    monkeypatch.setattr(baseline, "load_clinc150", reject_load)
    monkeypatch.setattr(joblib, "load", reject_load)
    monkeypatch.setattr(
        sys, "argv", ["train_baseline", "--mode", "export", "--split", "test"]
    )

    with pytest.raises(SystemExit) as exc_info:
        baseline.main()

    assert exc_info.value.code == 2
    error_output = capsys.readouterr().err
    assert "--confirm-test-frozen" in error_output
    assert "M3 freezes validation OOD thresholds" in error_output


def test_test_export_succeeds_with_confirmation(
    prepared_data, config, monkeypatch, tmp_path
):
    pipeline, train_time = baseline.train_baseline(prepared_data, config)
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", tmp_path / "baseline.joblib")
    monkeypatch.setattr(baseline, "_RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(baseline, "load_config", lambda: config)
    monkeypatch.setattr(baseline, "load_clinc150", lambda: prepared_data)
    baseline.save_results(pipeline, prepared_data, config, train_time)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_baseline",
            "--mode",
            "export",
            "--split",
            "test",
            "--confirm-test-frozen",
        ],
    )

    baseline.main()

    metadata = json.loads((tmp_path / "results" / "baseline_metadata.json").read_text())
    assert metadata["exports"]["test"]["n_rows"] == 3


@pytest.mark.parametrize("mode", ["eval-test", "export"])
def test_mismatched_checkpoint_leaves_records_and_exports_unchanged(
    mode, prepared_data, config, monkeypatch, tmp_path
):
    model_path = tmp_path / "models" / "baseline.joblib"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", model_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", results_dir)
    monkeypatch.setattr(baseline, "load_config", lambda: config)
    monkeypatch.setattr(baseline, "load_clinc150", lambda: prepared_data)

    first_pipeline, train_time = baseline.train_baseline(prepared_data, config)
    baseline.save_results(first_pipeline, prepared_data, config, train_time)
    second_config = {**config, "random_seed": config["random_seed"] + 1}
    second_pipeline, _ = baseline.train_baseline(prepared_data, second_config)
    joblib.dump(second_pipeline, model_path)

    metadata_path = results_dir / "baseline_metadata.json"
    metrics_path = results_dir / "baseline_metrics.json"
    validation_csv = results_dir / "baseline_val_predictions.csv"
    before = {
        path: path.read_bytes()
        for path in (metadata_path, metrics_path, validation_csv)
    }
    arguments = ["train_baseline", "--mode", mode]
    if mode == "export":
        arguments.extend(["--split", "validation"])
    monkeypatch.setattr(sys, "argv", arguments)

    with pytest.raises(RuntimeError, match="checkpoint SHA-256"):
        baseline.main()

    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("mode", ["eval-test", "export"])
@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("file", "baseline_metadata.json is required"),
        ("checkpoint_sha256", "missing the checkpoint SHA-256"),
        ("dataset", "missing dataset provenance"),
        ("test-fingerprint", "missing the fingerprint for test"),
    ],
)
def test_missing_provenance_stops_before_loading_checkpoint(
    mode, missing, message, prepared_data, config, monkeypatch, tmp_path
):
    checkpoint = tmp_path / "baseline.joblib"
    checkpoint.write_bytes(b"placeholder checkpoint")
    monkeypatch.setattr(baseline, "_MODEL_PATH", checkpoint)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(baseline, "load_config", lambda: config)
    monkeypatch.setattr(baseline, "load_clinc150", lambda: prepared_data)
    monkeypatch.setattr(sys, "argv", ["train_baseline", "--mode", mode])

    def reject_model_load(*args, **kwargs):
        pytest.fail("loaded a checkpoint before verifying metadata")

    monkeypatch.setattr(joblib, "load", reject_model_load)
    metadata_path = tmp_path / "baseline_metadata.json"
    if missing != "file":
        metadata = {
            "checkpoint_sha256": baseline.checkpoint_sha256(),
            "dataset": {
                "name": prepared_data["dataset_name"],
                "config": prepared_data["dataset_config"],
                "split_fingerprints": prepared_data["fingerprints"].copy(),
            },
        }
        if missing == "test-fingerprint":
            del metadata["dataset"]["split_fingerprints"]["test"]
        else:
            del metadata[missing]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(RuntimeError, match=message):
        baseline.main()

    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_split_fingerprint_mismatch_fails_without_writing(
    prepared_data, config, monkeypatch, tmp_path
):
    model_path = tmp_path / "models" / "baseline.joblib"
    results_dir = tmp_path / "results"
    prepared_data["fingerprints"] = {
        "train": "train-original",
        "validation": "validation-original",
        "test": "test-original",
    }
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", model_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", results_dir)
    monkeypatch.setattr(baseline, "load_config", lambda: config)
    monkeypatch.setattr(baseline, "load_clinc150", lambda: prepared_data)
    pipeline, train_time = baseline.train_baseline(prepared_data, config)
    baseline.save_results(pipeline, prepared_data, config, train_time)
    metadata_path = results_dir / "baseline_metadata.json"
    metrics_path = results_dir / "baseline_metrics.json"
    before = {path: path.read_bytes() for path in (metadata_path, metrics_path)}
    prepared_data["fingerprints"]["validation"] = "validation-changed"
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_baseline", "--mode", "export", "--split", "validation"],
    )

    with pytest.raises(RuntimeError, match="fingerprint for validation"):
        baseline.main()

    assert {path: path.read_bytes() for path in before} == before


def test_export_preserves_training_git_commit(
    prepared_data, config, monkeypatch, tmp_path
):
    model_path = tmp_path / "models" / "baseline.joblib"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", model_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", results_dir)
    monkeypatch.setattr(baseline, "git_commit_hash", lambda: "training-commit")
    pipeline, train_time = baseline.train_baseline(prepared_data, config)
    baseline.save_results(pipeline, prepared_data, config, train_time)
    monkeypatch.setattr(baseline, "git_commit_hash", lambda: "export-commit")
    monkeypatch.setattr(baseline, "load_config", lambda: config)
    monkeypatch.setattr(baseline, "load_clinc150", lambda: prepared_data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_baseline", "--mode", "export", "--split", "validation"],
    )

    baseline.main()

    metadata = json.loads((results_dir / "baseline_metadata.json").read_text())
    assert metadata["git_commit"] == "training-commit"
    assert metadata["exports"]["validation"]["export_git_commit"] == "export-commit"

    monkeypatch.setattr(
        sys, "argv", ["train_baseline", "--mode", "eval-test"]
    )
    baseline.main()

    metadata = json.loads((results_dir / "baseline_metadata.json").read_text())
    assert metadata["git_commit"] == "training-commit"
    assert (
        metadata["known_test_evaluation"]["evaluation_git_commit"]
        == "export-commit"
    )
