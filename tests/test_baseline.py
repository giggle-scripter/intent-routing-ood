import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import train_baseline as baseline
from src.data import LabelMetadata, PreparedDataset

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
def config() -> dict[str, Any]:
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
def prepared_data() -> PreparedDataset:
    metadata: LabelMetadata = {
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
        "fingerprints": {},
    }


def test_pipeline_uses_configured_parameters() -> None:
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
    prepared_data: PreparedDataset, config: dict[str, Any]
) -> None:
    pipeline, training_time = baseline.train_baseline(prepared_data, config)
    predictions = pipeline.predict(["account balance please", "store opening hours"])

    assert isinstance(pipeline, Pipeline)
    assert predictions.tolist() == [0, 2]
    assert training_time >= 0


def test_predict_proba_has_one_column_per_class(
    prepared_data: PreparedDataset, config: dict[str, Any]
) -> None:
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    probabilities = pipeline.predict_proba(["account balance", "store hours"])

    assert probabilities.shape == (2, len(pipeline.named_steps["classifier"].classes_))
    assert probabilities.shape[1] == 2


def test_predict_proba_rows_sum_to_one(
    prepared_data: PreparedDataset, config: dict[str, Any]
) -> None:
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    probabilities = pipeline.predict_proba(
        ["account balance", "store hours", "another request"]
    )

    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(3), atol=1e-12)


def test_probability_columns_follow_classifier_class_order(
    prepared_data: PreparedDataset, config: dict[str, Any]
) -> None:
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    texts = ["account balance", "store hours"]
    classifier = pipeline.named_steps["classifier"]
    probabilities = pipeline.predict_proba(texts)
    predicted_from_columns = classifier.classes_[np.argmax(probabilities, axis=1)]

    assert classifier.classes_.tolist() == [0, 2]
    assert predicted_from_columns.tolist() == pipeline.predict(texts).tolist()


def test_training_excludes_oos_from_classifier_and_vocabulary(
    prepared_data: PreparedDataset, config: dict[str, Any]
) -> None:
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    classifier = pipeline.named_steps["classifier"]
    vocabulary = pipeline.named_steps["tfidf"].vocabulary_

    assert classifier.classes_.tolist() == [0, 2]
    assert "onlytoken" not in vocabulary
    assert "xylophone" not in vocabulary


def test_saved_and_loaded_model_has_equivalent_predictions(
    prepared_data: PreparedDataset,
    config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pipeline, training_time = baseline.train_baseline(prepared_data, config)
    model_path = tmp_path / "models" / "baseline.joblib"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(baseline, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(baseline, "_MODEL_PATH", model_path)
    monkeypatch.setattr(baseline, "_RESULTS_DIR", results_dir)

    baseline.save_results(pipeline, prepared_data, config, training_time)
    loaded_pipeline = joblib.load(model_path)
    texts = ["account balance please", "store opening hours"]

    assert loaded_pipeline.predict(texts).tolist() == pipeline.predict(texts).tolist()
    np.testing.assert_allclose(
        loaded_pipeline.predict_proba(texts), pipeline.predict_proba(texts)
    )
    assert json.loads((results_dir / "baseline_metrics.json").read_text())
    assert json.loads((results_dir / "baseline_metadata.json").read_text())


def test_validation_predictions_have_expected_schema(
    prepared_data: PreparedDataset, config: dict[str, Any]
) -> None:
    pipeline, _ = baseline.train_baseline(prepared_data, config)
    validation = prepared_data["splits"]["validation"]
    predictions = baseline.build_validation_predictions(
        pipeline, validation, prepared_data["metadata"]
    )

    assert predictions.columns.tolist() == _PREDICTION_COLUMNS
    assert predictions["split"].eq("validation").all()
    assert predictions["sample_id"].tolist() == [0, 1, 2]
    assert predictions["text"].tolist() == validation["text"].tolist()
    assert predictions["true_label"].tolist() == validation["label"].tolist()
    assert predictions["is_ood"].tolist() == [False, False, True]
    assert predictions["predicted_label"].isin([0, 2]).all()
    assert predictions["confidence"].between(0, 1).all()


def test_classification_metrics_are_computed_correctly() -> None:
    class FixedPredictions:
        def predict(self, texts: pd.Series) -> np.ndarray:
            return np.array([0, 2, 2, 2])

    frame = pd.DataFrame(
        {"text": ["a", "b", "c", "d"], "label": [0, 0, 2, 2]}
    )
    metrics = baseline.evaluate_classifier(FixedPredictions(), frame)  # type: ignore[arg-type]

    assert metrics["n_samples"] == 4
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(11 / 15)