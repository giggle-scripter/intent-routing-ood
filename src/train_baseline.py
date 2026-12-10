"""Train and evaluate the TF-IDF + Logistic Regression baseline."""

import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src.data import LabelMetadata, PreparedDataset, get_known_split, load_clinc150

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "configs" / "baseline.yaml"
_MODEL_PATH = _PROJECT_ROOT / "artifacts" / "models" / "baseline.joblib"
_RESULTS_DIR = _PROJECT_ROOT / "artifacts" / "results"


def load_config(config_path: str | Path = _DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load experiment settings from YAML."""
    with Path(config_path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: expected a YAML mapping")
    return config


def build_pipeline(config: dict[str, Any]) -> Pipeline:
    """Create the configured text-vectorization and intent-classification pipeline."""
    tfidf_config = config["tfidf"]
    classifier_config = config["classifier"]
    if classifier_config.get("type") != "logistic_regression":
        raise ValueError("classifier.type must be 'logistic_regression'")

    vectorizer = TfidfVectorizer(
        lowercase=tfidf_config["lowercase"],
        ngram_range=(tfidf_config["ngram_min"], tfidf_config["ngram_max"]),
        min_df=tfidf_config["min_df"],
        max_features=tfidf_config["max_features"],
        sublinear_tf=tfidf_config["sublinear_tf"],
    )
    classifier = LogisticRegression(
        max_iter=classifier_config["max_iter"],
        solver=classifier_config["solver"],
        random_state=config["random_seed"],
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def evaluate_classifier(pipeline: Pipeline, frame: pd.DataFrame) -> dict[str, float | int]:
    """Evaluate known-intent classification using original label IDs."""
    predictions = pipeline.predict(frame["text"])
    return {
        "n_samples": int(len(frame)),
        "accuracy": float(accuracy_score(frame["label"], predictions)),
        "macro_f1": float(f1_score(frame["label"], predictions, average="macro")),
    }


def build_validation_predictions(
    pipeline: Pipeline, validation: pd.DataFrame, metadata: LabelMetadata
) -> pd.DataFrame:
    """Create the M3-compatible validation output for known and OOS examples."""
    classifier = pipeline.named_steps["classifier"]
    probabilities = pipeline.predict_proba(validation["text"])
    predicted_labels = classifier.classes_[np.argmax(probabilities, axis=1)]
    label_id_to_name = metadata["label_id_to_name"]

    return pd.DataFrame(
        {
            "split": "validation",
            "sample_id": np.arange(len(validation), dtype=int),
            "text": validation["text"].to_numpy(),
            "true_label": validation["label"].to_numpy(),
            "true_label_name": validation["label_name"].to_numpy(),
            "is_ood": validation["is_ood"].to_numpy(),
            "predicted_label": predicted_labels,
            "predicted_label_name": pd.Series(predicted_labels).map(label_id_to_name).to_numpy(),
            "confidence": np.max(probabilities, axis=1),
        }
    )


def train_baseline(
    data: PreparedDataset, config: dict[str, Any]
) -> tuple[Pipeline, float]:
    """Fit the pipeline exclusively on known-intent training examples."""
    train_known = get_known_split(data, "train")
    pipeline = build_pipeline(config)
    started_at = time.perf_counter()
    pipeline.fit(train_known["text"], train_known["label"])
    return pipeline, time.perf_counter() - started_at


def save_results(
    pipeline: Pipeline,
    data: PreparedDataset,
    config: dict[str, Any],
    training_time_seconds: float,
) -> None:
    """Persist the fitted model and compact experiment artifacts."""
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    validation_known = get_known_split(data, "validation")
    test_known = get_known_split(data, "test")
    metrics = {
        "validation": evaluate_classifier(pipeline, validation_known),
        "test": evaluate_classifier(pipeline, test_known),
    }
    validation_predictions = build_validation_predictions(
        pipeline, data["splits"]["validation"], data["metadata"]
    )

    joblib.dump(pipeline, _MODEL_PATH)
    with (_RESULTS_DIR / "baseline_metrics.json").open("w", encoding="utf-8") as output_file:
        json.dump(metrics, output_file, indent=2)
        output_file.write("\n")
    validation_predictions.to_csv(
        _RESULTS_DIR / "baseline_val_predictions.csv", index=False
    )

    classifier = pipeline.named_steps["classifier"]
    metadata = {
        "dataset": {
            "name": data["dataset_name"],
            "config": data["dataset_config"],
            "split_fingerprints": data["fingerprints"],
        },
        "random_seed": config["random_seed"],
        "tfidf_parameters": config["tfidf"],
        "logistic_regression_parameters": {
            **config["classifier"],
            "random_state": config["random_seed"],
        },
        "classifier_parameters_used": classifier.get_params(deep=False),
        "class_order": classifier.classes_.tolist(),
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
        "training_time_seconds": training_time_seconds,
        "n_train_samples": len(get_known_split(data, "train")),
        "model_path": str(_MODEL_PATH.relative_to(_PROJECT_ROOT)),
        "validation_predictions_path": str(
            (_RESULTS_DIR / "baseline_val_predictions.csv").relative_to(_PROJECT_ROOT)
        ),
    }
    with (_RESULTS_DIR / "baseline_metadata.json").open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, indent=2)
        output_file.write("\n")


def main() -> None:
    """Train the baseline and write its model and experiment results."""
    config = load_config()
    data = load_clinc150()
    pipeline, training_time_seconds = train_baseline(data, config)
    save_results(pipeline, data, config, training_time_seconds)

    metrics_path = _RESULTS_DIR / "baseline_metrics.json"
    with metrics_path.open(encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    print(f"Model saved to {_MODEL_PATH.relative_to(_PROJECT_ROOT)}")
    for split_name, scores in metrics.items():
        print(
            f"{split_name.title()} known: n={scores['n_samples']}, "
            f"accuracy={scores['accuracy']:.4f}, macro_f1={scores['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
