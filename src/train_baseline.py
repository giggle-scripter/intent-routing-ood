# baseline training and evaluation

import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src.data import get_known_split, load_clinc150

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "configs" / "baseline.yaml"
_MODEL_PATH = _PROJECT_ROOT / "artifacts" / "models" / "baseline.joblib"
_RESULTS_DIR = _PROJECT_ROOT / "artifacts" / "results"


def load_config(config_path=_DEFAULT_CONFIG_PATH):
    # load yaml config
    with Path(config_path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: expected a YAML mapping")
    return config


def build_pipeline(config):
    # build the configured tfidf and logistic regression steps
    tfidf = config["tfidf"]
    clf_config = config["classifier"]
    if clf_config.get("type") != "logistic_regression":
        raise ValueError("classifier.type must be 'logistic_regression'")

    vectorizer = TfidfVectorizer(
        lowercase=tfidf["lowercase"],
        ngram_range=(tfidf["ngram_min"], tfidf["ngram_max"]),
        min_df=tfidf["min_df"],
        max_features=tfidf["max_features"],
        sublinear_tf=tfidf["sublinear_tf"],
    )
    clf = LogisticRegression(
        max_iter=clf_config["max_iter"],
        solver=clf_config["solver"],
        random_state=config["random_seed"],
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", clf)])


def evaluate_classifier(pipeline, frame):
    # score known intents with their original label ids
    preds = pipeline.predict(frame["text"])
    return {
        "n_samples": int(len(frame)),
        "accuracy": float(accuracy_score(frame["label"], preds)),
        "macro_f1": float(f1_score(frame["label"], preds, average="macro")),
    }


def build_validation_predictions(pipeline, validation, metadata):
    # map probability columns back to original label ids
    clf = pipeline.named_steps["classifier"]
    probs = pipeline.predict_proba(validation["text"])
    preds = clf.classes_[np.argmax(probs, axis=1)]
    id_to_name = metadata["label_id_to_name"]

    return pd.DataFrame(
        {
            "split": "validation",
            "sample_id": np.arange(len(validation), dtype=int),
            "text": validation["text"].to_numpy(),
            "true_label": validation["label"].to_numpy(),
            "true_label_name": validation["label_name"].to_numpy(),
            "is_ood": validation["is_ood"].to_numpy(),
            "predicted_label": preds,
            "predicted_label_name": pd.Series(preds).map(id_to_name).to_numpy(),
            "confidence": np.max(probs, axis=1),
        }
    )


def train_baseline(data, config):
    # fit on known intents only
    train_known = get_known_split(data, "train")
    pipeline = build_pipeline(config)
    start_time = time.perf_counter()
    pipeline.fit(train_known["text"], train_known["label"])
    return pipeline, time.perf_counter() - start_time


def save_results(pipeline, data, config, training_time_seconds):
    # save model and experiment results
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    val_known = get_known_split(data, "validation")
    test_known = get_known_split(data, "test")
    metrics = {
        "validation": evaluate_classifier(pipeline, val_known),
        "test": evaluate_classifier(pipeline, test_known),
    }
    val_preds = build_validation_predictions(
        pipeline, data["splits"]["validation"], data["metadata"]
    )

    joblib.dump(pipeline, _MODEL_PATH)
    with (_RESULTS_DIR / "baseline_metrics.json").open("w", encoding="utf-8") as output_file:
        json.dump(metrics, output_file, indent=2)
        output_file.write("\n")
    val_preds.to_csv(_RESULTS_DIR / "baseline_val_predictions.csv", index=False)

    clf = pipeline.named_steps["classifier"]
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
        "classifier_parameters_used": clf.get_params(deep=False),
        "class_order": clf.classes_.tolist(),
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


def main():
    # train and save the baseline
    config = load_config()
    data = load_clinc150()
    pipeline, train_time = train_baseline(data, config)
    save_results(pipeline, data, config, train_time)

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
