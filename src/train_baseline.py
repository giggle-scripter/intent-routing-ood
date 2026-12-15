# baseline training and evaluation

import argparse
import hashlib
import json
import platform
import subprocess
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


def build_split_predictions(pipeline, frame, split_name, metadata, *, probs=None):
    # map probability columns back to original label ids
    clf = pipeline.named_steps["classifier"]
    if probs is None:
        probs = pipeline.predict_proba(frame["text"])
    preds = clf.classes_[np.argmax(probs, axis=1)]
    id_to_name = metadata["label_id_to_name"]

    return pd.DataFrame(
        {
            "split": split_name,
            "sample_id": np.arange(len(frame), dtype=int),
            "text": frame["text"].to_numpy(),
            "true_label": frame["label"].to_numpy(),
            "true_label_name": frame["label_name"].to_numpy(),
            "is_ood": frame["is_ood"].to_numpy(),
            "predicted_label": preds,
            "predicted_label_name": pd.Series(preds).map(id_to_name).to_numpy(),
            "confidence": np.max(probs, axis=1),
        }
    )


def build_validation_predictions(pipeline, validation, metadata):
    return build_split_predictions(pipeline, validation, "validation", metadata)


def train_baseline(data, config):
    # fit on known intents only
    train_known = get_known_split(data, "train")
    pipeline = build_pipeline(config)
    start_time = time.perf_counter()
    pipeline.fit(train_known["text"], train_known["label"])
    return pipeline, time.perf_counter() - start_time


def checkpoint_sha256():
    digest = hashlib.sha256()
    with _MODEL_PATH.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_and_dataset(metadata, data):
    if not isinstance(metadata, dict) or not metadata:
        raise RuntimeError("baseline_metadata.json is required for export or eval-test")
    recorded_sha256 = metadata.get("checkpoint_sha256")
    if not isinstance(recorded_sha256, str) or not recorded_sha256.strip():
        raise RuntimeError("baseline metadata is missing the checkpoint SHA-256")
    actual_sha256 = checkpoint_sha256()
    if recorded_sha256 != actual_sha256:
        raise RuntimeError("checkpoint SHA-256 does not match baseline metadata")

    recorded_dataset = metadata.get("dataset")
    if not isinstance(recorded_dataset, dict):
        raise RuntimeError("baseline metadata is missing dataset provenance")
    for metadata_key, data_key in (("name", "dataset_name"), ("config", "dataset_config")):
        recorded_value = recorded_dataset.get(metadata_key)
        if not isinstance(recorded_value, str) or not recorded_value.strip():
            raise RuntimeError(f"baseline metadata is missing the dataset {metadata_key}")
        if recorded_value != data[data_key]:
            raise RuntimeError(f"dataset {metadata_key} does not match baseline metadata")

    recorded_fingerprints = recorded_dataset.get("split_fingerprints")
    if not isinstance(recorded_fingerprints, dict):
        raise RuntimeError("baseline metadata is missing dataset split fingerprints")
    for split_name in ("train", "validation", "test"):
        fingerprint = recorded_fingerprints.get(split_name)
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise RuntimeError(f"baseline metadata is missing the fingerprint for {split_name}")
        if data["fingerprints"].get(split_name) != fingerprint:
            raise RuntimeError(
                f"dataset fingerprint for {split_name} does not match baseline metadata"
            )

    return actual_sha256


def git_commit_hash():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def relative_artifact_path(path):
    return str(path.relative_to(_PROJECT_ROOT))


def export_split(pipeline, data, split_name):
    if split_name not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")

    frame = data["splits"][split_name]
    probs = pipeline.predict_proba(frame["text"])
    preds = build_split_predictions(pipeline, frame, split_name, data["metadata"], probs=probs)
    clf = pipeline.named_steps["classifier"]

    prefix = "val" if split_name == "validation" else "test"
    csv_path = _RESULTS_DIR / f"baseline_{prefix}_predictions.csv"
    npz_path = _RESULTS_DIR / f"baseline_{prefix}_outputs.npz"
    preds.to_csv(csv_path, index=False)
    np.savez_compressed(
        npz_path,
        sample_ids=preds["sample_id"].to_numpy(dtype=np.int64),
        class_ids=clf.classes_,
        probabilities=probs,
    )


def load_export_metadata():
    path = _RESULTS_DIR / "baseline_metadata.json"
    if path.exists():
        with path.open(encoding="utf-8") as metadata_file:
            return json.load(metadata_file)
    return {}


def save_metadata(metadata):
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _RESULTS_DIR / "baseline_metadata.json"
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, indent=2)
        output_file.write("\n")


def save_results(pipeline, data, config, training_time_seconds):
    # save model and experiment results
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    val_known = get_known_split(data, "validation")
    metrics = {"validation": evaluate_classifier(pipeline, val_known)}
    metrics_path = _RESULTS_DIR / "baseline_metrics.json"
    metadata = load_export_metadata()
    previous_sha256 = metadata.get("checkpoint_sha256")

    joblib.dump(pipeline, _MODEL_PATH)
    sha256 = checkpoint_sha256()

    previous_dataset = metadata.get("dataset")
    previous_fingerprints = (
        previous_dataset.get("split_fingerprints") if isinstance(previous_dataset, dict) else None
    )
    test_fingerprint = data["fingerprints"].get("test")
    # The checkpoint can stay identical even when the held-out split changes.
    same_test_snapshot = (
        previous_sha256 == sha256
        and isinstance(previous_fingerprints, dict)
        and previous_dataset.get("name") == data["dataset_name"]
        and previous_dataset.get("config") == data["dataset_config"]
        and isinstance(test_fingerprint, str)
        and bool(test_fingerprint.strip())
        and previous_fingerprints.get("test") == test_fingerprint
    )

    if metrics_path.exists():
        with metrics_path.open(encoding="utf-8") as metrics_file:
            existing = json.load(metrics_file)
        if (
            same_test_snapshot
            and existing.get("test", {}).get("checkpoint_sha256") == sha256
        ):
            metrics["test"] = existing["test"]
            for key in ("evaluation_date", "test_evaluation_note"):
                if key in existing:
                    metrics[key] = existing[key]

    with metrics_path.open("w", encoding="utf-8") as output_file:
        json.dump(metrics, output_file, indent=2)
        output_file.write("\n")

    export_split(pipeline, data, "validation")

    clf = pipeline.named_steps["classifier"]
    exports = metadata.get("exports", {})
    if not same_test_snapshot:
        exports = {}
        metadata.pop("known_test_evaluation", None)
    else:
        exports = {
            split_name: export
            for split_name, export in exports.items()
            if export.get("checkpoint_sha256") == sha256
        }
    exports["validation"] = {
        "csv": relative_artifact_path(_RESULTS_DIR / "baseline_val_predictions.csv"),
        "npz": relative_artifact_path(_RESULTS_DIR / "baseline_val_outputs.npz"),
        "n_rows": len(data["splits"]["validation"]),
        "checkpoint_sha256": sha256,
    }
    metadata.update(
        {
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
            "checkpoint_sha256": sha256,
            "git_commit": git_commit_hash(),
            "versions": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
            },
            "training_time_seconds": training_time_seconds,
            "n_train_samples": len(get_known_split(data, "train")),
            "model_path": relative_artifact_path(_MODEL_PATH),
            "validation_predictions_path": relative_artifact_path(
                _RESULTS_DIR / "baseline_val_predictions.csv"
            ),
            "validation_outputs_path": relative_artifact_path(
                _RESULTS_DIR / "baseline_val_outputs.npz"
            ),
            "test_predictions_path": relative_artifact_path(
                _RESULTS_DIR / "baseline_test_predictions.csv"
            ),
            "test_outputs_path": relative_artifact_path(
                _RESULTS_DIR / "baseline_test_outputs.npz"
            ),
            "exports": exports,
        }
    )
    save_metadata(metadata)


def main():
    parser = argparse.ArgumentParser(description="Train or export the baseline model")
    parser.add_argument("--mode", choices=("train", "export", "eval-test"), default="train")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--confirm-test-frozen", action="store_true")
    args = parser.parse_args()
    if args.mode == "export" and args.split == "test" and not args.confirm_test_frozen:
        parser.error(
            "test export requires --confirm-test-frozen after M3 freezes validation OOD thresholds"
        )

    config = load_config()
    data = load_clinc150()

    if args.mode in ("export", "eval-test"):
        metadata = load_export_metadata()
        actual_sha256 = verify_checkpoint_and_dataset(metadata, data)
        pipeline = joblib.load(_MODEL_PATH)
        if args.mode == "eval-test":
            test_known = get_known_split(data, "test")
            metrics = evaluate_classifier(pipeline, test_known)
            metrics["checkpoint_sha256"] = actual_sha256
            metrics_path = _RESULTS_DIR / "baseline_metrics.json"
            if metrics_path.exists():
                with metrics_path.open(encoding="utf-8") as metrics_file:
                    all_metrics = json.load(metrics_file)
            else:
                all_metrics = {}
            all_metrics["test"] = metrics
            all_metrics["evaluation_date"] = time.strftime("%Y-%m-%d")
            all_metrics[
                "test_evaluation_note"
            ] = "Known-only test metrics; evaluated separately, not used to tune the model."
            with metrics_path.open("w", encoding="utf-8") as output_file:
                json.dump(all_metrics, output_file, indent=2)
                output_file.write("\n")

            metadata["known_test_evaluation"] = {
                **metrics,
                "evaluation_date": all_metrics["evaluation_date"],
                "evaluation_git_commit": git_commit_hash(),
            }
            save_metadata(metadata)
            print(
                f"Test known: n={metrics['n_samples']}, "
                f"accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}"
            )
            return

        metadata["class_order"] = pipeline.named_steps["classifier"].classes_.tolist()

        export_split(pipeline, data, args.split)
        prefix = "val" if args.split == "validation" else "test"
        row_count = len(data["splits"][args.split])
        metadata.setdefault("exports", {})[args.split] = {
            "csv": relative_artifact_path(_RESULTS_DIR / f"baseline_{prefix}_predictions.csv"),
            "npz": relative_artifact_path(_RESULTS_DIR / f"baseline_{prefix}_outputs.npz"),
            "n_rows": row_count,
            "checkpoint_sha256": actual_sha256,
            "export_git_commit": git_commit_hash(),
        }
        save_metadata(metadata)
        print(
            f"Exported {args.split}: n={row_count}, "
            f"checkpoint_sha256={actual_sha256}"
        )
        return

    pipeline, train_time = train_baseline(data, config)
    save_results(pipeline, data, config, train_time)

    metrics_path = _RESULTS_DIR / "baseline_metrics.json"
    with metrics_path.open(encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    print(f"Model saved to {_MODEL_PATH.relative_to(_PROJECT_ROOT)}")
    for split_name in ("validation",):
        scores = metrics[split_name]
        print(
            f"{split_name.title()} known: n={scores['n_samples']}, "
            f"accuracy={scores['accuracy']:.4f}, macro_f1={scores['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
