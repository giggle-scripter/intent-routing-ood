"""Định tuyến truy vấn bằng classifier và ngưỡng OOD đã chốt."""

import argparse
import hashlib
import json
import math
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning

from src.evaluate_ood import apply_threshold, compute_ood_scores
from src.ood_artifacts import read_json_object

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _intent_names(mapping: dict, class_ids: list[int], oos_id: int) -> dict[int, str]:
    if mapping.get("class_ids") != class_ids or mapping.get("oos_label_id") != oos_id:
        raise ValueError("Label mapping does not match the frozen config")
    names = mapping.get("label_id_to_name")
    if not isinstance(names, dict):
        raise ValueError("Label mapping is missing intent names")
    selected = {label: names.get(label, names.get(str(label))) for label in class_ids}
    if any(not isinstance(name, str) or not name.strip() or name == "oos"
           for name in selected.values()):
        raise ValueError("Label mapping is missing a valid name for a known intent")
    return selected


def load_router(model_name: str, project_dir: Path = _PROJECT_ROOT) -> Callable[[str], dict]:
    """Xác minh artifact một lần rồi dùng lại model cho từng truy vấn."""
    if model_name not in ("baseline", "distilbert"):
        raise ValueError(f"Unsupported model: {model_name}")
    baseline = model_name == "baseline"
    method = "msp" if baseline else "entropy"
    artifacts = project_dir / "artifacts"
    model_dir = artifacts / "models" / "distilbert"
    checkpoint = (
        artifacts / "models" / "baseline.joblib" if baseline else model_dir / "model.safetensors"
    )
    config = read_json_object(artifacts / "results" / f"{model_name}_ood_config.json")
    class_ids = config.get("class_ids")
    oos_id = config.get("oos_label_id")
    try:
        selection = config["selection"]
        detector = config["detectors"][method]
        threshold = detector["threshold"]
        calibration = detector["calibration"]
        valid_detector = (
            config.get("model") == model_name
            and config.get("schema_version") == 1
            and config.get("best_validation_method") == method
            and selection["split"] == "validation"
            and selection["score_direction"] == "higher_is_ood"
            and selection["reject_rule"] == ">="
            and detector["scoring_method"] == method
            and calibration == {"method": "none", "temperature": None}
            and type(threshold) in (int, float)
            and 0 <= threshold <= math.nextafter(1.0, math.inf)
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid frozen {model_name} config") from error
    if not valid_detector:
        raise ValueError(f"Invalid frozen {model_name} detector: expected uncalibrated {method}")
    if (
        not isinstance(class_ids, list)
        or len(class_ids) < 2
        or any(type(label) is not int for label in class_ids)
        or len(set(class_ids)) != len(class_ids)
        or type(oos_id) is not int
        or oos_id in class_ids
    ):
        raise ValueError("Invalid class IDs in the frozen config")

    mapping_path = model_dir / "label_mapping.json"
    required = [checkpoint, mapping_path]
    if not baseline:
        required.extend(model_dir / name for name in (
            "config.json", "tokenizer.json", "tokenizer_config.json"
        ))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing inference artifact: {path}")
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != config.get("checkpoint_sha256"):
        raise ValueError(f"Checkpoint SHA-256 does not match the frozen config: {checkpoint}")

    if baseline:
        names = _intent_names(read_json_object(mapping_path), class_ids, oos_id)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                pipeline = joblib.load(checkpoint)
        except InconsistentVersionWarning as error:
            raise ValueError(
                f"Load the baseline with scikit-learn {error.original_sklearn_version}"
            ) from error
        if list(pipeline.named_steps["classifier"].classes_) != class_ids:
            raise ValueError("Baseline class order does not match the frozen config")

        def predict(text):
            probabilities = pipeline.predict_proba([text])
            column = int(probabilities[0].argmax())
            return probabilities, names[class_ids[column]], probabilities[0, column]
    else:
        try:
            from src.train_transformer import load_transformer, predict_transformer
        except ImportError as error:
            raise ValueError(
                "DistilBERT requires the dependencies in requirements-deep.txt"
            ) from error

        model, tokenizer, mapping = load_transformer(model_dir)
        names = _intent_names(mapping, class_ids, oos_id)
        if model.config.id2label != dict(enumerate(names[label] for label in class_ids)):
            raise ValueError("DistilBERT class order does not match the frozen config")

        def predict(text):
            result = predict_transformer([text], model, tokenizer, mapping)
            top_intent = result["predicted_label_name"][0]
            if names.get(int(result["predicted_label"][0])) != top_intent:
                raise ValueError("DistilBERT prediction does not match the intent mapping")
            return result["probabilities"], top_intent, result["confidence"][0]

    def route(text: str) -> dict:
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty")
        probabilities, top_intent, confidence = predict(text)
        scores = compute_ood_scores(probabilities, method)
        rejected = bool(apply_threshold(scores, threshold)[0])
        return {
            "intent": "oos" if rejected else top_intent,
            "top_intent": top_intent,
            "confidence": float(confidence),
            "ood_score": float(scores[0]),
            "threshold": threshold,
            "is_ood": rejected,
        }

    return route


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Route a query to a known intent or OOD.")
    parser.add_argument("--model", choices=("baseline", "distilbert"), default="distilbert")
    parser.add_argument("--text", help="Input query. Omit for interactive mode.")
    args = parser.parse_args(argv)
    if args.text is not None and not args.text.strip():
        parser.error("Input text must not be empty")

    try:
        route = load_router(args.model)
        if args.text is not None:
            print(json.dumps(route(args.text)))
            return

        if sys.stdin.isatty():
            print("Enter a query. Press Ctrl+C or send EOF to exit.", file=sys.stderr)
        while True:
            try:
                print(json.dumps(route(input())))
            except ValueError as error:
                print(f"Error: {error}", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        return
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
