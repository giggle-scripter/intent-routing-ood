"""Kiểm tra CSV, NPZ và danh tính checkpoint trước khi đánh giá OOD."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from src.calibration import apply_temperature
from src.data import PreparedDataset

PREDICTION_COLUMNS = (
    "split", "sample_id", "text", "true_label", "true_label_name", "is_ood",
    "predicted_label", "predicted_label_name", "confidence",
)
_CLINC_COUNTS = {"validation": (3100, 100), "test": (5500, 1000)}
_BOOLEAN_VALUES = {"true": True, "false": False, "1": True, "0": False}


@dataclass(frozen=True)
class PredictionArtifacts:
    model: str
    split: str
    frame: pd.DataFrame
    sample_ids: NDArray[np.int64]
    class_ids: NDArray[np.int64]
    probabilities: NDArray[np.float64]
    logits: NDArray[np.float64] | None
    oos_label_id: int
    checkpoint_sha256: str
    dataset: dict[str, Any]


def read_json_object(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def validate_probabilities(values: ArrayLike) -> NDArray[np.float64]:
    """Kiểm tra ma trận xác suất và dùng float64 cho các phép tính OOD."""
    array = np.asarray(values)
    if (
        array.ndim != 2 or array.shape[0] == 0 or array.shape[1] < 2
        or array.dtype.kind != "f"
    ):
        raise ValueError("probabilities must be a floating-point (N, K) matrix with N > 0, K >= 2")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all() or (array < 0).any() or (array > 1).any():
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not np.allclose(array.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError("probability rows must sum to 1")
    return array


def _integer_ids(values: ArrayLike, name: str) -> NDArray[np.int64]:
    ids = np.asarray(values)
    if (
        ids.ndim != 1 or ids.dtype.kind not in "iu"
        or (ids < 0).any() or (ids > np.iinfo(np.int64).max).any()
    ):
        raise ValueError(f"{name} must be a one-dimensional array of non-negative integer IDs")
    return ids.astype(np.int64, copy=False)


def _read_prediction_csv(path: str | Path) -> pd.DataFrame:
    string_fields = ("split", "text", "true_label_name", "predicted_label_name", "is_ood")
    frame = pd.read_csv(
        path,
        encoding="utf-8",
        keep_default_na=False,
        dtype={field: "string" for field in string_fields},
    )
    if tuple(frame.columns) != PREDICTION_COLUMNS:
        raise ValueError("prediction CSV columns must match the shared schema in order")
    parsed = frame["is_ood"].str.strip().str.lower().map(_BOOLEAN_VALUES)
    if parsed.isna().any():
        raise ValueError("CSV is_ood must contain true, false, 1, or 0")
    frame["is_ood"] = parsed.astype(bool)
    return frame


def _read_identity(
    metadata: dict[str, Any], model: str
) -> tuple[dict[str, Any], str, NDArray[np.int64]]:
    if model == "baseline":
        dataset = metadata.get("dataset")
        checkpoint = metadata.get("checkpoint_sha256")
        class_ids = metadata.get("class_order")
    elif model == "distilbert":
        dataset = {
            "name": metadata.get("dataset_name"),
            "config": metadata.get("dataset_config"),
            "split_fingerprints": metadata.get("dataset_fingerprints"),
        }
        checkpoint = metadata.get("weights_sha256")
        class_ids = metadata.get("class_ids")
    else:
        raise ValueError(f"Unsupported model artifact format: {model}")

    if not isinstance(checkpoint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", checkpoint):
        raise ValueError("metadata must contain a valid SHA-256 for the classifier checkpoint")
    if not isinstance(dataset, dict) or any(
        not isinstance(dataset.get(key), str) or not dataset[key].strip()
        for key in ("name", "config")
    ):
        raise ValueError("metadata must identify the dataset name and configuration")
    fingerprints = dataset.get("split_fingerprints")
    if not isinstance(fingerprints, dict) or any(
        value is not None and (not isinstance(value, str) or not value.strip())
        for value in fingerprints.values()
    ):
        raise ValueError("metadata must include a dataset split fingerprints mapping")
    identity = {
        "name": dataset["name"],
        "config": dataset["config"],
        "split_fingerprints": fingerprints,
    }
    return identity, checkpoint.lower(), _integer_ids(class_ids, "metadata class IDs")


def _verify_export_record(
    metadata: dict[str, Any],
    artifacts: PredictionArtifacts,
    csv_path: str | Path,
    npz_path: str | Path,
    official: bool,
) -> None:
    """Đối chiếu bản ghi export theo split với các artifact đầu vào.

    Baseline chính thức bắt buộc có bản ghi này. Với DistilBERT, kiểm tra nếu bản ghi có sẵn.
    """
    exports = metadata.get("exports")
    if exports is None and not (official and artifacts.model == "baseline"):
        return
    export = exports.get(artifacts.split) if isinstance(exports, dict) else None
    if not isinstance(export, dict):
        raise ValueError(f"metadata is missing the export record for {artifacts.split}")
    if (
        export.get("checkpoint_sha256") != artifacts.checkpoint_sha256
        or export.get("n_rows") != len(artifacts.frame)
    ):
        raise ValueError("export record does not match the checkpoint SHA-256 or row count")
    for key, path in (("csv", csv_path), ("npz", npz_path)):
        recorded_path = export.get(key)
        if (
            not isinstance(recorded_path, str)
            or Path(recorded_path.replace("\\", "/")).name != Path(path).name
        ):
            raise ValueError(f"export record does not match the supplied {key.upper()} filename")
    if "split_fingerprint" in export and export["split_fingerprint"] != (
        artifacts.dataset["split_fingerprints"].get(artifacts.split)
    ):
        raise ValueError("export split fingerprint does not match the dataset metadata")


def validate_predictions(artifacts: PredictionArtifacts) -> None:
    """Kiểm tra CSV và NPZ, dùng được cả với fixture nhỏ."""
    frame, probs, class_ids = artifacts.frame, artifacts.probabilities, artifacts.class_ids
    if probs.shape != (len(frame), len(class_ids)):
        raise ValueError("probability shape must match CSV rows and class_ids columns")
    if np.unique(class_ids).size != class_ids.size or artifacts.oos_label_id in class_ids:
        raise ValueError("class_ids must be unique and exclude OOS")
    csv_ids = _integer_ids(frame["sample_id"], "CSV sample_id")
    if not np.array_equal(csv_ids, artifacts.sample_ids) or not np.array_equal(
        csv_ids, np.arange(len(frame))
    ):
        raise ValueError("CSV and NPZ sample IDs must align in original zero-based row order")
    if not frame["split"].eq(artifacts.split).all():
        raise ValueError("CSV split does not match the requested split")
    if any(frame[field].str.strip().eq("").any() for field in (
        "text", "true_label_name", "predicted_label_name"
    )):
        raise ValueError("CSV utterances and label names must be non-empty")

    true = _integer_ids(frame["true_label"], "CSV true_label")
    pred = _integer_ids(frame["predicted_label"], "CSV predicted_label")
    ood = true == artifacts.oos_label_id
    if not np.array_equal(frame["is_ood"], ood) or not np.isin(true[~ood], class_ids).all():
        raise ValueError("CSV ground-truth label IDs and OOS flags are inconsistent")
    if not np.array_equal(pred, class_ids[probs.argmax(axis=1)]):
        raise ValueError("CSV predicted labels do not match argmax in NPZ class order")
    confidence = frame["confidence"].to_numpy()
    if (
        confidence.dtype.kind not in "iuf" or not np.isfinite(confidence).all()
        or (confidence < 0).any() or (confidence > 1).any()
        or not np.allclose(confidence, probs.max(axis=1), rtol=0, atol=1e-6)
    ):
        raise ValueError("CSV confidence does not match maximum NPZ probability")
    label_names = pd.concat([
        frame[["true_label", "true_label_name"]].set_axis(["id", "name"], axis=1),
        frame[["predicted_label", "predicted_label_name"]].set_axis(["id", "name"], axis=1),
    ]).drop_duplicates()
    if label_names["id"].duplicated().any() or label_names["name"].duplicated().any():
        raise ValueError("CSV label IDs and names do not form a consistent mapping")

    if artifacts.logits is not None:
        if artifacts.logits.shape != probs.shape or not np.allclose(
            apply_temperature(artifacts.logits, 1.0), probs, rtol=1e-5, atol=1e-7
        ):
            raise ValueError("raw logits shape and softmax must match exported probabilities")


def validate_clinc150_predictions(
    artifacts: PredictionArtifacts, data: PreparedDataset, checkpoint_path: str | Path
) -> None:
    """Đối chiếu cả split, fingerprint và hash checkpoint của lượt chạy chính thức."""
    expected_identity = {
        "name": data["dataset_name"],
        "config": data["dataset_config"],
        "split_fingerprints": data["fingerprints"],
    }
    if (data["dataset_name"], data["dataset_config"]) != ("clinc/clinc_oos", "plus"):
        raise ValueError("Official OOD runs require the shared CLINC150 plus dataset")
    if artifacts.dataset != expected_identity or any(
        not data["fingerprints"].get(split) for split in ("train", "validation", "test")
    ):
        raise ValueError("Dataset identity or split fingerprints differ; verify the export")
    expected_rows, expected_ood = _CLINC_COUNTS[artifacts.split]
    frame, original = artifacts.frame, data["splits"][artifacts.split]
    metadata = data["metadata"]
    if len(frame) != expected_rows or int(frame["is_ood"].sum()) != expected_ood:
        raise ValueError(f"{artifacts.split}: unexpected CLINC150 sample or OOS count")
    if len(artifacts.class_ids) != 150 or set(artifacts.class_ids) != set(
        metadata["known_intent_label_ids"]
    ):
        raise ValueError("class_ids must contain all 150 original known CLINC150 label IDs")
    for column, source in (
        ("text", "text"), ("true_label", "label"), ("true_label_name", "label_name"),
        ("is_ood", "is_ood"),
    ):
        if not np.array_equal(frame[column].to_numpy(), original[source].to_numpy()):
            raise ValueError(f"CSV {column} does not match original CLINC150 split order/content")
    names = frame["predicted_label"].map(metadata["label_id_to_name"])
    if not np.array_equal(names.to_numpy(), frame["predicted_label_name"].to_numpy()):
        raise ValueError("CSV predicted label names do not match shared CLINC150 metadata")
    with Path(checkpoint_path).open("rb") as handle:
        actual_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual_sha256 != artifacts.checkpoint_sha256:
        raise ValueError("Local checkpoint SHA-256 does not match the prediction metadata")


def load_predictions(
    csv_path: str | Path,
    npz_path: str | Path,
    metadata_path: str | Path,
    *,
    model: str,
    split: str,
    oos_label_id: int | None = None,
    official_data: PreparedDataset | None = None,
    checkpoint_path: str | Path | None = None,
) -> PredictionArtifacts:
    """Truyền dataset và checkpoint để đối chiếu đầy đủ trong lượt chạy chính thức."""
    if split not in _CLINC_COUNTS:
        raise ValueError("split must be validation or test")
    if official_data is not None:
        if checkpoint_path is None:
            raise ValueError("Official validation requires the local checkpoint file")
        actual_oos_id = official_data["metadata"]["oos_label_id"]
        if oos_label_id is not None and oos_label_id != actual_oos_id:
            raise ValueError("Supplied OOS label ID differs from the shared dataset")
        oos_label_id = actual_oos_id
    if oos_label_id is None:
        raise ValueError("Supply the OOS label ID from dataset metadata")

    metadata = read_json_object(metadata_path)
    dataset, checkpoint, expected_class_ids = _read_identity(metadata, model)
    if metadata.get("oos_label_id", oos_label_id) != oos_label_id:
        raise ValueError("Model and dataset OOS label IDs differ")
    frame = _read_prediction_csv(csv_path)
    archive = np.load(npz_path, allow_pickle=False)
    if not hasattr(archive, "files"):
        raise ValueError("Prediction arrays must be supplied as an NPZ archive")
    with archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("NPZ array names must be unique")
        missing = {"sample_ids", "class_ids", "probabilities"}.difference(archive.files)
        if missing:
            raise ValueError(f"NPZ missing arrays: {', '.join(sorted(missing))}")
        sample_ids = _integer_ids(archive["sample_ids"], "NPZ sample_ids")
        class_ids = _integer_ids(archive["class_ids"], "NPZ class_ids")
        probs = validate_probabilities(archive["probabilities"])
        logits = archive["logits"] if "logits" in archive.files else None
    if not np.array_equal(class_ids, expected_class_ids):
        raise ValueError("NPZ class_ids do not match the metadata column order")
    if model == "distilbert" and logits is None:
        raise ValueError("DistilBERT prediction NPZ is missing raw logits")
    artifacts = PredictionArtifacts(
        model=model, split=split, frame=frame, sample_ids=sample_ids, class_ids=class_ids,
        probabilities=probs, logits=logits, oos_label_id=oos_label_id,
        checkpoint_sha256=checkpoint, dataset=dataset,
    )
    validate_predictions(artifacts)
    _verify_export_record(metadata, artifacts, csv_path, npz_path, official_data is not None)
    if official_data is not None and checkpoint_path is not None:
        validate_clinc150_predictions(artifacts, official_data, checkpoint_path)
    return artifacts
