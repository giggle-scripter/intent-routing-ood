"""Load and validate CLINC150 for intent classification and OOD detection."""

from itertools import combinations
from pathlib import Path
from typing import TypedDict

import pandas as pd
import yaml
from datasets import ClassLabel, Dataset, DatasetDict, Value
from datasets import load_dataset as hf_load_dataset

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "baseline.yaml"
_SPLIT_NAMES = ("train", "validation", "test")
_OOS_LABEL_NAME = "oos"
_CLINC150_KNOWN_INTENTS = 150


class LabelMetadata(TypedDict):
    label_id_to_name: dict[int, str]
    label_name_to_id: dict[str, int]
    oos_label_id: int
    known_intent_names: list[str]
    known_intent_label_ids: list[int]
    num_known_intents: int
    known_label_id_to_classifier_id: dict[int, int]
    classifier_id_to_label_id: dict[int, int]


class PreparedDataset(TypedDict):
    dataset_name: str
    dataset_config: str
    splits: dict[str, pd.DataFrame]
    metadata: LabelMetadata
    fingerprints: dict[str, str | None]


class DatasetSummary(TypedDict):
    dataset_name: str
    dataset_config: str
    num_known_intents: int
    oos_label_id: int
    oos_label_name: str
    splits: dict[str, dict[str, int]]
    totals: dict[str, int]
    overlapping_utterances: dict[str, int]


def _read_dataset_config(config_path: str | Path) -> tuple[str, str]:
    with Path(config_path).open(encoding="utf-8") as config_file:
        content = yaml.safe_load(config_file)

    settings = content.get("dataset") if isinstance(content, dict) else None
    if not isinstance(settings, dict):
        raise ValueError(f"{config_path}: expected a 'dataset' mapping")

    dataset_name = settings.get("name")
    dataset_config = settings.get("config")
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError(f"{config_path}: 'dataset.name' must be a non-empty string")
    if not isinstance(dataset_config, str) or not dataset_config.strip():
        raise ValueError(f"{config_path}: 'dataset.config' must be a non-empty string")
    return dataset_name, dataset_config


def _validate_features(split: Dataset, split_name: str) -> list[str]:
    missing_columns = sorted({"text", "intent"}.difference(split.column_names))
    if missing_columns:
        raise ValueError(f"{split_name}: missing required columns: {', '.join(missing_columns)}")

    text_feature = split.features.get("text")
    if not isinstance(text_feature, Value) or text_feature.dtype not in ("string", "large_string"):
        raise ValueError(f"{split_name}: 'text' feature must be a string")

    intent_feature = split.features.get("intent")
    if not isinstance(intent_feature, ClassLabel):
        raise ValueError(f"{split_name}: 'intent' feature must provide ClassLabel metadata")
    names = intent_feature.names
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"{split_name}: invalid or missing label names in 'intent' metadata")
    if len(names) != len(set(names)):
        raise ValueError(f"{split_name}: duplicate label names in 'intent' metadata")
    return names


def _build_label_metadata(names: list[str]) -> LabelMetadata:
    id_to_name = dict(enumerate(names))
    name_to_id = {name: label_id for label_id, name in id_to_name.items()}
    if _OOS_LABEL_NAME not in name_to_id:
        raise ValueError(f"Label metadata is missing the '{_OOS_LABEL_NAME}' label")

    oos_id = name_to_id[_OOS_LABEL_NAME]
    known_ids = [label_id for label_id in id_to_name if label_id != oos_id]
    classifier_id_to_label_id = dict(enumerate(known_ids))
    return {
        "label_id_to_name": id_to_name,
        "label_name_to_id": name_to_id,
        "oos_label_id": oos_id,
        "known_intent_names": [id_to_name[label_id] for label_id in known_ids],
        "known_intent_label_ids": known_ids,
        "num_known_intents": len(known_ids),
        "known_label_id_to_classifier_id": {
            label_id: classifier_id
            for classifier_id, label_id in classifier_id_to_label_id.items()
        },
        "classifier_id_to_label_id": classifier_id_to_label_id,
    }


def _text_counts(texts: pd.Series) -> tuple[int, int]:
    return int(texts.isna().sum()), int(texts.str.strip().eq("").sum())


def _validate_prepared_split(
    frame: pd.DataFrame, split_name: str, metadata: LabelMetadata
) -> None:
    missing_text, empty_text = _text_counts(frame["text"])
    if missing_text or empty_text:
        raise ValueError(
            f"{split_name}: found {missing_text} missing and {empty_text} empty text values"
        )

    labels = frame["label"]
    if labels.isna().any() or not pd.api.types.is_integer_dtype(labels.dtype):
        raise ValueError(f"{split_name}: label IDs must be non-missing integers")
    id_to_name = metadata["label_id_to_name"]
    invalid = labels.loc[~labels.isin(id_to_name)]
    if not invalid.empty:
        raise ValueError(f"{split_name}: invalid label IDs: {invalid.unique()[:5].tolist()}")
    if not frame["label_name"].equals(labels.map(id_to_name).astype("string")):
        raise ValueError(f"{split_name}: label names do not match the original label IDs")
    if not frame["is_ood"].equals(labels.eq(metadata["oos_label_id"])):
        raise ValueError(f"{split_name}: OOD flags do not match the OOS label ID")


def _prepare_splits(dataset: DatasetDict) -> tuple[dict[str, pd.DataFrame], LabelMetadata]:
    if not isinstance(dataset, DatasetDict):
        raise ValueError("Expected a Hugging Face DatasetDict with train, validation, and test")
    missing_splits = [name for name in _SPLIT_NAMES if name not in dataset]
    if missing_splits:
        raise ValueError(f"Missing required splits: {', '.join(missing_splits)}")

    label_names = _validate_features(dataset["train"], "train")
    metadata = _build_label_metadata(label_names)
    splits = {}
    for name in _SPLIT_NAMES:
        split = dataset[name]
        if name != "train" and _validate_features(split, name) != label_names:
            raise ValueError(f"{name}: label definitions differ from train")

        frame = split.select_columns(["text", "intent"]).to_pandas()
        frame = frame.rename(columns={"intent": "label"})
        frame["text"] = frame["text"].astype("string")
        frame["label_name"] = frame["label"].map(metadata["label_id_to_name"]).astype("string")
        frame["is_ood"] = frame["label"].eq(metadata["oos_label_id"])
        _validate_prepared_split(frame, name, metadata)
        splits[name] = frame
    return splits, metadata


def load_clinc150(
    config_path: str | Path = _DEFAULT_CONFIG_PATH,
    *,
    cache_dir: str | Path | None = None,
) -> PreparedDataset:
    """Read project YAML and load the original CLINC150 splits using the Hugging Face cache."""
    dataset_name, dataset_config = _read_dataset_config(config_path)
    original = hf_load_dataset(dataset_name, dataset_config, cache_dir=cache_dir, token=False)
    splits, metadata = _prepare_splits(original)
    num_known_intents = metadata["num_known_intents"]
    if num_known_intents != _CLINC150_KNOWN_INTENTS:
        raise ValueError(
            f"{dataset_name} ({dataset_config}): expected {_CLINC150_KNOWN_INTENTS} known intent "
            f"classes, found {num_known_intents}"
        )

    return {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "splits": splits,
        "metadata": metadata,
        "fingerprints": {name: getattr(original[name], "_fingerprint", None) for name in splits},
    }


def _get_split(data: PreparedDataset, split_name: str) -> pd.DataFrame:
    if split_name not in data["splits"]:
        available = ", ".join(data["splits"])
        raise ValueError(f"Unknown split {split_name!r}. Available splits: {available}")
    return data["splits"][split_name]


def get_known_split(data: PreparedDataset, split_name: str) -> pd.DataFrame:
    """Return an independent subset containing only known intents."""
    frame = _get_split(data, split_name)
    return frame.loc[~frame["is_ood"]].copy()


def get_ood_split(data: PreparedDataset, split_name: str) -> pd.DataFrame:
    """Return an independent subset containing only out-of-scope examples."""
    frame = _get_split(data, split_name)
    return frame.loc[frame["is_ood"]].copy()


def summarize_dataset(data: PreparedDataset) -> DatasetSummary:
    """Return JSON-serializable sample counts and exact-text overlap statistics."""
    split_stats = {}
    split_texts = {}
    for name, frame in data["splits"].items():
        texts = frame["text"]
        missing_text, empty_text = _text_counts(texts)
        ood_count = int(frame["is_ood"].sum())
        split_stats[name] = {
            "total": len(frame),
            "known": len(frame) - ood_count,
            "ood": ood_count,
            "unique_known_intents": int(frame.loc[~frame["is_ood"], "label"].nunique()),
            "missing_text": missing_text,
            "empty_text": empty_text,
            "duplicate_text_rows": int(texts.dropna().duplicated().sum()),
        }
        split_texts[name] = set(texts.dropna())

    totals = {
        field: sum(stats[field] for stats in split_stats.values())
        for field in ("total", "known", "ood", "missing_text", "empty_text")
    }
    metadata = data["metadata"]
    oos_id = metadata["oos_label_id"]
    return {
        "dataset_name": data["dataset_name"],
        "dataset_config": data["dataset_config"],
        "num_known_intents": metadata["num_known_intents"],
        "oos_label_id": oos_id,
        "oos_label_name": metadata["label_id_to_name"][oos_id],
        "splits": split_stats,
        "totals": totals,
        "overlapping_utterances": {
            f"{left}/{right}": len(split_texts[left] & split_texts[right])
            for left, right in combinations(split_texts, 2)
        },
    }


def main() -> None:
    """Load and validate the dataset, then print a short report."""
    data = load_clinc150()
    summary = summarize_dataset(data)
    print(f"Dataset: {summary['dataset_name']}")
    print(f"Configuration: {summary['dataset_config']}")
    print(f"Known intents: {summary['num_known_intents']}")
    print(f"OOS label: {summary['oos_label_name']}")
    print(f"OOS label ID: {summary['oos_label_id']}")

    print(f"\n{'Split':<14}{'Known':>8}{'OOS':>8}{'Total':>8}")
    print("-" * 38)
    rows = {**summary["splits"], "total": summary["totals"]}
    for name, counts in rows.items():
        print(f"{name.title():<14}{counts['known']:>8}{counts['ood']:>8}{counts['total']:>8}")

    print("\nRepeated text rows within each split:")
    for name, counts in summary["splits"].items():
        print(f"  {name}: {counts['duplicate_text_rows']}")
    print("Distinct utterances shared across splits:")
    for pair, count in summary["overlapping_utterances"].items():
        print(f"  {pair}: {count}")
    print("Source split fingerprints:")
    for name, fingerprint in data["fingerprints"].items():
        print(f"  {name}: {fingerprint or 'unavailable'}")

    for title, examples in (
        ("Known-intent training examples", get_known_split(data, "train")),
        ("OOS training examples", get_ood_split(data, "train")),
    ):
        print(f"\n{title}:")
        for example in examples.head(2).itertuples(index=False):
            print(f"  [{example.label_name}] {example.text!r}")
    print("\nDataset validation passed.")


if __name__ == "__main__":
    main()
