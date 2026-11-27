import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
from pandas.testing import assert_frame_equal

from src import data as loader

LABEL_NAMES = ["balance", "oos", "store_hours"]


def make_split(
    texts: list[str | None], labels: list[int | None], names: list[str]
) -> Dataset:
    features = Features({"text": Value("string"), "intent": ClassLabel(names=names)})
    return Dataset.from_dict({"text": texts, "intent": labels}, features=features)


@pytest.fixture
def source() -> DatasetDict:
    return DatasetDict(
        {
            "train": make_split(
                ["  Keep case!  ", "outside request", "train store"], [0, 1, 2], LABEL_NAMES
            ),
            "validation": make_split(["  Keep case!  ", "val out"], [0, 1], LABEL_NAMES),
            "test": make_split(
                ["test out", "test store", "test store", "outside request"],
                [1, 2, 2, 1],
                LABEL_NAMES,
            ),
        }
    )


@pytest.fixture
def prepared(source: DatasetDict) -> loader.PreparedDataset:
    splits, metadata = loader._prepare_splits(source)
    return {
        "dataset_name": "test/clinc_fixture",
        "dataset_config": "fixture",
        "splits": splits,
        "metadata": metadata,
        "fingerprints": {},
    }


def test_schema_and_original_rows(
    source: DatasetDict, prepared: loader.PreparedDataset
) -> None:
    assert list(prepared["splits"]) == ["train", "validation", "test"]
    for split_name, frame in prepared["splits"].items():
        assert list(frame.columns) == ["text", "label", "label_name", "is_ood"]
        assert isinstance(frame["text"].dtype, pd.StringDtype)
        assert isinstance(frame["label_name"].dtype, pd.StringDtype)
        assert pd.api.types.is_integer_dtype(frame["label"])
        assert pd.api.types.is_bool_dtype(frame["is_ood"])
        assert frame["text"].tolist() == list(source[split_name]["text"])
        assert frame["label"].tolist() == list(source[split_name]["intent"])
        assert frame["label_name"].tolist() == [LABEL_NAMES[label] for label in frame["label"]]


def test_label_metadata_and_classifier_mappings(prepared: loader.PreparedDataset) -> None:
    metadata = prepared["metadata"]
    assert metadata["oos_label_id"] == 1
    assert metadata["label_id_to_name"] == dict(enumerate(LABEL_NAMES))
    assert metadata["label_name_to_id"] == {"balance": 0, "oos": 1, "store_hours": 2}
    assert metadata["known_intent_label_ids"] == [0, 2]
    assert metadata["known_intent_names"] == ["balance", "store_hours"]
    assert metadata["num_known_intents"] == 2
    assert metadata["known_label_id_to_classifier_id"] == {0: 0, 2: 1}
    assert metadata["classifier_id_to_label_id"] == {0: 0, 1: 2}


@pytest.mark.parametrize("split_name", ["train", "validation", "test"])
def test_subsets_partition_split_and_are_independent(
    prepared: loader.PreparedDataset, split_name: str
) -> None:
    original = prepared["splits"][split_name]
    before = original.copy()
    known = loader.get_known_split(prepared, split_name)
    ood = loader.get_ood_split(prepared, split_name)

    assert not known["is_ood"].any()
    assert ood["is_ood"].all()
    assert 1 not in known["label"].tolist()
    assert set(ood["label"]) == {1}
    assert_frame_equal(pd.concat([known, ood]).sort_index(), before)

    known.loc[:, "text"] = "new known text"
    ood.loc[:, "text"] = "new OOS text"
    assert_frame_equal(original, before)


@pytest.mark.parametrize("get_split", [loader.get_known_split, loader.get_ood_split])
def test_invalid_split_name(
    prepared: loader.PreparedDataset,
    get_split: Callable[[loader.PreparedDataset, str], pd.DataFrame],
) -> None:
    with pytest.raises(ValueError, match="Unknown split 'dev'.*train, validation, test"):
        get_split(prepared, "dev")


def test_missing_split(source: DatasetDict) -> None:
    del source["validation"]
    with pytest.raises(ValueError, match="Missing required splits: validation"):
        loader._prepare_splits(source)


@pytest.mark.parametrize("column", ["text", "intent"])
def test_missing_required_column(source: DatasetDict, column: str) -> None:
    source["test"] = source["test"].remove_columns(column)
    with pytest.raises(ValueError, match=f"test: missing required columns: {column}"):
        loader._prepare_splits(source)


def test_non_string_text_feature(source: DatasetDict) -> None:
    source["train"] = source["train"].cast_column("text", Value("binary"))
    with pytest.raises(ValueError, match="train: 'text' feature must be a string"):
        loader._prepare_splits(source)


def test_missing_class_label_metadata(source: DatasetDict) -> None:
    source["train"] = source["train"].cast_column("intent", Value("int64"))
    with pytest.raises(ValueError, match="train: 'intent' feature must provide ClassLabel"):
        loader._prepare_splits(source)


def test_missing_oos_label(source: DatasetDict) -> None:
    source["train"] = make_split(["balance"], [0], ["balance", "other"])
    with pytest.raises(ValueError, match="missing the 'oos' label"):
        loader._prepare_splits(source)


def test_inconsistent_label_definitions(source: DatasetDict) -> None:
    source["validation"] = make_split(["val out"], [0], ["oos", "balance", "store_hours"])
    with pytest.raises(ValueError, match="validation: label definitions differ from train"):
        loader._prepare_splits(source)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "1 missing and 0 empty"),
        ("", "0 missing and 1 empty"),
        (" \t", "0 missing and 1 empty"),
    ],
)
def test_missing_or_empty_text(source: DatasetDict, text: str | None, message: str) -> None:
    source["validation"] = make_split([text], [0], LABEL_NAMES)
    with pytest.raises(ValueError, match=f"validation: found {message} text"):
        loader._prepare_splits(source)


@pytest.mark.parametrize(
    ("label", "message"),
    [(-1, "invalid label IDs"), (None, "label IDs must be non-missing integers")],
)
def test_invalid_label_id(source: DatasetDict, label: int | None, message: str) -> None:
    source["test"] = make_split(["example"], [label], LABEL_NAMES)
    with pytest.raises(ValueError, match=f"test: {message}"):
        loader._prepare_splits(source)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("label_name", "wrong name", "label names"), ("is_ood", True, "OOD flags")],
)
def test_inconsistent_prepared_columns(
    prepared: loader.PreparedDataset, column: str, value: str | bool, message: str
) -> None:
    frame = prepared["splits"]["train"]
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=f"train: {message} do not match"):
        loader._validate_prepared_split(frame, "train", prepared["metadata"])


def test_summary_is_dynamic_and_json_serializable(prepared: loader.PreparedDataset) -> None:
    summary = loader.summarize_dataset(prepared)
    assert json.loads(json.dumps(summary)) == summary
    assert summary["dataset_name"] == "test/clinc_fixture"
    assert summary["dataset_config"] == "fixture"
    assert summary["num_known_intents"] == 2
    assert summary["oos_label_id"] == 1
    assert summary["oos_label_name"] == "oos"
    assert summary["totals"] == {
        "total": 9, "known": 5, "ood": 4, "missing_text": 0, "empty_text": 0
    }
    expected = {"train": (2, 1, 2, 0), "validation": (1, 1, 1, 0), "test": (2, 2, 1, 1)}
    for name, counts in summary["splits"].items():
        assert counts["known"] + counts["ood"] == counts["total"]
        assert counts["total"] == len(prepared["splits"][name])
        assert counts["missing_text"] == counts["empty_text"] == 0
        keys = ("known", "ood", "unique_known_intents", "duplicate_text_rows")
        assert tuple(counts[key] for key in keys) == expected[name]
    assert summary["overlapping_utterances"] == {
        "train/validation": 1, "train/test": 1, "validation/test": 0
    }


@pytest.mark.parametrize("use_default_config", [True, False])
def test_load_path_and_benchmark_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_default_config: bool
) -> None:
    names = [f"intent_{index}" for index in range(150)]
    names.insert(2, "oos")
    original = DatasetDict(
        {
            name: make_split(["known", "ood", "another known"], [0, 2, 150], names)
            for name in ("train", "validation", "test")
        }
    )
    hf_load = Mock(return_value=original)
    monkeypatch.setattr(loader, "hf_load_dataset", hf_load)
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / "cache"
    if use_default_config:
        data = loader.load_clinc150(cache_dir=cache_dir)
        hf_load.assert_called_once_with("clinc/clinc_oos", "plus", cache_dir=cache_dir, token=False)
    else:
        config_path = tmp_path / "test.yaml"
        config_path.write_text("dataset:\n  name: test/override\n  config: override\n", "utf-8")
        data = loader.load_clinc150(config_path, cache_dir=cache_dir)
        hf_load.assert_called_once_with(
            "test/override", "override", cache_dir=cache_dir, token=False
        )

    metadata = data["metadata"]
    assert metadata["num_known_intents"] == 150
    assert metadata["oos_label_id"] == 2
    to_classifier = metadata["known_label_id_to_classifier_id"]
    from_classifier = metadata["classifier_id_to_label_id"]
    assert 2 not in to_classifier
    assert list(to_classifier.values()) == list(range(150))
    assert all(
        from_classifier[classifier_id] == label for label, classifier_id in to_classifier.items()
    )
    assert data["splits"]["train"]["label"].tolist() == [0, 2, 150]
    assert data["fingerprints"] == {name: split._fingerprint for name, split in original.items()}


def test_public_loader_rejects_wrong_intent_count(
    source: DatasetDict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loader, "hf_load_dataset", Mock(return_value=source))
    with pytest.raises(ValueError, match="expected 150 known intent classes, found 2"):
        loader.load_clinc150()
