"""Offline unit tests for the DistilBERT training, inference, and export pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

torch = pytest.importorskip("torch", reason="PyTorch is required for transformer tests")
transformers = pytest.importorskip(
    "transformers", reason="Transformers is required for transformer tests"
)

from transformers import (  # noqa: E402
    DataCollatorWithPadding,
    DistilBertConfig,
    DistilBertTokenizerFast,
)

from src import data as loader  # noqa: E402
from src import train_transformer as tt  # noqa: E402

# Deliberately non-alphabetical order with 'oos' in the middle (original ID 2)
# so classifier IDs 2 and 3 differ from original IDs 3 and 4.
SYNTHETIC_LABEL_NAMES = ["zebra_intent", "alpha_intent", "oos", "middle_intent", "beta_intent"]
VOCAB_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "check",
    "my",
    "balance",
    "book",
    "a",
    "flight",
    "store",
    "hours",
    "weather",
    "today",
    "outside",
    "query",
    "keep",
    "case",
    "extra",
    "long",
    "utterance",
    "tokens",
    "please",
    "now",
]


def _make_hf_split(texts: list[str], labels: list[int]) -> Dataset:
    features = Features(
        {"text": Value("string"), "intent": ClassLabel(names=SYNTHETIC_LABEL_NAMES)}
    )
    return Dataset.from_dict({"text": texts, "intent": labels}, features=features)


@pytest.fixture
def synthetic_data() -> loader.PreparedDataset:
    # Grouped by intent on purpose to verify smoke sampling is random, not head(N).
    train_texts = [
        "  Keep Case balance check  ",
        "check balance please",
        "check my balance now",
        "book a flight",
        "book flight today",
        "book flight now",
        "outside query one",
        "outside query two",
        "store hours today",
        "check store hours",
        "store hours please",
        "weather today",
        "check weather now",
        "weather please",
    ]
    train_labels = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4]

    val_texts = [
        "check my balance",
        "book a flight today",
        "outside query val",
        "store hours now",
        "weather today please",
        "outside query val two",
    ]
    val_labels = [0, 1, 2, 3, 4, 2]

    test_texts = [
        "balance check test",
        "outside query test",
        "weather now",
        "store hours",
        "book flight",
    ]
    test_labels = [0, 2, 4, 3, 1]

    source = DatasetDict(
        {
            "train": _make_hf_split(train_texts, train_labels),
            "validation": _make_hf_split(val_texts, val_labels),
            "test": _make_hf_split(test_texts, test_labels),
        }
    )
    splits, metadata = loader._prepare_splits(source)
    return {
        "dataset_name": "synthetic/clinc",
        "dataset_config": "unit",
        "splits": splits,
        "metadata": metadata,
        "fingerprints": {"train": "fp_train", "validation": "fp_val", "test": "fp_test"},
    }


@pytest.fixture
def local_tokenizer(tmp_path: Path) -> DistilBertTokenizerFast:
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(VOCAB_TOKENS) + "\n", encoding="utf-8")
    return DistilBertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)


@pytest.fixture
def tiny_model(synthetic_data: loader.PreparedDataset) -> transformers.PreTrainedModel:
    transformers.set_seed(42)
    label_maps = tt.build_label_maps(synthetic_data["metadata"])
    config = DistilBertConfig(
        vocab_size=len(VOCAB_TOKENS),
        max_position_embeddings=64,
        dim=32,
        n_layers=1,
        n_heads=2,
        hidden_dim=64,
        dropout=0.0,
        attention_dropout=0.0,
        seq_classif_dropout=0.0,
    )
    return tt.build_model(config, label_maps)


# --- Group A: Label mapping ---


def test_label_mapping_excludes_oos_and_preserves_order(
    synthetic_data: loader.PreparedDataset,
) -> None:
    label_maps = tt.build_label_maps(synthetic_data["metadata"])

    assert label_maps["oos_label_id"] == 2
    assert label_maps["num_labels"] == 4
    assert label_maps["class_ids"] == [0, 1, 3, 4]
    assert 2 not in label_maps["class_ids"]
    assert 2 not in label_maps["known_label_id_to_classifier_id"]
    assert 2 not in label_maps["classifier_id_to_label_id"].values()

    # Exact metadata order preserved (no alphabetical re-sorting).
    assert label_maps["id2label"] == {
        0: "zebra_intent",
        1: "alpha_intent",
        2: "middle_intent",
        3: "beta_intent",
    }
    assert label_maps["label2id"] == {
        "zebra_intent": 0,
        "alpha_intent": 1,
        "middle_intent": 2,
        "beta_intent": 3,
    }
    for orig_id, cls_id in label_maps["known_label_id_to_classifier_id"].items():
        assert label_maps["classifier_id_to_label_id"][cls_id] == orig_id


def test_label_mapping_rejects_oos_in_classifier_ids(
    synthetic_data: loader.PreparedDataset,
) -> None:
    bad_metadata = dict(synthetic_data["metadata"])
    bad_metadata["classifier_id_to_label_id"] = {0: 0, 1: 1, 2: 2, 3: 4}
    with pytest.raises(ValueError, match="OOS label ID 2 must not appear"):
        tt.build_label_maps(bad_metadata)  # type: ignore[arg-type]


# --- Group B: Data preparation and tokenization ---


def test_prepare_training_data_known_only_and_targets(
    synthetic_data: loader.PreparedDataset,
) -> None:
    prepared = tt.prepare_training_data(
        synthetic_data,
        random_seed=42,
        expected_num_labels=4,
        expected_train_rows=12,
        expected_val_rows=4,
    )
    train_frame = prepared["train_frame"]
    val_frame = prepared["val_frame"]
    train_targets = prepared["train_targets"]
    val_targets = prepared["val_targets"]

    assert len(train_frame) == 12
    assert len(val_frame) == 4
    assert not train_frame["is_ood"].any()
    assert not val_frame["is_ood"].any()
    assert 2 not in train_frame["label"].tolist()
    assert 2 not in val_frame["label"].tolist()

    # Text is unchanged (spaces and casing preserved).
    assert train_frame["text"].iloc[0] == "  Keep Case balance check  "

    assert train_targets.dtype == np.int64
    assert val_targets.dtype == np.int64
    assert train_targets.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert val_targets.tolist() == [0, 1, 2, 3]


def test_prepare_training_data_enforces_row_counts_outside_smoke(
    synthetic_data: loader.PreparedDataset,
) -> None:
    with pytest.raises(ValueError, match="expected 15000 known rows"):
        tt.prepare_training_data(synthetic_data, random_seed=42, expected_num_labels=4)


def test_prepare_training_data_smoke_random_sampling(
    synthetic_data: loader.PreparedDataset,
) -> None:
    prepared = tt.prepare_training_data(
        synthetic_data,
        random_seed=42,
        smoke_size=6,
        expected_num_labels=4,
    )
    assert len(prepared["train_frame"]) == 6
    assert len(prepared["val_frame"]) == 1
    assert not prepared["train_frame"]["is_ood"].any()
    # Seeded random sample should span more than just the first two grouped intents.
    assert prepared["train_frame"]["label"].nunique() >= 3


def test_tokenize_frame_schema_dynamic_padding_and_token_stats(
    synthetic_data: loader.PreparedDataset,
    local_tokenizer: DistilBertTokenizerFast,
) -> None:
    prepared = tt.prepare_training_data(
        synthetic_data,
        random_seed=42,
        expected_num_labels=4,
        expected_train_rows=12,
        expected_val_rows=4,
    )
    dataset = tt.tokenize_frame(
        prepared["train_frame"],
        local_tokenizer,
        max_length=5,
        truncation=True,
        targets=prepared["train_targets"],
    )
    assert len(dataset) == 12
    first = dataset[0]
    assert set(first.keys()) == {"input_ids", "attention_mask", "labels"}
    assert "token_type_ids" not in first
    assert all(len(dataset[i]["input_ids"]) <= 5 for i in range(len(dataset)))

    collator = DataCollatorWithPadding(tokenizer=local_tokenizer)
    batch = collator([dataset[0], dataset[3]])
    assert "token_type_ids" not in batch
    assert batch["input_ids"].shape[0] == 2
    assert batch["labels"].tolist() == [0, 1]

    long_texts = [
        "check balance",
        "extra long utterance tokens please check my balance now today",
    ]
    stats = tt.compute_token_length_stats(long_texts, local_tokenizer, max_length=6)
    assert stats["n_samples"] == 2
    assert stats["max"] > 6
    assert stats["n_truncated"] == 1
    assert stats["share_truncated"] == pytest.approx(0.5)


# --- Group C: Prediction processing from synthetic logits ---


def test_process_logits_maps_to_original_ids_and_valid_probabilities(
    synthetic_data: loader.PreparedDataset,
) -> None:
    label_maps = tt.build_label_maps(synthetic_data["metadata"])
    # Row 0 -> cls 0 (orig 0), Row 1 -> cls 2 (orig 3 != 2), Row 2 -> cls 3 (orig 4 != 3).
    synthetic_logits = np.array(
        [
            [4.0, 1.0, -1.0, 0.0],
            [-2.0, 0.5, 3.5, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )

    out = tt.process_logits(synthetic_logits, label_maps)
    assert out["logits"].dtype == np.float32
    assert out["probabilities"].dtype == np.float32
    assert out["confidence"].dtype == np.float32
    assert out["predicted_label"].dtype == np.int64
    assert out["probabilities"].shape == (3, 4)

    assert np.isfinite(out["probabilities"]).all()
    assert np.all(out["probabilities"] >= 0.0)
    assert np.all(out["probabilities"] <= 1.0)
    np.testing.assert_allclose(out["probabilities"].sum(axis=1), np.ones(3), atol=1e-6)
    np.testing.assert_allclose(out["confidence"], out["probabilities"].max(axis=1), atol=1e-6)

    assert out["predicted_label"].tolist() == [0, 3, 4]
    assert 2 not in out["predicted_label"].tolist()
    assert out["predicted_label_name"] == ["zebra_intent", "middle_intent", "beta_intent"]


# --- Group D: Export contract and test guard ---


def test_export_split_contract_alignment_and_test_guard(
    synthetic_data: loader.PreparedDataset,
    tiny_model: transformers.PreTrainedModel,
    local_tokenizer: DistilBertTokenizerFast,
    tmp_path: Path,
) -> None:
    label_maps = tt.build_label_maps(synthetic_data["metadata"])
    model_dir = tmp_path / "saved_model"
    results_dir = tmp_path / "results"
    tiny_model.save_pretrained(str(model_dir))
    local_tokenizer.save_pretrained(str(model_dir))
    tt.save_label_mapping(model_dir, label_maps, max_length=16, truncation=True)

    val_info = tt.export_split(
        model_dir,
        synthetic_data,
        "validation",
        results_dir,
        prefix="distilbert",
        batch_size=2,
        device="cpu",
    )
    val_csv = Path(val_info["csv_path"])
    val_npz = Path(val_info["npz_path"])
    assert val_csv.name == "distilbert_val_predictions.csv"
    assert val_npz.name == "distilbert_val_outputs.npz"

    df = pd.read_csv(val_csv)
    assert list(df.columns) == tt.PREDICTION_CSV_COLUMNS
    assert len(df) == 6
    assert (df["split"] == "validation").all()
    assert df["sample_id"].tolist() == list(range(6))
    assert df["is_ood"].tolist() == [False, False, True, False, False, True]
    assert df["true_label"].tolist() == [0, 1, 2, 3, 4, 2]
    assert 2 not in df["predicted_label"].tolist()

    with np.load(val_npz, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"sample_ids", "class_ids", "probabilities", "logits"}
        assert arrays["sample_ids"].dtype == np.int64
        assert arrays["class_ids"].dtype == np.int64
        assert arrays["probabilities"].dtype == np.float32
        assert arrays["logits"].dtype == np.float32
        assert arrays["sample_ids"].shape == (6,)
        assert arrays["class_ids"].shape == (4,)
        assert arrays["probabilities"].shape == (6, 4)
        assert arrays["logits"].shape == (6, 4)
        assert 2 not in arrays["class_ids"].tolist()

        np.testing.assert_array_equal(arrays["sample_ids"], df["sample_id"].to_numpy())
        expected_pred = arrays["class_ids"][np.argmax(arrays["probabilities"], axis=1)]
        np.testing.assert_array_equal(expected_pred, df["predicted_label"].to_numpy())
        np.testing.assert_allclose(
            np.max(arrays["probabilities"], axis=1),
            df["confidence"].to_numpy(),
            atol=1e-6,
        )

    # Test export must be refused without confirm_test_frozen.
    with pytest.raises(ValueError, match="confirm-test-frozen"):
        tt.export_split(model_dir, synthetic_data, "test", results_dir, device="cpu")

    # CLI must also exit with error for --split test without --confirm-test-frozen.
    with pytest.raises(SystemExit) as exc_info:
        tt.main(["--mode", "export", "--model-dir", str(model_dir), "--split", "test"])
    assert exc_info.value.code != 0

    # With confirm_test_frozen=True, test filenames are distinct from validation filenames.
    test_info = tt.export_split(
        model_dir,
        synthetic_data,
        "test",
        results_dir,
        prefix="distilbert",
        batch_size=2,
        device="cpu",
        confirm_test_frozen=True,
    )
    assert Path(test_info["csv_path"]).name == "distilbert_test_predictions.csv"
    assert Path(test_info["npz_path"]).name == "distilbert_test_outputs.npz"
    assert test_info["csv_path"] != val_info["csv_path"]
    assert test_info["npz_path"] != val_info["npz_path"]


# --- Group E: Metrics in original label space ---


def test_metrics_computed_in_original_label_space_excluding_oos(
    synthetic_data: loader.PreparedDataset,
) -> None:
    label_maps = tt.build_label_maps(synthetic_data["metadata"])
    compute_metrics = tt.make_compute_metrics(
        label_maps["classifier_id_to_label_id"],
        label_maps["class_ids"],
    )

    # Classifier IDs: true=[0, 1, 2, 3], pred=[0, 2, 2, 3]
    # Original IDs:   true=[0, 1, 3, 4], pred=[0, 3, 3, 4] (OOS ID 2 excluded)
    logits = np.array(
        [
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )
    true_cls = np.array([0, 1, 2, 3], dtype=np.int64)
    result = compute_metrics(SimpleNamespace(predictions=logits, label_ids=true_cls))

    y_true_orig = [0, 1, 3, 4]
    y_pred_orig = [0, 3, 3, 4]
    known_ids = [0, 1, 3, 4]

    assert result["accuracy"] == pytest.approx(accuracy_score(y_true_orig, y_pred_orig))
    assert result["macro_f1"] == pytest.approx(
        f1_score(y_true_orig, y_pred_orig, labels=known_ids, average="macro", zero_division=0)
    )
    assert result["macro_precision"] == pytest.approx(
        precision_score(
            y_true_orig, y_pred_orig, labels=known_ids, average="macro", zero_division=0
        )
    )
    assert result["macro_recall"] == pytest.approx(
        recall_score(y_true_orig, y_pred_orig, labels=known_ids, average="macro", zero_division=0)
    )
    assert result["weighted_f1"] == pytest.approx(
        f1_score(y_true_orig, y_pred_orig, labels=known_ids, average="weighted", zero_division=0)
    )
    # Including OOS ID 2 in labels would dilute macro F1 by 4/5; confirm it is NOT diluted.
    diluted = f1_score(
        y_true_orig, y_pred_orig, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0
    )
    assert result["macro_f1"] != pytest.approx(diluted)


# --- Group F: Save/load roundtrip ---


def test_save_load_roundtrip_preserves_logits_and_int_mapping_keys(
    synthetic_data: loader.PreparedDataset,
    tiny_model: transformers.PreTrainedModel,
    local_tokenizer: DistilBertTokenizerFast,
    tmp_path: Path,
) -> None:
    label_maps = tt.build_label_maps(synthetic_data["metadata"])
    save_dir = tmp_path / "roundtrip_model"
    texts = ["check my balance", "book a flight today", "outside query"]

    tiny_model.to("cpu")
    before = tt.predict_transformer(
        texts,
        model=tiny_model,
        tokenizer=local_tokenizer,
        mapping={**label_maps, "max_length": 16, "truncation": True},
        batch_size=2,
    )

    tiny_model.save_pretrained(str(save_dir))
    local_tokenizer.save_pretrained(str(save_dir))
    tt.save_label_mapping(save_dir, label_maps, max_length=16, truncation=True)

    # Confirm JSON file stored string keys and load_transformer converts them back to int.
    raw_json = json.loads((save_dir / tt.LABEL_MAPPING_FILENAME).read_text(encoding="utf-8"))
    assert all(isinstance(k, str) for k in raw_json["classifier_id_to_label_id"])

    reloaded_model, reloaded_tokenizer, reloaded_mapping = tt.load_transformer(
        save_dir, device="cpu"
    )
    assert all(isinstance(k, int) for k in reloaded_mapping["classifier_id_to_label_id"])
    assert all(isinstance(k, int) for k in reloaded_mapping["known_label_id_to_classifier_id"])
    assert all(isinstance(k, int) for k in reloaded_mapping["id2label"])
    assert reloaded_mapping["class_ids"] == [0, 1, 3, 4]
    assert reloaded_model.config.id2label == label_maps["id2label"]
    assert reloaded_model.config.label2id == label_maps["label2id"]

    after = tt.predict_transformer(
        texts,
        model=reloaded_model,
        tokenizer=reloaded_tokenizer,
        mapping=reloaded_mapping,
        batch_size=2,
    )

    np.testing.assert_allclose(after["logits"], before["logits"], atol=1e-5)
    np.testing.assert_allclose(after["probabilities"], before["probabilities"], atol=1e-5)
    np.testing.assert_array_equal(after["predicted_label"], before["predicted_label"])
    assert after["predicted_label_name"] == before["predicted_label_name"]


def test_config_loads_default_yaml() -> None:
    cfg = tt.load_config()
    assert cfg["model"]["name"] == "distilbert/distilbert-base-uncased"
    assert cfg["model"]["num_labels"] == 150
    assert cfg["tokenizer"]["max_length"] == 64
    assert cfg["training"]["selection_metric"] == "macro_f1"
    assert cfg["random_seed"] == 42
