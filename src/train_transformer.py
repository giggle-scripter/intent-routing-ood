"""Fine-tune DistilBERT on CLINC150 known intents and export predictions."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import accelerate
import numpy as np
import pandas as pd
import torch
import transformers
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data import LabelMetadata, PreparedDataset, get_known_split, load_clinc150

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "distilbert.yaml"
SMOKE_ROOT_DIR = Path("artifacts/smoke/distilbert")
LABEL_MAPPING_FILENAME = "label_mapping.json"
PREDICTION_CSV_COLUMNS = [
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
_CLINC150_TRAIN_KNOWN_ROWS = 15000
_CLINC150_VAL_KNOWN_ROWS = 3000
_REQUIRED_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "model": ("name", "num_labels"),
    "tokenizer": ("max_length", "truncation", "padding"),
    "training": (
        "num_train_epochs",
        "learning_rate",
        "train_batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
        "weight_decay",
        "warmup_ratio",
        "optimizer",
        "scheduler",
        "max_grad_norm",
        "selection_metric",
        "greater_is_better",
        "fp16",
    ),
    "output": ("model_dir", "checkpoint_dir", "results_dir"),
}


class TokenizedIntentDataset(TorchDataset):
    """Map-style dataset holding tokenized inputs and optional classifier targets."""

    def __init__(
        self,
        input_ids: list[list[int]],
        attention_mask: list[list[int]],
        labels: list[int] | None = None,
    ) -> None:
        if len(input_ids) != len(attention_mask):
            raise ValueError("input_ids and attention_mask must have the same length")
        if labels is not None and len(labels) != len(input_ids):
            raise ValueError("labels must match the number of tokenized examples")
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
        }
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the transformer training YAML configuration."""
    path = Path(config_path)
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)

    if not isinstance(content, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    if "random_seed" not in content or not isinstance(content["random_seed"], int):
        raise ValueError(f"{path}: 'random_seed' must be an integer")

    for section, keys in _REQUIRED_CONFIG_KEYS.items():
        block = content.get(section)
        if not isinstance(block, dict):
            raise ValueError(f"{path}: missing required section '{section}'")
        missing = [key for key in keys if key not in block]
        if missing:
            raise ValueError(f"{path}: section '{section}' missing keys: {', '.join(missing)}")

    return content


def build_label_maps(metadata: LabelMetadata) -> dict[str, Any]:
    """Build contiguous classifier-ID mappings and model id2label/label2id from dataset metadata."""
    num_known = int(metadata["num_known_intents"])
    oos_label_id = int(metadata["oos_label_id"])
    raw_cls_to_orig = {int(k): int(v) for k, v in metadata["classifier_id_to_label_id"].items()}
    raw_orig_to_cls = {
        int(k): int(v) for k, v in metadata["known_label_id_to_classifier_id"].items()
    }
    label_id_to_name = {int(k): str(v) for k, v in metadata["label_id_to_name"].items()}

    expected_cls_ids = list(range(num_known))
    if sorted(raw_cls_to_orig) != expected_cls_ids:
        raise ValueError(
            f"classifier_id_to_label_id keys must be contiguous 0..{num_known - 1}"
        )

    class_ids = [raw_cls_to_orig[cls_id] for cls_id in expected_cls_ids]
    if len(set(class_ids)) != num_known:
        raise ValueError("class_ids contains duplicate original label IDs")
    if oos_label_id in class_ids:
        raise ValueError(f"OOS label ID {oos_label_id} must not appear in class_ids")

    known_intent_ids = [int(label_id) for label_id in metadata["known_intent_label_ids"]]
    if class_ids != known_intent_ids:
        raise ValueError("class_ids order does not match metadata['known_intent_label_ids']")

    for cls_id, orig_id in enumerate(class_ids):
        if raw_orig_to_cls.get(orig_id) != cls_id:
            raise ValueError(
                f"Inconsistent reverse mapping for original label {orig_id} <-> {cls_id}"
            )
        if orig_id not in label_id_to_name:
            raise ValueError(f"Original label ID {orig_id} missing from label_id_to_name")
    if len(raw_orig_to_cls) != num_known:
        raise ValueError("known_label_id_to_classifier_id has unexpected length")

    id2label = {cls_id: label_id_to_name[orig_id] for cls_id, orig_id in enumerate(class_ids)}
    label2id = {name: cls_id for cls_id, name in id2label.items()}
    if len(label2id) != num_known:
        raise ValueError("Duplicate known intent names found in metadata")

    return {
        "id2label": id2label,
        "label2id": label2id,
        "class_ids": class_ids,
        "classifier_id_to_label_id": {cls_id: orig_id for cls_id, orig_id in enumerate(class_ids)},
        "known_label_id_to_classifier_id": {
            orig_id: cls_id for cls_id, orig_id in enumerate(class_ids)
        },
        "label_id_to_name": label_id_to_name,
        "oos_label_id": oos_label_id,
        "num_labels": num_known,
    }


def _validate_known_frame(
    frame: pd.DataFrame,
    split_name: str,
    known_label_id_to_classifier_id: Mapping[int, int],
    oos_label_id: int,
) -> np.ndarray:
    if frame.empty:
        raise ValueError(f"{split_name}: known split is empty")
    if bool(frame["is_ood"].any()):
        raise ValueError(f"{split_name}: found OOD rows in known split")
    if bool((frame["label"] == oos_label_id).any()):
        raise ValueError(f"{split_name}: found OOS label ID {oos_label_id} in known split")

    mapped = frame["label"].map(known_label_id_to_classifier_id)
    if bool(mapped.isna().any()):
        raise ValueError(f"{split_name}: found labels missing from known classifier mapping")

    targets = mapped.to_numpy(dtype=np.int64)
    num_classes = len(known_label_id_to_classifier_id)
    if targets.min() < 0 or targets.max() >= num_classes:
        raise ValueError(f"{split_name}: mapped targets outside [0, {num_classes - 1}]")
    return targets


def prepare_training_data(
    data: PreparedDataset,
    *,
    random_seed: int,
    smoke_size: int | None = None,
    expected_num_labels: int | None = None,
    expected_train_rows: int | None = _CLINC150_TRAIN_KNOWN_ROWS,
    expected_val_rows: int | None = _CLINC150_VAL_KNOWN_ROWS,
) -> dict[str, Any]:
    """Prepare known-only train and validation DataFrames with contiguous int64 targets."""
    metadata = data["metadata"]
    label_maps = build_label_maps(metadata)
    num_labels = label_maps["num_labels"]
    if expected_num_labels is not None and num_labels != expected_num_labels:
        raise ValueError(f"Expected {expected_num_labels} known intents, found {num_labels}")

    train_known = get_known_split(data, "train")
    val_known = get_known_split(data, "validation")

    oos_label_id = label_maps["oos_label_id"]
    orig_to_cls = label_maps["known_label_id_to_classifier_id"]

    _validate_known_frame(train_known, "train", orig_to_cls, oos_label_id)
    _validate_known_frame(val_known, "validation", orig_to_cls, oos_label_id)

    if smoke_size is not None:
        if smoke_size <= 0:
            raise ValueError(f"smoke_size must be positive, got {smoke_size}")
        n_train = min(int(smoke_size), len(train_known))
        n_val = max(1, min(int(smoke_size) // 5, len(val_known)))
        train_frame = train_known.sample(n=n_train, random_state=random_seed).reset_index(drop=True)
        val_frame = val_known.sample(n=n_val, random_state=random_seed).reset_index(drop=True)
    else:
        if expected_train_rows is not None and len(train_known) != expected_train_rows:
            raise ValueError(
                f"train: expected {expected_train_rows} known rows, found {len(train_known)}"
            )
        if expected_val_rows is not None and len(val_known) != expected_val_rows:
            raise ValueError(
                f"validation: expected {expected_val_rows} known rows, found {len(val_known)}"
            )
        if int(train_known["label"].nunique()) != num_labels:
            raise ValueError(
                f"train: expected {num_labels} unique known labels, "
                f"found {int(train_known['label'].nunique())}"
            )
        train_frame = train_known.reset_index(drop=True)
        val_frame = val_known.reset_index(drop=True)

    train_targets = _validate_known_frame(train_frame, "train", orig_to_cls, oos_label_id)
    val_targets = _validate_known_frame(val_frame, "validation", orig_to_cls, oos_label_id)

    return {
        "train_frame": train_frame,
        "val_frame": val_frame,
        "train_targets": train_targets,
        "val_targets": val_targets,
    }


def tokenize_frame(
    frame: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_length: int,
    truncation: bool = True,
    targets: Sequence[int] | np.ndarray | None = None,
) -> TokenizedIntentDataset:
    """Tokenize unchanged utterance texts without token_type_ids for dynamic padding."""
    texts = frame["text"].tolist()
    encoded = tokenizer(
        texts,
        truncation=truncation,
        max_length=max_length,
        padding=False,
        return_token_type_ids=False,
    )
    input_ids = [list(seq) for seq in encoded["input_ids"]]
    attention_mask = [list(mask) for mask in encoded["attention_mask"]]
    labels = [int(target) for target in targets] if targets is not None else None
    return TokenizedIntentDataset(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def compute_token_length_stats(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_length: int,
) -> dict[str, Any]:
    """Compute untruncated token-length percentiles, max, and truncation share."""
    text_list = list(texts)
    if not text_list:
        return {
            "n_samples": 0,
            "max_length": int(max_length),
            "min": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
            "n_truncated": 0,
            "share_truncated": 0.0,
        }

    encoded = tokenizer(
        text_list,
        truncation=False,
        padding=False,
        return_token_type_ids=False,
    )
    lengths = np.asarray([len(ids) for ids in encoded["input_ids"]], dtype=np.int64)
    n_truncated = int((lengths > max_length).sum())
    return {
        "n_samples": int(len(lengths)),
        "max_length": int(max_length),
        "min": int(lengths.min()),
        "mean": round(float(lengths.mean()), 4),
        "p50": float(np.percentile(lengths, 50)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "n_truncated": n_truncated,
        "share_truncated": round(float(n_truncated / len(lengths)), 6),
    }


def build_model(
    model_source: str | Path | PretrainedConfig,
    label_maps: Mapping[str, Any],
) -> PreTrainedModel:
    """Create a sequence classification model with explicit 0..N-1 label mappings."""
    num_labels = int(label_maps["num_labels"])
    id2label = {int(k): str(v) for k, v in label_maps["id2label"].items()}
    label2id = {str(k): int(v) for k, v in label_maps["label2id"].items()}

    if isinstance(model_source, PretrainedConfig):
        model_source.num_labels = num_labels
        model_source.id2label = id2label
        model_source.label2id = label2id
        model = AutoModelForSequenceClassification.from_config(model_source)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_source),
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )

    if int(model.config.num_labels) != num_labels:
        raise ValueError(
            f"Model num_labels ({model.config.num_labels}) != expected ({num_labels})"
        )
    return model


def compute_classification_metrics(
    y_true_original: Sequence[int] | np.ndarray,
    y_pred_original: Sequence[int] | np.ndarray,
    known_intent_label_ids: Sequence[int],
) -> dict[str, float]:
    """Compute known-intent classification metrics in original label-ID space."""
    y_true = np.asarray(y_true_original, dtype=np.int64)
    y_pred = np.asarray(y_pred_original, dtype=np.int64)
    labels = [int(label_id) for label_id in known_intent_label_ids]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
    }


def make_compute_metrics(
    classifier_id_to_label_id: Mapping[int, int],
    known_intent_label_ids: Sequence[int],
):
    """Create a Trainer compute_metrics callback operating in original label-ID space."""
    cls_to_orig = {int(k): int(v) for k, v in classifier_id_to_label_id.items()}
    known_ids = [int(label_id) for label_id in known_intent_label_ids]

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        predictions = eval_pred.predictions if hasattr(eval_pred, "predictions") else eval_pred[0]
        label_ids = eval_pred.label_ids if hasattr(eval_pred, "label_ids") else eval_pred[1]
        logits = predictions[0] if isinstance(predictions, tuple) else predictions
        pred_cls_ids = np.argmax(logits, axis=-1)
        true_cls_ids = np.asarray(label_ids, dtype=np.int64)

        y_true_orig = np.asarray([cls_to_orig[int(idx)] for idx in true_cls_ids], dtype=np.int64)
        y_pred_orig = np.asarray([cls_to_orig[int(idx)] for idx in pred_cls_ids], dtype=np.int64)
        return compute_classification_metrics(y_true_orig, y_pred_orig, known_ids)

    return compute_metrics


def save_label_mapping(
    model_dir: str | Path,
    label_maps: Mapping[str, Any],
    *,
    max_length: int,
    truncation: bool = True,
) -> Path:
    """Persist label mappings and tokenizer settings alongside saved model weights."""
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "known_label_id_to_classifier_id": {
            str(k): int(v) for k, v in label_maps["known_label_id_to_classifier_id"].items()
        },
        "classifier_id_to_label_id": {
            str(k): int(v) for k, v in label_maps["classifier_id_to_label_id"].items()
        },
        "label_id_to_name": {str(k): str(v) for k, v in label_maps["label_id_to_name"].items()},
        "id2label": {str(k): str(v) for k, v in label_maps["id2label"].items()},
        "label2id": {str(k): int(v) for k, v in label_maps["label2id"].items()},
        "class_ids": [int(x) for x in label_maps["class_ids"]],
        "oos_label_id": int(label_maps["oos_label_id"]),
        "num_labels": int(label_maps["num_labels"]),
        "max_length": int(max_length),
        "truncation": bool(truncation),
    }
    output_path = target_dir / LABEL_MAPPING_FILENAME
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


def load_label_mapping(model_dir: str | Path) -> dict[str, Any]:
    """Load label_mapping.json and convert JSON string integer keys back to ints."""
    mapping_path = Path(model_dir) / LABEL_MAPPING_FILENAME
    raw = json.loads(mapping_path.read_text(encoding="utf-8"))
    class_ids = [int(x) for x in raw["class_ids"]]
    return {
        "known_label_id_to_classifier_id": {
            int(k): int(v) for k, v in raw["known_label_id_to_classifier_id"].items()
        },
        "classifier_id_to_label_id": {
            int(k): int(v) for k, v in raw["classifier_id_to_label_id"].items()
        },
        "label_id_to_name": {int(k): str(v) for k, v in raw["label_id_to_name"].items()},
        "id2label": {int(k): str(v) for k, v in raw["id2label"].items()},
        "label2id": {str(k): int(v) for k, v in raw["label2id"].items()},
        "class_ids": class_ids,
        "oos_label_id": int(raw["oos_label_id"]),
        "num_labels": int(raw.get("num_labels", len(class_ids))),
        "max_length": int(raw["max_length"]),
        "truncation": bool(raw.get("truncation", True)),
    }


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve explicit device or auto-detect CUDA with CPU fallback."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_transformer(
    model_dir: str | Path,
    device: str | torch.device | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, Any]]:
    """Load saved transformer model, tokenizer, and label mapping in eval mode."""
    target_dir = Path(model_dir)
    if not target_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {target_dir}")

    mapping = load_label_mapping(target_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(target_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(target_dir))
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    model.eval()
    return model, tokenizer, mapping


def process_logits(
    logits: np.ndarray | torch.Tensor,
    mapping: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert raw classifier logits (N, C) into probabilities and original-ID predictions."""
    class_ids = np.asarray(mapping["class_ids"], dtype=np.int64)
    num_classes = len(class_ids)
    label_id_to_name = {int(k): str(v) for k, v in mapping["label_id_to_name"].items()}

    logits_tensor = (
        logits.detach().float().cpu()
        if isinstance(logits, torch.Tensor)
        else torch.as_tensor(logits, dtype=torch.float32)
    )
    if logits_tensor.ndim != 2 or logits_tensor.shape[1] != num_classes:
        raise ValueError(
            f"Expected logits shape (N, {num_classes}), got {tuple(logits_tensor.shape)}"
        )

    probs_tensor = torch.softmax(logits_tensor, dim=-1)
    logits_np = logits_tensor.numpy().astype(np.float32, copy=False)
    probs_np = probs_tensor.numpy().astype(np.float32, copy=False)

    if len(logits_np) == 0:
        return {
            "logits": logits_np,
            "probabilities": probs_np,
            "confidence": np.empty((0,), dtype=np.float32),
            "predicted_label": np.empty((0,), dtype=np.int64),
            "predicted_label_name": [],
        }

    pred_cls_ids = np.argmax(probs_np, axis=-1)
    confidence = np.max(probs_np, axis=-1).astype(np.float32, copy=False)
    predicted_label = class_ids[pred_cls_ids].astype(np.int64, copy=False)
    predicted_label_name = [label_id_to_name[int(label_id)] for label_id in predicted_label]

    return {
        "logits": logits_np,
        "probabilities": probs_np,
        "confidence": confidence,
        "predicted_label": predicted_label,
        "predicted_label_name": predicted_label_name,
    }


def predict_transformer(
    texts: Iterable[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    mapping: Mapping[str, Any],
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run batched inference with model.eval() and torch.inference_mode()."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    text_list = list(texts)
    num_classes = len(mapping["class_ids"])
    if not text_list:
        return process_logits(np.empty((0, num_classes), dtype=np.float32), mapping)

    max_length = int(mapping["max_length"])
    truncation = bool(mapping.get("truncation", True))
    model_device = next(model.parameters()).device

    model.eval()
    logit_batches: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(text_list), batch_size):
            batch_texts = text_list[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=truncation,
                max_length=max_length,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            model_inputs = {
                key: value.to(model_device)
                for key, value in encoded.items()
                if key in ("input_ids", "attention_mask")
            }
            outputs = model(**model_inputs)
            logit_batches.append(outputs.logits.detach().float().cpu())

    all_logits = torch.cat(logit_batches, dim=0)
    return process_logits(all_logits, mapping)


def _validate_export_payload(
    *,
    sample_ids: np.ndarray,
    class_ids: np.ndarray,
    logits: np.ndarray,
    probabilities: np.ndarray,
    confidence: np.ndarray,
    predicted_label: np.ndarray,
    oos_label_id: int,
    expected_rows: int,
) -> None:
    num_classes = len(class_ids)
    if sample_ids.shape != (expected_rows,) or sample_ids.dtype != np.int64:
        raise ValueError(f"sample_ids must have shape ({expected_rows},) and dtype int64")
    if class_ids.ndim != 1 or class_ids.dtype != np.int64:
        raise ValueError("class_ids must be a 1D int64 array")
    if oos_label_id in set(class_ids.tolist()):
        raise ValueError(f"OOS label ID {oos_label_id} must not appear in class_ids")
    if logits.shape != (expected_rows, num_classes) or logits.dtype != np.float32:
        raise ValueError(
            f"logits must have shape ({expected_rows}, {num_classes}) and dtype float32"
        )
    if probabilities.shape != (expected_rows, num_classes) or probabilities.dtype != np.float32:
        raise ValueError(
            f"probabilities must have shape ({expected_rows}, {num_classes}) and dtype float32"
        )
    if not np.isfinite(logits).all():
        raise ValueError("logits contain NaN or Inf values")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain NaN or Inf values")
    if not (np.all(probabilities >= 0.0) and np.all(probabilities <= 1.0)):
        raise ValueError("probabilities must lie within [0, 1]")
    if expected_rows > 0:
        row_sums = probabilities.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-4):
            raise ValueError("probability rows must sum to approximately 1.0")
        argmax_labels = class_ids[np.argmax(probabilities, axis=1)]
        if not np.array_equal(argmax_labels, predicted_label):
            raise ValueError("predicted_label does not match argmax over class_ids")
        max_probs = np.max(probabilities, axis=1)
        if not np.allclose(max_probs, confidence, atol=1e-6):
            raise ValueError("confidence does not match max probability per row")
        if oos_label_id in set(predicted_label.tolist()):
            raise ValueError(f"predicted_label must not contain OOS label ID {oos_label_id}")


def export_split(
    model_dir: str | Path,
    data: PreparedDataset,
    split: str,
    results_dir: str | Path,
    *,
    prefix: str = "distilbert",
    batch_size: int = 64,
    device: str | torch.device | None = None,
    confirm_test_frozen: bool = False,
) -> dict[str, Any]:
    """Export full-split predictions CSV and logits/probabilities NPZ without training."""
    if split not in ("validation", "test"):
        raise ValueError(f"Export split must be 'validation' or 'test', got {split!r}")
    if split == "test" and not confirm_test_frozen:
        raise ValueError(
            "Refusing to export test split without explicit --confirm-test-frozen confirmation."
        )
    if split not in data["splits"]:
        raise ValueError(f"Split {split!r} not found in prepared dataset")

    model, tokenizer, mapping = load_transformer(model_dir, device=device)
    data_oos_id = int(data["metadata"]["oos_label_id"])
    mapping_oos_id = int(mapping["oos_label_id"])
    if data_oos_id != mapping_oos_id:
        raise ValueError(
            f"OOS label ID mismatch between dataset ({data_oos_id}) and model ({mapping_oos_id})"
        )

    frame = data["splits"][split]
    sample_ids = np.arange(len(frame), dtype=np.int64)
    class_ids = np.asarray(mapping["class_ids"], dtype=np.int64)
    preds = predict_transformer(
        frame["text"].tolist(),
        model=model,
        tokenizer=tokenizer,
        mapping=mapping,
        batch_size=batch_size,
    )

    _validate_export_payload(
        sample_ids=sample_ids,
        class_ids=class_ids,
        logits=preds["logits"],
        probabilities=preds["probabilities"],
        confidence=preds["confidence"],
        predicted_label=preds["predicted_label"],
        oos_label_id=mapping_oos_id,
        expected_rows=len(frame),
    )

    csv_frame = pd.DataFrame(
        {
            "split": [split] * len(frame),
            "sample_id": sample_ids,
            "text": frame["text"].tolist(),
            "true_label": frame["label"].to_numpy(dtype=np.int64),
            "true_label_name": frame["label_name"].tolist(),
            "is_ood": frame["is_ood"].to_numpy(dtype=bool),
            "predicted_label": preds["predicted_label"],
            "predicted_label_name": preds["predicted_label_name"],
            "confidence": preds["confidence"],
        },
        columns=PREDICTION_CSV_COLUMNS,
    )

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_tag = "val" if split == "validation" else "test"
    csv_path = out_dir / f"{prefix}_{split_tag}_predictions.csv"
    npz_path = out_dir / f"{prefix}_{split_tag}_outputs.npz"

    csv_frame.to_csv(csv_path, index=False, encoding="utf-8")
    np.savez_compressed(
        npz_path,
        sample_ids=sample_ids,
        class_ids=class_ids,
        probabilities=preds["probabilities"],
        logits=preds["logits"],
    )

    return {
        "split": split,
        "n_samples": len(frame),
        "csv_path": str(csv_path),
        "npz_path": str(npz_path),
    }


def _resolve_fp16(fp16_setting: Any) -> bool:
    cuda_available = bool(torch.cuda.is_available())
    if isinstance(fp16_setting, str):
        if fp16_setting.lower() == "auto":
            return cuda_available
        raise ValueError(f"Unsupported fp16 setting: {fp16_setting!r}")
    return bool(fp16_setting) and cuda_available


def _build_training_arguments(
    training_cfg: Mapping[str, Any],
    *,
    checkpoint_dir: Path,
    num_train_epochs: int,
    random_seed: int,
    n_train: int,
) -> tuple[TrainingArguments, dict[str, Any]]:
    sig_params = inspect.signature(TrainingArguments.__init__).parameters
    use_fp16 = _resolve_fp16(training_cfg["fp16"])
    train_batch_size = int(training_cfg["train_batch_size"])
    grad_accum = int(training_cfg["gradient_accumulation_steps"])
    steps_per_epoch = max(1, math.ceil(n_train / max(1, train_batch_size * grad_accum)))
    logging_steps = max(1, min(50, steps_per_epoch))

    kwargs: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": num_train_epochs,
        "learning_rate": float(training_cfg["learning_rate"]),
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": int(training_cfg["eval_batch_size"]),
        "gradient_accumulation_steps": grad_accum,
        "weight_decay": float(training_cfg["weight_decay"]),
        "optim": str(training_cfg["optimizer"]),
        "lr_scheduler_type": str(training_cfg["scheduler"]),
        "max_grad_norm": float(training_cfg["max_grad_norm"]),
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "logging_strategy": "steps",
        "logging_steps": logging_steps,
        "load_best_model_at_end": True,
        "metric_for_best_model": str(training_cfg["selection_metric"]),
        "greater_is_better": bool(training_cfg["greater_is_better"]),
        "fp16": use_fp16,
        "seed": random_seed,
        "data_seed": random_seed,
        "dataloader_num_workers": 0,
        "report_to": "none",
    }

    if "eval_strategy" in sig_params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    warmup_ratio = float(training_cfg["warmup_ratio"])
    if "warmup_ratio" in sig_params:
        kwargs["warmup_ratio"] = warmup_ratio
    else:
        kwargs["warmup_steps"] = warmup_ratio

    training_args = TrainingArguments(**kwargs)
    return training_args, kwargs


def _format_training_history(log_history: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for entry in log_history:
        record: dict[str, Any] = {}
        if "epoch" in entry:
            record["epoch"] = float(entry["epoch"])
        if "step" in entry:
            record["global_step"] = int(entry["step"])
        if "loss" in entry:
            record["train_loss"] = float(entry["loss"])
        if "learning_rate" in entry:
            record["learning_rate"] = float(entry["learning_rate"])
        for metric_key in (
            "eval_loss",
            "eval_accuracy",
            "eval_macro_f1",
            "eval_macro_precision",
            "eval_macro_recall",
            "eval_weighted_f1",
        ):
            if metric_key in entry:
                record[metric_key] = float(entry[metric_key])
        if "train_loss" in record or "eval_loss" in record:
            history.append(record)
    return history


def _find_best_epoch(
    log_history: Sequence[Mapping[str, Any]],
    selection_metric: str,
    best_metric: float | None,
) -> float | None:
    eval_key = (
        selection_metric if selection_metric.startswith("eval_") else f"eval_{selection_metric}"
    )
    eval_entries = [entry for entry in log_history if eval_key in entry]
    if not eval_entries:
        return None
    if best_metric is not None:
        for entry in eval_entries:
            if math.isclose(float(entry[eval_key]), float(best_metric), rel_tol=1e-6, abs_tol=1e-9):
                return float(entry["epoch"]) if "epoch" in entry else None
    best_entry = max(eval_entries, key=lambda entry: float(entry[eval_key]))
    return float(best_entry["epoch"]) if "epoch" in best_entry else None


def _get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _resolve_pretrained_revision(model: PreTrainedModel, model_name: str) -> str | None:
    commit_hash = getattr(model.config, "_commit_hash", None)
    if isinstance(commit_hash, str) and commit_hash:
        return commit_hash
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "config.json")
        if isinstance(cached, str):
            return Path(cached).parent.name or None
    except Exception:
        return None
    return None


def _hash_saved_weights(model_dir: Path) -> tuple[str | None, str | None]:
    for filename in ("model.safetensors", "pytorch_model.bin"):
        candidate = model_dir / filename
        if candidate.is_file():
            digest = hashlib.sha256()
            with candidate.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            return filename, digest.hexdigest()
    return None, None


def train_distilbert(
    config: Mapping[str, Any],
    *,
    data: PreparedDataset | None = None,
    smoke_size: int | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    model: PreTrainedModel | None = None,
    enforce_clinc150_counts: bool = True,
) -> dict[str, Any]:
    """Fine-tune DistilBERT on known CLINC150 intents and export validation predictions."""
    random_seed = int(config["random_seed"])
    set_seed(random_seed)

    is_smoke = smoke_size is not None
    if is_smoke:
        model_dir = SMOKE_ROOT_DIR / "model"
        checkpoint_dir = SMOKE_ROOT_DIR / "checkpoints"
        results_dir = SMOKE_ROOT_DIR / "results"
        num_train_epochs = 1
    else:
        model_dir = Path(config["output"]["model_dir"])
        checkpoint_dir = Path(config["output"]["checkpoint_dir"])
        results_dir = Path(config["output"]["results_dir"])
        num_train_epochs = int(config["training"]["num_train_epochs"])

    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_clinc150() if data is None else data
    label_maps = build_label_maps(dataset["metadata"])
    expected_num_labels = int(config["model"]["num_labels"])
    if label_maps["num_labels"] != expected_num_labels:
        raise ValueError(
            f"Config num_labels ({expected_num_labels}) != dataset known intents "
            f"({label_maps['num_labels']})"
        )

    prepared = prepare_training_data(
        dataset,
        random_seed=random_seed,
        smoke_size=smoke_size,
        expected_num_labels=expected_num_labels,
        expected_train_rows=_CLINC150_TRAIN_KNOWN_ROWS if enforce_clinc150_counts else None,
        expected_val_rows=_CLINC150_VAL_KNOWN_ROWS if enforce_clinc150_counts else None,
    )

    model_name = str(config["model"]["name"])
    tok = AutoTokenizer.from_pretrained(model_name) if tokenizer is None else tokenizer
    max_length = int(config["tokenizer"]["max_length"])
    truncation = bool(config["tokenizer"]["truncation"])

    token_length_report = {
        "train_known": compute_token_length_stats(
            prepared["train_frame"]["text"].tolist(), tok, max_length=max_length
        ),
        "val_known": compute_token_length_stats(
            prepared["val_frame"]["text"].tolist(), tok, max_length=max_length
        ),
    }

    train_dataset = tokenize_frame(
        prepared["train_frame"],
        tok,
        max_length=max_length,
        truncation=truncation,
        targets=prepared["train_targets"],
    )
    val_dataset = tokenize_frame(
        prepared["val_frame"],
        tok,
        max_length=max_length,
        truncation=truncation,
        targets=prepared["val_targets"],
    )

    classifier = build_model(model_name, label_maps) if model is None else model
    pretrained_revision = _resolve_pretrained_revision(classifier, model_name)

    training_args, resolved_training_kwargs = _build_training_arguments(
        config["training"],
        checkpoint_dir=checkpoint_dir,
        num_train_epochs=num_train_epochs,
        random_seed=random_seed,
        n_train=len(train_dataset),
    )

    data_collator = DataCollatorWithPadding(tokenizer=tok)
    compute_metrics = make_compute_metrics(
        label_maps["classifier_id_to_label_id"],
        label_maps["class_ids"],
    )

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": classifier,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tok
    else:
        trainer_kwargs["tokenizer"] = tok

    trainer = Trainer(**trainer_kwargs)
    start_time = time.perf_counter()
    trainer.train()
    training_time_seconds = round(time.perf_counter() - start_time, 3)

    history = _format_training_history(trainer.state.log_history)
    best_metric = (
        float(trainer.state.best_metric) if trainer.state.best_metric is not None else None
    )
    best_epoch = _find_best_epoch(
        trainer.state.log_history,
        str(config["training"]["selection_metric"]),
        best_metric,
    )

    eval_results = trainer.evaluate(eval_dataset=val_dataset)

    trainer.save_model(str(model_dir))
    tok.save_pretrained(str(model_dir))
    save_label_mapping(
        model_dir,
        label_maps,
        max_length=max_length,
        truncation=truncation,
    )

    weights_file, weights_sha256 = _hash_saved_weights(model_dir)

    metrics_payload = {
        "model": "distilbert",
        "smoke": is_smoke,
        "validation": {
            "n_samples": len(val_dataset),
            "accuracy": float(eval_results["eval_accuracy"]),
            "macro_f1": float(eval_results["eval_macro_f1"]),
            "macro_precision": float(eval_results["eval_macro_precision"]),
            "macro_recall": float(eval_results["eval_macro_recall"]),
            "weighted_f1": float(eval_results["eval_weighted_f1"]),
            "eval_loss": float(eval_results["eval_loss"]),
        },
        "test": {"status": "not_evaluated"},
    }

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    n_devices = max(1, int(getattr(training_args, "n_gpu", 1)))
    effective_batch_size = (
        int(training_args.per_device_train_batch_size)
        * int(training_args.gradient_accumulation_steps)
        * n_devices
    )

    metadata_payload = {
        "model_name": model_name,
        "pretrained_revision": pretrained_revision,
        "dataset_name": dataset["dataset_name"],
        "dataset_config": dataset["dataset_config"],
        "dataset_fingerprints": dataset["fingerprints"],
        "known_label_id_to_classifier_id": {
            str(k): int(v) for k, v in label_maps["known_label_id_to_classifier_id"].items()
        },
        "classifier_id_to_label_id": {
            str(k): int(v) for k, v in label_maps["classifier_id_to_label_id"].items()
        },
        "class_ids": label_maps["class_ids"],
        "oos_label_id": label_maps["oos_label_id"],
        "random_seed": random_seed,
        "training_args": resolved_training_kwargs,
        "tokenizer_settings": {
            "max_length": max_length,
            "truncation": truncation,
            "padding": str(config["tokenizer"]["padding"]),
        },
        "token_length_report": token_length_report,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "best_checkpoint_path": trainer.state.best_model_checkpoint,
        "selection_metric": str(config["training"]["selection_metric"]),
        "n_train": len(train_dataset),
        "n_val": len(val_dataset),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "accelerate": accelerate.__version__,
        },
        "device": device_type,
        "device_name": device_name,
        "effective_batch_size": effective_batch_size,
        "training_time_seconds": training_time_seconds,
        "git_commit": _get_git_commit(),
        "weights_file": weights_file,
        "weights_sha256": weights_sha256,
        "smoke": is_smoke,
        "smoke_size": int(smoke_size) if smoke_size is not None else None,
    }

    metrics_path = results_dir / "distilbert_metrics.json"
    metadata_path = results_dir / "distilbert_metadata.json"
    history_path = results_dir / "distilbert_training_history.json"

    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata_payload, indent=2) + "\n", encoding="utf-8")
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    export_info = export_split(
        model_dir,
        dataset,
        "validation",
        results_dir,
        prefix="distilbert",
        batch_size=int(config["training"]["eval_batch_size"]),
    )

    return {
        "model_dir": str(model_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "results_dir": str(results_dir),
        "metrics_path": str(metrics_path),
        "metadata_path": str(metadata_path),
        "history_path": str(history_path),
        "metrics": metrics_payload,
        "metadata": metadata_payload,
        "export": export_info,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for training and export modes."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT on CLINC150 known intents or export predictions."
    )
    parser.add_argument(
        "--mode",
        choices=("train", "export"),
        default="train",
        help="Execution mode: 'train' (default) or 'export' (inference only).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the DistilBERT YAML configuration file.",
    )
    parser.add_argument(
        "--smoke",
        type=int,
        default=None,
        metavar="N",
        help="Run a 1-epoch smoke test on N known train rows and N/5 known val rows.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Saved model directory used in --mode export.",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Dataset split to export in --mode export.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Destination directory for exported predictions in --mode export.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="distilbert",
        help="Filename prefix for exported prediction files.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Inference batch size in --mode export.",
    )
    parser.add_argument(
        "--confirm-test-frozen",
        action="store_true",
        help="Required safeguard to permit exporting the held-out test split.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for DistilBERT training and prediction export."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.split == "test" and not args.confirm_test_frozen:
        parser.error("Refusing to export test split without --confirm-test-frozen.")

    if args.mode == "export":
        config = load_config(args.config)
        model_dir = args.model_dir or Path(config["output"]["model_dir"])
        results_dir = args.results_dir or Path(config["output"]["results_dir"])
        data = load_clinc150()
        export_info = export_split(
            model_dir,
            data,
            args.split,
            results_dir,
            prefix=args.prefix,
            batch_size=args.batch_size,
            confirm_test_frozen=args.confirm_test_frozen,
        )
        print(
            f"Exported {export_info['split']} ({export_info['n_samples']} rows): "
            f"{export_info['csv_path']} and {export_info['npz_path']}"
        )
        return

    config = load_config(args.config)
    summary = train_distilbert(config, smoke_size=args.smoke)
    val_metrics = summary["metrics"]["validation"]
    print(
        f"Training complete (smoke={summary['metrics']['smoke']}): "
        f"val_acc={val_metrics['accuracy']:.4f}, "
        f"val_macro_f1={val_metrics['macro_f1']:.4f}, "
        f"time={summary['metadata']['training_time_seconds']:.1f}s"
    )
    print(f"Model saved to: {summary['model_dir']}")
    print(f"Validation export: {summary['export']['csv_path']}")


if __name__ == "__main__":
    main()
