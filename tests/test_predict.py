import hashlib
import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src import predict


@pytest.fixture
def handoff(tmp_path):
    models = tmp_path / "artifacts" / "models"
    distilbert = models / "distilbert"
    distilbert.mkdir(parents=True)
    results = tmp_path / "artifacts" / "results"
    results.mkdir()
    mapping = {
        "class_ids": [2, 8],
        "label_id_to_name": {"2": "alarm", "8": "balance"},
        "oos_label_id": 4,
    }
    (distilbert / "label_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (distilbert / name).write_text("{}", encoding="utf-8")

    def config(model_name, threshold=0.7):
        model_file = (models / "baseline.joblib" if model_name == "baseline"
                      else distilbert / "model.safetensors")
        model_file.write_bytes(b"synthetic weights")
        method = {"baseline": "msp", "distilbert": "entropy"}[model_name]
        payload = {
            "model": model_name,
            "schema_version": 1,
            "best_validation_method": method,
            "class_ids": [2, 8],
            "oos_label_id": 4,
            "checkpoint_sha256": hashlib.sha256(b"synthetic weights").hexdigest(),
            "selection": {
                "split": "validation",
                "score_direction": "higher_is_ood",
                "reject_rule": ">=",
            },
            "detectors": {
                method: {
                    "scoring_method": method,
                    "threshold": threshold,
                    "calibration": {"method": "none", "temperature": None},
                },
            },
        }
        path = results / f"{model_name}_ood_config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return model_file, path

    return tmp_path, config, mapping


def stub_baseline(monkeypatch, class_ids=(2, 8)):
    monkeypatch.setitem(sys.modules, "src.train_transformer", None)
    pipeline = SimpleNamespace(
        named_steps={"classifier": SimpleNamespace(classes_=np.array(class_ids))},
        predict_proba=lambda texts: np.array([[0.25, 0.75]]),
    )
    monkeypatch.setattr(predict.joblib, "load", lambda path: pipeline)


def test_baseline_routes_using_original_ids_and_msp(handoff, monkeypatch):
    root, config, _ = handoff
    config("baseline")
    stub_baseline(monkeypatch)

    route = predict.load_router("baseline", root)
    assert route(" Check my balance ") == {
        "intent": "balance",
        "top_intent": "balance",
        "confidence": 0.75,
        "ood_score": 0.25,
        "threshold": 0.7,
        "is_ood": False,
    }
    with pytest.raises(ValueError, match="must not be empty"):
        route("   ")


def test_rejects_at_threshold_and_preserves_top_intent(handoff, monkeypatch):
    root, config, _ = handoff
    config("baseline", threshold=0.25)
    stub_baseline(monkeypatch)

    result = predict.load_router("baseline", root)("Check my balance")
    assert result["is_ood"] is True
    assert result["intent"] == "oos"
    assert result["top_intent"] == "balance"
    assert result["confidence"] == 0.75
    assert result["ood_score"] == result["threshold"] == 0.25


def test_distilbert_reuses_transformer_output_with_entropy(handoff, monkeypatch):
    root, config, mapping = handoff
    config("distilbert")
    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "alarm", 1: "balance"}))
    tokenizer = object()

    def load(model_dir):
        assert model_dir == root / "artifacts/models/distilbert"
        return model, tokenizer, mapping

    def infer(texts, loaded_model, loaded_tokenizer, loaded_mapping):
        assert texts == ["An unfamiliar query"]
        assert (loaded_model, loaded_tokenizer, loaded_mapping) == (model, tokenizer, mapping)
        return {
            "probabilities": np.array([[0.25, 0.75]], dtype=np.float32),
            "predicted_label": np.array([8]),
            "predicted_label_name": ["balance"],
            "confidence": np.array([0.75], dtype=np.float32),
        }

    monkeypatch.setitem(sys.modules, "src.train_transformer", SimpleNamespace(
        load_transformer=load,
        predict_transformer=infer,
    ))
    result = predict.load_router("distilbert", root)("An unfamiliar query")
    assert result["intent"] == "oos"
    assert result["top_intent"] == "balance"
    assert result["confidence"] == 0.75
    assert result["ood_score"] > result["threshold"] == 0.7
    assert result["is_ood"] is True
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("checkpoint", "Checkpoint SHA-256"),
        ("calibration", "Invalid frozen baseline detector"),
        ("class order", "Baseline class order"),
        ("missing mapping", "Missing inference artifact"),
    ],
)
def test_rejects_incompatible_baseline_artifacts(handoff, monkeypatch, problem, message):
    root, config, _ = handoff
    checkpoint, path = config("baseline")
    stub_baseline(monkeypatch, (8, 2) if problem == "class order" else (2, 8))
    if problem == "checkpoint":
        checkpoint.write_bytes(b"wrong weights")
    elif problem == "calibration":
        frozen = json.loads(path.read_text(encoding="utf-8"))
        frozen["detectors"]["msp"]["calibration"]["method"] = "temperature_scaling"
        path.write_text(json.dumps(frozen), encoding="utf-8")
    elif problem == "missing mapping":
        (root / "artifacts/models/distilbert/label_mapping.json").unlink()

    error = FileNotFoundError if problem == "missing mapping" else ValueError
    with pytest.raises(error, match=message):
        predict.load_router("baseline", root)


def test_cli_reuses_default_router_in_interactive_mode(monkeypatch, capsys):
    loaded = []

    def load(name):
        loaded.append(name)
        return lambda text: {"intent": text}

    monkeypatch.setattr(predict, "load_router", load)
    monkeypatch.setattr(sys, "stdin", io.StringIO("one\ntwo\n"))
    predict.main([])
    assert loaded == ["distilbert"]
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"intent": "one"}, {"intent": "two"},
    ]
