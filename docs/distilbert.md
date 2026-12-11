# DistilBERT Intent Classifier

This document covers setup, training, inference, prediction export, validation results, error analysis, and handoff details for the fine-tuned DistilBERT intent classifier (`src/train_transformer.py`, `configs/distilbert.yaml`).

## Deep Learning Setup

Install base dependencies first (`requirements.txt`), then install the deep learning packages from `requirements-deep.txt` (`torch==2.11.0`, `transformers==5.27.1`, `accelerate==1.16.0`).

### CUDA (NVIDIA GPU)

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install transformers==5.27.1 accelerate==1.16.0
```

### CPU only

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-deep.txt
```

### GPU verification snippet

```powershell
.\.venv\Scripts\python.exe -c "import torch, transformers; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'transformers:', transformers.__version__)"
```

## Training

Run from the repository root.

Standard shell (with virtual environment active):

```bash
python -m src.train_transformer --config configs/distilbert.yaml
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.train_transformer --config configs/distilbert.yaml
```

Optional 1-epoch smoke test (writes to `artifacts/smoke/distilbert/` without touching official outputs):

```powershell
.\.venv\Scripts\python.exe -m src.train_transformer --config configs/distilbert.yaml --smoke 200
```

### Configuration (`configs/distilbert.yaml`)

| Section | Key | Value | Purpose |
| --- | --- | --- | --- |
| `model` | `name` | `distilbert/distilbert-base-uncased` | Pretrained Hugging Face backbone |
| `model` | `num_labels` | `150` | Number of known intent classes (excludes `oos`) |
| `tokenizer` | `max_length` | `64` | Maximum token sequence length |
| `tokenizer` | `truncation` | `true` | Truncate sequences exceeding `max_length` |
| `tokenizer` | `padding` | `dynamic` | Batch-level dynamic padding via `DataCollatorWithPadding` |
| `training` | `num_train_epochs` | `3` | Fine-tuning epochs on known train split |
| `training` | `learning_rate` | `2e-5` | Peak learning rate |
| `training` | `train_batch_size` | `16` | Per-device training batch size |
| `training` | `eval_batch_size` | `32` | Per-device evaluation and post-train export batch size |
| `training` | `gradient_accumulation_steps` | `1` | Gradient accumulation steps (effective batch size = 16) |
| `training` | `weight_decay` | `0.01` | AdamW weight decay |
| `training` | `warmup_ratio` | `0.1` | Linear warmup fraction (passed as `warmup_steps=0.1` on transformers 5.x) |
| `training` | `optimizer` | `adamw_torch` | PyTorch AdamW optimizer |
| `training` | `scheduler` | `linear` | Linear learning-rate decay schedule |
| `training` | `max_grad_norm` | `1.0` | Gradient clipping norm |
| `training` | `selection_metric` | `macro_f1` | Validation metric used for best-checkpoint selection |
| `training` | `greater_is_better` | `true` | Maximize `macro_f1` when selecting the best epoch |
| `training` | `fp16` | `auto` | Mixed precision enabled automatically on CUDA, disabled on CPU |
| `random_seed` | — | `42` | Seed for `transformers.set_seed`, Trainer `seed`, and `data_seed` |
| `output` | `model_dir` | `artifacts/models/distilbert` | Final best model, tokenizer, and `label_mapping.json` |
| `output` | `checkpoint_dir` | `artifacts/models/distilbert_checkpoints` | Per-epoch Trainer checkpoints (`save_total_limit=2`) |
| `output` | `results_dir` | `artifacts/results` | JSON metrics/metadata/history and exported CSV/NPZ predictions |

### Outputs

| Path | Tracked in Git | Description |
| --- | --- | --- |
| `artifacts/models/distilbert/` | No | Saved best model weights, config, tokenizer, and `label_mapping.json` |
| `artifacts/models/distilbert_checkpoints/` | No | Intermediate epoch checkpoints |
| `artifacts/results/distilbert_metrics.json` | Yes | Known-intent validation metrics (`test` marked `not_evaluated`) |
| `artifacts/results/distilbert_metadata.json` | Yes | Config snapshot, label maps, token stats, fingerprints, versions, SHA-256 |
| `artifacts/results/distilbert_training_history.json` | Yes | Step-level training loss/LR and per-epoch validation metrics |
| `artifacts/results/distilbert_val_predictions.csv` | No | Full validation split predictions (3,100 rows: 3,000 known + 100 OOS) |
| `artifacts/results/distilbert_val_outputs.npz` | No | Full validation logits and softmax probabilities (`float32`) |

## Loading and Predicting Raw Utterances

```python
from src.train_transformer import load_transformer, predict_transformer

model, tokenizer, mapping = load_transformer("artifacts/models/distilbert")  # auto CUDA/CPU, or device="cpu"
texts = [
    "what is my checking account balance",
    "book a table for two at seven",
]
preds = predict_transformer(texts, model, tokenizer, mapping, batch_size=64)

for text, label_id, label_name, conf in zip(
    texts,
    preds["predicted_label"],
    preds["predicted_label_name"],
    preds["confidence"],
    strict=True,
):
    print(f"{text!r} -> {label_name} (orig_id={int(label_id)}, conf={float(conf):.4f})")
```

`predict_transformer` runs in `model.eval()` and `torch.inference_mode()`, returning `logits` `(N, 150)`, `probabilities` `(N, 150)`, `confidence` `(N,)`, `predicted_label` `(N,)` in original CLINC150 ID space, and `predicted_label_name`.

## Exporting Validation and Test Predictions

Export runs inference only and never retrains the model.

Validation split (3,100 rows):

```powershell
.\.venv\Scripts\python.exe -m src.train_transformer --mode export --model-dir artifacts/models/distilbert --split validation --results-dir artifacts/results
```

Held-out test split (5,500 rows) — **run only after the team freezes OOD thresholds and calibration on validation**:

```powershell
.\.venv\Scripts\python.exe -m src.train_transformer --mode export --model-dir artifacts/models/distilbert --split test --results-dir artifacts/results --confirm-test-frozen
```

Without `--confirm-test-frozen`, both the CLI and `export_split()` refuse to export the test split.

## Label-Mapping Convention

CLINC150 (`plus`) defines 151 labels: 150 known intents plus `oos` (original label ID `42`). The classifier trains strictly on the 150 known intents:

- Contiguous classifier IDs `0..149` map in ascending order to the 150 known original IDs:
  - Classifier IDs `0..41` -> original IDs `0..41`
  - Original ID `42` (`oos`) is **excluded** from training targets and model output classes
  - Classifier IDs `42..149` -> original IDs `43..150`
- **Never treat classifier ID `42` as `oos`.** Classifier ID `42` is the known intent `shopping_list` (original ID `43`).
- `artifacts/models/distilbert/label_mapping.json` persists `class_ids`, `classifier_id_to_label_id`, `known_label_id_to_classifier_id`, `label_id_to_name`, `oos_label_id`, `max_length`, and `truncation`. `load_label_mapping()` converts JSON string keys back to Python integers.

## Shared Output Contract

- **CSV** (`<prefix>_<val|test>_predictions.csv`): exact column order
  `split, sample_id, text, true_label, true_label_name, is_ood, predicted_label, predicted_label_name, confidence`.
  - `sample_id` is `0..N-1`, matching the exact row order of `load_clinc150()["splits"][split]`.
  - `true_label` and `predicted_label` are in original CLINC150 ID space; `predicted_label` never contains `42` (`oos`).
- **NPZ** (`<prefix>_<val|test>_outputs.npz`, load with `allow_pickle=False`):
  - `sample_ids`: `(N,)`, `int64`
  - `class_ids`: `(150,)`, `int64` (original IDs for columns `0..149`; `42` excluded)
  - `probabilities`: `(N, 150)`, `float32` (finite, rows sum to ~1.0, `class_ids[argmax] == predicted_label`, `max == confidence`)
  - `logits`: `(N, 150)`, `float32` (`softmax(logits) == probabilities`)

## Validation Results

Official full run on known-intent validation rows (`n = 3,000`; `test` not evaluated):

| Metric | Value |
| --- | --- |
| Accuracy | `0.9407` (2,822 / 3,000) |
| Macro F1 | `0.9400` |
| Macro Precision | `0.9464` |
| Macro Recall | `0.9407` |
| Weighted F1 | `0.9400` |
| Validation Loss | `0.4974` |
| Best Epoch | `3.0` (epoch 1 macro F1: `0.8169`, epoch 2: `0.9281`, epoch 3: `0.9400`) |
| Training Time | `164.6 s` (~2.7 min; total CLI wall time `177.2 s`) |
| Device | `cuda` (`NVIDIA GeForce RTX 4060 Ti`, fp16) |

Recomputing accuracy and macro F1 in `float32` from `distilbert_val_predictions.csv` (known rows only) matches `distilbert_metrics.json` exactly (`0.940667` accuracy, `0.939961` macro F1).

### Token-Length and Truncation Statistics

Computed on untruncated `distilbert/distilbert-base-uncased` token lengths against `max_length = 64`:

| Split (Known) | Samples | Min | Mean | p50 | p90 | p95 | p99 | Max | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 15,000 | 3 | 11.04 | 11 | 16 | 18 | 21 | 33 | 0 (0.0%) |
| Validation | 3,000 | 3 | 10.97 | 11 | 16 | 18 | 23 | 29 | 0 (0.0%) |

No utterances were truncated in either split at `max_length = 64`.

## Error Analysis

Analysis is restricted to the 3,000 known-intent validation rows (`is_ood == False`), where the classifier made 178 errors (`accuracy = 0.9407`).

### 10 Lowest-F1 Intents

| Intent | F1 | Precision | Recall | Support |
| --- | ---: | ---: | ---: | ---: |
| `todo_list` | 0.7027 | 0.7647 | 0.6500 | 20 |
| `nutrition_info` | 0.7097 | 1.0000 | 0.5500 | 20 |
| `shopping_list` | 0.7500 | 1.0000 | 0.6000 | 20 |
| `accept_reservations` | 0.7647 | 0.9286 | 0.6500 | 20 |
| `what_can_i_ask_you` | 0.7843 | 0.6452 | 1.0000 | 20 |
| `restaurant_reservation` | 0.8000 | 0.9333 | 0.7000 | 20 |
| `shopping_list_update` | 0.8000 | 0.7200 | 0.9000 | 20 |
| `confirm_reservation` | 0.8085 | 0.7037 | 0.9500 | 20 |
| `todo_list_update` | 0.8095 | 0.7727 | 0.8500 | 20 |
| `no` | 0.8205 | 0.8421 | 0.8000 | 20 |

### Top 10 Confused Pairs (True -> Predicted)

| True Intent | Predicted Intent | Count |
| --- | --- | ---: |
| `accept_reservations` | `confirm_reservation` | 6 |
| `shopping_list` | `shopping_list_update` | 6 |
| `last_maintenance` | `oil_change_when` | 5 |
| `change_accent` | `freeze_account` | 3 |
| `new_card` | `application_status` | 3 |
| `nutrition_info` | `calories` | 3 |
| `nutrition_info` | `ingredient_substitution` | 3 |
| `redeem_rewards` | `rewards_balance` | 3 |
| `repeat` | `what_can_i_ask_you` | 3 |
| `todo_list` | `todo_list_update` | 3 |

*(Note: `todo_list -> what_can_i_ask_you` is also tied at count 3.)*

### Representative Misclassified Utterances

| Utterance | True Intent | Predicted Intent | Confidence |
| --- | --- | --- | ---: |
| `will i be able to schedule a reservation at 4 seasons in los angeles` | `accept_reservations` | `confirm_reservation` | 0.4775 |
| `did i add salt to my shopping list` | `shopping_list` | `shopping_list_update` | 0.6172 |
| `did i put cutting the grass on my todo list` | `todo_list` | `todo_list_update` | 0.5146 |
| `when did i change my oil` | `last_maintenance` | `oil_change_when` | 0.5667 |
| `how many grams of sodium are in potato chips` | `nutrition_info` | `calories` | 0.6295 |
| `tell me about the chase credit card application process` | `new_card` | `application_status` | 0.7927 |
| `help me change my account` | `change_accent` | `freeze_account` | 0.6120 |
| `how do i ask about the weather in chinese` | `translate` | `weather` | 0.7541 |

### Likely Causes

Most validation errors occur between near-duplicate intent pairs inside the same domain where subtle phrasing distinguishes read vs. write or general vs. specific queries (e.g., `shopping_list` vs. `shopping_list_update`, `todo_list` vs. `todo_list_update`, `accept_reservations` vs. `confirm_reservation`, and `last_maintenance` vs. `oil_change_when`). In list-checking questions such as *"did i add salt to my shopping list"*, the verb *"add"* triggers the update intent even though the speaker is checking list contents. Similarly, domain-specific keywords pull multi-clause utterances toward a stronger lexical neighbor, such as *"weather"* dominating *"in chinese"* in `translate -> weather`, or *"application"* pulling `new_card` toward `application_status`. A small share of errors also stems from source-dataset typos and label noise (for instance, *"help me change my account"* labeled `change_accent`, where "account" was likely intended as "accent").

### Descriptive Confidence Summary (Validation)

Reported purely as descriptive statistics from the exported validation CSV (OOD scoring and threshold selection are handled in a separate module):

- Mean maximum softmax confidence on known validation rows (`n = 3,000`): **`0.7030`** (correctly classified: `0.7235`; misclassified: `0.3790`).
- Mean maximum softmax confidence on OOS validation rows (`n = 100`): **`0.1975`**.

## Reproducibility

| Item | Value |
| --- | --- |
| Git commit (at training time) | `81aa011ee72de0747a02f90029f4062c52d79c7e` |
| Random seed | `42` |
| Pretrained model revision | `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| Python | `3.13.12` |
| PyTorch | `2.11.0+cu128` |
| Transformers | `5.27.1` |
| Accelerate | `1.16.0` |
| Train split fingerprint | `856c9083ff5cc7f9` |
| Validation split fingerprint | `d6f7ca8e5307b664` |
| Test split fingerprint | `57ba29a2c365a450` |
| Saved weights file | `model.safetensors` |
| Saved weights SHA-256 | `20179ed29b34e8eaa64fbbd573177f9ceafdad9ba03629f3d95812b27f69fb4a` |

## Model Handoff

Model weights are git-ignored (`artifacts/models/` is excluded from version control) and must be shared outside Git.

- **Shared model link: TBD**

Expected contents of `artifacts/models/distilbert/` (~269 MB total):

- `model.safetensors` (~268.3 MB) — fine-tuned classifier weights
- `config.json` — model architecture and `id2label` / `label2id` mappings
- `label_mapping.json` — contiguous-to-original label maps, `class_ids`, `oos_label_id`, tokenizer settings
- `tokenizer.json` and `tokenizer_config.json` — saved DistilBERT fast tokenizer
- `training_args.bin` — serialized Trainer arguments

Verify integrity after download by checking the SHA-256 hash of `model.safetensors` against `distilbert_metadata.json` (`20179ed29b34e8eaa64fbbd573177f9ceafdad9ba03629f3d95812b27f69fb4a`).

## Known Limitations

- **Single run / single seed (`42`)**: No multi-seed variance estimate has been measured yet.
- **No hyperparameter tuning**: Trained once with the default `configs/distilbert.yaml` settings (3 epochs, `lr=2e-5`); validation loss and macro F1 were still improving through epoch 3.
- **No OOD detection or calibration here**: This classifier only outputs 150-class known-intent logits and softmax probabilities. OOD scoring, calibration, and threshold selection are performed separately on the exported validation artifacts, and the test split remains untouched.
