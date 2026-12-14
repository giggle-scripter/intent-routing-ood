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
| `training` | `num_train_epochs` | `5` | Fine-tuning epochs on known train split (tuned from `3`) |
| `training` | `learning_rate` | `3e-5` | Peak learning rate (tuned from `2e-5`) |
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
| Accuracy | `0.9620` (2,886 / 3,000) |
| Macro F1 | `0.9618` |
| Macro Precision | `0.9650` |
| Macro Recall | `0.9620` |
| Weighted F1 | `0.9618` |
| Validation Loss | `0.1854` |
| Best Epoch | `5.0` (checkpoint `checkpoint-4690`) |
| Training Time | `271.4 s` (~4.5 min; total CLI wall time `284 s`) |
| Device | `cuda` (`NVIDIA GeForce RTX 4060 Ti`, fp16) |

Recomputing accuracy and macro F1 in `float32` from `distilbert_val_predictions.csv` (known rows only) matches `distilbert_metrics.json` exactly (`0.962000` accuracy, `0.961819` macro F1).

### Per-Epoch Validation Progression

| Epoch | Global Step | Eval Loss | Accuracy | Macro F1 | Macro Precision | Macro Recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 938 | `1.1643` | `0.8657` | `0.8577` | `0.8844` | `0.8657` |
| 2 | 1,876 | `0.2692` | `0.9457` | `0.9453` | `0.9509` | `0.9457` |
| 3 | 2,814 | `0.1889` | `0.9580` | `0.9577` | `0.9613` | `0.9580` |
| 4 | 3,752 | `0.1856` | `0.9613` | `0.9611` | `0.9644` | `0.9613` |
| 5 | 4,690 | `0.1854` | `0.9620` | `0.9618` | `0.9650` | `0.9620` |

## Hyperparameter Tuning

The initial official baseline (`lr = 2e-5`, `3` epochs) had not converged: the best checkpoint was the final epoch, with validation macro F1 still rising (`0.8169 -> 0.9281 -> 0.9400`) and validation loss still falling steeply (`1.9968 -> 0.7097 -> 0.4974`).

A small validation-only sweep evaluated learning rates `{2e-5, 3e-5, 5e-5}` for `5` epochs (`configs/tuning/distilbert_lr{2e-5,3e-5,5e-5}_ep5.yaml`, results in `artifacts/results/tuning/<run>/`), keeping seed `42` and all other hyperparameters identical to `configs/distilbert.yaml`. Selection used known-intent validation macro F1 only (from each run's `load_best_model_at_end` checkpoint), with tie-breaking (`|diff| < 0.001`) preferring fewer configured epochs and then a lower learning rate. The held-out test split remained untouched throughout.

| Config | LR | Epochs | Best Epoch | Best Val Macro F1 | Val Accuracy | Eval Loss (Best) | Per-Epoch Macro F1 | Train Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Baseline (`configs/distilbert.yaml`, pre-tuning) | `2e-5` | 3 | 3.0 | `0.9400` (`0.939961`) | `0.9407` | `0.4974` | `0.8169, 0.9281, 0.9400` | `164.6 s` |
| `distilbert_lr2e-5_ep5` | `2e-5` | 5 | 5.0 | `0.9588` (`0.958821`) | `0.9590` | `0.2027` | `0.7926, 0.9285, 0.9497, 0.9568, 0.9588` | `274.4 s` |
| **`distilbert_lr3e-5_ep5` (Winner)** | **`3e-5`** | **5** | **5.0** | **`0.9618` (`0.961819`)** | **`0.9620`** | **`0.1854`** | **`0.8577, 0.9453, 0.9577, 0.9611, 0.9618`** | **`270.8 s`** |
| `distilbert_lr5e-5_ep5` | `5e-5` | 5 | 4.0 | `0.9621` (`0.962050`) | `0.9623` | `0.1896` | `0.9115, 0.9536, 0.9605, 0.9621, 0.9618` | `270.7 s` |

**Selection rationale:** All three 5-epoch runs improved substantially over the 3-epoch baseline (`+0.0189` to `+0.0221` macro F1). The top two runs (`lr = 5e-5` at `0.962050` and `lr = 3e-5` at `0.961819`) tied within `< 0.001` (`|diff| = 0.000231`, a 1-sample difference out of 3,000) and share the same configured epoch count (`5`). By the lower-LR tie-breaker, `distilbert_lr3e-5_ep5` won; it also achieved the lowest validation loss (`0.1854` vs. `0.1896`) and converged smoothly without epoch-5 degradation.

**Official configuration update (before -> after):**
- `training.learning_rate`: `0.00002` (`2e-5`) -> `0.00003` (`3e-5`)
- `training.num_train_epochs`: `3` -> `5`

Re-running the official training pipeline with the updated `configs/distilbert.yaml` reproduced the winning tuning run exactly (`val_macro_f1 = 0.961819`, `val_accuracy = 0.962000`, `eval_loss = 0.185368`, identical `model.safetensors` SHA-256).

### Token-Length and Truncation Statistics

Computed on untruncated `distilbert/distilbert-base-uncased` token lengths against `max_length = 64`:

| Split (Known) | Samples | Min | Mean | p50 | p90 | p95 | p99 | Max | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 15,000 | 3 | 11.04 | 11 | 16 | 18 | 21 | 33 | 0 (0.0%) |
| Validation | 3,000 | 3 | 10.97 | 11 | 16 | 18 | 23 | 29 | 0 (0.0%) |

No utterances were truncated in either split at `max_length = 64`.

## Error Analysis

Analysis is restricted to the 3,000 known-intent validation rows (`is_ood == False`), where the tuned classifier made 114 errors (`accuracy = 0.9620`), down from 178 errors (`accuracy = 0.9407`) in the 3-epoch baseline.

### 10 Lowest-F1 Intents

| Intent | F1 | Precision | Recall | Support |
| --- | ---: | ---: | ---: | ---: |
| `restaurant_reservation` | 0.7778 | 0.8750 | 0.7000 | 20 |
| `what_can_i_ask_you` | 0.8333 | 0.7143 | 1.0000 | 20 |
| `nutrition_info` | 0.8571 | 1.0000 | 0.7500 | 20 |
| `reminder` | 0.8571 | 1.0000 | 0.7500 | 20 |
| `todo_list` | 0.8780 | 0.8571 | 0.9000 | 20 |
| `income` | 0.8837 | 0.8261 | 0.9500 | 20 |
| `oil_change_when` | 0.8837 | 0.8261 | 0.9500 | 20 |
| `change_accent` | 0.8889 | 1.0000 | 0.8000 | 20 |
| `expiration_date` | 0.8889 | 1.0000 | 0.8000 | 20 |
| `freeze_account` | 0.8889 | 0.8000 | 1.0000 | 20 |

*(Note: `payday` and `rewards_balance` are also tied at F1 `0.8889`.)*

### Top 10 Confused Pairs (True -> Predicted)

| True Intent | Predicted Intent | Count |
| --- | --- | ---: |
| `change_accent` | `freeze_account` | 3 |
| `expiration_date` | `replacement_card_duration` | 3 |
| `redeem_rewards` | `rewards_balance` | 3 |
| `account_blocked` | `freeze_account` | 2 |
| `last_maintenance` | `oil_change_when` | 2 |
| `nutrition_info` | `ingredient_substitution` | 2 |
| `order_status` | `order` | 2 |
| `payday` | `bill_due` | 2 |
| `payday` | `income` | 2 |
| `reminder` | `todo_list` | 2 |

*(Note: `reminder -> what_can_i_ask_you`, `repeat -> what_can_i_ask_you`, `restaurant_reservation -> change_ai_name`, `rollover_401k -> carry_on`, and `schedule_maintenance -> oil_change_when` are also tied at count 2.)*

### Representative Misclassified Utterances

| Utterance | True Intent | Predicted Intent | Confidence |
| --- | --- | --- | ---: |
| `help me change my account` | `change_accent` | `freeze_account` | 0.9864 |
| `my card will work until what month` | `expiration_date` | `replacement_card_duration` | 0.8984 |
| `how do i get my rewards from my visa card` | `redeem_rewards` | `rewards_balance` | 0.9700 |
| `need help with frozen bank account` | `account_blocked` | `freeze_account` | 0.9768 |
| `how long since i swapped oil` | `last_maintenance` | `oil_change_when` | 0.8158 |
| `what is on my to do list` | `reminder` | `todo_list` | 0.9960 |
| `what is my pay` | `payday` | `income` | 0.9940 |
| `how do i ask about the weather in chinese` | `translate` | `weather` | 0.9825 |

### Likely Causes

With 5 epochs at `lr = 3e-5`, many of the 3-epoch under-training confusions (such as `accept_reservations -> confirm_reservation` and `shopping_list -> shopping_list_update`) largely disappeared. The remaining 114 errors concentrate in genuinely overlapping fine-grained intent pairs within the same domain (`expiration_date` vs. `replacement_card_duration`, `redeem_rewards` vs. `rewards_balance`, `account_blocked` vs. `freeze_account`, `payday` vs. `income`/`bill_due`, and `last_maintenance`/`schedule_maintenance` vs. `oil_change_when`). A noticeable share of the highest-confidence errors also reflects source-dataset typos or noisy gold labels—for example, *"help me change my account"* and *"i need to change my account"* labeled `change_accent` (likely intended as "accent"), *"what is on my to do list"* labeled `reminder`, and *"allow me to turn on the lights"* labeled `restaurant_reservation`.

### Descriptive Confidence Summary (Validation)

Reported purely as descriptive statistics from the exported validation CSV (OOD scoring and threshold selection are handled in a separate module):

- Mean maximum softmax confidence on known validation rows (`n = 3,000`): **`0.9755`** (correctly classified: `0.9848`; misclassified: `0.7408`).
- Mean maximum softmax confidence on OOS validation rows (`n = 100`): **`0.5190`**.

Compared with the under-converged 3-epoch baseline (known `0.7030` vs. OOS `0.1975`), the converged 5-epoch model produces sharper softmax distributions while retaining a `0.4565` mean confidence separation between known and OOS validation queries; calibration and OOD thresholding remain in the separate OOD module.

## Reproducibility

| Item | Value |
| --- | --- |
| Git commit (at training time) | `5aebd5b564755652bc73ced3a1fe3fa6537f781e` |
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
| Saved weights SHA-256 | `47d80cbe52b579631ff19b3ceceed1cb1f07126b679c3c0d4baaae6dd9ddbe3f` |

## Model Handoff

Model weights are git-ignored (`artifacts/models/` is excluded from version control) and must be shared outside Git.

- **Shared model link:** [distilbert_handoff.zip](https://drive.google.com/file/d/19USIo99HlfNucOHTNik92FXOA11H3V5Y/view?usp=sharing) (~251 MB, SHA-256 `141e0d4ee6972d08227161ae622a92fb5dc27734b69d8de18922c2114c909d18`)

Extract the archive at the repository root. Paths inside it mirror the repository layout:

- `artifacts/models/distilbert/model.safetensors` — fine-tuned classifier weights
- `artifacts/models/distilbert/config.json` — model architecture and `id2label` / `label2id` mappings
- `artifacts/models/distilbert/label_mapping.json` — contiguous-to-original label maps, `class_ids`, `oos_label_id`, tokenizer settings
- `artifacts/models/distilbert/tokenizer.json` and `tokenizer_config.json` — saved DistilBERT fast tokenizer
- `artifacts/results/distilbert_val_predictions.csv` and `distilbert_val_outputs.npz` — full validation predictions, probabilities and logits
- `artifacts/results/distilbert_metrics.json` and `distilbert_metadata.json` — same files as in the repository

After extraction, the model loads with `load_transformer("artifacts/models/distilbert")` and the export command above works without retraining.

Verify integrity after download by checking the SHA-256 hash of `model.safetensors` against `distilbert_metadata.json` (`47d80cbe52b579631ff19b3ceceed1cb1f07126b679c3c0d4baaae6dd9ddbe3f`).

## Known Limitations

- **Single run / single seed (`42`)**: No multi-seed variance estimate has been measured yet.
- **Limited hyperparameter search**: Validation-only tuning covered learning rates `{2e-5, 3e-5, 5e-5}` and `3–5` epochs; other hyperparameters (batch size, warmup fraction, weight decay, dropout) remained at their defaults.
- **No OOD detection or calibration here**: This classifier only outputs 150-class known-intent logits and softmax probabilities. OOD scoring, calibration, and threshold selection are performed separately on the exported validation artifacts, and the test split remains untouched.
