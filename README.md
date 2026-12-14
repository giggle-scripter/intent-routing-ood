# Intent Routing with Out-of-Distribution Detection

## Overview

The planned system takes a user query and routes it to a supported intent. It rejects queries
outside the supported intents as out-of-distribution (OOD).

## Dataset

The shared loader uses CLINC150 (`clinc/clinc_oos`) with the `plus` configuration.
It preserves the original splits and exposes known-intent and out-of-scope (OOS) subsets.
The intent classifier will train on known intents, with OOS examples available for separate
OOD validation and evaluation.

Run `python -m src.data` from the project root to load and validate the dataset.
See [dataset documentation](data/README.md) for usage, counts, and label mappings.

## Planned Models

- Classical baseline with TF-IDF and logistic regression, with an optional linear SVM later.
- Fine-tuned DistilBERT.

## OOD Detection

The baseline will use the classifier's maximum predicted probability as its confidence score.
Queries below the threshold will be rejected. The threshold will be selected on the validation
split, and final results will be measured on the test split.

If time permits, possible extensions include energy scores and embedding-distance methods.

## Project Structure

| Directory | Purpose |
| --- | --- |
| `configs/` | Planned experiment settings. |
| `data/` | Dataset documentation and local raw and processed files. |
| `notebooks/` | Exploratory data analysis and small experiments. |
| `src/` | Reusable code for data preparation, training, evaluation, and inference. |
| `artifacts/` | Local models, experiment results, and figures. |
| `tests/` | Test suite directory. |

## Environment

Use **Python 3.13**. From the project root in Windows PowerShell, run the following commands.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

If the Windows launcher cannot find your pyenv-win installation, check that
`& (pyenv which python) --version` reports Python 3.13. Use
`& (pyenv which python) -m venv .venv` for the first step.

## DistilBERT Intent Classifier

Fine-tune DistilBERT (`distilbert/distilbert-base-uncased`) on the 150 known CLINC150 intents and export validation predictions:

```powershell
.\.venv\Scripts\python.exe -m src.train_transformer --config configs/distilbert.yaml
.\.venv\Scripts\python.exe -m src.train_transformer --mode export --model-dir artifacts/models/distilbert --split validation --results-dir artifacts/results
```

Validation result (known intents, `n = 3,000`, `lr = 3e-5`, best epoch 5): **accuracy `0.9620`**, **macro F1 `0.9618`**.
See [DistilBERT documentation](docs/distilbert.md) for deep-learning setup, inference usage, label-mapping rules, output contract, error analysis, and test-export guardrails.

## Current Status

Project structure initialized. The CLINC150 data loader and its validation tests are implemented.

## Next Steps

1. Perform lightweight EDA.
2. Implement the TF-IDF + Logistic Regression baseline.
3. Add confidence-based OOD detection.
4. Fine-tune DistilBERT.
5. Compare models and perform error analysis.
6. Integrate the inference and demo flow.
