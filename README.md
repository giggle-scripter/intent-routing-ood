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

M3-A provides a shared evaluator for the baseline and DistilBERT prediction artifacts. It uses
MSP (`1 - max_probability`), normalized entropy, or probability margin. Higher scores indicate
OOD, and a score at or above its threshold is rejected. Each threshold maximizes OOD F1 on
the full validation split. For a tie, prefer lower known rejection, then a higher threshold.
The active settings are in [configs/ood.yaml](configs/ood.yaml). The legacy `ood` block in
`configs/baseline.yaml` remains for classifier compatibility.

### Verify M3-A locally

Run from the project root in Windows PowerShell. The SciPy declaration supports scalar temperature
optimization. The M3-A tests use synthetic artifacts and can run with the classical dependencies.

```powershell
git status
git diff --stat
git diff
git ls-files --others --exclude-standard

$python = '.\.venv\Scripts\python.exe'
& $python --version
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -m compileall src
& $python -m ruff check src tests
& $python -m pytest -q
& $python -m src.evaluate_ood --help
```

### Fit on validation when classifier artifacts are ready

M3-A can be reviewed before either classifier handoff. For an official run, place each
classifier's validation CSV, NPZ and metadata in `artifacts/results/`. The CSV and NPZ must use
the same rows in original order. Baseline NPZ requires `sample_ids`, `class_ids` and
`probabilities`. DistilBERT also requires raw `logits`. The evaluator hashes the matching local
checkpoint file at `artifacts/models/baseline.joblib` or
`artifacts/models/distilbert/model.safetensors`. Alternate paths can be passed via `--csv`,
`--npz`, `--metadata`, and `--checkpoint`.

```powershell
& $python -m src.evaluate_ood --model baseline --mode fit
& $python -m src.evaluate_ood --model distilbert --mode fit --temperature-scaling
```

The CLI checks the original texts and labels against the shared CLINC150 `plus` loader. It
matches checkpoint SHA-256, class order, and dataset fingerprints. The baseline metadata must
include its validation export record. For DistilBERT metadata without per-split export records,
use the CSV/NPZ and checkpoint together from the same trusted handoff. Matching the checkpoint
hash and the data schema alone cannot prove which checkpoint generated an arbitrary NPZ.

Raw MSP, entropy, and margin each get their own threshold. `--temperature-scaling` fits a positive
temperature by minimizing NLL on the 3,000 known validation rows, applies it to the full 3,100
rows, and fits a separate calibrated MSP threshold. The frozen config records calibration status
and known-only NLL/ECE. A failed optimizer is reported without a calibrated detector entry.

Fit writes `{model}_ood_config.json`, `{model}_ood_validation_metrics.json`,
`{model}_ood_validation_predictions.csv`, and `{model}_ood_threshold_sweep.csv`. Sample-level CSV
files are Git-ignored. The reusable plot helpers return Matplotlib axes for use in M3-B and M3-C.

### Later, evaluate frozen settings

After both validation experiments are complete and the team has frozen checkpoints, methods,
temperature and thresholds, obtain the full 5,500-row test CSV/NPZ for each model. Use the same
checkpoint as validation and the matching metadata. Baseline metadata must include a test export
record. The test operation reads the frozen config and writes separate test metrics and
predictions without fitting. Use `--frozen-config` to point to a reviewed JSON at another path.

```powershell
& $python -m src.evaluate_ood --model baseline --mode evaluate --confirm-test-frozen
& $python -m src.evaluate_ood --model distilbert --mode evaluate --confirm-test-frozen
```

Test writes `{model}_ood_test_metrics.json` and `{model}_ood_test_predictions.csv`. Metrics
include binary OOD detection and end-to-end intent routing. Undefined values such as accepted-known
accuracy when no known query is accepted are stored as JSON `null`.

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
