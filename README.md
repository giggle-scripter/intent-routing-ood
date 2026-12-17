# Intent Routing with Out-of-Distribution Detection

## Overview

The system classifies requests into 150 supported intents. The classical baseline returns a
known intent and its probabilities; rejecting out-of-scope (OOS) requests is a later milestone.

## Dataset and Experimental Protocol

The shared loader uses CLINC150 (`clinc/clinc_oos`, `plus`) and preserves its original splits.
See [dataset documentation](data/README.md) for label mappings, counts, and loader usage.

The baseline is fit only on the 15,000 known-intent training examples. OOS training rows are
excluded from both TF-IDF fitting and classifier fitting. Validation metrics use only the 3,000
known validation examples; validation predictions include all 3,100 rows, including 100 OOS
examples, for the later OOD milestone. Test metrics use only the 4,500 known test examples.
The test split is not used to tune the model. No OOD threshold or OOD metrics are implemented
in this baseline. The frozen known-test evaluation uses the TF-IDF + LogisticRegression
configuration in `configs/baseline.yaml` with `random_state=42`; its checkpoint SHA-256 is
`5b88406b8da2df9e8244a2d7b3a7cd5f13a026431d51b7e0b8c553a67ebedfef`.

## Environment and Training

Use Python 3.13 from the project root. On macOS or Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m src.train_baseline --mode train
python -m src.train_baseline --mode export --split validation
python -m src.train_baseline --mode eval-test
```

In Windows PowerShell, create and activate the environment with `py -3.13 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1`, then run the same pip install and training commands.
If the Windows launcher cannot find a pyenv-win installation, check that
`& (pyenv which python) --version` reports Python 3.13 and use
`& (pyenv which python) -m venv .venv` to create the environment.
Training loads the shared dataset through `src.data`, fits the configured TF-IDF + Logistic
Regression pipeline, evaluates validation known rows only, and writes:

- `artifacts/models/baseline.joblib` - fitted pipeline, ignored by Git.
- `artifacts/results/baseline_metrics.json` - known-intent validation metrics and preserved test metrics.
- `artifacts/results/baseline_metadata.json` - checkpoint hash, git commit, dataset fingerprints,
  parameters, class order, software versions, training time, and artifact paths.
- `artifacts/results/baseline_val_predictions.csv` - all 3,100 validation rows.
- `artifacts/results/baseline_val_outputs.npz` - full validation probability matrix.

The default `train` command does not evaluate test. Export commands load the existing checkpoint,
do not call `fit()`, and write only the requested split. The test export contains all 5,500 test
rows and is not part of the routine workflow.

TF-IDF settings are in `configs/baseline.yaml`: lowercase text, unigram/bigram features,
`min_df=2`, up to 50,000 features, and sublinear term frequency. Logistic Regression uses
`max_iter=2000`, the `lbfgs` solver, and random seed 42.

## Final Full Test Export — Gated

Exporting the full 5,500-row test split (4,500 known-intent and 1,000 OOS samples) is a final,
gated step. Run this only after M3 has frozen OOD thresholds using the validation split:

```bash
python -m src.train_baseline --mode export --split test --confirm-test-frozen
```

## Loading and Predicting

The saved joblib pipeline accepts raw text and returns predicted original dataset label IDs.
`predict_proba` returns probabilities in the class order exposed by the classifier; never assume
that probability column `i` means label ID `i`.

```python
import joblib
import numpy as np

pipeline = joblib.load("artifacts/models/baseline.joblib")
texts = ["what is my account balance"]

predicted_label_ids = pipeline.predict(texts)
probabilities = pipeline.predict_proba(texts)
class_ids = pipeline.named_steps["classifier"].classes_
top_label_ids = class_ids[np.argmax(probabilities, axis=1)]
confidence = probabilities.max(axis=1)
```

`predicted_label_ids` and `top_label_ids` are original label IDs. To get intent names, map them
through `load_clinc150()["metadata"]["label_id_to_name"]`. The baseline does not reject any
request; `confidence` is the maximum known-intent probability, not a threshold decision.

Prediction CSV files use this schema: `split`, `sample_id`, `text`, `true_label`,
`true_label_name`, `is_ood`, `predicted_label`, `predicted_label_name`, and `confidence`.
`sample_id` is the row position in the original split. The NPZ files contain `sample_ids`,
`class_ids`, and `probabilities`. They use unrounded float probabilities and the same row order
as the CSV. NPZ shapes are `(3100, 150)` for validation and `(5500, 150)` for test.

Probability column `i` corresponds to `class_ids[i]` in `clf.classes_`; `class_ids` and
`baseline_metadata.json.class_order` use this same convention. Load NPZ files with
`numpy.load(path, allow_pickle=False)`.

Exported CSV and NPZ prediction artifacts are ignored by Git under
`artifacts/results/*_predictions.csv` and `artifacts/results/*_outputs.npz`.

## Baseline Results

Results from the recorded run (Python 3.13.5, scikit-learn 1.10.0):

| Split | Evaluated samples | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Validation, known only | 3,000 | 0.8833 | 0.8827 |
| Test, known only | 4,500 | 0.8893 | 0.8883 |

The fit took about 4.01 seconds in that run; elapsed time depends on the machine. The known-only test metrics were evaluated on 2026-12-14 and were not used for tuning. Exact values,
split fingerprints, and effective estimator parameters are recorded in `artifacts/results/`.
The known-only test score is bound to the frozen checkpoint SHA-256 documented above.

## Validation Error Analysis

This analysis uses only the known-intent portion of validation: 350 of 3,000 examples were
misclassified. Each known intent has 20 validation examples. The lowest per-intent F1 scores were:

| Intent | F1 |
| --- | ---: |
| `cancel` | 0.522 |
| `change_user_name` | 0.606 |
| `distance` | 0.645 |
| `cancel_reservation` | 0.667 |
| `current_location` | 0.684 |

Most frequent directional confusions included `change_user_name` -> `user_name` (6 examples),
`insurance` -> `insurance_change` (6), `current_location` -> `share_location` (5),
`how_old_are_you` -> `where_are_you_from` (5), and `taxes` -> `income` (4). Eight representative
validation errors:

| True intent -> predicted intent | Utterance |
| --- | --- |
| `change_user_name` -> `user_name` | `my name is jason` |
| `insurance` -> `insurance_change` | `what is covered under my insurance` |
| `current_location` -> `share_location` | `give me my gps coordinates` |
| `how_old_are_you` -> `where_are_you_from` | `were you born in the 80s` |
| `taxes` -> `income` | `how much am i being taxed` |
| `report_fraud` -> `damaged_card` | `looks like my card is being used by someone else, report it` |
| `credit_limit_change` -> `credit_limit` | `how can up my credit limit` |
| `cancel` -> `cancel_reservation` | `whats the procedure to cancel it` |

These errors commonly involve overlapping vocabulary but a different requested action or
relationship. Unigram/bigram TF-IDF has no broader conversational context to separate, for
example, asking for a current name from changing it, or reporting card fraud from a damaged card.
This is consistent with the EDA's ambiguous boundaries between `whisper_mode` and
`change_volume` (`turn up your volume`) and between `todo_list` and `reminder`
(`what is on my to do list`). EDA also found exact utterances shared across splits, including
some with different labels; those ambiguous labels cannot be resolved from text alone and can
make validation scores noisy. The original splits are retained, and this analysis is descriptive,
not an additional tuning step.

## Project Structure

| Directory | Purpose |
| --- | --- |
| `configs/` | Experiment settings. |
| `data/` | Dataset documentation and local raw/processed data. |
| `notebooks/` | Exploratory data analysis and small experiments. |
| `src/` | Data loading, baseline training, evaluation, and inference modules. |
| `artifacts/` | Local models, experiment results, and figures. |
| `tests/` | Unit tests for data loading and baseline behavior. |

## DistilBERT Quick Start

Install the deep-learning dependencies using the [DistilBERT setup guide](docs/distilbert.md#deep-learning-setup).
From the project root in PowerShell, run the following commands to train and export validation predictions.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m src.train_transformer --config configs/distilbert.yaml
& $python -m src.train_transformer --mode export --model-dir artifacts/models/distilbert --split validation --results-dir artifacts/results
```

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

The CLI checks the original texts and labels against the shared CLINC150 `plus` loader. It
matches checkpoint SHA-256, class order, and dataset fingerprints. The baseline metadata must
include its validation export record. For DistilBERT metadata without per-split export records,
use the CSV/NPZ and checkpoint together from the same trusted handoff. Matching the checkpoint
hash and the data schema alone cannot prove which checkpoint generated an arbitrary NPZ.

Raw MSP, entropy, and margin each get their own threshold. For DistilBERT, `--temperature-scaling`
fits a positive temperature by minimizing NLL on the 3,000 known validation rows, applies it to
the full 3,100 rows, and fits a separate calibrated MSP threshold. The frozen config records
calibration status and known-only NLL/ECE. A failed optimizer is reported without a calibrated
detector entry.

Fit writes `{model}_ood_config.json`, `{model}_ood_validation_metrics.json`,
`{model}_ood_validation_predictions.csv`, and `{model}_ood_threshold_sweep.csv`. Sample-level CSV
files are Git-ignored. The reusable plot helpers return Matplotlib axes for use in M3-B and M3-C.

### M3-B baseline validation

Use the trusted M2 handoff. Keep `baseline.joblib` under `artifacts/models/` and keep
`baseline_metrics.json`, `baseline_metadata.json`, `baseline_val_predictions.csv`, and
`baseline_val_outputs.npz` together under `artifacts/results/`. Verification requires all 3,100
original validation rows, confirms the local checkpoint SHA-256 against the export metadata,
and compares the known-only accuracy and macro F1 against M2. The evaluator reads the exported
probabilities and hashes the checkpoint file without deserializing it.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m src.evaluate_ood --model baseline --mode verify
& $python -m src.evaluate_ood --model baseline --mode fit
Get-Content artifacts/results/baseline_ood_validation_metrics.json
Get-Content artifacts/results/baseline_ood_config.json
Import-Csv artifacts/results/baseline_ood_validation_errors.csv | Group-Object method,error_type
```

Run `fit` after `verify` succeeds. The report includes B-Closed (accept all), B-MSP, B-Entropy,
and B-Margin. MSP stays the reference. The best validation method is selected by OOD F1, then
lower known rejection rate, then MSP, entropy, margin in that order. Each scored method keeps
its own threshold in the frozen JSON. B-Closed has no threshold, score, or ranking metrics.

`fit` also writes five `baseline_ood_*.png` figures under `artifacts/figures/` and an ignored
sample-level error CSV. The plots cover score distributions, ROC, precision-recall, threshold
sweeps, and the MSP confusion matrix. The error CSV keeps up to five examples per group and
scored method. Cases classified correctly but rejected also count toward known rejections.

### M3-C DistilBERT validation

Verify the M4 handoff, then fit the raw detectors and temperature-scaled MSP on validation.
The [M3-C guide](docs/distilbert_ood.md) covers the handoff, calibration comparison, outputs, and
frozen test procedure.

```powershell
& $python -m src.evaluate_ood --model distilbert --mode verify
& $python -m src.evaluate_ood --model distilbert --mode fit --temperature-scaling
```

### Later, evaluate frozen settings

After both validation experiments are complete and the team has frozen checkpoints, methods,
temperature and thresholds, obtain the full 5,500-row test CSV/NPZ for each model. Use the same
checkpoint as validation and the matching metadata. Baseline metadata must include a test export
record. The test operation reads the frozen config and writes separate test metrics and
predictions without fitting. Use `--frozen-config` to point to a reviewed JSON at another path.

For the baseline, verify the trusted checkpoint against the frozen config before exporting
the full test split. The M2 exporter adds test provenance to its metadata and preserves its
historical known-only test metrics. Keep those metrics separate from the full OOD test report.

```powershell
$frozen = Get-Content -Raw artifacts/results/baseline_ood_config.json | ConvertFrom-Json
$checkpoint = Get-FileHash artifacts/models/baseline.joblib -Algorithm SHA256
if ($checkpoint.Hash -ine $frozen.checkpoint_sha256) { throw 'Frozen checkpoint mismatch' }
& $python -m src.train_baseline --mode export --split test --confirm-test-frozen
```

```powershell
& $python -m src.evaluate_ood --model baseline --mode evaluate --confirm-test-frozen
& $python -m src.evaluate_ood --model distilbert --mode evaluate --confirm-test-frozen
```

Test writes `{model}_ood_test_metrics.json` and `{model}_ood_test_predictions.csv`. Metrics
include binary OOD detection and end-to-end intent routing. Undefined values such as accepted-known
accuracy when no known query is accepted are stored as JSON `null`.

## Current Status and Next Steps

The CLINC150 loader, EDA, TF-IDF + Logistic Regression baseline, validation outputs, synthetic
tests, and DistilBERT validation run are complete. The DistilBERT classifier uses
`distilbert/distilbert-base-uncased` on the 150 known intents; its validation result is accuracy
`0.9620` and macro F1 `0.9618` for 3,000 known examples (`lr=3e-5`, best epoch 5). See
[DistilBERT documentation](docs/distilbert.md) for setup, inference, output contract, and
evaluation guardrails.

The shared OOD core (M3-A) and baseline validation results (M3-B) are available. Next, run
DistilBERT OOD validation (M3-C), compare models, conduct final error analysis, and integrate the
inference/demo flow. Full test export remains gated until M3 has frozen the validation settings.
