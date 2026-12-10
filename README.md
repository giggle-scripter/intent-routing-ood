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
in this baseline.

## Environment and Training

Use Python 3.13 from the project root. On macOS or Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m src.train_baseline
```

In Windows PowerShell, create and activate the environment with `py -3.13 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1`, then run the same pip install and training commands.
Training loads the shared dataset through `src.data`, fits the configured TF-IDF + Logistic
Regression pipeline, and writes:

- `artifacts/models/baseline.joblib` - fitted pipeline, ignored by Git.
- `artifacts/results/baseline_metrics.json` - known-intent validation and test metrics.
- `artifacts/results/baseline_metadata.json` - dataset fingerprints, parameters, class order,
	software versions, and training time.
- `artifacts/results/baseline_val_predictions.csv` - all validation predictions, ignored by Git
	because it contains utterance text.

TF-IDF settings are in `configs/baseline.yaml`: lowercase text, unigram/bigram features,
`min_df=2`, up to 50,000 features, and sublinear term frequency. Logistic Regression uses
`max_iter=2000`, the `lbfgs` solver, and random seed 42.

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

The validation CSV uses this schema: `split`, `sample_id`, `text`, `true_label`,
`true_label_name`, `is_ood`, `predicted_label`, `predicted_label_name`, and `confidence`.
`sample_id` is the row position in the original validation split. The probability is retained
without an early rounding step. Model `classes_` in `baseline_metadata.json` documents the
probability column order.

## Baseline Results

Results from the recorded run (Python 3.13.5, scikit-learn 1.10.0):

| Split | Evaluated samples | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Validation, known only | 3,000 | 0.8833 | 0.8827 |
| Test, known only | 4,500 | 0.8893 | 0.8883 |

The fit took about 3.50 seconds in that run; elapsed time depends on the machine. Exact values,
split fingerprints, and effective estimator parameters are recorded in `artifacts/results/`.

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

## Current Status and Next Steps

The CLINC150 loader, EDA, TF-IDF + Logistic Regression baseline, validation outputs, and
synthetic unit tests are complete. Next: implement validation-selected OOD detection, then compare
with a fine-tuned DistilBERT model and conduct the final error analysis.
