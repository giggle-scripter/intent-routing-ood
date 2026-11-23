# Intent Routing with Out-of-Distribution Detection

## Overview

The planned system takes a user query and routes it to a supported intent. It rejects queries
outside the supported intents as out-of-distribution (OOD).

## Dataset

The planned dataset is CLINC150 (`clinc/clinc_oos`). The intent classifier will train on known
intents. Out-of-scope (OOS) examples will be kept separate for OOD validation and evaluation.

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

## Current Status

Project structure initialized.

## Next Steps

1. Implement the CLINC150 data pipeline.
2. Perform lightweight EDA.
3. Implement the TF-IDF + Logistic Regression baseline.
4. Add confidence-based OOD detection.
5. Fine-tune DistilBERT.
6. Compare models and perform error analysis.
7. Integrate the inference and demo flow.
