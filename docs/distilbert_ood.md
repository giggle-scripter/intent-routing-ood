# DistilBERT OOD validation and calibration

M3-C evaluates the existing M4 checkpoint from exported arrays on CPU. The model handoff is
documented in [DistilBERT Model Handoff](distilbert.md#model-handoff). Keep the checkpoint and
validation exports from the same trusted bundle. The M4 metadata identifies the best checkpoint
and its weights hash. The current export does not carry a separate checkpoint hash in each NPZ.

## Verify and run on validation

Use PowerShell at the project root. The OOD commands use the classical dependencies. The offline
flag reuses the cached CLINC150 `plus` dataset established during M3-B.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m ruff check src tests
& $python -m pytest -q -rs
```

After the checks, verify the handoff and run the full validation experiment.

```powershell
$previousOffline = $env:HF_HUB_OFFLINE
try {
    $env:HF_HUB_OFFLINE = '1'
    & $python -m src.evaluate_ood --model distilbert --mode verify
    if ($LASTEXITCODE -ne 0) { throw 'M4 handoff verification failed' }
    & $python -m src.evaluate_ood --model distilbert --mode fit --temperature-scaling
    if ($LASTEXITCODE -ne 0) { throw 'M3-C validation fit failed' }
} finally {
    $env:HF_HUB_OFFLINE = $previousOffline
}
```

`verify` checks the checkpoint hash, label maps, dataset fingerprints, and 3,100 validation rows.
The NPZ must contain logits and probabilities of shape `(3100, 150)` in the same class order.
The command also checks that the best checkpoint step in training history maximizes known
validation macro F1 and that the exported known accuracy and macro F1 agree with M4.

`fit` keeps D-Closed, D-MSP, D-Entropy, and D-Margin. With `--temperature-scaling`, it tries
D-TS-MSP and includes it when calibration succeeds. D-MSP remains the reference. The best
successful scored method is chosen by highest OOD F1, lowest known rejection rate, then the fixed
order MSP, entropy, margin, temperature-scaled MSP. D-Closed accepts every input and has null
ranking metrics. In the CLI, omitting `--temperature-scaling` runs the raw methods only.

## Temperature scaling and interpretation

DistilBERT's logits are the scores before softmax. Temperature scaling computes `softmax(z / T)`
with one positive `T`. The optimizer minimizes mean negative log probability of the true known
label on the 3,000 known validation rows. The NLL objective penalizes assigning little
probability to the true label. `class_ids` maps original CLINC150 labels to the correct columns.
Optimizing `log(T)` keeps `T` positive, and the fitter compares the solution with `T = 1`.

Dividing every logit in a row by the same positive value keeps its ordering, so the classifier's
top-1 label stays the same. Probability magnitudes change. D-TS-MSP scores all 3,100 rows using
the calibrated probabilities and fits a separate OOD F1 threshold. NLL and top-label ECE measure
confidence quality on known labels. OOD metrics measure separation and routing on known and OOS
queries, so improved NLL or ECE alone does not imply improved OOD results. The reliability plot
uses the same 15 bins as ECE and omits empty bins.

The MSP comparison uses binary OOD ground truth to label a row `corrected`, `degraded`,
`unchanged_correct`, or `unchanged_incorrect`. It compares decisions after both the temperature
change and the independent threshold fit. Compare the two named entries in `detectors` for
classification, calibration, OOD, and routing metrics. Treat themes in the error examples as
hypotheses to check against the examples and aggregate results.

## Review the outputs

```powershell
Get-Content artifacts/results/distilbert_ood_config.json
Get-Content artifacts/results/distilbert_ood_validation_metrics.json
Get-Content artifacts/results/distilbert_calibration.json
Import-Csv artifacts/results/distilbert_ood_validation_msp_comparison.csv | Group-Object comparison
Import-Csv artifacts/results/distilbert_ood_validation_errors.csv | Group-Object method,error_type
```

| Output | What to check |
| --- | --- |
| `distilbert_ood_config.json` | Checkpoint and dataset identity, M4 selection, chosen method, and one threshold for each scored method. |
| `distilbert_ood_validation_metrics.json` | Binary OOD and routing results, raw confidence statistics, and the counts of each MSP decision change. |
| `distilbert_calibration.json` | Fit split, sample count, optimization status and settings, temperature, and known NLL/ECE before and after. |
| `distilbert_ood_validation_predictions.csv` | 15,500 rows with all five methods. Raw confidence is preserved, and calibrated confidence is present on D-TS-MSP rows. |
| `distilbert_ood_threshold_sweep.csv` | A separate sweep and selected operating point for each scored method. |
| `distilbert_ood_validation_errors.csv` | Up to five representative false positives and false negatives per scored method, including scores and thresholds. |
| `distilbert_ood_validation_msp_comparison.csv` | One row per validation sample when calibration succeeds, with both decisions and thresholds. |

The validation prediction, error, and decision comparison CSVs are Git-ignored. Figures in
`artifacts/figures/` are `distilbert_ood_score_distribution.png`, `distilbert_ood_roc_curve.png`,
`distilbert_ood_pr_curve.png`, `distilbert_ood_threshold_sweep.png`,
`distilbert_ood_confusion_matrix.png`, `distilbert_reliability_diagram.png`, and
`distilbert_confidence_distribution.png`.

If calibration fails, the report records its status and message. The validation prediction CSV
then has 12,400 rows for the four raw methods, the comparison CSV has headers only, and the
confidence plots show the raw series. The same reporting convention applies to a raw-only run,
with status `not_requested`.

## Full test after freezing

Use these commands only after the group has reviewed and frozen the validation config. The first
command exports the 5,500 full test rows from the same DistilBERT model and tokenizer, so it needs
the transformer inference environment documented in the M4 guide. If the team already supplied a
trusted test CSV/NPZ from the same handoff, use those files and run the evaluator directly.

```powershell
$frozen = Get-Content -Raw artifacts/results/distilbert_ood_config.json | ConvertFrom-Json
$checkpoint = Get-FileHash artifacts/models/distilbert/model.safetensors -Algorithm SHA256
if ($checkpoint.Hash -ine $frozen.checkpoint_sha256) { throw 'Frozen checkpoint mismatch' }
& $python -m src.train_transformer --mode export --split test --model-dir artifacts/models/distilbert --results-dir artifacts/results --confirm-test-frozen
if ($LASTEXITCODE -ne 0) { throw 'DistilBERT test export failed' }
& $python -m src.evaluate_ood --model distilbert --mode evaluate --confirm-test-frozen
```

The evaluator reads the saved thresholds and temperature, applies them to test, and saves
`distilbert_ood_test_metrics.json` and `distilbert_ood_test_predictions.csv`. Calibration metrics
for test use only the 4,500 known examples when D-TS-MSP is present.
