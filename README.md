# Industrial Predictive Maintenance Lab

[![Verification](https://github.com/hrushikeshgalagali/predictive-maintenance-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hrushikeshgalagali/predictive-maintenance-lab/actions/workflows/ci.yml)

Random forest fault classification on explicitly synthetic machine telemetry, with machine-level held-out validation to avoid leakage across the same machine.

**Provenance:** New AI-assisted portfolio project prepared for Hrushikesh Galagali to study, extend and demonstrate.

## Architecture
Seeded sensor generator → group-aware train/test split → random forest → confusion matrix and classification report.

## Run and test
```sh
pip install -r requirements.txt
python -m unittest -v
python maintenance.py
```

## Scope and limitations
Synthetic labels and features are intentionally correlated; performance does not imply actual industrial fault detection. No remaining useful life prediction.

See [interview guide](docs/INTERVIEW.md). No claim of hardware deployment or personal authorship of AI-generated implementation.

## License
MIT for this new implementation. See LICENSE.

## Verification
See TEST_RESULTS.txt for local run. The GitHub Actions verification workflow passed on the initial published implementation.

## Observed demonstration
The seeded synthetic split held out 15 machines (1,500 samples), with 45 training machines. Accuracy 99.0%; fault recall 97.0%; 6 false negatives, 9 false positives. These are synthetic-only results; see results.json.

## Operating point and sensor-shift study

```sh
python operating_point.py --output evidence
```

The second experiment uses **36 training, 12 validation and 12 test machines**, with no overlap. A weighted error cost (missed fault = 5, false alarm = 1, illustrative only) selects the score threshold on validation machines; the test set is never used to choose it. This does not calibrate the model's probabilities. The shifted evaluation adds fixed offsets and seeded noise to the existing synthetic test features without changing labels.

[Verified CI run 51913522943](https://github.com/hrushikeshgalagali/predictive-maintenance-lab/actions/runs/51913522943) passed all eight tests and generated `operating-point-evaluation` (JSON, plot, dependency versions).

| Held-out case (1,200 synthetic samples) | Threshold | Missed faults | False alarms | Fault recall | Cost |
|---|---:|---:|---:|---:|---:|
| Nominal, default | 0.50 | 2 | 11 | 98.71% | 21 |
| Nominal, validation-selected | 0.23 | 2 | 28 | 98.71% | 38 |
| Shifted sensors, selected | 0.23 | 0 | 125 | 100% | 125 |

The validation-selected threshold minimized validation cost, **but did not beat the default on held-out machines**. Sensor shift substantially increased false alarms. Nominal/shifted ROC-AUC was 0.9993/0.9953; Brier score was 0.0089/0.0388. The high synthetic AUC does not establish industrial performance. This study is a reproducible illustration of model selection uncertainty and domain shift, not a claim of deployment readiness.
