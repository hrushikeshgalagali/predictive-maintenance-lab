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
