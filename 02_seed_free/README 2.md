# Project 2 — Seed-free graph matching

## Setup
Run from the `02_seed_free` directory. Use the supplied `environment.yml` and Python 3.11. The experiments were run with Python 3.11.18 on Windows. If the shared environment already exists, skip creation.

```sh
conda env create -f environment.yml
conda activate privacy_projects
```

## Reproduction
Run in this order:

```sh
python seed_free.py
python confidence_evaluation.py
python predict_test.py
python predict_test.py --verify-only
```

The first two commands use only `student/seed_free/train` and `student/seed_free/val` and their ground truth for evaluation. The final method is documented in `frozen_settings.json`; do not alter it using Test results. The prediction script uses only Test node and edge files and the frozen configuration. The verification-only command reads saved predictions and valid node lists without regenerating predictions.

## Files
- `seed_free.py`: graph loading, degree baseline, structural features, assignment, evaluation.
- `confidence_evaluation.py`: margin analysis and threshold comparison.
- `predict_test.py`: frozen prediction generation and saved-file checks.
- `frozen_settings.json`: selected method (11 features, joint z-score, Euclidean cost, Hungarian assignment, no rejection).
- `results/initial_results.csv`: 72 per-instance baseline and structural evaluations.
- `results/threshold_results.csv`, `threshold_summary.csv`: 216 threshold evaluations and validation macro summary.
- `results/confidence_analysis.csv`, `confidence_summary.csv`: match-level diagnostic results.
- `results/test_prediction_summary.csv`: Test coverage and runtime.
- `results/test_predictions/<instance>/predictions.csv`: 18 files, exactly `node_a,node_b`.
- `project2_report.md`: methodology, results and limitations.

Keep the original instructor data in `student/seed_free/`. No other project's seeds or mappings are needed. Expected verification: 18 files, 11,400 pairs, unique and valid node IDs in both columns, full coverage. Hidden Test accuracy is not available. Timings vary by machine.
