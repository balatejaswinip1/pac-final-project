# Project 01 — Seed-based Graph Matching

Privacy Aware Computing | Required project

## Environment and data

Run the commands from `01_seed_based/` in Anaconda Prompt. The supplied `environment.yml` is unchanged. The experiments were executed with Python 3.11.18 on Windows using the `privacy_projects` environment.

```bash
conda env create -f environment.yml
conda activate privacy_projects
```

If the environment already exists, skip its creation. Keep the supplied dataset at `student/seed_based/{train,val,test}/<instance>/`. Training and validation have 27 and 9 graph pairs respectively; Test has 18. Each graph contains 300, 600 or 1,000 nodes.

## Reproduce the experiments

Run in this order to reproduce the development workflow. The submitted `frozen_settings.json` records the settings selected before Test prediction. Do not use Test outputs to change them.

```bash
python seed_based.py --mode demo
python seed_based.py --mode tune
python seed_based.py --mode evaluate
python seed_based.py --mode confidence
python seed_based.py --mode predict
python verify_predictions.py
```

The demo runs a single training instance; tune runs five seed weights on Train/Val at 5% seeds; evaluate compares all three methods at all six seed configurations; confidence analyzes promoted validation matches; predict generates frozen Test predictions. Running these commands overwrites the corresponding output files; timing measurements may differ on another machine. The default mode is `predict`.

## Methods

- Structural baseline: five graph features, joint z-score normalization, Euclidean distance and Hungarian assignment.
- Seed-assisted: adds the Manhattan distance between binary connection fingerprints of corresponding seeds, preserving the supplied seed pairs.
- Iterative: promotes sufficiently confident matches to anchors and repeats assignment, at most five promotion rounds followed by a final assignment if needed.

The selected seed weight is 2.0, confidence margin threshold is 0.5, and minimum shared-anchor connections is 2. These settings are recorded in `frozen_settings.json`; the minimum connection count and feature definitions are fixed in the implementation. No predictions are rejected. Each seed configuration is processed independently.

## Output layout

```text
01_seed_based/
  environment.yml
  seed_based.py
  verify_predictions.py
  frozen_settings.json
  README.md
  student/seed_based/                 # supplied data
  results/
    weight_tuning.csv
    comprehensive_results.csv
    validation_summary.csv
    confidence_analysis.csv
    confidence_summary.csv
    test_prediction_summary.csv
    test_predictions/
      <instance>/<seed_config>/predictions.csv
```

Seed configurations: `random_01`, `random_05`, `random_10`, `degree_01`, `degree_05`, `degree_10`. Every prediction CSV has exactly `node_a,node_b`. The expected verification output is 108 files, 68,400 predicted pairs, full coverage, unique valid node IDs and preservation of original seeds. Test correctness is not measured because ground truth is withheld.

## Results

The iterative method achieved 98.03% macro validation F1 and 97.98% macro unseeded recall across all configurations. At the primary 5% setting, macro unseeded recall was 98.54% across both strategies. See the report for details, experimental limitations and the distinction between validation accuracy and Test coverage.
