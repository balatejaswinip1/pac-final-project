# Project 3 — Membership Inference and Early Stopping

## Environment

Use the supplied `environment.yml` and the supplied `data/digits/digits.csv`. The experiment was executed with Python 3.11.18 in the `privacy_projects` Conda environment. Matplotlib 3.11.2 was additionally installed for plotting; the instructor's environment file was left unchanged.

From the `03_membership_inference` folder, run:

```bash
# Create only if the shared environment does not already exist.
conda env create -f environment.yml
conda activate privacy_projects
python -m pip install matplotlib==3.11.2
python prepare_data.py
python membership_inference.py
python visualize_results.py
```

The training script uses the saved split identifiers and generates all calibration attacks before evaluating any target attack-test sets. Re-running the scripts reproduces the experiment with the fixed configuration, but overwrites the corresponding output files. Preserve the original results before rerunning. Exact runtime depends on hardware; numerical results may vary slightly across library builds.

## Scripts

- `prepare_data.py`: deduplicates the supplied images, creates stratified disjoint splits for seeds 42, 43 and 44, checks isolation, and saves record identifiers and class counts.
- `membership_inference.py`: trains fixed and early-stopped MLPs, fits the shadow attack classifiers, calibrates thresholds, saves the frozen settings, evaluates target models, and computes individual and aggregate metrics.
- `visualize_results.py`: reads saved histories, ROC coordinates and result CSVs to generate eight figures; it does not retrain or tune models.
- `frozen_settings.json`: records the experiment configuration. The training script defines the same settings in its `SETTINGS` dictionary and writes this JSON before training; the JSON is a record, not an independent configuration input.

## Experimental protocol

For each seed, 1,500 distinct images are selected from the supplied CSV. The target train, validation and test sets contain 100 images each. Three disjoint development shadows and one independent calibration shadow each have 100 training, 100 validation and 100 nonmember images. Preprocessing is fitted on each model's training samples only. Target validation data are excluded from attack testing. Both training procedures use the same splits and corresponding initialization seeds.

The target and shadow classifiers are MLPs with hidden layers (64, 32). Fixed training uses 600 epochs; early stopping monitors validation cross-entropy with patience 10 and restores the best checkpoint. Each procedure has a separately trained shadow attack. Thresholds maximize calibration balanced accuracy and are saved before target testing. The empirical TPR at FPR <= 0.05 is calculated from the target ROC without interpolation and is separate from the frozen-threshold operating point.

## Output structure

```text
03_membership_inference/
  environment.yml
  PROJECT_INSTRUCTIONS.txt
  data/digits/digits.csv
  prepare_data.py
  membership_inference.py
  visualize_results.py
  frozen_settings.json
  README.md
  project3_report.md
  results/
    split_manifest.csv
    class_distribution.csv
    calibration_metrics.csv
    individual_results.csv
    summary_results.csv
    seed_42/                       # also seed_43 and seed_44
      split_ids.json
      fixed/                       # also early_stopping
        shadow_1_history.csv
        shadow_2_history.csv
        shadow_3_history.csv
        calibration_history.csv
        target_history.csv
        frozen_thresholds.json
        shadow_attack.joblib
        loss_threshold_roc.csv
        shadow_attack_roc.csv
        target_attack_scores.csv
    figures/
      learning_curves_seed_42.png  # also 43 and 44
      roc_curves_seed_42.png       # also 43 and 44
      utility_comparison.png
      privacy_comparison.png
```

## Verification

The recorded run produced 4,500 split-manifest rows, 30 MLP training runs (6 targets, 18 development shadows, 6 calibration shadows), 6 binary logistic attack models, 12 target attack evaluations and 12 calibration evaluations. The aggregate table contains four procedure/attack combinations. The six per-seed/procedure attack settings are frozen before target testing. The eight figures were generated successfully. Keep all saved results, not just the best seed. The results describe empirical membership leakage on the supplied dataset, not a formal privacy guarantee.
