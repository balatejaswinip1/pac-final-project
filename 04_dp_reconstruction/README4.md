# Project 4 — Ten-step reconstruction and differential privacy

Privacy Aware Computing | Additional/bonus project (subject to latest course announcement)

## Setup

Run from `04_dp_reconstruction/` using the existing `privacy_projects` Conda environment. The experiments used Python 3.11.18 on Windows and the instructor's `environment.yml`. Matplotlib is additionally required for figures.

```powershell
# Create only if the environment does not already exist.
conda env create -f environment.yml
conda activate privacy_projects
python -m pip install matplotlib==3.11.2
```

Keep the instructor's `public.npz`, `validation/`, `observations/`, `scenario.json`, `START_HERE.txt` and `DP_STUDENT_10STEPS.txt` in their original locations. No external Digits dataset is required or permitted.

## Reproduction and verification

The submitted results were generated in two development runs, followed by freezing the final settings and producing the nine hidden-Test prediction files. To reproduce the public experiments, use `run_validation_v1.py` for the initial run, preserve its `results/` as `results_v1/`, then execute `run_validation.py` for the final run. On an existing submission, preserve both results directories before rerunning anything; scripts overwrite outputs.

```powershell
python inspect_data.py
python public_baseline.py
python reconstruction.py
python verify_gradients.py
# Optional reproduction of V1, on a clean copy:
# python run_validation_v1.py
# Copy-Item .\results .\results_v1 -Recurse
python run_validation.py
python check_robustness.py
```

The final configuration was frozen by copying `results/validation_settings.json` to `frozen_settings.json` before hidden-Test prediction. The archived file should be retained unchanged. The final validation script defines the optimizer settings in code; the submission script reads the selected prior factor from the JSON and imports the same optimizer. The JSON's `hidden_test_accessed: false` describes the development/freeze stage, not the later prediction stage.

```powershell
# With the archived frozen settings and V1 results in place:
python visualize_results.py
python generate_submission.py
python verify_submission.py
```

The verifier checks file presence, exact NPZ key, shape, pixel bounds and finiteness. It does not measure hidden reconstruction accuracy. The recorded local run verified nine files and 900 predictions.

## Methods

Plain matching uses all ten parameter differences within one trajectory; the prior-assisted objective adds a class-conditional Gaussian penalty using only 800 public images. The no-update baseline outputs the class mean. Per-example clipping is applied before averaging. The final L-BFGS-B configuration uses 1,500 iterations, 100,000 function evaluations, 50 line-search steps, history size 20, ftol 1e-12, gtol 1e-6, pixel bounds [0,1], variance floor 1e-4 and prior factor 1.0. Public validation is used for scoring and tuning; hidden originals are not available. Trials are independent and no other project's data is used.

## Files to retain

```text
04_dp_reconstruction/
  environment.yml, START_HERE.txt, DP_STUDENT_10STEPS.txt, scenario.json
  public.npz, validation/, observations/     # instructor data
  inspect_data.py, public_baseline.py, reconstruction.py
  verify_gradients.py, run_validation_v1.py, run_validation.py
  check_robustness.py, visualize_results.py
  generate_submission.py, verify_submission.py
  frozen_settings.json
  README.md, project4_report.md
  results_v1/                              # archived initial experiment
  results/
    public_prior.npz
    privacy_accounting.csv
    public_baseline_results.csv, public_baseline_summary.csv
    optimizer_pilot.csv
    validation_all_candidates.csv, validation_results.csv
    validation_summary.csv, prior_selection.csv
    optimization_convergence.csv, utility_accuracy.csv
    validation_settings.json, robustness_results.csv
    validation_predictions/                # 15 public validation NPZs
    figures/                               # nine PNGs
  submission/
    seed42/batch{1,2,4}_eps_4.npz
    seed43/batch{1,2,4}_eps_4.npz
    seed44/batch{1,2,4}_eps_4.npz
```

The brace notation denotes three separate files per seed. Expected shapes are (100,1,64), (50,2,64), (25,4,64); each contains only `images`. All three repeats use the same 100 hidden images, not independent datasets.

See `project4_report.md` for exact public-validation metrics and limitations. Hidden-Test reconstruction accuracy and instructor utility scores are pending instructor evaluation. Runtime and numerical precision can vary across platforms.
