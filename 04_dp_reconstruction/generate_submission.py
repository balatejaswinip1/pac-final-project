from pathlib import Path
import json
import numpy as np

from run_validation import optimize_public

BASE = Path(__file__).resolve().parent

with open(BASE / "frozen_settings.json") as f:
    settings = json.load(f)

factor = settings["selected_prior_factor"]

with np.load(BASE / "results/public_prior.npz") as prior:
    means = prior["means"]
    variances = prior["variances"]

paths = sorted((BASE / "observations").rglob("*.npz"))

assert len(paths) == 9

for path in paths:

    print("Processing:", path.relative_to(BASE))

    with np.load(path, allow_pickle=False) as data:

        states = data["states"]
        labels = data["labels"]

        lr = float(data["lr"])
        clip = float(data["clip"])
        sigma = float(data["sigma_per_step"])

        trials, batch_size = labels.shape

        images = np.empty((trials, batch_size, 64))

        for trial in range(trials):

            predicted, result, history, runtime = optimize_public(
                states[trial],
                labels[trial],
                lr,
                clip,
                sigma,
                means,
                variances,
                factor
            )

            images[trial] = predicted

    assert np.isfinite(images).all()
    assert images.min() >= 0
    assert images.max() <= 1

    output = BASE / "submission" / path.relative_to(
        BASE / "observations"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output, images=images)

    print("Saved:", output.relative_to(BASE), images.shape)

print("\nSUBMISSION GENERATION COMPLETE")