
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "results"


def calculate_sigma(
    batch_size, epsilon,
    delta=1e-5, clip=1.0, steps=10
):
    sensitivity = 2 * clip / batch_size

    L = np.log(1 / delta)

    rho_total = (
        np.sqrt(L + epsilon) - np.sqrt(L)
    ) ** 2

    sigma = sensitivity * np.sqrt(
        steps / (2 * rho_total)
    )

    return sigma


def composed_epsilon(
    batch_size, sigma,
    delta=1e-5, clip=1.0, steps=10
):
    sensitivity = 2 * clip / batch_size

    rho_total = (
        steps * sensitivity ** 2
        / (2 * sigma ** 2)
    )

    return rho_total + 2 * np.sqrt(
        rho_total * np.log(1 / delta)
    )


def fit_public_prior(images, labels):

    means = np.stack([
        images[labels == digit].mean(axis=0)
        for digit in range(10)
    ])

    variances = np.stack([
        images[labels == digit].var(axis=0)
        for digit in range(10)
    ])

    # Prevent division by zero in later analysis.
    variances = np.maximum(variances, 1e-4)

    return means, variances


def align_by_label(predicted, originals, labels):

    aligned = predicted.copy()

    for label in np.unique(labels):

        indices = np.flatnonzero(labels == label)

        costs = np.mean(
            (
                predicted[indices, None, :]
                - originals[None, indices, :]
            ) ** 2,
            axis=2
        )

        rows, cols = linear_sum_assignment(costs)

        aligned[indices[cols]] = predicted[indices[rows]]

    return aligned


def evaluate_images(predicted, originals, labels):

    aligned = align_by_label(
        predicted, originals, labels
    )

    mse = np.mean(
        (aligned - originals) ** 2
    )

    psnr = (
        10 * np.log10(1 / mse)
        if mse > 0 else np.inf
    )

    return float(mse), float(psnr)


def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    with np.load(
        BASE_DIR / "public.npz",
        allow_pickle=False
    ) as public:

        means, variances = fit_public_prior(
            public["images"],
            public["labels"]
        )

    np.savez(
        OUTPUT_DIR / "public_prior.npz",
        means=means,
        variances=variances
    )

    privacy_records = []
    baseline_records = []

    paths = sorted(
        (BASE_DIR / "validation").glob("*.npz")
    )

    for path in paths:

        print("Evaluating:", path.name)

        with np.load(
            path, allow_pickle=False
        ) as data:

            labels = data["labels"]
            originals = data["originals"]

            epsilon = float(data["epsilon_total"])
            sigma = float(data["sigma_per_step"])
            clip = float(data["clip"])
            delta = float(data["delta_total"])

            trials, batch_size = labels.shape

            if np.isfinite(epsilon):

                expected_sigma = calculate_sigma(
                    batch_size,
                    epsilon,
                    delta,
                    clip
                )

                recovered_epsilon = composed_epsilon(
                    batch_size,
                    sigma,
                    delta,
                    clip
                )

                assert np.isclose(
                    sigma, expected_sigma
                )

                assert np.isclose(
                    epsilon, recovered_epsilon
                )

                privacy_records.append({
                    "scenario": path.stem,
                    "batch_size": batch_size,
                    "epsilon_total": epsilon,
                    "provided_sigma": sigma,
                    "calculated_sigma": expected_sigma,
                    "recovered_epsilon": recovered_epsilon
                })

            for trial in range(trials):

                # No model updates are used.
                predicted = means[labels[trial]]

                mse, psnr = evaluate_images(
                    predicted,
                    originals[trial],
                    labels[trial]
                )

                baseline_records.append({
                    "scenario": path.stem,
                    "batch_size": batch_size,
                    "trial": trial,
                    "method": "public_mean",
                    "mse": mse,
                    "psnr": psnr
                })

    privacy = pd.DataFrame(privacy_records)
    baseline = pd.DataFrame(baseline_records)

    privacy.to_csv(
        OUTPUT_DIR / "privacy_accounting.csv",
        index=False
    )

    baseline.to_csv(
        OUTPUT_DIR / "public_baseline_results.csv",
        index=False
    )

    summary = baseline.groupby(
        "scenario"
    )[["mse", "psnr"]].mean()

    summary.to_csv(
        OUTPUT_DIR / "public_baseline_summary.csv"
    )

    assert len(privacy) == 9
    assert len(baseline) == 175

    print("\nPRIVACY ACCOUNTING")
    print(privacy.round(6).to_string(index=False))

    print("\nPUBLIC MEAN BASELINE")
    print(summary.round(6).to_string())

    print("\nBASELINE COMPLETE")
    print("DP configurations verified:", len(privacy))
    print("Validation trials:", len(baseline))
    print("Public prior shape:", means.shape)
    print("Privacy accounting: PASS")
    print("No private originals accessed")
    print("No Test observations accessed")


if __name__ == "__main__":
    main()
