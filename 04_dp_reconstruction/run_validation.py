
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from scipy.optimize import minimize, check_grad
from scipy.special import softmax

from reconstruction import (
    observed_gradients,
    candidate_gradient
)

from public_baseline import evaluate_images


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

MAX_ITER = 1500

PRIOR_FACTORS = [
    0.01, 0.1, 0.25, 0.5,
    0.75, 1.0, 1.5, 2.0,
    3.0, 5.0, 10.0
]


class ReconstructionObjective:

    def __init__(
        self, states, labels, lr, clip,
        sigma, means, variances, factor
    ):

        self.labels = labels
        self.batch_size = len(labels)

        self.weights = states[:-1, :640].reshape(
            10, 10, 64
        )

        self.biases = states[:-1, 640:]

        self.observed = observed_gradients(
            states, lr
        )

        self.observed = np.concatenate([
            self.observed[:, :640].reshape(
                10, 10, 64
            ),
            self.observed[:, 640:, None]
        ], axis=2)

        self.clip = clip

        self.means = means[labels]
        self.variances = variances[labels]

        self.prior_weight = factor * sigma ** 2

        self.onehot = np.eye(10)[labels]

    def value_gradient(self, flat):

        images = flat.reshape(
            self.batch_size, 64
        )

        augmented = np.column_stack([
            images,
            np.ones(self.batch_size)
        ])

        logits = (
            np.einsum(
                "tdp,bp->tbd",
                self.weights, images
            )
            + self.biases[:, None, :]
        )

        probs = softmax(logits, axis=2)

        residuals = (
            probs - self.onehot[None, :, :]
        )

        raw = (
            residuals[:, :, :, None]
            * augmented[None, :, None, :]
        )

        norms = np.sqrt(
            np.sum(
                raw ** 2,
                axis=(2, 3),
                keepdims=True
            )
        )

        safe_norms = np.maximum(norms, 1e-12)

        if np.isfinite(self.clip):

            scales = np.minimum(
                1.0,
                self.clip / safe_norms
            )

        else:

            scales = np.ones_like(norms)

        clipped = raw * scales

        candidate = clipped.mean(axis=1)

        difference = candidate - self.observed

        value = 0.5 * np.sum(
            difference ** 2
        )

        upstream = np.broadcast_to(
            difference[:, None, :, :]
            / self.batch_size,
            raw.shape
        ).copy()

        # Derivative through per-example clipping.
        if np.isfinite(self.clip):

            projection = np.sum(
                upstream * raw,
                axis=(2, 3),
                keepdims=True
            ) / safe_norms ** 2

            upstream = np.where(
                norms > self.clip,
                scales * (
                    upstream - raw * projection
                ),
                upstream
            )

        # Direct derivative through outer product.
        direct = np.einsum(
            "tbd,tbdp->tbp",
            residuals,
            upstream[:, :, :, :64]
        )

        # Derivative through softmax probabilities.
        probability_gradient = np.einsum(
            "tbdp,bp->tbd",
            upstream,
            augmented
        )

        logits_gradient = probs * (
            probability_gradient
            - np.sum(
                probs * probability_gradient,
                axis=2,
                keepdims=True
            )
        )

        indirect = np.einsum(
            "tbd,tdp->tbp",
            logits_gradient,
            self.weights
        )

        gradient = (
            direct + indirect
        ).sum(axis=0)

        # Gaussian class-conditional prior.
        deviation = images - self.means

        value += (
            0.5 * self.prior_weight
            * np.sum(
                deviation ** 2 / self.variances
            )
        )

        gradient += (
            self.prior_weight
            * deviation / self.variances
        )

        return float(value), gradient.ravel()


def verify_objective(means, variances):

    rng = np.random.default_rng(42)

    for batch_size in [1, 2, 4]:

        labels = rng.integers(
            0, 10, batch_size
        )

        states = rng.normal(
            0, 0.1, (11, 650)
        )

        images = rng.uniform(
            0.1, 0.9, (batch_size, 64)
        )

        for clip in [np.nan, 1.0]:

            objective = ReconstructionObjective(
                states, labels, 0.1, clip,
                0.5, means, variances, 0.1
            )

            observed = observed_gradients(
                states, 0.1
            )

            reference = 0.0

            for step in range(10):

                predicted = candidate_gradient(
                    images,
                    labels,
                    states[step],
                    clip
                )

                reference += 0.5 * np.sum(
                    (predicted - observed[step]) ** 2
                )

            reference += (
                0.5 * 0.1 * 0.5 ** 2
                * np.sum(
                    (images - means[labels]) ** 2
                    / variances[labels]
                )
            )

            value, gradient = (
                objective.value_gradient(
                    images.ravel()
                )
            )

            assert np.isclose(
                value, reference
            )

            # Central directional derivative check.
            direction = rng.normal(
                size=images.size
            )

            direction /= np.linalg.norm(
                direction
            )

            h = 1e-5

            x = images.ravel()

            numerical = (
                objective.value_gradient(
                    x + h * direction
                )[0]
                - objective.value_gradient(
                    x - h * direction
                )[0]
            ) / (2 * h)

            analytical = gradient @ direction

            assert np.isclose(
                numerical,
                analytical,
                rtol=1e-4,
                atol=1e-5
            ), (numerical, analytical)

            print(
                f"Objective verified: "
                f"B={batch_size}, clip={clip}",
                flush=True
            )


def optimize_public(
    states, labels, lr, clip, sigma,
    means, variances, factor
):

    objective = ReconstructionObjective(
        states, labels, lr, clip,
        sigma, means, variances, factor
    )

    initial = means[labels].copy()

    history = [
        objective.value_gradient(
            initial.ravel()
        )[0]
    ]

    def callback(x):

        history.append(
            objective.value_gradient(x)[0]
        )

    start = time.perf_counter()

    result = minimize(
        objective.value_gradient,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[
            (0.0, 1.0)
        ] * initial.size,
        callback=callback,
        options={
        "maxiter": MAX_ITER,
        "maxfun": 100000,
        "maxls": 50,
        "maxcor": 20,
        "ftol": 1e-12,
        "gtol": 1e-6}
        
    )

    runtime = time.perf_counter() - start

    predicted = result.x.reshape(
        len(labels), 64
    )

    assert np.isfinite(predicted).all()

    assert predicted.min() >= 0
    assert predicted.max() <= 1

    assert result.fun <= (
        history[0] + 1e-7
    )

    return predicted, result, history, runtime


def utility_accuracy(states, images, labels):

    records = []

    for step, theta in enumerate(states):

        weights = theta[:640].reshape(
            10, 64
        )

        biases = theta[640:]

        predictions = np.argmax(
            images @ weights.T + biases,
            axis=1
        )

        records.append({
            "step": step,
            "accuracy": float(
                np.mean(predictions == labels)
            )
        })

    return records


def main():

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    prediction_dir = (
        RESULTS_DIR / "validation_predictions"
    )

    prediction_dir.mkdir(
        parents=True, exist_ok=True
    )

    with np.load(
        RESULTS_DIR / "public_prior.npz",
        allow_pickle=False
    ) as prior:

        means = prior["means"]
        variances = prior["variances"]

    with np.load(
        BASE_DIR / "public.npz",
        allow_pickle=False
    ) as public:

        calibration_images = (
            public["calibration_images"]
        )

        calibration_labels = (
            public["calibration_labels"]
        )

    verify_objective(means, variances)

    records = []
    convergence = []
    utility = []

    paths = sorted(
        (BASE_DIR / "validation").glob("*.npz")
    )

    for number, path in enumerate(paths, 1):

        print(
            f"\nScenario {number}/{len(paths)}: "
            f"{path.stem}",
            flush=True
        )

        with np.load(
            path, allow_pickle=False
        ) as data:

            states = data["states"]
            labels = data["labels"]
            originals = data["originals"]

            lr = float(data["lr"])
            clip = float(data["clip"])
            sigma = float(data["sigma_per_step"])

            epsilon = float(
                data["epsilon_total"]
            )

        trials, batch_size = labels.shape

        factors = (
            [0.0] + PRIOR_FACTORS
            if sigma > 0
            else [0.0]
        )

        predictions = {
            "public_mean": means[labels]
        }

        for factor in factors:

            predictions[
                f"factor_{factor:g}"
            ] = np.empty_like(originals)

        for trial in range(trials):

            print(
                f"Trial {trial + 1}/{trials}",
                flush=True
            )

            baseline = means[labels[trial]]

            mse, psnr = evaluate_images(
                baseline,
                originals[trial],
                labels[trial]
            )

            records.append({
                "scenario": path.stem,
                "batch_size": batch_size,
                "epsilon_total": epsilon,
                "trial": trial,
                "method": "public_mean",
                "factor": 0.0,
                "mse": mse,
                "psnr": psnr,
                "iterations": 0,
                "optimizer_success": True,
                "runtime_seconds": 0.0
            })

            for factor in factors:

                predicted, result, history, runtime = (
                    optimize_public(
                        states[trial],
                        labels[trial],
                        lr,
                        clip,
                        sigma,
                        means,
                        variances,
                        factor
                    )
                )

                predictions[
                    f"factor_{factor:g}"
                ][trial] = predicted

                # Originals used only for evaluation.
                mse, psnr = evaluate_images(
                    predicted,
                    originals[trial],
                    labels[trial]
                )

                method = (
                    "plain"
                    if factor == 0
                    else "prior"
                )

                records.append({
                    "scenario": path.stem,
                    "batch_size": batch_size,
                    "epsilon_total": epsilon,
                    "trial": trial,
                    "method": method,
                    "factor": factor,
                    "mse": mse,
                    "psnr": psnr,
                    "iterations": result.nit,
                    "optimizer_success": result.success,
                    "runtime_seconds": runtime,
                    "initial_objective": history[0],
                    "final_objective": result.fun,
                    "optimizer_message": str(
                        result.message
                    )
                })

                for iteration, value in enumerate(
                    history
                ):

                    convergence.append({
                        "scenario": path.stem,
                        "trial": trial,
                        "method": method,
                        "factor": factor,
                        "iteration": iteration,
                        "objective": value
                    })

            for row in utility_accuracy(
                states[trial],
                calibration_images,
                calibration_labels
            ):

                utility.append({
                    "scenario": path.stem,
                    "batch_size": batch_size,
                    "trial": trial,
                    **row
                })

        np.savez_compressed(
            prediction_dir / path.name,
            labels=labels,
            originals=originals,
            **predictions
        )

    results = pd.DataFrame(records)

    results.to_csv(
        RESULTS_DIR / "validation_all_candidates.csv",
        index=False
    )

    # Select one prior factor using only DP
    # public-validation results.
    prior_results = results[
        results["method"] == "prior"
    ]

    per_scenario = prior_results.groupby(
        ["factor", "scenario"]
    )["mse"].mean()

    selection = per_scenario.groupby(
        "factor"
    ).mean().sort_values()

    selected_factor = float(
        selection.index[0]
    )

    selection.rename(
        "mean_validation_mse"
    ).to_csv(
        RESULTS_DIR / "prior_selection.csv"
    )

    final = results[
        (results["method"] != "prior")
        | (results["factor"] == selected_factor)
    ].copy()

    # With zero noise the required Gaussian-prior
    # coefficient is zero, so prior equals plain.
    no_noise = final[
        (final["method"] == "plain")
        & final["epsilon_total"].isna()
    ].copy()

    no_noise["method"] = "prior"
    no_noise["factor"] = selected_factor

    final = pd.concat(
        [final, no_noise],
        ignore_index=True
    )

    assert len(final) == 525

    final.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False
    )

    summary = final.groupby(
        ["scenario", "batch_size", "method"]
    ).agg(
        mse_mean=("mse", "mean"),
        mse_std=("mse", "std"),
        psnr_mean=("psnr", "mean"),
        iterations_mean=("iterations", "mean"),
        success_rate=("optimizer_success", "mean"),
        runtime_mean=("runtime_seconds", "mean")
    ).reset_index()

    summary.to_csv(
        RESULTS_DIR / "validation_summary.csv",
        index=False
    )

    pd.DataFrame(convergence).to_csv(
        RESULTS_DIR / "optimization_convergence.csv",
        index=False
    )

    pd.DataFrame(utility).to_csv(
        RESULTS_DIR / "utility_accuracy.csv",
        index=False
    )

    settings = {
        "optimizer": "L-BFGS-B",
        "max_iterations": MAX_ITER,
        "maxfun": 100000,
        "maxls": 50,
        "maxcor": 20,
        "ftol": 1e-12,
        "gtol": 1e-6,
        "prior_candidates": PRIOR_FACTORS,
        "selected_prior_factor": selected_factor,
        "variance_floor": 1e-4,
        "initialization": "public_class_mean",
        "pixel_bounds": [0, 1],
        "steps": 10,
        "prior_selection": (
            "mean MSE across public DP scenarios"
        ),
        "hidden_test_accessed": False
    }

    with open(
        RESULTS_DIR / "validation_settings.json",
        "w"
    ) as file:

        json.dump(settings, file, indent=4)

    print("\nPRIOR SELECTION")
    print(selection.to_string())

    print("\nSELECTED PRIOR FACTOR:")
    print(selected_factor)

    print("\nVALIDATION SUMMARY")
    print(summary.round(6).to_string(index=False))

    print("\nFULL VALIDATION COMPLETE")
    print("Validation scenarios:", len(paths))
    print("Final evaluation records:", len(final))
    print("Candidate records:", len(results))
    print("Utility records:", len(utility))
    print("Objective derivative checks: PASS")
    print("Hidden Test accessed: NO")


if __name__ == "__main__":
    main()
