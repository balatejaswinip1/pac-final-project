
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from public_baseline import align_by_label


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SCENARIOS = [
    "non_private",
    "clip_only",
    "eps_16",
    "eps_4",
    "eps_1"
]

SCENARIO_LABELS = [
    "Non-private",
    "Clip only",
    "Epsilon 16",
    "Epsilon 4",
    "Epsilon 1"
]

METHODS = [
    "public_mean",
    "plain",
    "prior"
]

METHOD_LABELS = [
    "Public mean",
    "Plain attack",
    "Prior-assisted"
]


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Generated:", name)


def plot_reconstructions(factor):

    for batch_size in [1, 2, 4]:

        fig, axes = plt.subplots(
            5, 4 * batch_size,
            figsize=(3 * batch_size + 3, 10),
            squeeze=False
        )

        for row, scenario in enumerate(SCENARIOS):

            path = (
                RESULTS_DIR
                / "validation_predictions"
                / f"batch{batch_size}_{scenario}.npz"
            )

            with np.load(
                path, allow_pickle=False
            ) as data:

                trial = 0

                originals = data["originals"][trial]
                labels = data["labels"][trial]

                baseline = align_by_label(
                    data["public_mean"][trial],
                    originals,
                    labels
                )

                plain = align_by_label(
                    data["factor_0"][trial],
                    originals,
                    labels
                )

                key = f"factor_{factor:g}"

                prior = (
                    align_by_label(
                        data[key][trial],
                        originals,
                        labels
                    )
                    if key in data.files
                    else plain
                )

                groups = [
                    originals,
                    baseline,
                    plain,
                    prior
                ]

                titles = [
                    "Original",
                    "Public mean",
                    "Plain",
                    "Prior"
                ]

                for group, images in enumerate(groups):

                    for slot in range(batch_size):

                        col = group * batch_size + slot

                        ax = axes[row, col]

                        ax.imshow(
                            images[slot].reshape(8, 8),
                            cmap="gray",
                            vmin=0,
                            vmax=1
                        )

                        ax.set_xticks([])
                        ax.set_yticks([])

                        if row == 0:
                            ax.set_title(
                                titles[group],
                                fontsize=9
                            )

                        if col == 0:
                            ax.set_ylabel(
                                SCENARIO_LABELS[row],
                                fontsize=9
                            )

        fig.suptitle(
            f"Public Validation Reconstructions: B={batch_size}"
        )

        save_figure(
            fig,
            f"reconstruction_batch{batch_size}.png"
        )


def plot_metric_comparison(summary, metric, ylabel):

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5)
    )

    x = np.arange(len(SCENARIOS))
    width = 0.25

    for ax, batch_size in zip(axes, [1, 2, 4]):

        for index, method in enumerate(METHODS):

            values = []

            for scenario in SCENARIOS:

                subset = summary[
                    (
                        summary["scenario"]
                        == f"batch{batch_size}_{scenario}"
                    )
                    & (summary["method"] == method)
                ]

                values.append(
                    subset[metric].iloc[0]
                )

            ax.bar(
                x + (index - 1) * width,
                values,
                width,
                label=METHOD_LABELS[index]
            )

        ax.set_xticks(
            x, SCENARIO_LABELS,
            rotation=35, ha="right"
        )

        ax.set_title(f"Batch size {batch_size}")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)

    save_figure(fig, f"{metric}_comparison.png")


def plot_convergence(factor):

    data = pd.read_csv(
        RESULTS_DIR / "optimization_convergence.csv"
    )

    fig, axes = plt.subplots(
        3, 5, figsize=(19, 10)
    )

    for row, batch_size in enumerate([1, 2, 4]):

        for col, scenario in enumerate(SCENARIOS):

            ax = axes[row, col]

            subset = data[
                (
                    data["scenario"]
                    == f"batch{batch_size}_{scenario}"
                )
                & (data["trial"] == 0)
            ]

            for value, label in [
                (0.0, "Plain"),
                (factor, "Prior")
            ]:

                curve = subset[
                    subset["factor"] == value
                ]

                if curve.empty:
                    continue

                ax.plot(
                    curve["iteration"],
                    curve["objective"],
                    label=label
                )

            ax.set_title(
                f"B={batch_size}, {SCENARIO_LABELS[col]}"
            )

            ax.set_xlabel("Iteration")
            ax.set_ylabel("Objective")
            ax.set_yscale("symlog", linthresh=1e-12)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)

    save_figure(fig, "optimization_convergence.png")


def plot_utility():

    utility = pd.read_csv(
        RESULTS_DIR / "utility_accuracy.csv"
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    for ax, batch_size in zip(axes, [1, 2, 4]):

        for scenario, label in zip(
            SCENARIOS, SCENARIO_LABELS
        ):

            subset = utility[
                utility["scenario"]
                == f"batch{batch_size}_{scenario}"
            ]

            curve = subset.groupby(
                "step"
            )["accuracy"].mean()

            ax.plot(
                curve.index,
                curve.values,
                marker="o",
                markersize=3,
                label=label
            )

        ax.set_title(f"Batch size {batch_size}")
        ax.set_xlabel("SGD step")
        ax.set_ylabel("Public calibration accuracy")
        ax.set_xticks(range(11))
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    save_figure(fig, "utility_accuracy.png")


def plot_prior_selection(factor):

    data = pd.read_csv(
        RESULTS_DIR / "prior_selection.csv"
    ).sort_values("factor")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        data["factor"],
        data["mean_validation_mse"],
        marker="o"
    )

    ax.axvline(
        factor,
        linestyle="--",
        label=f"Selected factor: {factor}"
    )

    ax.axhline(
        0.044744,
        linestyle=":",
        label="Public-mean baseline"
    )

    ax.set_xscale("log")
    ax.set_xlabel("Prior factor")
    ax.set_ylabel("Mean validation MSE")
    ax.set_title("Public Validation Prior Selection")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "prior_selection.png")


def plot_version_comparison(summary):

    old = pd.read_csv(
        BASE_DIR
        / "results_v1"
        / "validation_summary.csv"
    )

    old = old[old["method"] == "plain"]
    new = summary[summary["method"] == "plain"]

    merged = old.merge(
        new,
        on="scenario",
        suffixes=("_v1", "_v2")
    ).sort_values("scenario")

    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(len(merged))

    ax.bar(
        x - 0.18,
        merged["success_rate_v1"] * 100,
        0.36,
        label="Version 1"
    )

    ax.bar(
        x + 0.18,
        merged["success_rate_v2"] * 100,
        0.36,
        label="Version 2"
    )

    ax.set_xticks(
        x, merged["scenario"],
        rotation=45, ha="right"
    )

    ax.set_ylabel("Optimizer success rate (%)")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "optimizer_comparison.png")


def main():

    FIGURES_DIR.mkdir(
        parents=True, exist_ok=True
    )

    with open(
        BASE_DIR / "frozen_settings.json"
    ) as file:

        settings = json.load(file)

    factor = settings["selected_prior_factor"]

    summary = pd.read_csv(
        RESULTS_DIR / "validation_summary.csv"
    )

    assert len(summary) == 45

    plot_reconstructions(factor)

    plot_metric_comparison(
        summary, "mse_mean", "Mean MSE"
    )

    plot_metric_comparison(
        summary, "psnr_mean", "Mean PSNR (dB)"
    )

    plot_convergence(factor)
    plot_utility()
    plot_prior_selection(factor)
    plot_version_comparison(summary)

    expected = [
        "reconstruction_batch1.png",
        "reconstruction_batch2.png",
        "reconstruction_batch4.png",
        "mse_mean_comparison.png",
        "psnr_mean_comparison.png",
        "optimization_convergence.png",
        "utility_accuracy.png",
        "prior_selection.png",
        "optimizer_comparison.png"
    ]

    for name in expected:

        path = FIGURES_DIR / name

        assert path.exists()
        assert path.stat().st_size > 0

    print("\nVISUALIZATION COMPLETE")
    print("Verified figures:", len(expected))
    print("Frozen prior factor:", factor)
    print("Resolution: 300 DPI")
    print("Hidden Test accessed: NO")


if __name__ == "__main__":
    main()
