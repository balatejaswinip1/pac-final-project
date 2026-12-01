
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SEEDS = [42, 43, 44]

PROCEDURES = {
    "fixed": "Fixed training",
    "early_stopping": "Early stopping"
}

ATTACKS = {
    "loss_threshold": "Loss-threshold attack",
    "shadow_attack": "Shadow-model attack"
}

COLORS = {
    "fixed": "#2563eb",
    "early_stopping": "#dc2626"
}


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_learning_curves(results):

    for seed in SEEDS:

        fig, axes = plt.subplots(
            2, 2, figsize=(12, 8)
        )

        for col, (procedure, title) in enumerate(
            PROCEDURES.items()
        ):

            history = pd.read_csv(
                RESULTS_DIR
                / f"seed_{seed}"
                / procedure
                / "target_history.csv"
            )

            selected_epoch = int(
                results.loc[
                    (results["seed"] == seed)
                    & (results["procedure"] == procedure),
                    "selected_epoch"
                ].iloc[0]
            )

            loss_ax = axes[0, col]
            accuracy_ax = axes[1, col]

            loss_ax.plot(
                history["epoch"],
                history["train_loss"],
                label="Training"
            )

            loss_ax.plot(
                history["epoch"],
                history["validation_loss"],
                label="Validation"
            )

            loss_ax.axvline(
                selected_epoch,
                linestyle="--",
                color="black",
                label=f"Selected epoch: {selected_epoch}"
            )

            loss_ax.set_title(title + " - Loss")
            loss_ax.set_xlabel("Epoch")
            loss_ax.set_ylabel("Cross-entropy loss")
            loss_ax.legend()
            loss_ax.grid(alpha=0.2)

            accuracy_ax.plot(
                history["epoch"],
                history["train_accuracy"],
                label="Training"
            )

            accuracy_ax.plot(
                history["epoch"],
                history["validation_accuracy"],
                label="Validation"
            )

            accuracy_ax.axvline(
                selected_epoch,
                linestyle="--",
                color="black"
            )

            accuracy_ax.set_title(title + " - Accuracy")
            accuracy_ax.set_xlabel("Epoch")
            accuracy_ax.set_ylabel("Accuracy")
            accuracy_ax.set_ylim(0, 1.05)
            accuracy_ax.legend()
            accuracy_ax.grid(alpha=0.2)

        fig.suptitle(
            f"Target Model Learning Curves - Seed {seed}",
            fontsize=15
        )

        save_figure(
            fig,
            f"learning_curves_seed_{seed}.png"
        )


def plot_roc_curves(results):

    for seed in SEEDS:

        fig, axes = plt.subplots(
            1, 2, figsize=(12, 5)
        )

        for ax, (attack, title) in zip(
            axes, ATTACKS.items()
        ):

            for procedure, label in PROCEDURES.items():

                roc = pd.read_csv(
                    RESULTS_DIR
                    / f"seed_{seed}"
                    / procedure
                    / f"{attack}_roc.csv"
                )

                auc = results.loc[
                    (results["seed"] == seed)
                    & (results["procedure"] == procedure)
                    & (results["attack"] == attack),
                    "roc_auc"
                ].iloc[0]

                ax.plot(
                    roc["fpr"],
                    roc["tpr"],
                    color=COLORS[procedure],
                    label=f"{label} (AUC={auc:.4f})"
                )

            ax.plot(
                [0, 1], [0, 1],
                linestyle="--",
                color="gray",
                label="Random guessing"
            )

            ax.axvline(
                0.05,
                linestyle=":",
                color="black",
                label="5% FPR"
            )

            ax.set_title(title)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"Membership Inference ROC Curves - Seed {seed}",
            fontsize=15
        )

        save_figure(
            fig,
            f"roc_curves_seed_{seed}.png"
        )


def plot_utility_comparison(results):

    utility = results.drop_duplicates(
        subset=["seed", "procedure"]
    )

    metrics = [
        ("train_accuracy", "Training accuracy"),
        ("test_accuracy", "Test accuracy")
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(metrics))
    width = 0.32

    for index, (procedure, title) in enumerate(
        PROCEDURES.items()
    ):

        subset = utility[
            utility["procedure"] == procedure
        ]

        means = [
            subset[metric].mean()
            for metric, _ in metrics
        ]

        stds = [
            subset[metric].std(ddof=1)
            for metric, _ in metrics
        ]

        ax.bar(
            x + (index - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=5,
            label=title,
            color=COLORS[procedure]
        )

    ax.set_xticks(
        x, [label for _, label in metrics]
    )

    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.1)
    ax.set_title("Classification Utility")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "utility_comparison.png")


def plot_privacy_comparison(results):

    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("tpr_at_5pct_fpr", "TPR at FPR <= 5%"),
        ("frozen_tpr", "Frozen-threshold TPR"),
        ("frozen_fpr", "Frozen-threshold FPR")
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8)
    )

    x = np.arange(len(ATTACKS))
    width = 0.32

    for ax, (metric, title) in zip(
        axes.flat, metrics
    ):

        for index, (procedure, label) in enumerate(
            PROCEDURES.items()
        ):

            subset = results[
                results["procedure"] == procedure
            ]

            means = []
            stds = []

            for attack in ATTACKS:

                values = subset.loc[
                    subset["attack"] == attack,
                    metric
                ]

                means.append(values.mean())
                stds.append(values.std(ddof=1))

            ax.bar(
                x + (index - 0.5) * width,
                means,
                width,
                yerr=stds,
                capsize=5,
                label=label,
                color=COLORS[procedure]
            )

        ax.set_xticks(
            x,
            ["Loss threshold", "Shadow attack"]
        )

        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)

        if metric == "roc_auc":
            ax.axhline(
                0.5,
                color="gray",
                linestyle="--"
            )

    fig.suptitle(
        "Privacy Comparison: Mean and Sample SD",
        fontsize=15
    )

    save_figure(fig, "privacy_comparison.png")


def main():

    FIGURES_DIR.mkdir(
        parents=True, exist_ok=True
    )

    results = pd.read_csv(
        RESULTS_DIR / "individual_results.csv"
    )

    assert len(results) == 12

    plot_learning_curves(results)
    plot_roc_curves(results)
    plot_utility_comparison(results)
    plot_privacy_comparison(results)

    expected = [
        *[
            f"learning_curves_seed_{seed}.png"
            for seed in SEEDS
        ],
        *[
            f"roc_curves_seed_{seed}.png"
            for seed in SEEDS
        ],
        "utility_comparison.png",
        "privacy_comparison.png"
    ]

    for filename in expected:

        path = FIGURES_DIR / filename

        assert path.exists()
        assert path.stat().st_size > 0

        print("Generated:", filename)

    print("\nVISUALIZATION COMPLETE")
    print("Verified figures:", len(expected))
    print("Resolution: 300 DPI")
    print("Output:", FIGURES_DIR)


if __name__ == "__main__":
    main()
