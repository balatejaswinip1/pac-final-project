
from pathlib import Path

import hashlib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold

from public_baseline import align_by_label


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

N_FOLDS = 5


def image_id(image):

    image = np.asarray(
        image, dtype=np.float64
    )

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def main():

    records = []

    paths = sorted(
        (
            RESULTS_DIR
            / "validation_predictions"
        ).glob("*eps*.npz")
    )

    assert len(paths) == 9

    for path in paths:

        with np.load(
            path, allow_pickle=False
        ) as data:

            originals = data["originals"]
            labels = data["labels"]

            candidate_keys = [
                key for key in data.files
                if key.startswith("factor_")
                and key != "factor_0"
            ]

            trials, batch_size = labels.shape

            for key in candidate_keys:

                factor = float(
                    key.removeprefix("factor_")
                )

                predictions = data[key]

                for trial in range(trials):

                    aligned = align_by_label(
                        predictions[trial],
                        originals[trial],
                        labels[trial]
                    )

                    for slot in range(batch_size):

                        original = originals[
                            trial, slot
                        ]

                        mse = np.mean(
                            (
                                aligned[slot]
                                - original
                            ) ** 2
                        )

                        records.append({
                            "scenario": path.stem,
                            "factor": factor,
                            "image_id": image_id(
                                original
                            ),
                            "mse": mse
                        })

    results = pd.DataFrame(records)

    assert not results.isna().any().any()

    print("DP scenarios:", len(paths))

    print(
        "Unique public images:",
        results["image_id"].nunique()
    )

    print(
        "Prior factors:",
        sorted(results["factor"].unique())
    )

    splitter = GroupKFold(
        n_splits=N_FOLDS
    )

    fold_records = []

    for fold, (train_idx, holdout_idx) in enumerate(
        splitter.split(
            results,
            groups=results["image_id"]
        ),
        start=1
    ):

        train = results.iloc[train_idx]
        holdout = results.iloc[holdout_idx]

        assert not (
            set(train["image_id"])
            & set(holdout["image_id"])
        )

        train_scores = train.groupby(
            ["factor", "scenario"]
        )["mse"].mean().groupby(
            "factor"
        ).mean()

        selected_factor = float(
            train_scores.idxmin()
        )

        holdout_scores = holdout.groupby(
            ["factor", "scenario"]
        )["mse"].mean().groupby(
            "factor"
        ).mean()

        fold_records.append({
            "fold": fold,
            "selection_images":
                train["image_id"].nunique(),
            "holdout_images":
                holdout["image_id"].nunique(),
            "selected_factor": selected_factor,
            "selection_mse":
                train_scores[selected_factor],
            "holdout_mse":
                holdout_scores[selected_factor],
            "factor_1_holdout_mse":
                holdout_scores[1.0]
        })

    summary = pd.DataFrame(fold_records)

    summary.to_csv(
        RESULTS_DIR / "robustness_results.csv",
        index=False
    )

    print("\nGROUPED ROBUSTNESS RESULTS")
    print(
        summary.round(8).to_string(index=False)
    )

    print("\nPRIOR SELECTION FREQUENCY")
    print(
        summary["selected_factor"].value_counts()
    )

    print(
        "\nMean holdout MSE:",
        summary["holdout_mse"].mean()
    )

    print(
        "Fixed factor 1.0 mean holdout MSE:",
        summary["factor_1_holdout_mse"].mean()
    )

    print("\nROBUSTNESS CHECK COMPLETE")
    print("Image identity overlap: NONE")
    print("Models retrained: NO")
    print("Hidden Test accessed: NO")


if __name__ == "__main__":
    main()
