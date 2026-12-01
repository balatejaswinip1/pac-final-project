
from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "digits" / "digits.csv"
OUTPUT_DIR = BASE_DIR / "results"

SEEDS = [42, 43, 44]

PIXEL_COLUMNS = [
    f"pixel_{i}" for i in range(64)
]

CLASSES = np.arange(10)


def load_dataset():
    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "record_id",
        *PIXEL_COLUMNS,
        "income"
    ]

    assert all(
        column in df.columns
        for column in required_columns
    )

    assert not df[required_columns].isna().any().any()
    assert df["record_id"].is_unique

    original_count = len(df)

    df = df.drop_duplicates(
        subset=PIXEL_COLUMNS
    ).reset_index(drop=True)

    assert not df.duplicated(
        subset=PIXEL_COLUMNS
    ).any()

    assert set(df["income"]) == set(CLASSES)

    assert len(df) >= 1500

    print("Original samples:", original_count)
    print("Unique samples:", len(df))
    print("Duplicates removed:",
          original_count - len(df))

    return df


def stratified_take(df, indices, size, seed):

    selected, remaining = train_test_split(
        indices,
        train_size=size,
        stratify=df.iloc[indices]["income"],
        random_state=seed
    )

    return selected, remaining


def split_three(df, indices, seed):

    train, remaining = stratified_take(
        df, indices, 100, seed
    )

    validation, nonmembers = stratified_take(
        df, remaining, 100, seed + 1
    )

    return train, validation, nonmembers


def create_splits(df, seed):

    indices = np.arange(len(df))

    target_pool, remaining = stratified_take(
        df, indices, 300, seed
    )

    shadow_pool, unused = stratified_take(
        df, remaining, 1200, seed + 1
    )

    target_train, target_val, target_test = split_three(
        df, target_pool, seed + 2
    )

    development, calibration = stratified_take(
        df, shadow_pool, 900, seed + 4
    )

    splits = {
        "target_train": target_train,
        "target_val": target_val,
        "target_test": target_test
    }

    remaining_development = development.copy()

    for shadow_number in range(1, 4):

        if shadow_number < 3:
            shadow_subset, remaining_development = (
                stratified_take(
                    df,
                    remaining_development,
                    300,
                    seed + 10 + shadow_number
                )
            )
        else:
            shadow_subset = remaining_development

        train, val, nonmembers = split_three(
            df,
            shadow_subset,
            seed + 20 + shadow_number * 2
        )

        prefix = f"shadow_{shadow_number}"

        splits[f"{prefix}_train"] = train
        splits[f"{prefix}_val"] = val
        splits[f"{prefix}_nonmembers"] = nonmembers

    cal_train, cal_val, cal_nonmembers = split_three(
        df, calibration, seed + 40
    )

    splits["calibration_train"] = cal_train
    splits["calibration_val"] = cal_val
    splits["calibration_nonmembers"] = cal_nonmembers

    # Verify every individual split.
    for name, subset in splits.items():

        assert len(subset) == 100, name
        assert len(set(subset)) == 100, name

        labels = df.iloc[subset]["income"]

        assert set(labels) == set(CLASSES), name

    # Verify pairwise data isolation.
    for name_a, name_b in combinations(splits, 2):

        overlap = (
            set(splits[name_a])
            & set(splits[name_b])
        )

        assert not overlap, (
            f"Overlap: {name_a} and {name_b}"
        )

    all_selected = np.concatenate(
        list(splits.values())
    )

    assert len(all_selected) == 1500
    assert len(set(all_selected)) == 1500

    assert not (
        set(all_selected) & set(unused)
    )

    return splits


def save_splits(df, splits, seed):

    seed_dir = OUTPUT_DIR / f"seed_{seed}"

    seed_dir.mkdir(
        parents=True, exist_ok=True
    )

    split_ids = {}
    records = []

    for name, indices in splits.items():

        subset = df.iloc[indices]

        split_ids[name] = [
            int(record_id)
            for record_id in subset["record_id"]
        ]

        for record_id, label in subset[
            ["record_id", "income"]
        ].itertuples(index=False, name=None):

            records.append({
                "seed": seed,
                "split": name,
                "record_id": int(record_id),
                "task_label": int(label)
            })

    with open(
        seed_dir / "split_ids.json", "w"
    ) as file:

        json.dump(split_ids, file, indent=4)

    return records


def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    df = load_dataset()

    all_records = []

    for seed in SEEDS:

        print(f"\nRandom seed: {seed}")

        splits = create_splits(df, seed)

        records = save_splits(
            df, splits, seed
        )

        all_records.extend(records)

        for name, indices in splits.items():
            print(f"{name}: {len(indices)}")

        print("Total selected samples: 1500")
        print("Duplicate images: NONE")
        print("Split overlap: NONE")
        print("All ten classes represented: PASS")
        print("Data isolation: PASS")

    manifest = pd.DataFrame(all_records)

    manifest.to_csv(
        OUTPUT_DIR / "split_manifest.csv",
        index=False
    )

    class_distribution = manifest.groupby(
        ["seed", "split", "task_label"]
    ).size().reset_index(name="count")

    class_distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False
    )

    assert len(manifest) == 4500

    print("\nDATA PREPARATION COMPLETE")
    print("Random seeds:", SEEDS)
    print("Total manifest records:", len(manifest))
    print("All split identifiers saved")
    print("All data isolation checks passed")


if __name__ == "__main__":
    main()
