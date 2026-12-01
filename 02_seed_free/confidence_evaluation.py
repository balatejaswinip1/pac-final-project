
from seed_free import (
    DATA_DIR,
    OUTPUT_DIR,
    load_graph,
    extract_features,
    structural_cost,
    evaluate
)

import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


THRESHOLDS = [None, 0.0, 0.1, 0.25, 0.5, 1.0]


def calculate_confidence(cost, row, col):
    selected_cost = cost[row, col]

    row_alternatives = np.delete(cost[row, :], col)
    col_alternatives = np.delete(cost[:, col], row)

    row_margin = row_alternatives.min() - selected_cost
    col_margin = col_alternatives.min() - selected_cost

    return float(min(row_margin, col_margin))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    confidence_records = []
    experiment_records = []

    for split in ["train", "val"]:

        instances = sorted(
            p for p in (DATA_DIR / split).iterdir()
            if p.is_dir()
        )

        for instance in instances:

            print(f"Analyzing: {split}/{instance.name}")

            graph_a = load_graph(instance, "a")
            graph_b = load_graph(instance, "b")

            nodes_a, fa = extract_features(graph_a)
            nodes_b, fb = extract_features(graph_b)

            truth_df = pd.read_csv(
                instance / "ground_truth.csv"
            )

            truth = dict(zip(
                truth_df["node_a"],
                truth_df["node_b"]
            ))

            start = time.perf_counter()

            cost = structural_cost(fa, fb)

            rows, cols = linear_sum_assignment(cost)

            matches = []

            for row, col in zip(rows, cols):

                a = nodes_a[row]
                b = nodes_b[col]

                confidence = calculate_confidence(
                    cost, row, col
                )

                matches.append((a, b, confidence))

                confidence_records.append({
                    "split": split,
                    "instance": instance.name,
                    "node_a": a,
                    "node_b": b,
                    "confidence": confidence,
                    "correct": int(truth.get(a) == b)
                })

            matching_runtime = time.perf_counter() - start

            family, difficulty, _ = (
                instance.name.rsplit("_", 2)
            )

            for threshold in THRESHOLDS:

                predictions = {
                    a: b
                    for a, b, confidence in matches
                    if threshold is None
                    or confidence >= threshold
                }

                assert len(predictions) == len(
                    set(predictions.values())
                )

                experiment_records.append({
                    "split": split,
                    "instance": instance.name,
                    "family": family,
                    "difficulty": difficulty,
                    "threshold": (
                        "none" if threshold is None
                        else str(threshold)
                    ),
                    "matching_runtime": matching_runtime,
                    **evaluate(predictions, truth)
                })

    results = pd.DataFrame(experiment_records)

    results.to_csv(
        OUTPUT_DIR / "threshold_results.csv",
        index=False
    )

    validation = results[results["split"] == "val"]

    summary = validation.groupby("threshold")[
        ["precision", "recall", "f1", "coverage"]
    ].mean()

    summary.to_csv(
        OUTPUT_DIR / "threshold_summary.csv"
    )

    print("\nValidation Threshold Comparison:")
    print(summary.round(4).to_string())

    best_threshold = summary["f1"].idxmax()

    print("\nBest threshold by validation F1:",
          best_threshold)

    confidence_df = pd.DataFrame(confidence_records)

    confidence_df.to_csv(
        OUTPUT_DIR / "confidence_analysis.csv",
        index=False
    )

    val_confidence = confidence_df[
        confidence_df["split"] == "val"
    ].copy()

    val_confidence["confidence_group"] = pd.cut(
        val_confidence["confidence"],
        bins=[
            -np.inf, 0, 0.1, 0.25,
            0.5, 1.0, np.inf
        ],
        labels=[
            "negative", "0-0.1", "0.1-0.25",
            "0.25-0.5", "0.5-1", "1+"
        ],
        right=False
    )

    confidence_summary = val_confidence.groupby(
        "confidence_group",
        observed=True
    ).agg(
        matches=("correct", "size"),
        accuracy=("correct", "mean")
    )

    confidence_summary.to_csv(
        OUTPUT_DIR / "confidence_summary.csv"
    )

    print("\nValidation Confidence Summary:")
    print(confidence_summary.round(4).to_string())

    print("\nTotal threshold experiment records:",
          len(results))


if __name__ == "__main__":
    main()
