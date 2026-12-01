
import json
import time
import pandas as pd

from seed_free import (
    BASE_DIR,
    DATA_DIR,
    OUTPUT_DIR,
    load_graph,
    extract_features,
    structural_cost,
    match_nodes
)


PRED_DIR = OUTPUT_DIR / "test_predictions"


def generate_predictions():

    with open(BASE_DIR / "frozen_settings.json") as file:
        settings = json.load(file)

    assert settings["use_seeds"] is False
    assert settings["confidence_threshold"] is None
    assert settings["prediction_rejection"] is False
    assert settings["method"] == "structural_matching"
    assert settings["distance_metric"] == "euclidean"
    assert settings["normalization"] == "joint_z_score"
    assert settings["assignment"] == "hungarian"

    instances = sorted(
        p for p in (DATA_DIR / "test").iterdir()
        if p.is_dir()
    )

    assert len(instances) == 18

    records = []

    for instance in instances:

        print(f"Generating: {instance.name}")

        graph_a = load_graph(instance, "a")
        graph_b = load_graph(instance, "b")

        start = time.perf_counter()

        nodes_a, fa = extract_features(graph_a)
        nodes_b, fb = extract_features(graph_b)

        feature_runtime = time.perf_counter() - start

        start = time.perf_counter()

        cost = structural_cost(fa, fb)

        predictions = match_nodes(
            nodes_a, nodes_b, cost
        )

        matching_runtime = time.perf_counter() - start

        assert len(predictions) == len(nodes_a)
        assert len(predictions) == len(set(predictions.values()))
        assert set(predictions) == set(nodes_a)
        assert set(predictions.values()) == set(nodes_b)

        prediction_dir = PRED_DIR / instance.name

        prediction_dir.mkdir(
            parents=True, exist_ok=True
        )

        pd.DataFrame(
            list(predictions.items()),
            columns=["node_a", "node_b"]
        ).to_csv(
            prediction_dir / "predictions.csv",
            index=False
        )

        family, difficulty, _ = instance.name.rsplit("_", 2)

        records.append({
            "instance": instance.name,
            "family": family,
            "difficulty": difficulty,
            "node_count": len(nodes_a),
            "predictions": len(predictions),
            "coverage": len(predictions) / len(nodes_a),
            "feature_runtime": feature_runtime,
            "matching_runtime": matching_runtime
        })

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUTPUT_DIR / "test_prediction_summary.csv",
        index=False
    )

    print("\nTEST PREDICTION GENERATION COMPLETE")
    print("Graph instances:", len(instances))
    print("Prediction files:", len(summary))
    print("Total predicted pairs:", summary["predictions"].sum())
    print("Mean coverage:", summary["coverage"].mean())
    print("No seeds used")
    print("No Test ground truth accessed")


def verify_predictions():

    verified_files = 0
    total_pairs = 0

    instances = sorted(
        p for p in (DATA_DIR / "test").iterdir()
        if p.is_dir()
    )

    for instance in instances:

        nodes_a = set(pd.read_csv(
            instance / "nodes_a.csv"
        )["node_id"])

        nodes_b = set(pd.read_csv(
            instance / "nodes_b.csv"
        )["node_id"])

        path = PRED_DIR / instance.name / "predictions.csv"

        assert path.exists(), f"Missing file: {path}"

        df = pd.read_csv(path)

        assert list(df.columns) == ["node_a", "node_b"]
        assert not df.isna().any().any()

        assert df["node_a"].is_unique
        assert df["node_b"].is_unique

        assert set(df["node_a"]) == nodes_a
        assert set(df["node_b"]) == nodes_b

        assert len(df) == len(nodes_a)

        verified_files += 1
        total_pairs += len(df)

    assert verified_files == 18

    assert len(list(
        PRED_DIR.rglob("predictions.csv")
    )) == 18

    print("\nSUBMISSION VERIFICATION PASSED")
    print("Verified prediction files:", verified_files)
    print("Total predicted pairs:", total_pairs)
    print("Correct CSV format: PASS")
    print("No missing values: PASS")
    print("Valid node identifiers: PASS")
    print("One-to-one correspondence: PASS")
    print("Full coverage: PASS")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--verify-only",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.verify_only:
        generate_predictions()

    verify_predictions()
