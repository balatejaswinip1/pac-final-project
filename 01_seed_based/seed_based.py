
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import networkx as nx

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "student" / "seed_based"
OUTPUT_DIR = BASE_DIR / "results"

SEED_CONFIGS = [
    "random_01",
    "random_05",
    "random_10",
    "degree_01",
    "degree_05",
    "degree_10"
]


def load_graph(instance_dir, graph_name):
    nodes = pd.read_csv(
        instance_dir / f"nodes_{graph_name}.csv"
    )

    edges = pd.read_csv(
        instance_dir / f"edges_{graph_name}.csv"
    )

    graph = nx.Graph()

    graph.add_nodes_from(nodes["node_id"])

    graph.add_edges_from(
        edges[["source", "target"]].itertuples(
            index=False, name=None
        )
    )

    return graph


def load_seeds(instance_dir, config):
    seeds = pd.read_csv(
        instance_dir / f"seeds_{config}.csv"
    )

    return dict(zip(seeds["node_a"], seeds["node_b"]))


def load_metadata(instance_dir):
    with open(instance_dir / "metadata.json") as file:
        return json.load(file)

def extract_features(graph):
    nodes = list(graph.nodes())
    degrees = dict(graph.degree())
    clustering = nx.clustering(graph)

    features = []

    for node in nodes:
        neighbors = list(graph.neighbors(node))

        neighbor_degrees = [
            degrees[n] for n in neighbors
        ]

        two_hop = set()

        for neighbor in neighbors:
            two_hop.update(graph.neighbors(neighbor))

        two_hop.discard(node)
        two_hop.difference_update(neighbors)

        features.append([
            degrees[node],
            np.mean(neighbor_degrees) if neighbors else 0,
            np.std(neighbor_degrees) if neighbors else 0,
            clustering[node],
            len(two_hop)
        ])

    return nodes, np.array(features, dtype=float)


def baseline_matching(nodes_a, features_a,
                      nodes_b, features_b):

    combined = np.vstack([features_a, features_b])

    mean = combined.mean(axis=0)
    std = combined.std(axis=0)

    std[std == 0] = 1.0

    normalized_a = (features_a - mean) / std
    normalized_b = (features_b - mean) / std

    cost_matrix = cdist(
        normalized_a,
        normalized_b,
        metric="euclidean"
    )

    row_ind, col_ind = linear_sum_assignment(
        cost_matrix
    )

    predictions = {
        nodes_a[i]: nodes_b[j]
        for i, j in zip(row_ind, col_ind)
    }

    return predictions


def evaluate_predictions(predictions, ground_truth,
                         seeds=None):

    seeds = seeds or {}

    correct = sum(
        ground_truth.get(a) == b
        for a, b in predictions.items()
    )

    precision = (
        correct / len(predictions)
        if predictions else 0
    )

    recall = correct / len(ground_truth)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    coverage = len(predictions) / len(ground_truth)

    unseeded_truth = {
        a: b for a, b in ground_truth.items()
        if a not in seeds
    }

    unseeded_correct = sum(
        predictions.get(a) == b
        for a, b in unseeded_truth.items()
    )

    unseeded_recall = (
        unseeded_correct / len(unseeded_truth)
        if unseeded_truth else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": coverage,
        "unseeded_recall": unseeded_recall
    }


def seed_assisted_matching(
    graph_a, graph_b,
    nodes_a, features_a,
    nodes_b, features_b,
    seeds, seed_weight=2.0
):
    combined = np.vstack([features_a, features_b])

    mean = combined.mean(axis=0)
    std = combined.std(axis=0)
    std[std == 0] = 1.0

    norm_a = (features_a - mean) / std
    norm_b = (features_b - mean) / std

    seed_nodes_a = list(seeds.keys())
    seed_nodes_b = list(seeds.values())

    seed_features_a = np.array([
        [
            int(graph_a.has_edge(node, seed))
            for seed in seed_nodes_a
        ]
        for node in nodes_a
    ])

    seed_features_b = np.array([
        [
            int(graph_b.has_edge(node, seed))
            for seed in seed_nodes_b
        ]
        for node in nodes_b
    ])

    structural_cost = cdist(
        norm_a, norm_b, metric="euclidean"
    )

    seed_cost = cdist(
        seed_features_a,
        seed_features_b,
        metric="cityblock"
    )

    cost = structural_cost + seed_weight * seed_cost

    remaining_a = [
        i for i, node in enumerate(nodes_a)
        if node not in seeds
    ]

    used_b = set(seeds.values())

    remaining_b = [
        j for j, node in enumerate(nodes_b)
        if node not in used_b
    ]

    reduced_cost = cost[
        np.ix_(remaining_a, remaining_b)
    ]

    rows, cols = linear_sum_assignment(reduced_cost)

    predictions = dict(seeds)

    for i, j in zip(rows, cols):
        a = nodes_a[remaining_a[i]]
        b = nodes_b[remaining_b[j]]

        predictions[a] = b

    return predictions

def tune_seed_weight():
    weights = [0.5, 1.0, 2.0, 4.0, 8.0]

    records = []

    for split in ["train", "val"]:

        instances = sorted(
            p for p in (DATA_DIR / split).iterdir()
            if p.is_dir()
        )

        for instance in instances:

            print(f"Tuning: {split}/{instance.name}")

            graph_a = load_graph(instance, "a")
            graph_b = load_graph(instance, "b")

            nodes_a, features_a = extract_features(graph_a)
            nodes_b, features_b = extract_features(graph_b)

            truth_df = pd.read_csv(
                instance / "ground_truth.csv"
            )

            ground_truth = dict(zip(
                truth_df["node_a"],
                truth_df["node_b"]
            ))

            for config in ["random_05", "degree_05"]:

                seeds = load_seeds(instance, config)

                for weight in weights:

                    start = time.perf_counter()

                    predictions = seed_assisted_matching(
                        graph_a, graph_b,
                        nodes_a, features_a,
                        nodes_b, features_b,
                        seeds,
                        seed_weight=weight
                    )

                    metrics = evaluate_predictions(
                        predictions,
                        ground_truth,
                        seeds
                    )

                    records.append({
                        "split": split,
                        "instance": instance.name,
                        "config": config,
                        "seed_weight": weight,
                        "runtime": time.perf_counter() - start,
                        **metrics
                    })

    results = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_DIR / "weight_tuning.csv",
        index=False
    )

    summary = results.groupby(
        ["split", "seed_weight"]
    )[
        ["precision", "recall", "f1",
         "coverage", "unseeded_recall"]
    ].mean()

    print("\nHyperparameter Tuning Results:")
    print(summary.to_string())

    validation = results[
        results["split"] == "val"
    ]

    validation_scores = validation.groupby(
        "seed_weight"
    )["unseeded_recall"].mean()

    best_weight = float(validation_scores.idxmax())

    print("\nBest validation seed weight:", best_weight)

    return best_weight


def iterative_matching(
    graph_a, graph_b,
    nodes_a, features_a,
    nodes_b, features_b,
    seeds,
    seed_weight=2.0,
    confidence_threshold=0.5,
    max_iterations=5,
    confidence_records=None
):
    combined = np.vstack([features_a, features_b])

    mean = combined.mean(axis=0)
    std = combined.std(axis=0)
    std[std == 0] = 1.0

    structural_cost = cdist(
        (features_a - mean) / std,
        (features_b - mean) / std,
        metric="euclidean"
    )

    anchors = dict(seeds)

    for iteration in range(max_iterations + 1):

        anchor_a = list(anchors.keys())
        anchor_b = list(anchors.values())

        used_b = set(anchor_b)

        remaining_a = [
            i for i, node in enumerate(nodes_a)
            if node not in anchors
        ]

        remaining_b = [
            j for j, node in enumerate(nodes_b)
            if node not in used_b
        ]

        if not remaining_a:
            return dict(anchors)

        fingerprint_a = np.array([
            [
                int(graph_a.has_edge(nodes_a[i], a))
                for a in anchor_a
            ]
            for i in remaining_a
        ])

        fingerprint_b = np.array([
            [
                int(graph_b.has_edge(nodes_b[j], b))
                for b in anchor_b
            ]
            for j in remaining_b
        ])

        seed_cost = cdist(
            fingerprint_a,
            fingerprint_b,
            metric="cityblock"
        )

        cost = (
            structural_cost[np.ix_(
                remaining_a, remaining_b
            )]
            + seed_weight * seed_cost
        )

        rows, cols = linear_sum_assignment(cost)

        predictions = dict(anchors)
        confident_matches = {}

        for r, c in zip(rows, cols):

            a = nodes_a[remaining_a[r]]
            b = nodes_b[remaining_b[c]]

            predictions[a] = b

            if cost.shape[1] < 2:
                continue

            alternatives_row = np.delete(cost[r, :], c)
            alternatives_col = np.delete(cost[:, c], r)

            row_margin = (
                alternatives_row.min() - cost[r, c]
            )

            col_margin = (
                alternatives_col.min() - cost[r, c]
            )

            confidence = min(row_margin, col_margin)

            shared_connections = np.dot(
                fingerprint_a[r],
                fingerprint_b[c]
            )

            if (
                confidence >= confidence_threshold
                and shared_connections >= 2
            ):
                confident_matches[a] = b
                if (
                    confidence_records is not None
                    and iteration < max_iterations
                ):
                    confidence_records.append({
                        "node_a": a,
                        "node_b": b,
                        "iteration": iteration + 1,
                        "confidence": float(confidence),
                        "shared_connections": int(
                            shared_connections
                        )
                    })
        

        if (
            iteration == max_iterations
            or not confident_matches
        ):
            return predictions

        anchors.update(confident_matches)

    return predictions


def comprehensive_evaluation():
    records = []

    for split in ["train", "val"]:

        instances = sorted(
            p for p in (DATA_DIR / split).iterdir()
            if p.is_dir()
        )

        for instance in instances:

            print(f"Evaluating: {split}/{instance.name}")

            graph_a = load_graph(instance, "a")
            graph_b = load_graph(instance, "b")

            nodes_a, features_a = extract_features(graph_a)
            nodes_b, features_b = extract_features(graph_b)

            truth_df = pd.read_csv(
                instance / "ground_truth.csv"
            )

            ground_truth = dict(zip(
                truth_df["node_a"],
                truth_df["node_b"]
            ))

            family, difficulty, _ = (
                instance.name.rsplit("_", 2)
            )

            start = time.perf_counter()

            baseline = baseline_matching(
                nodes_a, features_a,
                nodes_b, features_b
            )

            baseline_runtime = (
                time.perf_counter() - start
            )

            for config in SEED_CONFIGS:

                seeds = load_seeds(instance, config)

                strategy, proportion = config.split("_")

                predictions_by_method = [
                    ("baseline", baseline, baseline_runtime)
                ]

                start = time.perf_counter()

                assisted = seed_assisted_matching(
                    graph_a, graph_b,
                    nodes_a, features_a,
                    nodes_b, features_b,
                    seeds,
                    seed_weight=2.0
                )

                predictions_by_method.append((
                    "seed_assisted",
                    assisted,
                    time.perf_counter() - start
                ))

                start = time.perf_counter()

                refined = iterative_matching(
                    graph_a, graph_b,
                    nodes_a, features_a,
                    nodes_b, features_b,
                    seeds,
                    seed_weight=2.0,
                    confidence_threshold=0.5,
                    max_iterations=5
                )

                predictions_by_method.append((
                    "iterative",
                    refined,
                    time.perf_counter() - start
                ))

                for method, predictions, runtime in (
                    predictions_by_method
                ):

                    assert len(predictions) == len(
                        set(predictions.values())
                    )

                    assert set(predictions).issubset(nodes_a)

                    assert set(
                        predictions.values()
                    ).issubset(nodes_b)

                    if method != "baseline":
                        assert all(
                            predictions[a] == b
                            for a, b in seeds.items()
                        )

                    metrics = evaluate_predictions(
                        predictions,
                        ground_truth,
                        seeds
                    )

                    records.append({
                        "split": split,
                        "instance": instance.name,
                        "family": family,
                        "difficulty": difficulty,
                        "node_count": len(nodes_a),
                        "config": config,
                        "strategy": strategy,
                        "seed_percentage": int(proportion),
                        "seed_count": len(seeds),
                        "method": method,
                        "runtime": runtime,
                        **metrics
                    })

    results = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_DIR / "comprehensive_results.csv",
        index=False
    )

    validation = results[results["split"] == "val"]

    metrics_columns = [
        "precision",
        "recall",
        "f1",
        "coverage",
        "unseeded_recall",
        "runtime"
    ]

    summary = validation.groupby(
        ["config", "method"]
    )[metrics_columns].mean()

    summary.to_csv(
        OUTPUT_DIR / "validation_summary.csv"
    )

    print("\nValidation Summary:")
    print(summary.round(4).to_string())

    print("\nOverall Validation Performance:")

    overall = validation.groupby(
        "method"
    )[metrics_columns].mean()

    print(overall.round(4).to_string())

    print("\nTotal experiment records:", len(results))

    return results

def analyze_confidence():
    records = []

    instances = sorted(
        p for p in (DATA_DIR / "val").iterdir()
        if p.is_dir()
    )

    for instance in instances:

        print(f"Confidence analysis: {instance.name}")

        graph_a = load_graph(instance, "a")
        graph_b = load_graph(instance, "b")

        nodes_a, features_a = extract_features(graph_a)
        nodes_b, features_b = extract_features(graph_b)

        truth_df = pd.read_csv(
            instance / "ground_truth.csv"
        )

        ground_truth = dict(zip(
            truth_df["node_a"],
            truth_df["node_b"]
        ))

        for config in SEED_CONFIGS:

            seeds = load_seeds(instance, config)
            confidence_records = []

            iterative_matching(
                graph_a, graph_b,
                nodes_a, features_a,
                nodes_b, features_b,
                seeds,
                seed_weight=2.0,
                confidence_threshold=0.5,
                max_iterations=5,
                confidence_records=confidence_records
            )

            for record in confidence_records:

                records.append({
                    "instance": instance.name,
                    "config": config,
                    **record,
                    "correct": int(
                        ground_truth.get(
                            record["node_a"]
                        ) == record["node_b"]
                    )
                })

    results = pd.DataFrame(records)

    if results.empty:
        print("No promoted matches recorded")
        return results

    results["confidence_group"] = pd.cut(
        results["confidence"],
        bins=[0.5, 1, 2, 4, np.inf],
        labels=["0.5-1", "1-2", "2-4", "4+"],
        right=False
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_DIR / "confidence_analysis.csv",
        index=False
    )

    summary = results.groupby(
        "confidence_group",
        observed=True
    ).agg(
        matches=("correct", "size"),
        accuracy=("correct", "mean")
    )

    summary.to_csv(
        OUTPUT_DIR / "confidence_summary.csv"
    )

    print("\nConfidence Summary:")
    print(summary.round(4).to_string())

    print("\nTotal promoted matches:", len(results))
    print("Promoted match accuracy:",
          round(results["correct"].mean(), 4))

    return results

def generate_test_predictions():

    with open(BASE_DIR / "frozen_settings.json") as file:
        settings = json.load(file)

    instances = sorted(
        p for p in (DATA_DIR / "test").iterdir()
        if p.is_dir()
    )

    records = []

    for instance in instances:

        print(f"Generating predictions: {instance.name}")

        start = time.perf_counter()

        graph_a = load_graph(instance, "a")
        graph_b = load_graph(instance, "b")

        nodes_a, features_a = extract_features(graph_a)
        nodes_b, features_b = extract_features(graph_b)

        feature_runtime = time.perf_counter() - start

        for config in settings["seed_configurations"]:

            seeds = load_seeds(instance, config)

            start = time.perf_counter()

            predictions = iterative_matching(
                graph_a, graph_b,
                nodes_a, features_a,
                nodes_b, features_b,
                seeds,
                seed_weight=settings["seed_weight"],
                confidence_threshold=settings[
                    "confidence_threshold"
                ],
                max_iterations=settings["max_iterations"]
            )

            runtime = time.perf_counter() - start

            assert len(predictions) == len(
                set(predictions.values())
            )

            assert set(predictions).issubset(nodes_a)

            assert set(
                predictions.values()
            ).issubset(nodes_b)

            assert all(
                predictions[a] == b
                for a, b in seeds.items()
            )

            prediction_df = pd.DataFrame(
                list(predictions.items()),
                columns=["node_a", "node_b"]
            )

            prediction_dir = (
                OUTPUT_DIR / "test_predictions"
                / instance.name / config
            )

            prediction_dir.mkdir(
                parents=True, exist_ok=True
            )

            prediction_df.to_csv(
                prediction_dir / "predictions.csv",
                index=False
            )

            records.append({
                "instance": instance.name,
                "config": config,
                "node_count": len(nodes_a),
                "seed_count": len(seeds),
                "predictions": len(predictions),
                "coverage": len(predictions) / len(nodes_a),
                "matching_runtime": runtime,
                "feature_runtime": feature_runtime
            })

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUTPUT_DIR / "test_prediction_summary.csv",
        index=False
    )

    assert len(summary) == 108

    print("\nTest Prediction Generation Complete")
    print("Graph instances:", len(instances))
    print("Prediction files:", len(summary))
    print("Total predicted pairs:",
          summary["predictions"].sum())
    print("Mean coverage:",
          summary["coverage"].mean())
    print("All one-to-one constraints verified")
    print("All original seeds preserved")
    print("No Test ground truth accessed")


def main():
    for split in ["train", "val", "test"]:
        split_dir = DATA_DIR / split

        instances = sorted(
            p for p in split_dir.iterdir() if p.is_dir()
        )

        print(f"{split}: {len(instances)} graph pairs")

    instance = sorted(
        p for p in (DATA_DIR / "train").iterdir()
        if p.is_dir()
    )[0]

    graph_a = load_graph(instance, "a")
    graph_b = load_graph(instance, "b")
    seeds = load_seeds(instance, "random_05")

    print("\nSample instance:", instance.name)
    print("Graph A nodes:", graph_a.number_of_nodes())
    print("Graph A edges:", graph_a.number_of_edges())
    print("Graph B nodes:", graph_b.number_of_nodes())
    print("Graph B edges:", graph_b.number_of_edges())
    print("Known seeds:", len(seeds))
    
    nodes_a, features_a = extract_features(graph_a)
    nodes_b, features_b = extract_features(graph_b)

    print("\nGraph A feature shape:", features_a.shape)
    print("Graph B feature shape:", features_b.shape)

    print("\nFirst five feature vectors:")
    print(features_a[:5])

    assert np.isfinite(features_a).all()
    assert np.isfinite(features_b).all()

    print("\nFeature extraction successful")


    truth_df = pd.read_csv(
        instance / "ground_truth.csv"
    )

    ground_truth = dict(zip(
        truth_df["node_a"],
        truth_df["node_b"]
    ))

    start_time = time.perf_counter()

    predictions = baseline_matching(
        nodes_a, features_a,
        nodes_b, features_b
    )

    runtime = time.perf_counter() - start_time

    metrics = evaluate_predictions(
        predictions, ground_truth, seeds
    )

    assert len(predictions) == len(set(predictions.values()))

    print("\nBaseline Results:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"Runtime: {runtime:.4f} seconds")
    print("Total predictions:", len(predictions))
    print("One-to-one matching verified")


    start_time = time.perf_counter()

    seed_predictions = seed_assisted_matching(
        graph_a, graph_b,
        nodes_a, features_a,
        nodes_b, features_b,
        seeds,
        seed_weight=2.0
    )

    runtime = time.perf_counter() - start_time

    seed_metrics = evaluate_predictions(
        seed_predictions, ground_truth, seeds
    )

    assert len(seed_predictions) == len(
        set(seed_predictions.values())
    )

    assert all(
        seed_predictions[a] == b
        for a, b in seeds.items()
    )

    print("\nSeed-Assisted Results:")

    for metric, value in seed_metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"Runtime: {runtime:.4f} seconds")
    print("Total predictions:", len(seed_predictions))
    print("One-to-one matching verified")
    print("All known seeds preserved")

    print("\nBaseline vs Seed-Assisted:")

    for metric in metrics:
        print(
            f"{metric}: "
            f"{metrics[metric]:.4f} -> "
            f"{seed_metrics[metric]:.4f}"
        )
    
    start_time = time.perf_counter()

    iterative_predictions = iterative_matching(
        graph_a, graph_b,
        nodes_a, features_a,
        nodes_b, features_b,
        seeds,
        seed_weight=2.0,
        confidence_threshold=0.5,
        max_iterations=5
    )

    runtime = time.perf_counter() - start_time

    iterative_metrics = evaluate_predictions(
        iterative_predictions,
        ground_truth,
        seeds
    )

    assert len(iterative_predictions) == len(
        set(iterative_predictions.values())
    )

    assert all(
        iterative_predictions[a] == b
        for a, b in seeds.items()
    )

    print("\nIterative Matching Results:")

    for metric, value in iterative_metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"Runtime: {runtime:.4f} seconds")

    print("\nComparison of All Three Methods:")

    for metric in metrics:
        print(
            f"{metric}: "
            f"{metrics[metric]:.4f} -> "
            f"{seed_metrics[metric]:.4f} -> "
            f"{iterative_metrics[metric]:.4f}"
        )
    #comprehensive_evaluation()
    #best_weight = tune_seed_weight()
    #analyze_confidence()
    #generate_test_predictions()




if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Seed-based graph de-anonymization"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "demo",
            "tune",
            "evaluate",
            "confidence",
            "predict"
        ],
        default="predict"
    )

    args = parser.parse_args()

    if args.mode == "demo":
        main()
    elif args.mode == "tune":
        tune_seed_weight()
    elif args.mode == "evaluate":
        comprehensive_evaluation()
    elif args.mode == "confidence":
        analyze_confidence()
    elif args.mode == "predict":
        generate_test_predictions()

