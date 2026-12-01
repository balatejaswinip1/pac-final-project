
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "student" / "seed_free"
OUTPUT_DIR = BASE_DIR / "results"


def load_graph(instance, name):
    nodes = pd.read_csv(instance / f"nodes_{name}.csv")
    edges = pd.read_csv(instance / f"edges_{name}.csv")

    graph = nx.Graph()
    graph.add_nodes_from(nodes["node_id"])
    graph.add_edges_from(
        edges[["source", "target"]].itertuples(
            index=False, name=None
        )
    )
    return graph


def extract_features(graph):
    nodes = list(graph.nodes())
    degrees = dict(graph.degree())
    clustering = nx.clustering(graph)
    pagerank = nx.pagerank(graph)

    features = []

    for node in nodes:
        neighbors = list(graph.neighbors(node))
        nd = [degrees[n] for n in neighbors]

        two_hop = set()
        for neighbor in neighbors:
            two_hop.update(graph.neighbors(neighbor))

        two_hop.discard(node)
        two_hop.difference_update(neighbors)

        features.append([
            degrees[node],
            np.mean(nd) if nd else 0,
            np.std(nd) if nd else 0,
            np.min(nd) if nd else 0,
            np.max(nd) if nd else 0,
            np.median(nd) if nd else 0,
            clustering[node],
            len(two_hop),
            np.mean([degrees[n] for n in two_hop])
            if two_hop else 0,
            pagerank[node],
            np.mean([clustering[n] for n in neighbors])
            if neighbors else 0
        ])

    features = np.array(features, dtype=float)
    assert np.isfinite(features).all()

    return nodes, features


def structural_cost(features_a, features_b):
    combined = np.vstack([features_a, features_b])
    mean = combined.mean(axis=0)
    std = combined.std(axis=0)
    std[std == 0] = 1.0

    return cdist(
        (features_a - mean) / std,
        (features_b - mean) / std,
        metric="euclidean"
    )


def match_nodes(nodes_a, nodes_b, cost):
    rows, cols = linear_sum_assignment(cost)

    predictions = {
        nodes_a[r]: nodes_b[c]
        for r, c in zip(rows, cols)
    }

    assert len(predictions) == len(set(predictions.values()))
    return predictions


def evaluate(predictions, truth):
    correct = sum(
        truth.get(a) == b
        for a, b in predictions.items()
    )

    precision = correct / len(predictions) if predictions else 0
    recall = correct / len(truth)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": len(predictions) / len(truth)
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for split in ["train", "val"]:
        instances = sorted(
            p for p in (DATA_DIR / split).iterdir()
            if p.is_dir()
        )

        assert len(instances) == (
            27 if split == "train" else 9
        )

        for instance in instances:
            print(f"Evaluating: {split}/{instance.name}")

            graph_a = load_graph(instance, "a")
            graph_b = load_graph(instance, "b")

            start = time.perf_counter()

            nodes_a, fa = extract_features(graph_a)
            nodes_b, fb = extract_features(graph_b)

            feature_runtime = time.perf_counter() - start

            truth_df = pd.read_csv(
                instance / "ground_truth.csv"
            )

            truth = dict(zip(
                truth_df["node_a"],
                truth_df["node_b"]
            ))

            family, difficulty, _ = instance.name.rsplit("_", 2)

            for method in ["degree", "structural"]:
                start = time.perf_counter()

                if method == "degree":
                    cost = structural_cost(
                        fa[:, :1], fb[:, :1]
                    )
                else:
                    cost = structural_cost(fa, fb)

                predictions = match_nodes(
                    nodes_a, nodes_b, cost
                )

                runtime = time.perf_counter() - start

                records.append({
                    "split": split,
                    "instance": instance.name,
                    "family": family,
                    "difficulty": difficulty,
                    "node_count": len(nodes_a),
                    "method": method,
                    "matching_runtime": runtime,
                    "feature_runtime": feature_runtime,
                    **evaluate(predictions, truth)
                })

    results = pd.DataFrame(records)

    results.to_csv(
        OUTPUT_DIR / "initial_results.csv",
        index=False
    )

    summary = results.groupby(
        ["split", "method"]
    )[
        ["precision", "recall", "f1",
         "coverage", "matching_runtime"]
    ].mean()

    print("\nInitial Experimental Results:")
    print(summary.round(4).to_string())
    print("\nTotal records:", len(results))


if __name__ == "__main__":
    main()
