
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "student" / "seed_based" / "test"
PRED_DIR = BASE_DIR / "results" / "test_predictions"

CONFIGS = [
    "random_01", "random_05", "random_10",
    "degree_01", "degree_05", "degree_10"
]

verified_files = 0
total_pairs = 0

for instance in sorted(DATA_DIR.iterdir()):

    if not instance.is_dir():
        continue

    nodes_a = set(pd.read_csv(
        instance / "nodes_a.csv"
    )["node_id"])

    nodes_b = set(pd.read_csv(
        instance / "nodes_b.csv"
    )["node_id"])

    for config in CONFIGS:

        path = (
            PRED_DIR / instance.name
            / config / "predictions.csv"
        )

        assert path.exists(), f"Missing: {path}"

        df = pd.read_csv(path)

        assert list(df.columns) == ["node_a", "node_b"]
        assert not df.isna().any().any()
        assert df["node_a"].is_unique
        assert df["node_b"].is_unique

        assert set(df["node_a"]).issubset(nodes_a)
        assert set(df["node_b"]).issubset(nodes_b)

        assert len(df) == len(nodes_a)

        seeds = pd.read_csv(
            instance / f"seeds_{config}.csv"
        )

        predictions = dict(zip(
            df["node_a"], df["node_b"]
        ))

        for a, b in seeds.itertuples(
            index=False, name=None
        ):
            assert predictions.get(a) == b

        verified_files += 1
        total_pairs += len(df)

assert verified_files == 108

assert len(list(
    PRED_DIR.rglob("predictions.csv")
)) == 108

print("SUBMISSION VERIFICATION PASSED")
print("Verified prediction files:", verified_files)
print("Total predicted pairs:", total_pairs)
print("Correct CSV format: PASS")
print("No missing values: PASS")
print("Valid node identifiers: PASS")
print("One-to-one correspondence: PASS")
print("Seed preservation: PASS")
print("Full coverage: PASS")
