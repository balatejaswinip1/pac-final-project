
from pathlib import Path
from copy import deepcopy
import json
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
    roc_curve
)

from prepare_data import (
    BASE_DIR,
    OUTPUT_DIR,
    PIXEL_COLUMNS,
    CLASSES,
    SEEDS,
    load_dataset
)


SETTINGS = {
    "hidden_layers": [64, 32],
    "activation": "relu",
    "solver": "adam",
    "learning_rate": 0.001,
    "batch_size": 32,
    "alpha": 0.0001,
    "max_epochs": 600,
    "patience": 10,
    "preprocessing": "StandardScaler",
    "attack_classifier": "LogisticRegression",
    "attack_regularization_C": 1.0,
    "threshold_selection": "shadow_validation_balanced_accuracy",
    "seeds": SEEDS,
    "development_shadows": 3,
    "calibration_shadows": 1,
    "target_validation_excluded_from_attack_test": True
}

PROCEDURES = ["fixed", "early_stopping"]


def load_splits(df, seed):

    path = OUTPUT_DIR / f"seed_{seed}" / "split_ids.json"

    with open(path) as file:
        split_ids = json.load(file)

    indexed = df.set_index("record_id")

    assert len(split_ids) == 15

    all_ids = [
        record_id
        for ids in split_ids.values()
        for record_id in ids
    ]

    assert len(all_ids) == 1500
    assert len(set(all_ids)) == 1500

    splits = {}

    for name, ids in split_ids.items():

        assert len(ids) == 100

        subset = indexed.loc[ids]

        X = subset[PIXEL_COLUMNS].to_numpy(dtype=float)
        y = subset["income"].to_numpy(dtype=int)

        assert set(y) == set(CLASSES)

        splits[name] = (X, y)

    return splits


def train_classifier(
    train_data,
    validation_data,
    procedure,
    model_seed
):

    X_train, y_train = train_data
    X_val, y_val = validation_data

    scaler = StandardScaler()

    # Fit only on this model's training members.
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    model = MLPClassifier(
        hidden_layer_sizes=tuple(
            SETTINGS["hidden_layers"]
        ),
        activation=SETTINGS["activation"],
        solver=SETTINGS["solver"],
        learning_rate_init=SETTINGS["learning_rate"],
        batch_size=SETTINGS["batch_size"],
        alpha=SETTINGS["alpha"],
        random_state=model_seed,
        shuffle=True,
        max_iter=1,
        early_stopping=False
    )

    best_loss = np.inf
    best_model = None
    best_epoch = 0
    waiting = 0
    history = []

    for epoch in range(
        1, SETTINGS["max_epochs"] + 1
    ):

        model.partial_fit(
            X_train_scaled,
            y_train,
            classes=CLASSES
        )

        train_probs = model.predict_proba(
            X_train_scaled
        )

        val_probs = model.predict_proba(
            X_val_scaled
        )

        train_loss = log_loss(
            y_train, train_probs, labels=CLASSES
        )

        val_loss = log_loss(
            y_val, val_probs, labels=CLASSES
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "train_accuracy": accuracy_score(
                y_train, model.predict(X_train_scaled)
            ),
            "validation_accuracy": accuracy_score(
                y_val, model.predict(X_val_scaled)
            )
        })

        if procedure == "early_stopping":

            if val_loss < best_loss:

                best_loss = val_loss
                best_model = deepcopy(model)
                best_epoch = epoch
                waiting = 0

            else:
                waiting += 1

            if waiting >= SETTINGS["patience"]:
                break

    epochs_run = len(history)

    if procedure == "early_stopping":
        model = best_model
        selected_epoch = best_epoch
    else:
        selected_epoch = epochs_run

    return (
        model,
        scaler,
        pd.DataFrame(history),
        epochs_run,
        selected_epoch
    )


def attack_features(model, scaler, data):

    X, y = data

    probabilities = model.predict_proba(
        scaler.transform(X)
    )

    clipped = np.clip(
        probabilities, 1e-15, 1.0
    )

    true_probability = clipped[
        np.arange(len(y)), y
    ]

    loss = -np.log(true_probability)

    entropy = -np.sum(
        clipped * np.log(clipped),
        axis=1
    )

    confidence = probabilities.max(axis=1)

    correctness = (
        model.classes_[probabilities.argmax(axis=1)]
        == y
    ).astype(float)

    # One-hot encoding of the true digit class.
    class_features = np.eye(10)[y]

    features = np.column_stack([
        true_probability,
        loss,
        entropy,
        confidence,
        correctness,
        class_features
    ])

    assert np.isfinite(features).all()

    return features, -loss


def membership_dataset(
    model, scaler, members, nonmembers
):

    member_features, member_scores = (
        attack_features(model, scaler, members)
    )

    nonmember_features, nonmember_scores = (
        attack_features(model, scaler, nonmembers)
    )

    X_attack = np.vstack([
        member_features,
        nonmember_features
    ])

    loss_scores = np.concatenate([
        member_scores,
        nonmember_scores
    ])

    membership_labels = np.concatenate([
        np.ones(len(member_features), dtype=int),
        np.zeros(len(nonmember_features), dtype=int)
    ])

    return (
        X_attack,
        loss_scores,
        membership_labels
    )


def select_threshold(labels, scores):

    fpr, tpr, thresholds = roc_curve(
        labels,
        scores,
        drop_intermediate=False
    )

    # Maximizing TPR - FPR is equivalent to
    # maximizing balanced accuracy.
    objective = tpr - fpr

    best_indices = np.flatnonzero(
        np.isclose(
            objective,
            objective.max(),
            rtol=0,
            atol=1e-12
        )
    )

    # Conservative tie-breaking: highest threshold.
    threshold = float(
        np.max(thresholds[best_indices])
    )

    if not np.isfinite(threshold):
        threshold = float(
            np.nextafter(scores.max(), np.inf)
        )

    return threshold


def evaluate_attack(labels, scores, threshold):

    fpr, tpr, _ = roc_curve(
        labels,
        scores,
        drop_intermediate=False
    )

    # Empirical TPR at FPR <= 5%.
    # No interpolation or splitting tied scores.
    low_fpr_tpr = float(
        np.max(tpr[fpr <= 0.05])
    )

    predicted_membership = (
        scores >= threshold
    ).astype(int)

    members = labels == 1
    nonmembers = labels == 0

    frozen_tpr = float(
        predicted_membership[members].mean()
    )

    frozen_fpr = float(
        predicted_membership[nonmembers].mean()
    )

    metrics = {
        "roc_auc": float(
            roc_auc_score(labels, scores)
        ),
        "tpr_at_5pct_fpr": low_fpr_tpr,
        "frozen_tpr": frozen_tpr,
        "frozen_fpr": frozen_fpr,
        "threshold": float(threshold)
    }

    roc_data = pd.DataFrame({
        "fpr": fpr,
        "tpr": tpr
    })

    return metrics, roc_data


def develop_attacks(
    splits, seed, procedure, output
):

    training_features = []
    training_labels = []

    # Three development shadow models.
    for shadow_number in range(1, 4):

        prefix = f"shadow_{shadow_number}"

        print(
            f"Seed {seed} | {procedure} | "
            f"Training {prefix}",
            flush=True
        )

        model, scaler, history, _, _ = (
            train_classifier(
                splits[f"{prefix}_train"],
                splits[f"{prefix}_val"],
                procedure,
                seed * 100 + shadow_number
            )
        )

        history.to_csv(
            output / f"{prefix}_history.csv",
            index=False
        )

        features, _, labels = membership_dataset(
            model,
            scaler,
            splits[f"{prefix}_train"],
            splits[f"{prefix}_nonmembers"]
        )

        training_features.append(features)
        training_labels.append(labels)

    X_attack = np.vstack(training_features)
    y_attack = np.concatenate(training_labels)

    assert X_attack.shape == (600, 15)
    assert int(y_attack.sum()) == 300

    attack_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=SETTINGS["attack_regularization_C"],
            max_iter=2000,
            random_state=seed
        )
    )

    attack_model.fit(X_attack, y_attack)

    # Independent calibration shadow.
    print(
        f"Seed {seed} | {procedure} | "
        "Training calibration shadow",
        flush=True
    )

    cal_model, cal_scaler, history, _, _ = (
        train_classifier(
            splits["calibration_train"],
            splits["calibration_val"],
            procedure,
            seed * 100 + 4
        )
    )

    history.to_csv(
        output / "calibration_history.csv",
        index=False
    )

    X_cal, loss_scores, y_cal = membership_dataset(
        cal_model,
        cal_scaler,
        splits["calibration_train"],
        splits["calibration_nonmembers"]
    )

    assert X_cal.shape == (200, 15)
    assert int(y_cal.sum()) == 100

    shadow_scores = attack_model.predict_proba(
        X_cal
    )[:, 1]

    thresholds = {
        "loss_threshold": select_threshold(
            y_cal, loss_scores
        ),
        "shadow_attack": select_threshold(
            y_cal, shadow_scores
        )
    }

    calibration_records = []

    for name, scores in [
        ("loss_threshold", loss_scores),
        ("shadow_attack", shadow_scores)
    ]:

        metrics, _ = evaluate_attack(
            y_cal, scores, thresholds[name]
        )

        calibration_records.append({
            "seed": seed,
            "procedure": procedure,
            "attack": name,
            **metrics
        })

    # Freeze attack thresholds and classifier
    # before any target attack-test evaluation.
    with open(
        output / "frozen_thresholds.json", "w"
    ) as file:

        json.dump(
            thresholds, file,
            indent=4, allow_nan=False
        )

    joblib.dump(
        attack_model,
        output / "shadow_attack.joblib"
    )

    return calibration_records


def evaluate_target(
    splits, seed, procedure, output
):

    print(
        f"Seed {seed} | {procedure} | "
        "Training target model",
        flush=True
    )

    start = time.perf_counter()

    model, scaler, history, epochs_run, selected_epoch = (
        train_classifier(
            splits["target_train"],
            splits["target_val"],
            procedure,
            seed * 100
        )
    )

    training_runtime = time.perf_counter() - start

    history.to_csv(
        output / "target_history.csv",
        index=False
    )

    X_train, y_train = splits["target_train"]
    X_test, y_test = splits["target_test"]

    train_accuracy = accuracy_score(
        y_train,
        model.predict(scaler.transform(X_train))
    )

    test_accuracy = accuracy_score(
        y_test,
        model.predict(scaler.transform(X_test))
    )

    with open(
        output / "frozen_thresholds.json"
    ) as file:
        thresholds = json.load(file)

    attack_model = joblib.load(
        output / "shadow_attack.joblib"
    )

    # Target validation is deliberately excluded.
    X_attack, loss_scores, membership_labels = (
        membership_dataset(
            model,
            scaler,
            splits["target_train"],
            splits["target_test"]
        )
    )

    assert len(membership_labels) == 200
    assert int(membership_labels.sum()) == 100

    shadow_scores = attack_model.predict_proba(
        X_attack
    )[:, 1]

    records = []

    for name, scores in [
        ("loss_threshold", loss_scores),
        ("shadow_attack", shadow_scores)
    ]:

        metrics, roc_data = evaluate_attack(
            membership_labels,
            scores,
            thresholds[name]
        )

        roc_data.to_csv(
            output / f"{name}_roc.csv",
            index=False
        )

        records.append({
            "seed": seed,
            "procedure": procedure,
            "attack": name,
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "epochs_run": epochs_run,
            "selected_epoch": selected_epoch,
            "training_runtime": training_runtime,
            **metrics
        })

    pd.DataFrame({
        "membership_label": membership_labels,
        "loss_attack_score": loss_scores,
        "shadow_attack_score": shadow_scores
    }).to_csv(
        output / "target_attack_scores.csv",
        index=False
    )

    return records


def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    df = load_dataset()

    # Freeze the experimental configuration.
    with open(
        BASE_DIR / "frozen_settings.json", "w"
    ) as file:

        json.dump(SETTINGS, file, indent=4)

    all_splits = {
        seed: load_splits(df, seed)
        for seed in SEEDS
    }

    calibration_records = []

    # PHASE 1:
    # Develop and freeze all six attack settings.
    for seed in SEEDS:

        for procedure in PROCEDURES:

            output = (
                OUTPUT_DIR
                / f"seed_{seed}"
                / procedure
            )

            output.mkdir(
                parents=True, exist_ok=True
            )

            calibration_records.extend(
                develop_attacks(
                    all_splits[seed],
                    seed,
                    procedure,
                    output
                )
            )

    pd.DataFrame(calibration_records).to_csv(
        OUTPUT_DIR / "calibration_metrics.csv",
        index=False
    )

    print("\nALL ATTACK SETTINGS FROZEN")

    # PHASE 2:
    # Evaluate targets without modifying settings.
    target_records = []

    for seed in SEEDS:

        for procedure in PROCEDURES:

            output = (
                OUTPUT_DIR
                / f"seed_{seed}"
                / procedure
            )

            target_records.extend(
                evaluate_target(
                    all_splits[seed],
                    seed,
                    procedure,
                    output
                )
            )

    results = pd.DataFrame(target_records)

    assert len(results) == 12
    assert not results.isna().any().any()

    results.to_csv(
        OUTPUT_DIR / "individual_results.csv",
        index=False
    )

    metric_columns = [
        "train_accuracy",
        "test_accuracy",
        "roc_auc",
        "tpr_at_5pct_fpr",
        "frozen_tpr",
        "frozen_fpr",
        "epochs_run",
        "selected_epoch",
        "training_runtime"
    ]

    summary = results.groupby(
        ["procedure", "attack"]
    )[metric_columns].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary.to_csv(
        OUTPUT_DIR / "summary_results.csv"
    )

    print("\nINDIVIDUAL RESULTS:")

    print(results[[
        "seed",
        "procedure",
        "attack",
        "train_accuracy",
        "test_accuracy",
        "roc_auc",
        "tpr_at_5pct_fpr",
        "frozen_tpr",
        "frozen_fpr",
        "epochs_run",
        "selected_epoch"
    ]].round(4).to_string(index=False))

    print("\nMEAN AND SAMPLE STANDARD DEVIATION:")

    print(summary.round(4).to_string())

    print("\nEXPERIMENT COMPLETE")
    print("Random seeds:", SEEDS)
    print("Target models trained: 6")
    print("Development shadow models trained: 18")
    print("Calibration shadow models trained: 6")
    print("Total attack evaluation records:", len(results))
    print("All attacks frozen before target evaluation")


if __name__ == "__main__":
    main()
