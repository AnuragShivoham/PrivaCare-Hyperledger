
"""
MediBELL Privacy-Utility Experiment.

Compares Federated DP-GNB at different epsilon values.

Fixed across experiments:
- Hospital datasets
- Local train/test splits
- Delta
- Feature preprocessing
- Model architecture
- Federated aggregation method

IMPORTANT:
All epsilon experiments reuse the same private training data.
Their privacy expenditures must be composed if multiple outputs
are released.
"""

import json
from pathlib import Path

import pandas as pd
from scipy.stats import t

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from config import MediBELLGNBConfig, DPConfig
from hospital_data_loader import load_all_hospitals
from preprocessing import preprocess_features
from client import FederatedGNBClient
from server import FederatedGNBServer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIRECTORY = (
    PROJECT_DIR.parent.parent / "datasets"
)

RESULTS_DIRECTORY = PROJECT_DIR / "results"

TARGET_COLUMN = "health_event"

EPSILON_VALUES = [
    0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.1, 1.2, 1.3, 1.4,
    1.5, 1.6, 1.7, 1.8, 1.9, 2.0
]

NUM_TRIALS = 50

DELTA = 1e-5

TEST_SIZE = 0.20
SPLIT_RANDOM_SEED = 42
ROUND_ID = 1



# ============================================================
# DATA SPLITTING
# ============================================================

def split_hospital_data(datasets):

    train_data = {}
    test_data = {}

    for client_id, df in datasets.items():

        train_df, test_df = train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=SPLIT_RANDOM_SEED,
            stratify=df[TARGET_COLUMN],
        )

        train_data[client_id] = train_df.reset_index(drop=True)
        test_data[client_id] = test_df.reset_index(drop=True)

    return train_data, test_data


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(y_true, y_pred, class_labels):

    return {
        "samples": int(len(y_true)),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=class_labels,
                average="weighted",
                zero_division=0,
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=class_labels,
        ).tolist(),
    }


# ============================================================
# RUN ONE FEDERATED DP EXPERIMENT
# ============================================================

def run_epsilon_experiment(
    epsilon,
    train_data,
    test_data,
    base_config,
):

    print("\n" + "=" * 65)
    print(f"FEDERATED DP-GNB | EPSILON = {epsilon}")
    print("=" * 65)

    # Create a fresh configuration for this epsilon.
    config = MediBELLGNBConfig()

    config.dp = DPConfig(
        epsilon=epsilon,
        delta=DELTA,
        random_seed=SPLIT_RANDOM_SEED,
    )

    config.model = base_config.model
    config.federation = base_config.federation

    config.validate()

    contributions = []

    # --------------------------------------------------------
    # CLIENT CONTRIBUTIONS
    # --------------------------------------------------------

    for client_id, train_df in train_data.items():

        client = FederatedGNBClient(
            client_id=client_id,
            model_config=config.model,
            dp_config=config.dp,
            round_id=ROUND_ID,
        )

        contribution = client.create_private_contribution(
            train_df,
            target_column=TARGET_COLUMN,
        )

        contributions.append(contribution)

        print(
            f"{client_id}: "
            f"epsilon={contribution.epsilon}, "
            f"delta={contribution.delta}, "
            f"sigma={contribution.noise_sigma:.6f}"
        )

    # --------------------------------------------------------
    # FEDERATED AGGREGATION
    # --------------------------------------------------------

    server = FederatedGNBServer(
        model_config=config.model
    )

    global_model = server.aggregate(
        contributions
    )

    # --------------------------------------------------------
    # LOCAL TEST EVALUATION
    # --------------------------------------------------------

    all_true = []
    all_pred = []

    per_client_results = {}

    for client_id, test_df in test_data.items():

        X_test = preprocess_features(
            test_df,
            config.model,
        )

        y_test = test_df[TARGET_COLUMN].to_numpy()

        predictions = global_model.predict(X_test)

        metrics = evaluate_model(
            y_test,
            predictions,
            config.model.class_labels,
        )

        per_client_results[client_id] = metrics

        all_true.extend(y_test.tolist())
        all_pred.extend(predictions.tolist())

        print(
            f"{client_id}: "
            f"accuracy={metrics['accuracy']:.6f}, "
            f"macro_f1={metrics['macro_f1']:.6f}"
        )

    pooled_metrics = evaluate_model(
        np.asarray(all_true),
        np.asarray(all_pred),
        config.model.class_labels,
    )

    print("\nPOOLED RESULTS")
    print("Accuracy:", pooled_metrics["accuracy"])
    print("Macro F1:", pooled_metrics["macro_f1"])
    print("Weighted F1:", pooled_metrics["weighted_f1"])

    return {
        "epsilon": epsilon,
        "delta": DELTA,
        "round_id": ROUND_ID,
        "number_of_clients": len(contributions),

        "noise_sigma_per_client": {
            c.client_id: c.noise_sigma
            for c in contributions
        },

        "global_class_counts": (
            global_model.class_counts.tolist()
        ),

        "pooled": pooled_metrics,

        "per_client": per_client_results,
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):

    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        RESULTS_DIRECTORY / "privacy_utility_results.json"
    )

    with json_path.open("w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    # Flatten pooled results into a CSV table.
    rows = []

    for epsilon, result in results["experiments"].items():

        metrics = result["pooled"]

        rows.append({
            "epsilon": float(epsilon),
            "delta": result["delta"],
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        })

    dataframe = pd.DataFrame(rows)

    csv_path = (
        RESULTS_DIRECTORY / "privacy_utility_results.csv"
    )

    dataframe.to_csv(
        csv_path,
        index=False,
    )

    # Per-client evaluation results.
    client_rows = []

    for epsilon, result in results["experiments"].items():

        for client_id, metrics in result["per_client"].items():

            client_rows.append({
                "epsilon": float(epsilon),
                "client_id": client_id,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            })

    client_dataframe = pd.DataFrame(client_rows)

    client_csv_path = (
        RESULTS_DIRECTORY / "privacy_utility_per_client.csv"
    )

    client_dataframe.to_csv(
        client_csv_path,
        index=False,
    )

    print("\nResults saved:")
    print(json_path)
    print(csv_path)
    print(client_csv_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("MEDIBELL PRIVACY-UTILITY EXPERIMENT")
    print("=" * 65)

    base_config = MediBELLGNBConfig()
    base_config.validate()

    print("\nLoading hospital datasets...")

    datasets = load_all_hospitals(
        str(DATASET_DIRECTORY)
    )

    if len(datasets) != base_config.federation.num_clients:
        raise ValueError(
            "Loaded client count does not match configuration."
        )

    print("Clients:", len(datasets))

    # Use identical splits for every epsilon experiment.
    train_data, test_data = split_hospital_data(
        datasets
    )

    print("\nTraining records per client:")
    for client_id, df in train_data.items():
        print(client_id, len(df))

    print("\nTest records per client:")
    for client_id, df in test_data.items():
        print(client_id, len(df))

    experiments = {}

    for epsilon in EPSILON_VALUES:

        result = run_epsilon_experiment(
            epsilon=epsilon,
            train_data=train_data,
            test_data=test_data,
            base_config=base_config,
        )

        experiments[str(epsilon)] = result

    # --------------------------------------------------------
    # FINAL PRIVACY-UTILITY TABLE
    # --------------------------------------------------------

    comparison_rows = []

    for epsilon, result in experiments.items():

        metrics = result["pooled"]

        comparison_rows.append({
            "epsilon": float(epsilon),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        })

    comparison = pd.DataFrame(comparison_rows)

    print("\n\nPRIVACY-UTILITY COMPARISON")
    print("=" * 65)
    print(comparison.to_string(index=False))

    results = {
        "experiment_name": "MediBELL Federated DP-GNB Privacy-Utility Sweep",
        "delta": DELTA,
        "epsilon_values": EPSILON_VALUES,
        "test_size": TEST_SIZE,
        "split_random_seed": SPLIT_RANDOM_SEED,
        "federated_round": ROUND_ID,
        "number_of_clients": len(datasets),

        "privacy_accounting_warning": (
            "All epsilon runs reuse the same private training records. "
            "If multiple trained models or outputs are released, "
            "privacy composition must be accounted for. "
            "These results are not a single epsilon guarantee."
        ),

        "experiments": experiments,
    }

    save_results(results)

    print("\nPRIVACY-UTILITY EXPERIMENT COMPLETED.")


if __name__ == "__main__":
    main()
