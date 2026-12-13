
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import t

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from config import DPConfig, GNBConfig
from preprocessing import preprocess_features
from client import FederatedGNBClient
from server import FederatedGNBServer
from hospital_data_loader import load_all_hospitals

DATASET_DIRECTORY = (
    r"C:\Users\ANURAG\Dropbox\Privacy_AI\PrivaCare-AI\datasets"
)


# ============================================================
# CONFIGURATION
# ============================================================

EPSILON_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

DELTA = 1e-5

NUM_TRIALS = 10

TEST_SIZE = 0.2

RANDOM_STATE = 42

TARGET_COLUMN = "health_event"

CLASS_LABELS = [0, 1, 2, 3]

OUTPUT_DIR = Path("results")

CLASS_NAMES = {
    0: "Healthy",
    1: "Pre-diabetic",
    2: "Hypertensive",
    3: "Metabolic Risk"
}


# ============================================================
# CREATE FIXED TRAIN / TEST SPLITS
# ============================================================

def create_fixed_client_splits(hospital_datasets):

    client_splits = {}

    for client_id, df in hospital_datasets.items():

        train_df, test_df = train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df[TARGET_COLUMN],
        )

        client_splits[client_id] = {
            "train": train_df.reset_index(drop=True),
            "test": test_df.reset_index(drop=True),
        }

        print(
            f"{client_id}: "
            f"Training records = {len(train_df)}, "
            f"Testing records = {len(test_df)}"
        )

    return client_splits


# ============================================================
# RUN ONE FEDERATED DP EXPERIMENT
# ============================================================

def run_single_trial(client_splits, epsilon, trial_number):

    # DP configuration for this epsilon.
    dp_config = DPConfig(
        epsilon=epsilon,
        delta=DELTA,
        random_seed=RANDOM_STATE,
    )

    model_config = GNBConfig()

    contributions = []

    # --------------------------------------------------------
    # CLIENT-SIDE COMPUTATION
    # --------------------------------------------------------

    for client_id, split in client_splits.items():

        train_df = split["train"]

        client = FederatedGNBClient(
            client_id=client_id,
            model_config=model_config,
            dp_config=dp_config,
            round_id=trial_number,
        )

        contribution = client.create_private_contribution(
            train_df,
            target_column=TARGET_COLUMN,
        )

        contributions.append(contribution)

    # --------------------------------------------------------
    # SERVER-SIDE AGGREGATION
    # --------------------------------------------------------

    server = FederatedGNBServer(model_config)

    global_model = server.aggregate(contributions)

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    all_y_true = []
    all_y_pred = []

    client_metrics = {}

    for client_id, split in client_splits.items():

        test_df = split["test"]

        X_test = preprocess_features(
            test_df,
            model_config,
        )

        y_true = test_df[TARGET_COLUMN].to_numpy()

        y_pred = global_model.predict(X_test)

        all_y_true.extend(y_true.tolist())
        all_y_pred.extend(y_pred.tolist())

        client_accuracy = accuracy_score(
            y_true,
            y_pred,
        )

        client_metrics[client_id] = {
            "accuracy": float(client_accuracy),
        }

    y_true = np.asarray(all_y_true)
    y_pred = np.asarray(all_y_pred)

    # --------------------------------------------------------
    # POOLED METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASS_LABELS,
            average="weighted",
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
    )

    return {
        "epsilon": float(epsilon),
        "trial": int(trial_number),

        "accuracy": float(accuracy),

        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),

        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),

        "class_precision": precision.tolist(),
        "class_recall": recall.tolist(),
        "class_f1": f1.tolist(),
        "class_support": support.tolist(),

        "confusion_matrix": cm.tolist(),

        "client_metrics": client_metrics,
    }


# ============================================================
# RUN REPEATED EXPERIMENTS
# ============================================================

def run_repeated_experiment(
    client_splits,
    epsilon_values=EPSILON_VALUES,
    num_trials=NUM_TRIALS,
):

    all_results = []

    total_runs = len(epsilon_values) * num_trials
    completed_runs = 0

    for epsilon in epsilon_values:

        print("\n" + "=" * 65)
        print(f"EPSILON = {epsilon}")
        print("=" * 65)

        for trial in range(1, num_trials + 1):

            completed_runs += 1

            print(
                f"\nRun {completed_runs}/{total_runs} "
                f"| Epsilon = {epsilon} "
                f"| Trial = {trial}/{num_trials}"
            )

            result = run_single_trial(
                client_splits=client_splits,
                epsilon=epsilon,
                trial_number=trial,
            )

            all_results.append(result)

            print(
                f"Accuracy = {result['accuracy']:.6f} | "
                f"Macro-F1 = {result['macro_f1']:.6f} | "
                f"Weighted-F1 = {result['weighted_f1']:.6f}"
            )

            for client_id, metrics in result["client_metrics"].items():

                print(
                    f"  {client_id}: "
                    f"Accuracy = {metrics['accuracy']:.6f}"
                )

    return all_results


# ============================================================
# CONFIDENCE INTERVAL CALCULATION
# ============================================================

def calculate_confidence_interval(values):

    values = np.asarray(values, dtype=float)

    n = len(values)

    mean = float(np.mean(values))

    if n < 2:
        return mean, 0.0, mean, mean

    std = float(np.std(values, ddof=1))

    standard_error = std / np.sqrt(n)

    critical_value = t.ppf(
        0.975,
        df=n - 1,
    )

    margin = critical_value * standard_error

    return (
        mean,
        std,
        mean - margin,
        mean + margin,
    )


# ============================================================
# OVERALL PRIVACY-UTILITY SUMMARY
# ============================================================

def summarize_repeated_results(results):

    df = pd.DataFrame(results)

    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]

    summary_rows = []

    for epsilon, group in df.groupby("epsilon"):

        for metric in metrics:

            mean, std, ci_lower, ci_upper = (
                calculate_confidence_interval(
                    group[metric].values
                )
            )

            summary_rows.append({
                "epsilon": float(epsilon),
                "metric": metric,
                "mean": mean,
                "std": std,
                "ci_95_lower": ci_lower,
                "ci_95_upper": ci_upper,
                "trials": len(group),
            })

    return pd.DataFrame(summary_rows)


# ============================================================
# CLASS-WISE PERFORMANCE SUMMARY
# ============================================================

def summarize_class_metrics(results):

    rows = []

    for epsilon in EPSILON_VALUES:

        epsilon_results = [
            result
            for result in results
            if result["epsilon"] == epsilon
        ]

        for class_index, class_label in enumerate(CLASS_LABELS):

            for metric_name in [
                "class_precision",
                "class_recall",
                "class_f1",
            ]:

                values = [
                    result[metric_name][class_index]
                    for result in epsilon_results
                ]

                mean, std, ci_lower, ci_upper = (
                    calculate_confidence_interval(values)
                )

                rows.append({
                    "epsilon": epsilon,
                    "class": class_label,
                    "metric": metric_name,
                    "mean": mean,
                    "std": std,
                    "ci_95_lower": ci_lower,
                    "ci_95_upper": ci_upper,
                })

    return pd.DataFrame(rows)


# ============================================================
# CLIENT-WISE PERFORMANCE SUMMARY
# ============================================================

def summarize_client_metrics(results):

    rows = []

    for epsilon in EPSILON_VALUES:

        epsilon_results = [
            result
            for result in results
            if result["epsilon"] == epsilon
        ]

        if not epsilon_results:
            continue

        client_ids = list(
            epsilon_results[0]["client_metrics"].keys()
        )

        for client_id in client_ids:

            values = [
                result["client_metrics"][client_id]["accuracy"]
                for result in epsilon_results
            ]

            mean, std, ci_lower, ci_upper = (
                calculate_confidence_interval(values)
            )

            rows.append({
                "epsilon": epsilon,
                "client_id": client_id,
                "accuracy_mean": mean,
                "accuracy_std": std,
                "ci_95_lower": ci_lower,
                "ci_95_upper": ci_upper,
            })

    return pd.DataFrame(rows)


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results,
    summary_df,
    class_summary_df,
    client_summary_df,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Individual trial results.
    with open(
        OUTPUT_DIR / "repeated_trial_results.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    # Overall metrics.
    summary_df.to_csv(
        OUTPUT_DIR / "repeated_experiment_summary.csv",
        index=False,
    )

    # Class-wise metrics.
    class_summary_df.to_csv(
        OUTPUT_DIR / "repeated_class_summary.csv",
        index=False,
    )

    # Client-wise metrics.
    client_summary_df.to_csv(
        OUTPUT_DIR / "repeated_client_summary.csv",
        index=False,
    )

    print("\nAll results saved successfully.")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nMEDIBELL FEDERATED DP PRIVACY-UTILITY EXPERIMENT")
    print("=" * 65)

    # Load the four hospital datasets independently.
    print("\nLoading hospital datasets...")

    hospital_datasets = load_all_hospitals(DATASET_DIRECTORY)

    for client_id, df in hospital_datasets.items():

        print(
            f"{client_id}: {len(df)} records"
        )

    # Create fixed splits once.
    print("\nCreating fixed train/test splits...")

    client_splits = create_fixed_client_splits(
        hospital_datasets
    )

    # Execute all trials.
    print("\nStarting repeated experiments...")

    results = run_repeated_experiment(
        client_splits=client_splits,
        epsilon_values=EPSILON_VALUES,
        num_trials=NUM_TRIALS,
    )

    # Calculate summaries.
    print("\nCalculating statistical summaries...")

    summary_df = summarize_repeated_results(results)

    class_summary_df = summarize_class_metrics(results)

    client_summary_df = summarize_client_metrics(results)

    # Save all outputs.
    save_results(
        results=results,
        summary_df=summary_df,
        class_summary_df=class_summary_df,
        client_summary_df=client_summary_df,
    )

    # Display final results.
    print("\n" + "=" * 65)
    print("OVERALL PRIVACY-UTILITY SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 65)
    print("CLASS-WISE SUMMARY")
    print("=" * 65)

    print(
        class_summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 65)
    print("CLIENT-WISE SUMMARY")
    print("=" * 65)

    print(
        client_summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nExperiment completed successfully.")

    print(
        f"Results directory: {OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()
