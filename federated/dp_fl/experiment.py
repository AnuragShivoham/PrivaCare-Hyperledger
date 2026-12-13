
"""
MediBELL: Four-client Federated DP-GNB Experiment.

Experiments:
1. Local-only non-private Gaussian Naive Bayes.
2. Centralized non-private Gaussian Naive Bayes (simulation benchmark).
3. Four-client Federated Gaussian Naive Bayes with DP-protected
   sufficient statistics.

Each client retains its own train/test split.
Only DP-protected training statistics are passed to the FL server.
"""

import json
import hashlib
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

try:
    from .config import MediBELLGNBConfig
    from .preprocessing import preprocess_features
    from .hospital_data_loader import load_all_hospitals
    from .client import FederatedGNBClient
    from .server import FederatedGNBServer
    from .privacy_accountant import SequentialPrivacyAccountant
    from .model_artifact import save_model_artifact
except ImportError:
    from config import MediBELLGNBConfig
    from preprocessing import preprocess_features
    from hospital_data_loader import load_all_hospitals
    from client import FederatedGNBClient
    from server import FederatedGNBServer
    from privacy_accountant import SequentialPrivacyAccountant
    from model_artifact import save_model_artifact


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIRECTORY = (
    PROJECT_DIR.parent.parent / "datasets"
)

RESULTS_DIRECTORY = PROJECT_DIR / "results"
RUN_DIRECTORY = None

TARGET_COLUMN = "health_event"

TEST_SIZE = 0.20
SPLIT_RANDOM_SEED = 42
FEDERATED_ROUND = 1


# ============================================================
# DATA SPLITTING
# ============================================================

def split_hospital_data(clients):
    """
    Independently split every hospital dataset.

    Original hospital boundaries are preserved.
    """

    train_data = {}
    test_data = {}

    for client_id, df in clients.items():

        train_df, test_df = train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=SPLIT_RANDOM_SEED,
            stratify=df[TARGET_COLUMN],
        )

        train_data[client_id] = train_df.reset_index(drop=True)
        test_data[client_id] = test_df.reset_index(drop=True)

        print(f"\n{client_id}")
        print("Training records:", len(train_data[client_id]))
        print("Testing records:", len(test_data[client_id]))

    return train_data, test_data


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_xy(df, model_config):

    X = preprocess_features(df, model_config)

    y = df[TARGET_COLUMN].to_numpy()

    return X, y


# ============================================================
# EVALUATION
# ============================================================

def evaluate_predictions(y_true, y_pred, class_labels):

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

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        ),
    }


def print_metrics(title, metrics):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print("Samples          :", metrics["samples"])
    print("Accuracy         :", round(metrics["accuracy"], 4))
    print("Macro Precision  :", round(metrics["macro_precision"], 4))
    print("Macro Recall     :", round(metrics["macro_recall"], 4))
    print("Macro F1         :", round(metrics["macro_f1"], 4))
    print("Weighted F1      :", round(metrics["weighted_f1"], 4))

    print("\nConfusion Matrix:")
    print(np.array(metrics["confusion_matrix"]))


# ============================================================
# EXPERIMENT 1: LOCAL-ONLY GNB
# ============================================================

def run_local_baselines(train_data, test_data, config):

    results = {}

    all_true = []
    all_pred = []

    print("\n\nEXPERIMENT 1: LOCAL-ONLY GNB")

    for client_id in train_data:

        X_train, y_train = prepare_xy(
            train_data[client_id],
            config.model,
        )

        X_test, y_test = prepare_xy(
            test_data[client_id],
            config.model,
        )

        model = GaussianNB(
            var_smoothing=1e-9
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = evaluate_predictions(
            y_test,
            predictions,
            config.model.class_labels,
        )

        results[client_id] = metrics

        all_true.extend(y_test.tolist())
        all_pred.extend(predictions.tolist())

        print_metrics(
            f"LOCAL GNB - {client_id}",
            metrics,
        )

    pooled_metrics = evaluate_predictions(
        np.asarray(all_true),
        np.asarray(all_pred),
        config.model.class_labels,
    )

    print_metrics(
        "LOCAL GNB - POOLED HOSPITAL TEST RESULTS",
        pooled_metrics,
    )

    return {
        "per_client": results,
        "pooled": pooled_metrics,
    }


# ============================================================
# EXPERIMENT 2: CENTRALIZED NON-PRIVATE GNB
# ============================================================

def run_centralized_baseline(train_data, test_data, config):

    print("\n\nEXPERIMENT 2: CENTRALIZED NON-PRIVATE GNB")

    # This is a simulation-only reference.
    # Raw training records are pooled in memory here.
    pooled_train = pd.concat(
        list(train_data.values()),
        ignore_index=True,
    )

    pooled_test = pd.concat(
        list(test_data.values()),
        ignore_index=True,
    )

    X_train, y_train = prepare_xy(
        pooled_train,
        config.model,
    )

    X_test, y_test = prepare_xy(
        pooled_test,
        config.model,
    )

    model = GaussianNB(
        var_smoothing=1e-9
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = evaluate_predictions(
        y_test,
        predictions,
        config.model.class_labels,
    )

    print_metrics(
        "CENTRALIZED NON-PRIVATE GNB",
        metrics,
    )

    return metrics



# ============================================================
# CONTRIBUTION PERSISTENCE AND INTEGRITY
# ============================================================

def create_run_directory():
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + uuid.uuid4().hex[:8]
    )
    directory = RESULTS_DIRECTORY / "runs" / run_id
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    os.chmod(directory, 0o700)
    return run_id, directory


def atomic_private_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)

    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    temporary = Path(temporary_name)

    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        if temporary.exists():
            temporary.unlink()


def persist_and_verify_contributions(contributions, run_id, run_directory):
    expected_ids = [f"client_{i}" for i in range(1, 5)]
    actual_ids = sorted(c.client_id for c in contributions)

    if actual_ids != expected_ids:
        raise ValueError(
            f"Expected exactly {expected_ids}; received {actual_ids}"
        )

    if len({c.client_id for c in contributions}) != 4:
        raise ValueError("Duplicate contribution client IDs")

    rounds = {int(c.round_id) for c in contributions}
    epsilons = {float(c.epsilon) for c in contributions}
    deltas = {float(c.delta) for c in contributions}

    if len(rounds) != 1 or len(epsilons) != 1 or len(deltas) != 1:
        raise ValueError("Contribution round/privacy parameters differ")

    contribution_dir = run_directory / "contributions"
    contribution_dir.mkdir(mode=0o700)
    os.chmod(contribution_dir, 0o700)

    entries = []

    for contribution in sorted(contributions, key=lambda c: c.client_id):
        payload = contribution.canonical_json().encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()

        if digest != contribution.sha256():
            raise ValueError(
                f"In-memory hash mismatch: {contribution.client_id}"
            )

        filename = f"{contribution.client_id}.json"
        destination = contribution_dir / filename
        atomic_private_write(destination, payload)

        persisted = destination.read_bytes()
        persisted_hash = hashlib.sha256(persisted).hexdigest()

        if persisted_hash != digest:
            raise ValueError(
                f"Persisted payload hash mismatch: {contribution.client_id}"
            )

        entries.append({
            "client_id": contribution.client_id,
            "round_id": int(contribution.round_id),
            "epsilon": float(contribution.epsilon),
            "delta": float(contribution.delta),
            "noise_sigma": float(contribution.noise_sigma),
            "relative_path": f"contributions/{filename}",
            "sha256": digest,
        })

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "round_id": next(iter(rounds)),
        "number_of_clients": 4,
        "epsilon_per_client": next(iter(epsilons)),
        "delta_per_client": next(iter(deltas)),
        "contributions": entries,
    }

    manifest_bytes = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

    manifest_path = run_directory / "contribution_manifest.json"
    atomic_private_write(manifest_path, manifest_bytes)

    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()

    # Independent read-back verification of manifest and every payload.
    persisted_manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(persisted_manifest_bytes).hexdigest() != manifest_hash:
        raise ValueError("Manifest read-back hash mismatch")

    persisted_manifest = json.loads(persisted_manifest_bytes)
    if persisted_manifest != manifest:
        raise ValueError("Manifest read-back content mismatch")

    for entry in entries:
        payload_path = run_directory / entry["relative_path"]
        actual_hash = hashlib.sha256(payload_path.read_bytes()).hexdigest()
        if actual_hash != entry["sha256"]:
            raise ValueError(
                f"Final verification failed: {entry['client_id']}"
            )

    print("\nCONTRIBUTION INTEGRITY VERIFICATION: PASS")
    print("Run ID:", run_id)
    print("Verified contributions:", len(entries))
    print("Manifest SHA-256:", manifest_hash)

    return {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "contribution_count": len(entries),
        "contribution_ids": actual_ids,
        "contribution_hashes": {
            item["client_id"]: item["sha256"] for item in entries
        },
    }


# ============================================================
# EXPERIMENT 3: FEDERATED DP-GNB
# ============================================================

def run_federated_dp_gnb(train_data, test_data, config):

    print("\n\nEXPERIMENT 3: FEDERATED DP-GNB")

    clients = []
    contributions = []
    accountant = SequentialPrivacyAccountant(disjoint_clients=False)

    # --------------------------------------------------------
    # LOCAL CLIENT TRAINING
    # --------------------------------------------------------

    for client_id, train_df in train_data.items():

        print(f"\nPreparing contribution: {client_id}")

        client = FederatedGNBClient(
            client_id=client_id,
            model_config=config.model,
            dp_config=config.dp,
            round_id=FEDERATED_ROUND,
        )

        contribution = client.create_private_contribution(
            train_df,
            target_column=TARGET_COLUMN,
        )

        clients.append(client)
        contributions.append(contribution)
        accountant.record_release(
            client_id=contribution.client_id,
            release_id=f"round_{contribution.round_id}",
            epsilon=contribution.epsilon,
            delta=contribution.delta,
        )

        print("Client ID:", contribution.client_id)
        print("Round ID:", contribution.round_id)
        print("Epsilon:", contribution.epsilon)
        print("Delta:", contribution.delta)
        print("Noise sigma:", contribution.noise_sigma)

    if RUN_DIRECTORY is None:
        raise RuntimeError("Run directory was not initialized")

    contribution_manifest_info = persist_and_verify_contributions(
        contributions,
        RUN_DIRECTORY.name,
        RUN_DIRECTORY,
    )

    # --------------------------------------------------------
    # SERVER AGGREGATION
    # --------------------------------------------------------

    print("\nAggregating protected contributions...")

    server = FederatedGNBServer(
        model_config=config.model
    )

    global_model = server.aggregate(
        contributions
    )

    print("\nGlobal model constructed.")

    print("Global class counts:")
    print(global_model.class_counts)

    print("\nGlobal class priors:")
    print(global_model.class_priors)

    print("\nGlobal model means:")
    print(global_model.means)

    # --------------------------------------------------------
    # LOCAL TEST EVALUATION
    # --------------------------------------------------------

    per_client_results = {}

    all_true = []
    all_pred = []

    print("\nEvaluating global model on local test sets...")

    for client_id, test_df in test_data.items():

        X_test, y_test = prepare_xy(
            test_df,
            config.model,
        )

        predictions = global_model.predict(
            X_test
        )

        metrics = evaluate_predictions(
            y_test,
            predictions,
            config.model.class_labels,
        )

        per_client_results[client_id] = metrics

        all_true.extend(y_test.tolist())
        all_pred.extend(predictions.tolist())

        print_metrics(
            f"FEDERATED DP-GNB - {client_id}",
            metrics,
        )

    # --------------------------------------------------------
    # POOLED FEDERATED EVALUATION
    # --------------------------------------------------------

    pooled_metrics = evaluate_predictions(
        np.asarray(all_true),
        np.asarray(all_pred),
        config.model.class_labels,
    )

    print_metrics(
        "FEDERATED DP-GNB - POOLED TEST RESULTS",
        pooled_metrics,
    )

    privacy_metadata = {
        "epsilon_per_client": config.dp.epsilon,
        "delta_per_client": config.dp.delta,
        "round_id": FEDERATED_ROUND,
        "number_of_clients": len(contributions),
        "client_noise_sigma": {
            c.client_id: c.noise_sigma
            for c in contributions
        },
    }

    privacy_metadata.update({
        "contribution_manifest": contribution_manifest_info,
        "accounting_scope": "per_client_per_round",
        "parallel_composition_justified": False,
        "global_composition_status": "conservative_bound_within_execution",
        "accounting_persistence": "single_execution_only",
        "composition_summary": accountant.summary(),
    })

    results = {
        "per_client": per_client_results,
        "pooled": pooled_metrics,
        "privacy": privacy_metadata,
    }

    return results, global_model


# ============================================================
# SAVE RESULTS
# ============================================================


def save_results(results, output_directory):

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(output_directory, 0o700)

    json_path = output_directory / "metrics.json"

    # Save the complete experiment results.
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    summary_path = (
        output_directory / "experiment_summary.txt"
    )

    with summary_path.open("w", encoding="utf-8") as file:

        for experiment_name, experiment_result in results.items():

            file.write("\n")
            file.write("=" * 60 + "\n")
            file.write(experiment_name.upper() + "\n")
            file.write("=" * 60 + "\n")

            # Model comparison is a list of records.
            if experiment_name == "model_comparison":

                for model in experiment_result:
                    file.write(f"\nModel: {model['model']}\n")

                    for key in (
                        "accuracy",
                        "macro_precision",
                        "macro_recall",
                        "macro_f1",
                        "weighted_f1",
                    ):
                        file.write(
                            f"{key}: {model[key]}\n"
                        )

                continue

            # Other experiment results are dictionaries.
            if "pooled" in experiment_result:
                metrics = experiment_result["pooled"]
            else:
                metrics = experiment_result

            for key in (
                "samples",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
            ):
                file.write(
                    f"{key}: {metrics[key]}\n"
                )

    print("\nResults saved successfully:")
    print(json_path)
    print(summary_path)



# ============================================================
# MAIN
# ============================================================

def main():
    global RUN_DIRECTORY

    run_id, RUN_DIRECTORY = create_run_directory()
    print("RUN ID:", run_id)
    print("RUN DIRECTORY:", RUN_DIRECTORY)

    print("=" * 60)
    print("MEDIBELL FEDERATED DP-GNB EXPERIMENT")
    print("=" * 60)

    np.random.seed(SPLIT_RANDOM_SEED)

    config = MediBELLGNBConfig()
    config.validate()

    print("\nDP configuration:")
    print("Epsilon:", config.dp.epsilon)
    print("Delta:", config.dp.delta)

    print("\nLoading hospital datasets...")

    hospital_datasets = load_all_hospitals(
        str(DATASET_DIRECTORY)
    )

    if len(hospital_datasets) != config.federation.num_clients:
        raise ValueError(
            f"Expected {config.federation.num_clients} clients, "
            f"but loaded {len(hospital_datasets)}."
        )

    print("Number of clients:", len(hospital_datasets))

    train_data, test_data = split_hospital_data(
        hospital_datasets
    )

    # Experiment 1
    local_results = run_local_baselines(
        train_data,
        test_data,
        config,
    )

    # Experiment 2
    centralized_results = run_centralized_baseline(
        train_data,
        test_data,
        config,
    )

    # Experiment 3
    federated_results, global_model = run_federated_dp_gnb(
        train_data,
        test_data,
        config,
    )

    artifact_path = (
        RUN_DIRECTORY
        / "model_artifacts"
        / f"federated_dp_gnb_round_{FEDERATED_ROUND}.json"
    )

    artifact_info = save_model_artifact(
        model=global_model,
        path=artifact_path,
        config=config.model,
        training_metadata={
            "round_id": FEDERATED_ROUND,
            "run_id": federated_results["privacy"]["contribution_manifest"]["run_id"],
            "contribution_manifest_sha256": federated_results["privacy"]["contribution_manifest"]["manifest_sha256"],
            "contribution_count": federated_results["privacy"]["contribution_manifest"]["contribution_count"],
            "contribution_ids": federated_results["privacy"]["contribution_manifest"]["contribution_ids"],
            "number_of_clients": len(hospital_datasets),
            "epsilon_per_client": config.dp.epsilon,
            "delta_per_client": config.dp.delta,
            "privacy_accounting_scope": federated_results["privacy"]["accounting_scope"],
            "parallel_composition_justified": False,
            "global_composition_status": federated_results["privacy"]["global_composition_status"],
            "accounting_persistence": federated_results["privacy"]["accounting_persistence"],
            "composition_summary": federated_results["privacy"]["composition_summary"],
        },
    )

    print("\\nDeployable model artifact saved:")
    print("Path:", artifact_info["path"])
    print("SHA-256:", artifact_info["sha256"])
    print("Size:", artifact_info["size_bytes"], "bytes")

    # --------------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------------

    results = {
        "local_non_private_gnb": local_results,
        "centralized_non_private_gnb": centralized_results,
        "federated_dp_gnb": federated_results,
    }

    print("\n\nFINAL MODEL COMPARISON")

    comparison = pd.DataFrame([
        {
            "model": "Local Non-Private GNB",
            **{
                key: local_results["pooled"][key]
                for key in (
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_f1",
                )
            },
        },
        {
            "model": "Centralized Non-Private GNB",
            **{
                key: centralized_results[key]
                for key in (
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_f1",
                )
            },
        },
        {
            "model": "Federated DP-GNB",
            **{
                key: federated_results["pooled"][key]
                for key in (
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_f1",
                )
            },
        },
    ])

    print("\n")
    print(comparison.to_string(index=False))

    results["model_comparison"] = comparison.to_dict(
        orient="records"
    )

    save_results(results, RUN_DIRECTORY)

    print("\nEXPERIMENT COMPLETED.")


if __name__ == "__main__":
    main()
