
from pathlib import Path

import numpy as np
import pandas as pd

from hospital_data_loader import load_all_hospitals


DATASET_DIRECTORY = Path(__file__).resolve().parents[2] / "datasets"

TARGET = "health_event"

FEATURES = [
    "glucose_level",
    "stress_level",
    "heart_rate",
    "blood_pressure_systolic",
    "gender",
]


def audit_datasets(clients):

    print("\n========== DATASET AUDIT ==========")

    feature_hashes = {}
    full_hashes = {}

    for client_id, df in clients.items():

        print(f"\n{'=' * 50}")
        print(f"CLIENT: {client_id}")
        print("=" * 50)

        print("Records:", len(df))
        print("Missing values:", int(df.isnull().sum().sum()))

        print("\nClass distribution:")
        print(df[TARGET].value_counts().sort_index())

        print("\nFeature statistics:")
        print(df[FEATURES[:4]].describe().round(3))

        print("\nGender distribution:")
        print(df["gender"].value_counts(normalize=True).round(4))

        # Exact duplicate records within this client.
        print(
            "\nDuplicate full records:",
            int(df.duplicated().sum())
        )

        # Hash feature values separately from labels.
        feature_hashes[client_id] = set(
            pd.util.hash_pandas_object(
                df[FEATURES], index=False
            ).values
        )

        full_hashes[client_id] = set(
            pd.util.hash_pandas_object(
                df[FEATURES + [TARGET]], index=False
            ).values
        )

        # Inspect relationship between features and target.
        print("\nFeature means by health_event:")
        print(
            df.groupby(TARGET)[FEATURES[:4]]
            .mean()
            .round(3)
        )

    print("\n========== CROSS-CLIENT OVERLAP ==========")

    client_ids = list(clients.keys())

    for i in range(len(client_ids)):
        for j in range(i + 1, len(client_ids)):

            a = client_ids[i]
            b = client_ids[j]

            feature_overlap = (
                feature_hashes[a] & feature_hashes[b]
            )

            full_overlap = (
                full_hashes[a] & full_hashes[b]
            )

            print(f"\n{a} vs {b}")
            print(
                "Unique feature-row overlap:",
                len(feature_overlap)
            )
            print(
                "Unique full-row overlap:",
                len(full_overlap)
            )

    print("\n========== AUDIT COMPLETE ==========")


if __name__ == "__main__":

    clients = load_all_hospitals(DATASET_DIRECTORY)

    audit_datasets(clients)
