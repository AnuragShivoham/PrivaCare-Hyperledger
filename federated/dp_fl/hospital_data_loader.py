
import json
from pathlib import Path
from typing import Dict

import pandas as pd


DATASET_FILES = {
    "client_1": "dataset_1_rf_gaussian.json",
    "client_2": "dataset_2_rf_laplace.json",
    "client_3": "dataset_3_lr_gaussian.json",
    "client_4": "dataset_4_lr_laplace.json",
}

REQUIRED_COLUMNS = {
    "glucose_level",
    "stress_level",
    "heart_rate",
    "blood_pressure_systolic",
    "gender",
    "health_event",
}


def _extract_records(data, file_path: Path):
    """
    Supports JSON files whose root is:
    1. A list of records
    2. An object containing records/data/dataset
    """

    if isinstance(data, list):
        records = data

    elif isinstance(data, dict):
        records = None

        for key in ("records", "data", "dataset"):
            if key in data and isinstance(data[key], list):
                records = data[key]
                break

        if records is None:
            raise ValueError(
                f"Unsupported JSON structure in {file_path.name}. "
                "Expected a list or an object containing "
                "'records', 'data', or 'dataset'."
            )
    else:
        raise ValueError(
            f"Invalid JSON root in {file_path.name}: "
            f"{type(data).__name__}"
        )

    if not records:
        raise ValueError(f"No records found in {file_path.name}")

    return records


def load_single_hospital(file_path: Path) -> pd.DataFrame:
    """Load and validate one independent client dataset."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        raw_data = json.load(file)

    records = _extract_records(raw_data, file_path)
    df = pd.DataFrame(records)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(f"{file_path.name} contains no usable records")

    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError(
            f"{file_path.name} contains missing values "
            "in required columns."
        )

    # Validate numeric columns without silently changing the source file.
    numeric_columns = [
        "glucose_level",
        "stress_level",
        "heart_rate",
        "blood_pressure_systolic",
        "health_event",
    ]

    for column in numeric_columns:
        try:
            df[column] = pd.to_numeric(df[column], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid numeric values in {column} "
                f"of {file_path.name}"
            ) from exc

    valid_genders = {"male", "female"}
    genders = set(df["gender"].astype(str).str.lower().unique())

    if not genders.issubset(valid_genders):
        raise ValueError(
            f"Unexpected gender values in {file_path.name}: {genders}"
        )

    df["gender"] = df["gender"].astype(str).str.lower()

    return df


def load_all_hospitals(
    dataset_directory: str,
) -> Dict[str, pd.DataFrame]:
    """
    Load all four datasets independently.

    No merging, repartitioning, or shuffling is performed.
    """

    directory = Path(dataset_directory)

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Dataset directory does not exist: {directory}"
        )

    clients = {}

    for client_id, filename in DATASET_FILES.items():
        file_path = directory / filename

        df = load_single_hospital(file_path)
        clients[client_id] = df

    return clients


def print_dataset_summary(
    clients: Dict[str, pd.DataFrame],
) -> None:

    print("\n========== FEDERATED DATASET SUMMARY ==========")

    for client_id, df in clients.items():
        print(f"\n{client_id}")
        print("-" * 40)
        print("Records:", len(df))
        print("Features:", list(df.columns))
        print("Health-event distribution:")
        print(df["health_event"].value_counts().sort_index())

    print("\nTotal records across clients:",
          sum(len(df) for df in clients.values()))

    print("\nAll datasets loaded independently.")


if __name__ == "__main__":

    DATASET_DIRECTORY = (
        r"C:\Users\ANURAG\Dropbox\Privacy_AI\PrivaCare-AI\datasets"
    )

    hospital_datasets = load_all_hospitals(DATASET_DIRECTORY)

    print_dataset_summary(hospital_datasets)
