
import json
from pathlib import Path

import pandas as pd

DATASET_DIR = Path(
    r"C:\Users\ANURAG\Dropbox\Privacy_AI\PrivaCare-AI\datasets"
)

FILES = [
    "dataset_1_rf_gaussian.json",
    "dataset_2_rf_laplace.json",
    "dataset_3_lr_gaussian.json",
    "dataset_4_lr_laplace.json",
]

for filename in FILES:
    path = DATASET_DIR / filename

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        for key in ["records", "data", "dataset"]:
            if key in data:
                data = data[key]
                break

    df = pd.DataFrame(data)

    print("\n" + "=" * 65)
    print(f"DATASET: {filename}")
    print("=" * 65)

    print("\nClass distribution:")
    print(df["health_event"].value_counts().sort_index())

    print("\nFeature averages by class:")
    print(
        df.groupby("health_event")[
            [
                "glucose_level",
                "stress_level",
                "heart_rate",
                "blood_pressure_systolic"
            ]
        ].mean().round(2)
    )

    print("\nSample records per class:")
    for label in sorted(df["health_event"].unique()):
        print(f"\nClass {label}:")
        print(
            df[df["health_event"] == label].head(3).to_string(index=False)
        )
