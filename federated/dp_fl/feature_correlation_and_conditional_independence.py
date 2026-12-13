
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "datasets"

OUTPUT_DIR = Path("results") / "conditional_independence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_FILES = {
    "client_1": "dataset_1_rf_gaussian.json",
    "client_2": "dataset_2_rf_laplace.json",
    "client_3": "dataset_3_lr_gaussian.json",
    "client_4": "dataset_4_lr_laplace.json",
}

FEATURES = [
    "glucose_level",
    "stress_level",
    "heart_rate",
    "blood_pressure_systolic",
]

CLASS_NAMES = {
    0: "Healthy",
    1: "Pre-diabetic",
    2: "Hypertensive",
    3: "Metabolic Risk",
}

CLASS_ORDER = [0, 1, 2, 3]


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_dataset(path):

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        for key in ["records", "data", "dataset"]:
            if key in data:
                data = data[key]
                break

    df = pd.DataFrame(data)

    required = FEATURES + ["health_event"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    for column in required:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    if df[required].isna().any().any():
        raise ValueError(
            f"Missing values found in {path.name}"
        )

    if not set(df["health_event"].unique()).issubset(CLASS_ORDER):
        raise ValueError(
            f"Unexpected class labels in {path.name}"
        )

    return df


def load_all_datasets():

    datasets = {}

    for client_id, filename in DATASET_FILES.items():

        path = DATASET_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        datasets[client_id] = load_dataset(path)

        print(
            f"{client_id}: "
            f"{len(datasets[client_id])} records loaded"
        )

    return datasets


# ============================================================
# 3. CORRELATION MATRIX
# ============================================================

def calculate_correlations(df, scope, class_id=None):

    pearson = df[FEATURES].corr(method="pearson")
    spearman = df[FEATURES].corr(method="spearman")

    records = []

    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):

            feature_a = FEATURES[i]
            feature_b = FEATURES[j]

            x = df[feature_a].to_numpy()
            y = df[feature_b].to_numpy()

            p_result = pearsonr(x, y)
            s_result = spearmanr(x, y)

            records.append({

                "scope": scope,
                "class_id": class_id,
                "class_name": (
                    CLASS_NAMES[class_id]
                    if class_id is not None else "All Classes"
                ),

                "feature_a": feature_a,
                "feature_b": feature_b,

                "pearson_r": p_result.statistic,
                "pearson_p": p_result.pvalue,

                "spearman_r": s_result.statistic,
                "spearman_p": s_result.pvalue,

            })

    return pearson, spearman, records


# ============================================================
# 4. VIF AND MATRIX CONDITION NUMBER
# ============================================================

def calculate_vif(df, scope, class_id=None):

    # Standardized correlation matrix
    corr = df[FEATURES].corr().to_numpy()

    # Pseudoinverse handles singular matrices
    inverse_corr = np.linalg.pinv(corr)

    vif_values = np.diag(inverse_corr)

    eigenvalues = np.linalg.eigvalsh(corr)

    min_eigenvalue = float(np.min(eigenvalues))
    max_eigenvalue = float(np.max(eigenvalues))

    if min_eigenvalue <= 1e-12:
        condition_number = float("inf")
    else:
        condition_number = float(
            max_eigenvalue / min_eigenvalue
        )

    results = []

    for feature, vif in zip(FEATURES, vif_values):

        results.append({

            "scope": scope,

            "class_id": class_id,

            "class_name": (
                CLASS_NAMES[class_id]
                if class_id is not None else "All Classes"
            ),

            "feature": feature,

            "vif": float(vif),

            "minimum_correlation_eigenvalue": min_eigenvalue,

            "correlation_condition_number": condition_number,

        })

    return results


# ============================================================
# 5. CORRELATION HEATMAPS
# ============================================================

def plot_class_heatmaps(datasets, method="pearson"):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 10)
    )

    axes = axes.flatten()

    combined = pd.concat(
        [
            df.assign(client_id=client_id)
            for client_id, df in datasets.items()
        ],
        ignore_index=True
    )

    for index, class_id in enumerate(CLASS_ORDER):

        class_df = combined[
            combined["health_event"] == class_id
        ]

        corr = class_df[FEATURES].corr(method=method)

        im = axes[index].imshow(
            corr,
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        axes[index].set_title(
            CLASS_NAMES[class_id]
        )

        axes[index].set_xticks(range(len(FEATURES)))
        axes[index].set_yticks(range(len(FEATURES)))

        axes[index].set_xticklabels(
            FEATURES,
            rotation=35,
            ha="right",
            fontsize=8
        )

        axes[index].set_yticklabels(
            FEATURES,
            fontsize=8
        )

        for i in range(len(FEATURES)):
            for j in range(len(FEATURES)):

                axes[index].text(
                    j, i,
                    f"{corr.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9
                )

    fig.suptitle(
        f"{method.title()} Conditional Feature Correlations",
        fontsize=15,
        fontweight="bold"
    )

    fig.colorbar(
        im,
        ax=axes.tolist(),
        shrink=0.8,
        label="Correlation coefficient"
    )

    plt.savefig(
        OUTPUT_DIR / f"{method}_class_heatmaps.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 6. CLIENT-WISE CORRELATION HEATMAPS
# ============================================================

def plot_client_heatmaps(datasets):

    for client_id, df in datasets.items():

        fig, axes = plt.subplots(
            2, 2,
            figsize=(12, 9)
        )

        axes = axes.flatten()

        for index, class_id in enumerate(CLASS_ORDER):

            class_df = df[
                df["health_event"] == class_id
            ]

            corr = class_df[FEATURES].corr()

            im = axes[index].imshow(
                corr,
                cmap="coolwarm",
                vmin=-1,
                vmax=1
            )

            axes[index].set_title(
                CLASS_NAMES[class_id]
            )

            axes[index].set_xticks(range(4))
            axes[index].set_yticks(range(4))

            axes[index].set_xticklabels(
                FEATURES,
                rotation=35,
                ha="right",
                fontsize=7
            )

            axes[index].set_yticklabels(
                FEATURES,
                fontsize=7
            )

            for i in range(4):
                for j in range(4):

                    axes[index].text(
                        j, i,
                        f"{corr.iloc[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8
                    )

        fig.suptitle(
            f"{client_id}: Conditional Feature Correlations"
        )

        fig.colorbar(
            im,
            ax=axes.tolist(),
            shrink=0.8
        )

        plt.savefig(
            OUTPUT_DIR / f"{client_id}_correlation_heatmaps.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# ============================================================
# 7. MAIN ANALYSIS
# ============================================================

def main():

    print("\nMEDIBELL CONDITIONAL INDEPENDENCE ANALYSIS")
    print("=" * 70)

    datasets = load_all_datasets()

    combined = pd.concat(
        [
            df.assign(client_id=client_id)
            for client_id, df in datasets.items()
        ],
        ignore_index=True
    )

    correlation_records = []
    vif_records = []

    # Overall correlations are included for comparison,
    # but are NOT the conditional-independence test.
    _, _, records = calculate_correlations(
        combined,
        scope="all_clients_all_classes"
    )

    correlation_records.extend(records)

    vif_records.extend(
        calculate_vif(
            combined,
            scope="all_clients_all_classes"
        )
    )

    # Class-wise conditional correlations
    for class_id in CLASS_ORDER:

        class_df = combined[
            combined["health_event"] == class_id
        ]

        _, _, records = calculate_correlations(
            class_df,
            scope="pooled_class",
            class_id=class_id
        )

        correlation_records.extend(records)

        vif_records.extend(
            calculate_vif(
                class_df,
                scope="pooled_class",
                class_id=class_id
            )
        )

    # Client-wise conditional correlations
    for client_id, df in datasets.items():

        for class_id in CLASS_ORDER:

            class_df = df[
                df["health_event"] == class_id
            ]

            _, _, records = calculate_correlations(
                class_df,
                scope=client_id,
                class_id=class_id
            )

            correlation_records.extend(records)

            vif_records.extend(
                calculate_vif(
                    class_df,
                    scope=client_id,
                    class_id=class_id
                )
            )

    correlations_df = pd.DataFrame(
        correlation_records
    )

    vif_df = pd.DataFrame(vif_records)

    correlations_df.to_csv(
        OUTPUT_DIR / "conditional_correlations.csv",
        index=False
    )

    vif_df.to_csv(
        OUTPUT_DIR / "vif_analysis.csv",
        index=False
    )

    # Generate heatmaps
    plot_class_heatmaps(
        datasets,
        method="pearson"
    )

    plot_class_heatmaps(
        datasets,
        method="spearman"
    )

    plot_client_heatmaps(datasets)

    # Print pooled class-wise correlations
    print("\n" + "=" * 70)
    print("POOLED CLASS-WISE CONDITIONAL CORRELATIONS")
    print("=" * 70)

    pooled = correlations_df[
        correlations_df["scope"] == "pooled_class"
    ]

    print(
        pooled[
            [
                "class_name",
                "feature_a",
                "feature_b",
                "pearson_r",
                "spearman_r"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("POOLED CLASS-WISE VIF")
    print("=" * 70)

    pooled_vif = vif_df[
        vif_df["scope"] == "pooled_class"
    ]

    print(
        pooled_vif[
            [
                "class_name",
                "feature",
                "vif",
                "correlation_condition_number"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")

    for file in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {file.name}")


if __name__ == "__main__":
    main()
