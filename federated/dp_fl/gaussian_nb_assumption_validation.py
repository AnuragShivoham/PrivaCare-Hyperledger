
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    skew,
    kurtosis,
    normaltest,
    anderson,
    probplot
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "datasets"

OUTPUT_DIR = (
    Path("results") / "gaussian_nb_validation"
)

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

RANDOM_STATE = 42

# Normality tests are computationally manageable at this size.
# Subsampling is used for plotting only.
PLOT_SAMPLE_SIZE = 3000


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

    if not set(df["health_event"].unique()).issubset(
        CLASS_ORDER
    ):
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
# 3. DISTRIBUTION STATISTICS
# ============================================================

def calculate_distribution_statistics(df, scope):

    results = []

    for class_id in CLASS_ORDER:

        class_df = df[
            df["health_event"] == class_id
        ]

        for feature in FEATURES:

            values = class_df[feature].to_numpy()

            n = len(values)

            feature_skewness = skew(
                values,
                bias=False
            )

            excess_kurtosis = kurtosis(
                values,
                fisher=True,
                bias=False
            )

            # D'Agostino-Pearson normality test
            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                normality = normaltest(values)

            # Anderson-Darling test
            anderson_result = anderson(
                values,
                dist="norm"
            )

            # IQR-based outlier calculation
            q1 = np.quantile(values, 0.25)
            q3 = np.quantile(values, 0.75)

            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outliers = np.sum(
                (values < lower_bound)
                | (values > upper_bound)
            )

            results.append({

                "scope": scope,

                "class_id": class_id,

                "class_name": CLASS_NAMES[class_id],

                "feature": feature,

                "count": n,

                "mean": np.mean(values),

                "std": np.std(values, ddof=1),

                "median": np.median(values),

                "skewness": feature_skewness,

                "excess_kurtosis": excess_kurtosis,

                "normaltest_statistic": normality.statistic,

                "normaltest_p_value": normality.pvalue,

                "anderson_statistic": (
                    anderson_result.statistic
                ),

                "anderson_5pct_critical_value": (
                    anderson_result.critical_values[
                        list(anderson_result.significance_level)
                        .index(5.0)
                    ]
                ),

                "iqr_outlier_count": int(outliers),

                "iqr_outlier_percentage": (
                    outliers / n * 100
                ),

            })

    return pd.DataFrame(results)


# ============================================================
# 4. Q-Q PLOTS
# ============================================================

def plot_qq_distributions(datasets):

    combined = pd.concat(
        [
            df.assign(client_id=client_id)
            for client_id, df in datasets.items()
        ],
        ignore_index=True
    )

    rng = np.random.default_rng(RANDOM_STATE)

    fig, axes = plt.subplots(
        4, 4,
        figsize=(17, 15)
    )

    for row, class_id in enumerate(CLASS_ORDER):

        class_df = combined[
            combined["health_event"] == class_id
        ]

        for col, feature in enumerate(FEATURES):

            values = class_df[feature].to_numpy()

            sample_size = min(
                PLOT_SAMPLE_SIZE,
                len(values)
            )

            sample = rng.choice(
                values,
                size=sample_size,
                replace=False
            )

            ax = axes[row, col]

            probplot(
                sample,
                dist="norm",
                plot=ax
            )

            ax.set_title(
                f"{CLASS_NAMES[class_id]}\n{feature}",
                fontsize=9
            )

            ax.grid(alpha=0.25)

    fig.suptitle(
        "MediBELL Gaussian Distribution Validation: Q-Q Plots",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "qq_plots.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 5. HISTOGRAMS WITH GAUSSIAN REFERENCE CURVES
# ============================================================

def plot_distribution_histograms(datasets):

    combined = pd.concat(
        [
            df.assign(client_id=client_id)
            for client_id, df in datasets.items()
        ],
        ignore_index=True
    )

    rng = np.random.default_rng(RANDOM_STATE)

    fig, axes = plt.subplots(
        4, 4,
        figsize=(17, 15)
    )

    for row, class_id in enumerate(CLASS_ORDER):

        class_df = combined[
            combined["health_event"] == class_id
        ]

        for col, feature in enumerate(FEATURES):

            values = class_df[feature].to_numpy()

            sample_size = min(
                PLOT_SAMPLE_SIZE,
                len(values)
            )

            sample = rng.choice(
                values,
                size=sample_size,
                replace=False
            )

            mean = np.mean(values)

            std = np.std(values, ddof=1)

            ax = axes[row, col]

            ax.hist(
                sample,
                bins=40,
                density=True,
                alpha=0.65
            )

            x = np.linspace(
                np.min(values),
                np.max(values),
                300
            )

            gaussian_curve = (
                1 / (std * np.sqrt(2 * np.pi))
            ) * np.exp(
                -0.5 * ((x - mean) / std) ** 2
            )

            ax.plot(
                x,
                gaussian_curve,
                linewidth=2
            )

            ax.set_title(
                f"{CLASS_NAMES[class_id]}\n{feature}",
                fontsize=9
            )

            ax.set_ylabel("Density")

            ax.grid(alpha=0.2)

    fig.suptitle(
        "Observed Distributions vs Gaussian Reference",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "distribution_histograms.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 6. CLIENT-WISE DISTRIBUTION COMPARISON
# ============================================================

def calculate_client_statistics(datasets):

    results = []

    for client_id, df in datasets.items():

        client_results = calculate_distribution_statistics(
            df,
            scope=client_id
        )

        results.append(client_results)

    return pd.concat(
        results,
        ignore_index=True
    )


# ============================================================
# 7. PRINT SUMMARY
# ============================================================

def print_summary(results):

    print("\n" + "=" * 75)

    print("POOLED GAUSSIAN DISTRIBUTION VALIDATION")

    print("=" * 75)

    pooled = results[
        results["scope"] == "pooled"
    ]

    columns = [
        "class_name",
        "feature",
        "mean",
        "std",
        "skewness",
        "excess_kurtosis",
        "normaltest_p_value",
        "anderson_statistic",
        "anderson_5pct_critical_value",
        "iqr_outlier_percentage",
    ]

    print(
        pooled[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("CLIENT-WISE DISTRIBUTION VALIDATION")

    print("=" * 75)

    client_columns = [
        "scope",
        "class_name",
        "feature",
        "skewness",
        "excess_kurtosis",
        "normaltest_p_value",
        "iqr_outlier_percentage",
    ]

    print(
        results[
            results["scope"] != "pooled"
        ][client_columns]
        .round(5)
        .to_string(index=False)
    )


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print(
        "\nMEDIBELL GAUSSIAN NB ASSUMPTION VALIDATION"
    )

    print("=" * 75)

    print("\nLoading datasets...")

    datasets = load_all_datasets()

    combined = pd.concat(
        [
            df.assign(client_id=client_id)
            for client_id, df in datasets.items()
        ],
        ignore_index=True
    )

    print(
        f"\nTotal records: {len(combined)}"
    )

    print("\nCalculating pooled distribution statistics...")

    pooled_results = calculate_distribution_statistics(
        combined,
        scope="pooled"
    )

    print("\nCalculating client-wise statistics...")

    client_results = calculate_client_statistics(
        datasets
    )

    all_results = pd.concat(
        [
            pooled_results,
            client_results
        ],
        ignore_index=True
    )

    all_results.to_csv(
        OUTPUT_DIR / "gaussian_distribution_statistics.csv",
        index=False
    )

    print("\nGenerating Q-Q plots...")

    plot_qq_distributions(datasets)

    print("\nGenerating distribution histograms...")

    plot_distribution_histograms(datasets)

    print_summary(all_results)

    print("\n" + "=" * 75)

    print("ANALYSIS COMPLETED SUCCESSFULLY")

    print(
        f"\nOutput directory: {OUTPUT_DIR.resolve()}"
    )

    for file in sorted(OUTPUT_DIR.iterdir()):

        print(f"  {file.name}")


if __name__ == "__main__":
    main()
