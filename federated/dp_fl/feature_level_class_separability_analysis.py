
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import f_oneway, kruskal


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_DIR / "datasets"

OUTPUT_DIR = Path("results") / "feature_separability"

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

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):

        for key in ["records", "data", "dataset"]:

            if key in data:
                data = data[key]
                break

    df = pd.DataFrame(data)

    required_columns = FEATURES + ["health_event"]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    for col in FEATURES + ["health_event"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if df[required_columns].isna().any().any():
        raise ValueError(
            f"Missing values detected in {path.name}"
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

        df = load_dataset(path)

        datasets[client_id] = df

        print(
            f"{client_id}: {len(df)} records loaded"
        )

    return datasets


# ============================================================
# 3. COMBINE DATASETS
# ============================================================

def combine_datasets(datasets):

    frames = []

    for client_id, df in datasets.items():

        temp = df.copy()

        temp["client_id"] = client_id

        frames.append(temp)

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    return combined


# ============================================================
# 4. CLASS-WISE DESCRIPTIVE STATISTICS
# ============================================================

def calculate_class_statistics(df):

    records = []

    for class_id in CLASS_ORDER:

        class_df = df[
            df["health_event"] == class_id
        ]

        for feature in FEATURES:

            values = class_df[feature]

            records.append({

                "class_id": class_id,

                "class_name": CLASS_NAMES[class_id],

                "feature": feature,

                "count": len(values),

                "mean": values.mean(),

                "median": values.median(),

                "std": values.std(),

                "min": values.min(),

                "max": values.max(),

                "q25": values.quantile(0.25),

                "q75": values.quantile(0.75),

                "iqr": (
                    values.quantile(0.75)
                    - values.quantile(0.25)
                ),

            })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / "class_feature_statistics.csv",
        index=False
    )

    return result


# ============================================================
# 5. ANOVA, KRUSKAL-WALLIS AND ETA SQUARED
# ============================================================

def calculate_separability_tests(df):

    results = []

    for feature in FEATURES:

        groups = [

            df.loc[
                df["health_event"] == class_id,
                feature
            ].to_numpy()

            for class_id in CLASS_ORDER

        ]

        # ANOVA
        with warnings.catch_warnings():

            warnings.simplefilter("ignore")

            anova_result = f_oneway(*groups)

        # Kruskal-Wallis
        kruskal_result = kruskal(*groups)

        # Eta squared
        grand_mean = df[feature].mean()

        ss_between = sum(
            len(group) * (np.mean(group) - grand_mean) ** 2
            for group in groups
        )

        ss_total = np.sum(
            (df[feature].to_numpy() - grand_mean) ** 2
        )

        eta_squared = (
            ss_between / ss_total
            if ss_total > 0 else np.nan
        )

        results.append({

            "feature": feature,

            "anova_f_statistic": anova_result.statistic,

            "anova_p_value": anova_result.pvalue,

            "kruskal_statistic": kruskal_result.statistic,

            "kruskal_p_value": kruskal_result.pvalue,

            "eta_squared": eta_squared,

        })

    result = pd.DataFrame(results)

    result.to_csv(
        OUTPUT_DIR / "feature_separability_tests.csv",
        index=False
    )

    return result


# ============================================================
# 6. PAIRWISE COHEN'S D
# ============================================================

def calculate_cohens_d(group_a, group_b):

    mean_a = np.mean(group_a)
    mean_b = np.mean(group_b)

    std_a = np.std(group_a, ddof=1)
    std_b = np.std(group_b, ddof=1)

    n_a = len(group_a)
    n_b = len(group_b)

    pooled_variance = (

        ((n_a - 1) * std_a ** 2)
        + ((n_b - 1) * std_b ** 2)

    ) / (n_a + n_b - 2)

    pooled_std = np.sqrt(pooled_variance)

    if pooled_std == 0:
        return np.nan

    return (mean_a - mean_b) / pooled_std


def calculate_pairwise_separability(df):

    results = []

    for feature in FEATURES:

        for i in range(len(CLASS_ORDER)):

            for j in range(i + 1, len(CLASS_ORDER)):

                class_a = CLASS_ORDER[i]
                class_b = CLASS_ORDER[j]

                group_a = df.loc[
                    df["health_event"] == class_a,
                    feature
                ].to_numpy()

                group_b = df.loc[
                    df["health_event"] == class_b,
                    feature
                ].to_numpy()

                d = calculate_cohens_d(
                    group_a,
                    group_b
                )

                results.append({

                    "feature": feature,

                    "class_a": CLASS_NAMES[class_a],

                    "class_b": CLASS_NAMES[class_b],

                    "cohens_d": d,

                    "absolute_cohens_d": abs(d),

                })

    result = pd.DataFrame(results)

    result.to_csv(
        OUTPUT_DIR / "pairwise_cohens_d.csv",
        index=False
    )

    return result


# ============================================================
# 7. BOXPLOT VISUALIZATION
# ============================================================

def plot_boxplots(df):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    axes = axes.flatten()

    for i, feature in enumerate(FEATURES):

        values = [

            df.loc[
                df["health_event"] == class_id,
                feature
            ].to_numpy()

            for class_id in CLASS_ORDER

        ]

        axes[i].boxplot(
            values,
            tick_labels=[
                CLASS_NAMES[c]
                for c in CLASS_ORDER
            ],
            showfliers=False
        )

        axes[i].set_title(
            f"{feature} by Health Category"
        )

        axes[i].set_xlabel("Health Category")

        axes[i].set_ylabel(feature)

        axes[i].tick_params(
            axis="x",
            rotation=20
        )

        axes[i].grid(
            axis="y",
            linestyle="--",
            alpha=0.4
        )

    fig.suptitle(
        "MediBELL Feature-Level Class Separability",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_boxplots.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 8. FEATURE DISTRIBUTION HISTOGRAMS
# ============================================================

def plot_feature_distributions(df):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    axes = axes.flatten()

    for i, feature in enumerate(FEATURES):

        for class_id in CLASS_ORDER:

            values = df.loc[
                df["health_event"] == class_id,
                feature
            ]

            axes[i].hist(
                values,
                bins=45,
                density=True,
                histtype="step",
                linewidth=1.8,
                label=CLASS_NAMES[class_id]
            )

        axes[i].set_title(
            f"{feature} Distribution"
        )

        axes[i].set_xlabel(feature)

        axes[i].set_ylabel("Density")

        axes[i].legend(fontsize=8)

        axes[i].grid(
            linestyle="--",
            alpha=0.3
        )

    fig.suptitle(
        "Feature Distribution Across Health Categories",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_distribution_plots.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 9. CLIENT-WISE CLASS SEPARABILITY
# ============================================================

def client_wise_analysis(datasets):

    records = []

    for client_id, df in datasets.items():

        for feature in FEATURES:

            groups = [

                df.loc[
                    df["health_event"] == class_id,
                    feature
                ].to_numpy()

                for class_id in CLASS_ORDER

            ]

            anova = f_oneway(*groups)

            grand_mean = df[feature].mean()

            ss_between = sum(
                len(group)
                * (np.mean(group) - grand_mean) ** 2
                for group in groups
            )

            ss_total = np.sum(
                (df[feature].to_numpy() - grand_mean) ** 2
            )

            eta = (
                ss_between / ss_total
                if ss_total > 0 else np.nan
            )

            records.append({

                "client_id": client_id,

                "feature": feature,

                "anova_p_value": anova.pvalue,

                "eta_squared": eta,

            })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / "client_wise_separability.csv",
        index=False
    )

    return result


# ============================================================
# 10. PRINT RESULTS
# ============================================================

def print_results(
    statistics,
    tests,
    pairwise,
    client_results
):

    print("\n" + "=" * 70)
    print("CLASS-WISE FEATURE STATISTICS")
    print("=" * 70)

    print(
        statistics[
            [
                "class_name",
                "feature",
                "mean",
                "std",
                "median",
                "iqr"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("FEATURE SEPARABILITY TESTS")
    print("=" * 70)

    print(tests.round(6).to_string(index=False))

    print("\n" + "=" * 70)
    print("PAIRWISE COHEN'S D")
    print("=" * 70)

    print(
        pairwise.sort_values(
            "absolute_cohens_d"
        ).round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("CLIENT-WISE SEPARABILITY")
    print("=" * 70)

    print(client_results.round(6).to_string(index=False))


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("\nMEDIBELL FEATURE-LEVEL CLASS SEPARABILITY ANALYSIS")

    print("=" * 70)

    print("\nLoading four hospital datasets...")

    datasets = load_all_datasets()

    combined_df = combine_datasets(datasets)

    print(
        f"\nCombined records: {len(combined_df)}"
    )

    print("\nClass distribution:")

    print(
        combined_df["health_event"]
        .value_counts()
        .sort_index()
    )

    print("\nCalculating class-wise statistics...")

    statistics = calculate_class_statistics(
        combined_df
    )

    print("\nRunning statistical tests...")

    tests = calculate_separability_tests(
        combined_df
    )

    print("\nCalculating pairwise class separation...")

    pairwise = calculate_pairwise_separability(
        combined_df
    )

    print("\nGenerating boxplots...")

    plot_boxplots(combined_df)

    print("\nGenerating feature distribution plots...")

    plot_feature_distributions(combined_df)

    print("\nCalculating client-wise separability...")

    client_results = client_wise_analysis(
        datasets
    )

    print_results(
        statistics,
        tests,
        pairwise,
        client_results
    )

    print("\n" + "=" * 70)

    print("ANALYSIS COMPLETED SUCCESSFULLY")

    print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")

    print("\nGenerated files:")

    for file in sorted(OUTPUT_DIR.iterdir()):

        print(f"  {file.name}")


if __name__ == "__main__":
    main()
