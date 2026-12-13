"""
MediBELL DP-GNB statistical-fidelity and mathematical-validity experiment.

Place this file in dp_fl/ beside config.py, client.py, privacy.py,
preprocessing.py, server.py and hospital_data_loader.py.

Run:
    python dp_statistical_fidelity_experiment.py
or:
    python dp_statistical_fidelity_experiment.py --dataset-dir "PATH" --trials 50

This experiment:
- Reuses the project's fixed, stratified per-client train/test split.
- Computes non-private sufficient statistics on the training split.
- Adds independent Gaussian noise to each client's packed statistics,
  using the same sensitivity and sigma formula as privacy.py.
- Evaluates both the existing server post-processing and a constrained
  moment post-processing baseline.
- Measures statistical fidelity, mathematical validity and prediction utility.
- Writes every data-dependent artifact under results/statistical_fidelity/
  internal_only/ because oracle statistics and test metrics are not DP releases.

IMPORTANT:
The experiment's repeated model outputs are research simulations. Do not
release all trial outputs as if they jointly had a single (epsilon, delta)
guarantee. The code's privacy unit remains one record under add/remove
adjacency, not an entire hospital.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from secrets import SystemRandom
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from config import DPConfig, GNBConfig
from preprocessing import preprocess_features
from hospital_data_loader import load_all_hospitals
from client import ClientContribution
from server import FederatedGNBServer, GlobalGNBModel


# ----------------------------- Defaults -----------------------------

EPSILONS =[
    0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.1, 1.2, 1.3, 1.4,
    1.5, 1.6, 1.7, 1.8, 1.9, 2.0
]

NUM_TRIALS = 50
DELTA = 1e-5
TEST_SIZE = 0.20
SPLIT_SEED = 42
TARGET = "health_event"
TRIALS = 50
ROUND_ID = 1
CLASS_LABELS = [0, 1, 2, 3]
FEATURE_NAMES = [
    "glucose_level", "stress_level", "heart_rate",
    "blood_pressure_systolic", "gender_female", "gender_male",
]
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "statistical_fidelity"
RNG = SystemRandom()


# ----------------------------- Helpers -----------------------------

def gaussian_sigma(epsilon: float, delta: float, sensitivity: float) -> float:
    # Intentionally matches the calibration currently used in privacy.py.
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def exact_delta_for_sigma(epsilon: float, sigma: float, sensitivity: float) -> float:
    """Analytic Gaussian delta for the stated epsilon and sigma."""
    a = sensitivity / (2.0 * sigma) - epsilon * sigma / sensitivity
    b = -sensitivity / (2.0 * sigma) - epsilon * sigma / sensitivity
    return float(ndtr(a) - math.exp(epsilon) * ndtr(b))


def raw_sufficient_statistics(
    X: np.ndarray, y: np.ndarray, classes: List[int]
) -> Dict[str, np.ndarray]:
    counts = np.zeros(len(classes), dtype=np.float64)
    sums = np.zeros((len(classes), X.shape[1]), dtype=np.float64)
    squares = np.zeros_like(sums)
    for ci, label in enumerate(classes):
        block = X[y == label]
        counts[ci] = len(block)
        if len(block):
            sums[ci] = block.sum(axis=0)
            squares[ci] = np.square(block).sum(axis=0)
    return {"counts": counts, "sums": sums, "squares": squares}


def add_joint_gaussian_noise(stats: Dict[str, np.ndarray], sigma: float):
    """Noise the complete [counts, sums, squared sums] vector."""
    counts, sums, squares = stats["counts"], stats["sums"], stats["squares"]
    packed = np.concatenate([counts.ravel(), sums.ravel(), squares.ravel()])
    noise = np.fromiter(
        (RNG.gauss(0.0, sigma) for _ in range(packed.size)),
        dtype=np.float64, count=packed.size,
    )
    noisy = packed + noise
    k = counts.size
    d = sums.shape[1]
    offset = k
    noisy_counts = noisy[:k]
    noisy_sums = noisy[offset:offset + k*d].reshape(k, d)
    offset += k*d
    noisy_squares = noisy[offset:offset + k*d].reshape(k, d)
    return {
        "counts": noisy_counts,
        "sums": noisy_sums,
        "squares": noisy_squares,
    }


def sum_stats(stats_list: List[Dict[str, np.ndarray]]):
    return {
        key: np.sum([item[key] for item in stats_list], axis=0)
        for key in ("counts", "sums", "squares")
    }


def moments_from_stats(stats: Dict[str, np.ndarray], variance_floor: float):
    """Reproduce the existing server's count clamp and moment formulas."""
    counts = np.maximum(stats["counts"], 0.0)
    if counts.sum() <= 0:
        raise ValueError("All aggregate noisy class counts are non-positive.")
    denom = np.maximum(counts, 1e-12)
    means = stats["sums"] / denom[:, None]
    variances = stats["squares"] / denom[:, None] - np.square(means)
    variances = np.maximum(variances, variance_floor)
    zero = counts <= 1e-12
    if np.any(zero):
        means[zero] = 0.5
        variances[zero] = max(0.25, variance_floor)
    priors = counts / counts.sum()
    return counts, priors, means, variances


def constrained_moments(
    stats: Dict[str, np.ndarray],
    config: GNBConfig,
):
    """
    Simple feasible moment post-processing.

    1) Clamp noisy counts to nonnegative values.
    2) Clamp means to [0,1].
    3) For ordinary bounded features, clamp E[X^2] to [mean^2, mean].
    4) For one-hot gender indicators, impose E[X^2] = E[X].
    5) Apply the model's variance floor.

    This is a transparent feasible repair, not a claim of globally optimal
    Euclidean projection. It is post-processing of the DP outputs.
    """
    counts = np.maximum(stats["counts"], 0.0)
    if counts.sum() <= 0:
        raise ValueError("All aggregate noisy class counts are non-positive.")
    denom = np.maximum(counts, 1e-12)
    raw_means = stats["sums"] / denom[:, None]
    raw_second = stats["squares"] / denom[:, None]
    means = np.clip(raw_means, 0.0, 1.0)
    second = np.empty_like(raw_second)

    for j, name in enumerate(config.feature_names):
        if name.startswith("gender_"):
            # Binary one-hot variable: X^2 = X.
            second[:, j] = means[:, j]
        else:
            second[:, j] = np.clip(
                raw_second[:, j], np.square(means[:, j]), means[:, j]
            )

    variances_before_floor = np.maximum(second - np.square(means), 0.0)
    variances = np.maximum(variances_before_floor, config.variance_floor)

    zero = counts <= 1e-12
    if np.any(zero):
        means[zero] = 0.5
        variances[zero] = max(0.25, config.variance_floor)
        second[zero] = variances[zero] + np.square(means[zero])

    priors = counts / counts.sum()
    return counts, priors, means, variances, second, raw_means, raw_second


def model_from_arrays(config, counts, priors, means, variances):
    return GlobalGNBModel(
        classes=np.asarray(config.class_labels),
        class_counts=counts.copy(),
        class_priors=priors.copy(),
        means=means.copy(),
        variances=variances.copy(),
        feature_names=list(config.feature_names),
    )


def relative_error(actual, reference, floor=1e-10):
    actual = np.asarray(actual, dtype=float)
    reference = np.asarray(reference, dtype=float)
    denom = np.maximum(np.abs(reference), floor)
    return np.abs(actual - reference) / denom


def append_error_rows(rows, epsilon, trial, stage, metric, observed, reference):
    observed = np.asarray(observed, dtype=float)
    reference = np.asarray(reference, dtype=float)
    abs_err = np.abs(observed - reference)
    rel_err = relative_error(observed, reference)
    for idx in np.ndindex(observed.shape):
        rows.append({
            "epsilon": epsilon, "trial": trial, "stage": stage,
            "metric": metric, "index": "|".join(map(str, idx)),
            "reference": float(reference[idx]),
            "observed": float(observed[idx]),
            "absolute_error": float(abs_err[idx]),
            "relative_error": float(rel_err[idx]),
        })


def validity_record(epsilon, trial, stage, counts, priors, means, variances, second):
    supplied_second = np.asarray(second, dtype=float)
    bounded_means = bool(np.all((means >= -1e-10) & (means <= 1 + 1e-10)))
    nonnegative_variance = bool(np.all(variances >= 0))
    valid_priors = bool(
        np.all(priors >= -1e-10)
        and np.all(priors <= 1 + 1e-10)
        and np.isclose(priors.sum(), 1.0, atol=1e-8)
    )
    nonnegative_counts = bool(np.all(counts >= 0))
    # Feasibility of reconstructed second moments for [0,1] features.
    second_lower = np.square(means) - 1e-8
    second_upper = means + 1e-8
    second_feasible = bool(
        np.all(supplied_second >= second_lower)
        and np.all(supplied_second <= second_upper)
    )
    return {
        "epsilon": epsilon, "trial": trial, "stage": stage,
        "nonnegative_counts": nonnegative_counts,
        "valid_priors": valid_priors,
        "means_in_0_1": bounded_means,
        "nonnegative_variances": nonnegative_variance,
        "second_moment_feasible": second_feasible,
        "all_checks_pass": all([
            nonnegative_counts, valid_priors, bounded_means,
            nonnegative_variance, second_feasible,
        ]),
        "min_count": float(np.min(counts)),
        "min_prior": float(np.min(priors)),
        "max_prior": float(np.max(priors)),
        "min_mean": float(np.min(means)),
        "max_mean": float(np.max(means)),
        "min_variance": float(np.min(variances)),
        "max_variance": float(np.max(variances)),
    }


def evaluate_predictions(model, test_blocks, config):
    ys, preds = [], []
    for test_df in test_blocks.values():
        X = preprocess_features(test_df, config)
        y = test_df[TARGET].to_numpy()
        pred = model.predict(X)
        ys.extend(y.tolist())
        preds.extend(pred.tolist())
    ys, preds = np.asarray(ys), np.asarray(preds)
    return {
        "accuracy": float(accuracy_score(ys, preds)),
        "macro_f1": float(f1_score(
            ys, preds, labels=config.class_labels,
            average="macro", zero_division=0,
        )),
        "predictions": preds,
        "truth": ys,
    }


# ----------------------------- Main experiment -----------------------------

def run(args):
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Every artifact is data-dependent (including the oracle errors and test
    # metrics), so keep it explicitly separated as internal-only diagnostics.
    internal_dir = output_dir / "internal_only"
    internal_dir.mkdir(parents=True, exist_ok=True)

    config = GNBConfig()
    config.validate()

    print(f"Loading datasets from: {dataset_dir}")
    datasets = load_all_hospitals(str(dataset_dir))
    if len(datasets) != 4:
        raise ValueError(f"Expected four clients; found {len(datasets)}.")

    train_blocks, test_blocks = {}, {}
    for client_id, frame in datasets.items():
        tr, te = train_test_split(
            frame, test_size=TEST_SIZE, random_state=SPLIT_SEED,
            stratify=frame[TARGET],
        )
        train_blocks[client_id] = tr.reset_index(drop=True)
        test_blocks[client_id] = te.reset_index(drop=True)
        print(f"{client_id}: train={len(tr):,}, test={len(te):,}")

    # Non-private pooled reference statistics from exactly the training data.
    client_raw = {}
    for client_id, train_df in train_blocks.items():
        X = preprocess_features(train_df, config)
        y = train_df[TARGET].to_numpy()
        client_raw[client_id] = raw_sufficient_statistics(
            X, y, config.class_labels
        )
    pooled_raw = sum_stats(list(client_raw.values()))
    raw_counts = pooled_raw["counts"]
    raw_priors = raw_counts / raw_counts.sum()
    raw_means = pooled_raw["sums"] / raw_counts[:, None]
    raw_variances = (
        pooled_raw["squares"] / raw_counts[:, None] - np.square(raw_means)
    )
    raw_variances = np.maximum(raw_variances, config.variance_floor)
    raw_model = model_from_arrays(
        config, raw_counts, raw_priors, raw_means, raw_variances
    )
    raw_eval = evaluate_predictions(raw_model, test_blocks, config)

    error_rows, validity_rows, utility_rows, trial_rows = [], [], [], []
    privacy_rows = []

    for epsilon in EPSILONS:
        sigma = gaussian_sigma(
            epsilon, DELTA, math.sqrt(1 + 2 * len(config.feature_names))
        )
        achieved_delta = exact_delta_for_sigma(
            epsilon, sigma, math.sqrt(1 + 2 * len(config.feature_names))
        )
        print(f"\nε={epsilon:g} | sigma/client={sigma:.6f} "
              f"| analytic delta at this sigma={achieved_delta:.3e}")

        privacy_rows.append({
            "epsilon": epsilon, "target_delta": DELTA,
            "sensitivity": math.sqrt(1 + 2 * len(config.feature_names)),
            "sigma_per_client": sigma,
            "analytic_delta_at_sigma": achieved_delta,
            "adjacency": "record-level add/remove",
            "release_scope": "one noisy joint statistics vector per client per trial",
            "clients": len(train_blocks),
            "note": "Conditional on feature bounds, sensitivity and adjacency assumptions.",
        })

        for trial in range(1, args.trials + 1):
            noisy_clients = [
                add_joint_gaussian_noise(client_raw[cid], sigma)
                for cid in train_blocks
            ]
            pooled_noisy = sum_stats(noisy_clients)

            # Actual existing server post-processing: construct the exact
            # ClientContribution structure and call FederatedGNBServer.
            contributions = []
            for client_id, noisy in zip(train_blocks.keys(), noisy_clients):
                contributions.append(ClientContribution(
                    client_id=client_id,
                    round_id=trial,
                    class_counts=noisy["counts"],
                    feature_sums=noisy["sums"],
                    feature_squared_sums=noisy["squares"],
                    epsilon=epsilon, delta=DELTA, noise_sigma=sigma,
                ))
            existing_model = FederatedGNBServer(config).aggregate(contributions)

            # Independently compute the same existing-server statistics,
            # for detailed comparison and validity checks.
            e_counts, e_priors, e_means, e_vars = moments_from_stats(
                pooled_noisy, config.variance_floor
            )
            constrained = constrained_moments(pooled_noisy, config)
            c_counts, c_priors, c_means, c_vars, c_second, _, _ = constrained
            constrained_model = model_from_arrays(
                config, c_counts, c_priors, c_means, c_vars
            )

            # Fidelity: noisy aggregate raw stats and model parameters.
            for metric, observed, reference in [
                ("class_counts", pooled_noisy["counts"], raw_counts),
                ("class_priors", e_priors, raw_priors),
                ("means", e_means, raw_means),
                ("variances", e_vars, raw_variances),
                ("constrained_class_priors", c_priors, raw_priors),
                ("constrained_means", c_means, raw_means),
                ("constrained_variances", c_vars, raw_variances),
            ]:
                stage = "raw_noisy_aggregate" if metric == "class_counts" else (
                    "existing_server" if not metric.startswith("constrained_")
                    else "constrained_postprocessing"
                )
                append_error_rows(
                    error_rows, epsilon, trial, stage, metric,
                    observed, reference,
                )

            # Record raw DP noisy moments feasibility separately from server model.
            raw_denom = np.maximum(pooled_noisy["counts"], 1e-12)
            raw_noisy_means = pooled_noisy["sums"] / raw_denom[:, None]
            raw_noisy_second = pooled_noisy["squares"] / raw_denom[:, None]
            raw_noisy_vars = raw_noisy_second - np.square(raw_noisy_means)
            raw_noisy_priors = np.maximum(pooled_noisy["counts"], 0)
            if raw_noisy_priors.sum() > 0:
                raw_noisy_priors = raw_noisy_priors / raw_noisy_priors.sum()
            else:
                raw_noisy_priors = np.zeros_like(raw_noisy_priors)

            existing_second = np.divide(
                pooled_noisy["squares"],
                np.maximum(pooled_noisy["counts"], 1e-12)[:, None],
            )
            existing_zero = existing_model.class_counts <= 1e-12
            if np.any(existing_zero):
                existing_second[existing_zero] = (
                    existing_model.variances[existing_zero]
                    + np.square(existing_model.means[existing_zero])
                )
            validity_rows.append(validity_record(
                epsilon, trial, "existing_server",
                existing_model.class_counts, existing_model.class_priors,
                existing_model.means, existing_model.variances,
                existing_second,
            ))
            validity_rows.append(validity_record(
                epsilon, trial, "constrained_postprocessing",
                c_counts, c_priors, c_means, c_vars, c_second,
            ))

            # Raw noise diagnostic: constraints before any post-processing.
            raw_valid = bool(
                np.all(raw_noisy_means >= 0)
                and np.all(raw_noisy_means <= 1)
                and np.all(raw_noisy_vars >= 0)
                and np.all(raw_noisy_second >= np.square(raw_noisy_means))
                and np.all(raw_noisy_second <= raw_noisy_means)
            )
            validity_rows.append({
                "epsilon": epsilon, "trial": trial,
                "stage": "raw_noisy_aggregate",
                "nonnegative_counts": bool(np.all(pooled_noisy["counts"] >= 0)),
                "valid_priors": bool(
                    np.all(raw_noisy_priors >= 0)
                    and np.isclose(raw_noisy_priors.sum(), 1.0)
                ),
                "means_in_0_1": bool(np.all(
                    (raw_noisy_means >= 0) & (raw_noisy_means <= 1)
                )),
                "nonnegative_variances": bool(np.all(raw_noisy_vars >= 0)),
                "second_moment_feasible": bool(np.all(
                    (raw_noisy_second >= np.square(raw_noisy_means))
                    & (raw_noisy_second <= raw_noisy_means)
                )),
                "all_checks_pass": raw_valid,
                "min_count": float(np.min(pooled_noisy["counts"])),
                "min_prior": float(np.min(raw_noisy_priors)),
                "max_prior": float(np.max(raw_noisy_priors)),
                "min_mean": float(np.min(raw_noisy_means)),
                "max_mean": float(np.max(raw_noisy_means)),
                "min_variance": float(np.min(raw_noisy_vars)),
                "max_variance": float(np.max(raw_noisy_vars)),
            })

            existing_eval = evaluate_predictions(existing_model, test_blocks, config)
            constrained_eval = evaluate_predictions(
                constrained_model, test_blocks, config
            )
            utility_rows.extend([
                {
                    "epsilon": epsilon, "trial": trial,
                    "stage": "non_private_reference",
                    "accuracy": raw_eval["accuracy"],
                    "macro_f1": raw_eval["macro_f1"],
                    "prediction_disagreement_vs_nonprivate": 0.0,
                },
                {
                    "epsilon": epsilon, "trial": trial,
                    "stage": "existing_server",
                    "accuracy": existing_eval["accuracy"],
                    "macro_f1": existing_eval["macro_f1"],
                    "prediction_disagreement_vs_nonprivate": float(
                        np.mean(existing_eval["predictions"] != raw_eval["predictions"])
                    ),
                },
                {
                    "epsilon": epsilon, "trial": trial,
                    "stage": "constrained_postprocessing",
                    "accuracy": constrained_eval["accuracy"],
                    "macro_f1": constrained_eval["macro_f1"],
                    "prediction_disagreement_vs_nonprivate": float(
                        np.mean(constrained_eval["predictions"] != raw_eval["predictions"])
                    ),
                },
            ])
            trial_rows.append({
                "epsilon": epsilon, "trial": trial, "sigma_per_client": sigma,
                "existing_accuracy": existing_eval["accuracy"],
                "existing_macro_f1": existing_eval["macro_f1"],
                "constrained_accuracy": constrained_eval["accuracy"],
                "constrained_macro_f1": constrained_eval["macro_f1"],
                "existing_prediction_disagreement": float(np.mean(
                    existing_eval["predictions"] != raw_eval["predictions"]
                )),
                "constrained_prediction_disagreement": float(np.mean(
                    constrained_eval["predictions"] != raw_eval["predictions"]
                )),
            })

            if trial == 1 or trial % 10 == 0:
                print(
                    f"  trial {trial:>3}/{args.trials}: "
                    f"existing acc={existing_eval['accuracy']:.5f}, "
                    f"constrained acc={constrained_eval['accuracy']:.5f}"
                )

    # Convert and save all detailed results.
    errors_df = pd.DataFrame(error_rows)
    validity_df = pd.DataFrame(validity_rows)
    utility_df = pd.DataFrame(utility_rows)
    trials_df = pd.DataFrame(trial_rows)
    privacy_df = pd.DataFrame(privacy_rows)

    errors_df.to_csv(internal_dir / "statistical_errors_long.csv", index=False)
    validity_df.to_csv(internal_dir / "mathematical_validity.csv", index=False)
    utility_df.to_csv(internal_dir / "prediction_utility_trials.csv", index=False)
    trials_df.to_csv(internal_dir / "trial_level_summary.csv", index=False)
    privacy_df.to_csv(internal_dir / "privacy_parameters.csv", index=False)

    # Aggregate fidelity distribution by epsilon/stage/metric.
    fidelity_summary = (
        errors_df.groupby(["epsilon", "stage", "metric"])["absolute_error"]
        .agg(
            mean_absolute_error="mean",
            std_absolute_error="std",
            median_absolute_error="median",
            p95_absolute_error=lambda x: x.quantile(0.95),
            max_absolute_error="max",
        ).reset_index()
    )
    fidelity_summary.to_csv(internal_dir / "fidelity_summary.csv", index=False)

    relative_summary = (
        errors_df.groupby(["epsilon", "stage", "metric"])["relative_error"]
        .agg(
            mean_relative_error="mean",
            median_relative_error="median",
            p95_relative_error=lambda x: x.quantile(0.95),
            max_relative_error="max",
        ).reset_index()
    )
    relative_summary.to_csv(internal_dir / "relative_fidelity_summary.csv", index=False)

    utility_summary = (
        utility_df.groupby(["epsilon", "stage"])[
            ["accuracy", "macro_f1", "prediction_disagreement_vs_nonprivate"]
        ].agg(["mean", "std", "median"]).reset_index()
    )
    utility_summary.to_csv(internal_dir / "utility_summary.csv", index=False)

    validity_summary = (
        validity_df.groupby(["epsilon", "stage"])["all_checks_pass"]
        .agg(pass_rate="mean", trials="count").reset_index()
    )
    validity_summary.to_csv(internal_dir / "validity_pass_rates.csv", index=False)

    # Post-processing distortion: constrained values versus existing server values.
    distortion_rows = []
    for epsilon in EPSILONS:
        sub = errors_df[errors_df.epsilon == epsilon]
        # Existing and constrained error summaries are already reported against
        # the non-private reference; this file records per-trial prediction impact.
        for _, row in trials_df[trials_df.epsilon == epsilon].iterrows():
            distortion_rows.append({
                "epsilon": epsilon, "trial": int(row.trial),
                "accuracy_change_constrained_minus_existing":
                    float(row.constrained_accuracy - row.existing_accuracy),
                "macro_f1_change_constrained_minus_existing":
                    float(row.constrained_macro_f1 - row.existing_macro_f1),
            })
    pd.DataFrame(distortion_rows).to_csv(
        internal_dir / "postprocessing_utility_impact.csv", index=False
    )

    metadata = {
        "experiment": "MediBELL DP-GNB statistical fidelity and validity",
        "epsilon_values": EPSILONS,
        "delta": DELTA,
        "trials_per_epsilon": args.trials,
        "test_size": TEST_SIZE,
        "split_seed": SPLIT_SEED,
        "target": TARGET,
        "features": config.feature_names,
        "classes": config.class_labels,
        "sensitivity": math.sqrt(1 + 2 * len(config.feature_names)),
        "adjacency": "record-level add/remove",
        "privacy_unit_warning": (
            "This is not hospital-level DP. Hospital/client-level protection "
            "requires clipping/bounding each complete client contribution."
        ),
        "output_disclosure_warning": (
            "All generated artifacts are internal-only. They include exact "
            "non-private training references, errors against those references, "
            "and metrics evaluated on a fixed test set. These artifacts are "
            "not themselves differentially private and must not be published "
            "or shared as DP-protected outputs."
        ),
        "composition_warning": (
            "Each trial reuses the same private training records. Repeated "
            "trials are internal simulations only if their outputs are not "
            "released. Releasing multiple models/statistics requires privacy "
            "composition; epsilon values across separate released runs cannot "
            "be presented as one epsilon guarantee."
        ),
        "reference": (
            "Non-private sufficient statistics and non-private GNB computed "
            "from the same fixed training split."
        ),
        "constrained_postprocessing": (
            "Clamp means to [0,1], enforce bounded-feature second moments "
            "mean^2 <= E[X^2] <= mean, enforce E[X^2]=E[X] for one-hot gender, "
            "then apply configured variance floor. This is feasible repair, "
            "not an optimal projection."
        ),
        "normality_or_clinical_validity_warning": (
            "Moment feasibility is mathematical validity, not clinical "
            "validation or proof that Gaussian Naive Bayes assumptions hold."
        ),
        "non_private_reference_accuracy": raw_eval["accuracy"],
        "non_private_reference_macro_f1": raw_eval["macro_f1"],
        "output_files": [
            "fidelity_summary.csv", "relative_fidelity_summary.csv",
            "statistical_errors_long.csv", "mathematical_validity.csv",
            "validity_pass_rates.csv", "prediction_utility_trials.csv",
            "utility_summary.csv", "trial_level_summary.csv",
            "privacy_parameters.csv", "postprocessing_utility_impact.csv",
        ],
    }
    with (internal_dir / "experiment_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nExperiment complete.")
    print(f"INTERNAL-ONLY diagnostics: {internal_dir}")
    print("Do not publish these files as DP-protected outputs.")
    print("\nValidity pass rates:")
    print(validity_summary.to_string(index=False))
    print("\nUtility summary:")
    print(utility_summary.to_string(index=False))


def parse_args():
    project_dir = Path(__file__).resolve().parent
    default_dataset_dir = project_dir.parent.parent / "datasets"
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--trials", type=int, default=TRIALS)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must be at least 2")
    return args


if __name__ == "__main__":
    run(parse_args())
