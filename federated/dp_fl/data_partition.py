
"""
MediBELL federated dataset partitioning.

Supports:
- IID: randomized balanced partition
- Non-IID: class-wise Dirichlet partition

Partitions are disjoint and retain the original columns.
"""

from typing import List

import numpy as np
import pandas as pd

try:
    from .config import FederatedConfig
except ImportError:
    from config import FederatedConfig


def partition_iid(
    df: pd.DataFrame,
    num_clients: int,
    random_seed: int = 42,
) -> List[pd.DataFrame]:
    """Randomly distribute records approximately equally among clients."""

    if num_clients < 2:
        raise ValueError("num_clients must be >= 2")

    if len(df) < num_clients:
        raise ValueError("Dataset must have at least one record per client")

    rng = np.random.default_rng(random_seed)

    indices = rng.permutation(len(df))
    splits = np.array_split(indices, num_clients)

    partitions = [
        df.iloc[split].copy().reset_index(drop=True)
        for split in splits
    ]

    return partitions


def partition_non_iid(
    df: pd.DataFrame,
    target_column: str,
    num_clients: int,
    random_seed: int = 42,
    alpha: float = 0.5,
    min_samples_per_client: int = 1,
) -> List[pd.DataFrame]:
    """
    Distribute class records using a Dirichlet allocation.

    Lower alpha -> stronger class distribution differences.
    Higher alpha -> distributions closer to IID.

    This simulates heterogeneous hospitals; it is not evidence
    of real hospital-specific population distributions.
    """

    if target_column not in df.columns:
        raise ValueError(f"Target column missing: {target_column}")

    if num_clients < 2:
        raise ValueError("num_clients must be >= 2")

    if alpha <= 0:
        raise ValueError("alpha must be > 0")

    if len(df) < num_clients * min_samples_per_client:
        raise ValueError("Not enough records for requested minimum partition size")

    rng = np.random.default_rng(random_seed)
    y = df[target_column].to_numpy()
    labels = np.unique(y)

    # Retry if the generated allocation produces undersized partitions.
    for _ in range(1000):
        client_indices = [[] for _ in range(num_clients)]

        for label in labels:
            label_indices = np.where(y == label)[0]
            rng.shuffle(label_indices)

            proportions = rng.dirichlet(
                np.full(num_clients, alpha, dtype=float)
            )

            # Randomly balance against clients that are already large.

            proportions *= np.array([
                1.0 if len(client_indices[c]) < len(df) / num_clients
                else 0.0
                for c in range(num_clients)
            ])


            if proportions.sum() == 0:
                proportions = np.ones(num_clients, dtype=float)

            proportions /= proportions.sum()

            split_points = (
                np.cumsum(proportions) * len(label_indices)
            ).astype(int)[:-1]

            class_splits = np.split(label_indices, split_points)

            for client_id, split in enumerate(class_splits):
                client_indices[client_id].extend(split.tolist())

        sizes = [len(indices) for indices in client_indices]

        if min(sizes) >= min_samples_per_client:
            partitions = []

            for indices in client_indices:
                rng.shuffle(indices)
                part = df.iloc[indices].copy().reset_index(drop=True)
                partitions.append(part)

            return partitions

    raise RuntimeError(
        "Unable to generate non-IID partitions satisfying minimum size. "
        "Try increasing dataset size or alpha."
    )


def partition_dataset(
    df: pd.DataFrame,
    target_column: str,
    config: FederatedConfig,
    random_seed: int = None,
    alpha: float = 0.5,
) -> List[pd.DataFrame]:
    """Partition according to FederatedConfig."""

    config.validate()

    seed = (
        config.random_seed
        if random_seed is None
        else random_seed
    )

    if config.partition_type == "iid":
        return partition_iid(
            df=df,
            num_clients=config.num_clients,
            random_seed=seed,
        )

    if config.partition_type == "non_iid":
        return partition_non_iid(
            df=df,
            target_column=target_column,
            num_clients=config.num_clients,
            random_seed=seed,
            alpha=alpha,
        )

    raise ValueError(f"Unsupported partition type: {config.partition_type}")
