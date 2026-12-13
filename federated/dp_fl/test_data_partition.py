import numpy as np
import pandas as pd

from federated.dp_fl.config import FederatedConfig
from federated.dp_fl.data_partition import partition_dataset


def make_data(n=400):
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "patient_id": np.arange(n),
        "glucose_level": rng.uniform(60, 250, n),
        "stress_level": rng.uniform(0, 1, n),
        "heart_rate": rng.uniform(50, 180, n),
        "blood_pressure_systolic": rng.uniform(80, 200, n),
        "gender": rng.choice(["Female", "Male"], n),
        "health_event": rng.choice([0, 1, 2, 3], n),
    })


def test_iid_partition_and_reproducibility():
    df = make_data()
    config = FederatedConfig(
        num_clients=4,
        random_seed=42,
        partition_type="iid",
    )

    parts = partition_dataset(df, "health_event", config)
    repeated = partition_dataset(df, "health_event", config)

    assert len(parts) == 4
    assert sum(map(len, parts)) == len(df)

    ids = np.concatenate([part.patient_id.to_numpy() for part in parts])
    assert len(np.unique(ids)) == len(df)

    for first, second in zip(parts, repeated):
        assert np.array_equal(
            first.patient_id.to_numpy(),
            second.patient_id.to_numpy(),
        )


def test_non_iid_partition_preserves_all_records():
    df = make_data()
    config = FederatedConfig(
        num_clients=4,
        random_seed=42,
        partition_type="non_iid",
    )

    parts = partition_dataset(
        df, "health_event", config, alpha=0.3
    )

    assert len(parts) == 4
    assert sum(map(len, parts)) == len(df)

    ids = np.concatenate([part.patient_id.to_numpy() for part in parts])
    assert len(ids) == len(df)
    assert len(np.unique(ids)) == len(df)
