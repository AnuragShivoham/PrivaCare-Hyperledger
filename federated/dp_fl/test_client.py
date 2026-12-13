import copy
import json
import numpy as np
import pytest
import pandas as pd

from federated.dp_fl.config import GNBConfig, DPConfig
from federated.dp_fl.client import (
    FederatedGNBClient,
    ClientContribution,
)


def make_data():
    return pd.DataFrame({
        "glucose_level": [90, 110, 150, 200, 100, 180, 220, 130],
        "stress_level": [0.2, 0.4, 0.6, 0.8, 0.1, 0.7, 0.9, 0.3],
        "heart_rate": [70, 80, 90, 110, 75, 100, 120, 85],
        "blood_pressure_systolic": [110, 120, 140, 160, 115, 150, 170, 125],
        "gender": [
            "Female", "Male", "Female", "Male",
            "Female", "Male", "Female", "Male",
        ],
        "health_event": [0, 0, 1, 2, 0, 1, 2, 3],
    })


def test_local_statistics():
    client = FederatedGNBClient(
        client_id="hospital_01",
        model_config=GNBConfig(),
        dp_config=DPConfig(epsilon=1.0, delta=1e-5),
    )

    counts, sums, squared_sums = client.compute_local_statistics(
        make_data(), "health_event"
    )

    assert counts.shape == (4,)
    assert sums.shape == (4, 6)
    assert squared_sums.shape == (4, 6)
    assert counts.sum() == 8


def test_private_contribution_structure():
    client = FederatedGNBClient(
        client_id="hospital_01",
        model_config=GNBConfig(),
        dp_config=DPConfig(epsilon=1.0, delta=1e-5),
    )

    contribution = client.create_private_contribution(
        make_data(), "health_event"
    )

    assert isinstance(contribution, ClientContribution)
    assert contribution.client_id == "hospital_01"
    assert contribution.round_id == 1
    assert contribution.class_counts.shape == (4,)
    assert contribution.feature_sums.shape == (4, 6)
    assert contribution.feature_squared_sums.shape == (4, 6)
    assert contribution.epsilon == 1.0
    assert contribution.delta == 1e-5
    assert contribution.noise_sigma > 0

    for array in (
        contribution.class_counts,
        contribution.feature_sums,
        contribution.feature_squared_sums,
    ):
        assert np.isfinite(array).all()


def _make_hash_test_contribution():
    client = FederatedGNBClient(
        client_id="client_1",
        model_config=GNBConfig(),
        dp_config=DPConfig(epsilon=1.0, delta=1e-5),
        round_id=1,
    )
    return client.create_private_contribution(
        make_data(), "health_event"
    )


def test_contribution_sha256_is_deterministic():
    contribution = _make_hash_test_contribution()

    first = contribution.sha256()
    second = contribution.sha256()

    assert first == second
    assert len(first) == 64
    assert all(c in "0123456789abcdef" for c in first)


def test_contribution_hash_changes_when_payload_changes():
    contribution = _make_hash_test_contribution()
    original_hash = contribution.sha256()

    changed = copy.deepcopy(contribution)
    changed.feature_sums[0, 0] += 1.0

    assert changed.sha256() != original_hash

    changed_identity = copy.deepcopy(contribution)
    changed_identity.client_id = "client_2"
    assert changed_identity.sha256() != original_hash

    changed_round = copy.deepcopy(contribution)
    changed_round.round_id = 2
    assert changed_round.sha256() != original_hash


def test_contribution_canonical_json_excludes_raw_patient_data():
    contribution = _make_hash_test_contribution()
    payload = json.loads(contribution.canonical_json())

    assert set(payload) == {
        "client_id",
        "round_id",
        "class_counts",
        "feature_sums",
        "feature_squared_sums",
        "epsilon",
        "delta",
        "noise_sigma",
    }
    assert "patient_records" not in payload
    assert "raw_data" not in payload


def test_contribution_hash_rejects_non_finite_values():
    contribution = _make_hash_test_contribution()
    contribution.feature_sums[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        contribution.sha256()


def test_contribution_hash_rejects_infinite_privacy_parameter():
    contribution = _make_hash_test_contribution()
    contribution.epsilon = float("inf")

    with pytest.raises(ValueError, match="non-finite"):
        contribution.sha256()
