import numpy as np
import pandas as pd

from federated.dp_fl.config import GNBConfig, DPConfig
from federated.dp_fl.client import FederatedGNBClient
from federated.dp_fl.server import FederatedGNBServer


def make_hospital_data():
    base = [
        [90, 110, 150, 200],
        [100, 180, 220, 130],
        [85, 105, 165, 195],
    ]

    result = []

    for i, glucose in enumerate(base):
        result.append(pd.DataFrame({
            "glucose_level": glucose,
            "stress_level": [0.2, 0.4, 0.6, 0.8],
            "heart_rate": [70, 80, 90, 110],
            "blood_pressure_systolic": [110, 120, 140, 160],
            "gender": ["Female", "Male", "Female", "Male"],
            "health_event": [
                0, 0, 1, 2
            ] if i == 0 else [
                0, 1, 2, 3
            ],
        }))

    return result


def test_federated_aggregation_and_prediction():
    config = GNBConfig()
    dp_config = DPConfig(epsilon=1.0, delta=1e-5)

    contributions = []

    for i, data in enumerate(make_hospital_data(), start=1):
        client = FederatedGNBClient(
            client_id=f"hospital_{i}",
            model_config=config,
            dp_config=dp_config,
            round_id=1,
        )

        contributions.append(
            client.create_private_contribution(data, "health_event")
        )

    server = FederatedGNBServer(config)
    model = server.aggregate(contributions)

    assert model.means.shape == (4, 6)
    assert model.variances.shape == (4, 6)
    assert model.class_priors.shape == (4,)

    assert np.isfinite(model.means).all()
    assert np.isfinite(model.variances).all()
    assert np.isfinite(model.class_priors).all()

    assert np.all(model.variances >= config.variance_floor)
    assert np.isclose(model.class_priors.sum(), 1.0)

    X_test = np.array([
        [0.2, 0.3, 0.25, 0.3, 1, 0],
        [0.7, 0.8, 0.6, 0.7, 0, 1],
    ])

    probabilities = model.predict_proba(X_test)
    predictions = model.predict(X_test)

    assert probabilities.shape == (2, 4)
    assert predictions.shape == (2,)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
