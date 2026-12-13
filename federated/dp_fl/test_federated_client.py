import numpy as np
import pandas as pd
import pytest

from federated.dp_fl.federated_client import FederatedClient


def make_client():
    return FederatedClient(
        client_id="hospital_1",
        target_column="health_event",
        feature_transform=lambda df: df[["feature"]].to_numpy(),
        local_train_fn=lambda X, y, params: {
            "weight": params["weight"] + X.mean(axis=0)
        },
    )


def make_data():
    return pd.DataFrame({
        "feature": [1.0, 2.0, 3.0],
        "health_event": [0, 1, 1],
    })


def test_local_training_creates_client_update():
    client = make_client()
    initial = {"weight": np.array([0.0])}

    update = client.fit(make_data(), initial)

    assert update.client_id == "hospital_1"
    assert update.num_examples == 3
    assert np.allclose(update.parameters["weight"], [2.0])


def test_global_parameters_are_not_modified():
    client = make_client()
    initial = {"weight": np.array([5.0])}
    client.fit(make_data(), initial)

    assert np.array_equal(initial["weight"], [5.0])


def test_rejects_empty_dataset():
    with pytest.raises(ValueError):
        make_client().fit(make_data().iloc[0:0], {"weight": np.array([0.0])})


def test_rejects_missing_target():
    with pytest.raises(ValueError):
        make_client().fit(
            make_data().drop(columns="health_event"),
            {"weight": np.array([0.0])},
        )


def test_rejects_non_finite_features():
    data = make_data()
    data.loc[0, "feature"] = np.nan

    with pytest.raises(ValueError):
        make_client().fit(data, {"weight": np.array([0.0])})


def test_rejects_non_finite_model_parameters():
    client = FederatedClient(
        "hospital_1", "health_event",
        lambda df: df[["feature"]].to_numpy(),
        lambda X, y, params: {"weight": np.array([np.inf])},
    )

    with pytest.raises(ValueError):
        client.fit(make_data(), {"weight": np.array([0.0])})
