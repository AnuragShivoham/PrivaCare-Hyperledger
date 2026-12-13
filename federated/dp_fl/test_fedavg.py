import numpy as np
import pytest

from federated.dp_fl.fedavg import (
    ClientUpdate,
    FedAvgAggregator,
    FedAvgServer,
)


def update(client, count, weight):
    return ClientUpdate(
        client_id=client,
        num_examples=count,
        parameters={"weight": np.array([weight], dtype=float)},
    )


def test_weighted_aggregation():
    result = FedAvgAggregator().aggregate([
        update("h1", 100, 1.0),
        update("h2", 300, 3.0),
    ])
    assert np.allclose(result["weight"], [2.5])


def test_rejects_duplicate_clients():
    with pytest.raises(ValueError):
        FedAvgAggregator().aggregate([
            update("h1", 10, 1),
            update("h1", 20, 2),
        ])


def test_rejects_non_finite_parameters():
    with pytest.raises(ValueError):
        FedAvgAggregator().aggregate([
            update("h1", 10, np.nan),
        ])


def test_rejects_mismatched_parameter_shapes():
    with pytest.raises(ValueError):
        FedAvgAggregator().aggregate([
            update("h1", 10, 1),
            ClientUpdate("h2", 10, {"weight": np.array([1, 2])}),
        ])


def test_rejects_invalid_sample_count():
    with pytest.raises(ValueError):
        FedAvgAggregator().aggregate([update("h1", 0, 1)])


def test_server_multiple_rounds():
    server = FedAvgServer({"weight": np.array([0.0])})

    first = server.aggregate_round([
        update("h1", 10, 2),
        update("h2", 10, 4),
    ])
    assert np.allclose(first["weight"], [3.0])

    second = server.aggregate_round([
        update("h1", 10, 4),
        update("h2", 30, 8),
    ])
    assert np.allclose(second["weight"], [7.0])
    assert server.round_number == 2
