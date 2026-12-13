import numpy as np
import pytest

from federated.dp_fl.fedavg import ClientUpdate
from federated.dp_fl.federated_server import FederatedServer


CLIENTS = ("hospital_1", "hospital_2", "hospital_3", "hospital_4")


def update(client, count, weight):
    return ClientUpdate(
        client_id=client,
        num_examples=count,
        parameters={"weight": np.array([weight], dtype=float)},
    )


def make_server():
    return FederatedServer(
        {"weight": np.array([0.0])},
        CLIENTS,
    )


def all_updates():
    return [
        update("hospital_1", 100, 1),
        update("hospital_2", 200, 2),
        update("hospital_3", 300, 3),
        update("hospital_4", 400, 4),
    ]


def test_four_hospital_round():
    server = make_server()
    result = server.run_round(all_updates())

    assert result.round_number == 1
    assert result.total_examples == 1000
    assert len(result.participating_clients) == 4
    assert np.allclose(result.global_parameters["weight"], [3.0])


def test_multiple_rounds():
    server = make_server()
    server.run_round(all_updates())
    result = server.run_round([
        update(c, 100, 5) for c in CLIENTS
    ])

    assert result.round_number == 2
    assert np.allclose(result.global_parameters["weight"], [5.0])


def test_rejects_missing_hospital():
    server = make_server()
    with pytest.raises(ValueError):
        server.run_round(all_updates()[:3])

    assert server.round_number == 0


def test_rejects_unexpected_hospital():
    server = make_server()
    updates = all_updates()[:3] + [update("unknown", 100, 4)]

    with pytest.raises(ValueError):
        server.run_round(updates)

    assert server.round_number == 0


def test_rejects_duplicate_hospital():
    server = make_server()
    updates = all_updates()
    updates[-1] = update("hospital_1", 100, 4)

    with pytest.raises(ValueError):
        server.run_round(updates)

    assert server.round_number == 0


def test_failed_round_does_not_change_global_model():
    server = make_server()
    before = server.global_parameters

    updates = all_updates()
    updates[-1] = update("hospital_4", 0, 4)

    with pytest.raises(ValueError):
        server.run_round(updates)

    assert server.round_number == 0
    assert np.array_equal(
        server.global_parameters["weight"],
        before["weight"],
    )
