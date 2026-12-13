import pytest

from federated.dp_fl.privacy_accountant import (
    SequentialPrivacyAccountant,
)


def test_sequential_composition_same_client():
    accountant = SequentialPrivacyAccountant()
    accountant.record_release("h1", "round1", 1.0, 1e-5)
    result = accountant.record_release("h1", "round2", 0.5, 2e-5)

    assert result["global_epsilon_bound"] == 1.5
    assert result["global_delta_bound"] == pytest.approx(3e-5)


def test_conservative_composition_across_clients():
    accountant = SequentialPrivacyAccountant()
    accountant.record_release("h1", "r1", 1.0, 1e-5)
    result = accountant.record_release("h2", "r1", 2.0, 2e-5)

    assert result["global_epsilon_bound"] == 3.0
    assert result["global_delta_bound"] == pytest.approx(3e-5)


def test_parallel_composition_requires_explicit_flag():
    accountant = SequentialPrivacyAccountant(disjoint_clients=True)
    accountant.record_release("h1", "r1", 1.0, 1e-5)
    result = accountant.record_release("h2", "r1", 2.0, 2e-5)

    assert result["global_epsilon_bound"] == 2.0
    assert result["global_delta_bound"] == pytest.approx(2e-5)
    assert "assuming_disjoint" in result["accounting_scope"]


def test_repeated_releases_compose_within_each_client():
    accountant = SequentialPrivacyAccountant(disjoint_clients=True)
    accountant.record_release("h1", "r1", 1.0, 1e-5)
    accountant.record_release("h1", "r2", 1.0, 1e-5)
    accountant.record_release("h2", "r1", 0.5, 1e-5)

    result = accountant.summary()
    assert result["global_epsilon_bound"] == 2.0
    assert result["per_client"]["h1"]["releases"] == 2


def test_rejects_duplicate_release():
    accountant = SequentialPrivacyAccountant()
    accountant.record_release("h1", "r1", 1.0, 1e-5)

    with pytest.raises(ValueError):
        accountant.record_release("h1", "r1", 1.0, 1e-5)


@pytest.mark.parametrize(
    "epsilon,delta",
    [(0, 1e-5), (-1, 1e-5), (1, 0), (1, 1), (float("inf"), 1e-5)],
)
def test_rejects_invalid_privacy_parameters(epsilon, delta):
    with pytest.raises(ValueError):
        SequentialPrivacyAccountant().record_release(
            "h1", "r1", epsilon, delta
        )


def test_four_hospital_conservative_composition():
    accountant = SequentialPrivacyAccountant(disjoint_clients=False)

    for hospital in ("h1", "h2", "h3", "h4"):
        accountant.record_release(hospital, "round_1", 1.0, 1e-5)

    result = accountant.summary()

    assert result["release_count"] == 4
    assert result["global_epsilon_bound"] == 4.0
    assert result["global_delta_bound"] == pytest.approx(4e-5)
    assert result["accounting_scope"] == "conservative_sequential_composition"
