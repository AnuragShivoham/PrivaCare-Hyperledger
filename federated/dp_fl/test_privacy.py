import numpy as np
import pytest

from diffprivlib.mechanisms import GaussianAnalytic

from federated.dp_fl.privacy import (
    PrivacyParameters,
    StatisticsSensitivity,
    GaussianMechanism,
    pack_statistics,
    unpack_statistics,
    privatize_statistics,
)


def valid_statistics():
    counts = np.array([10, 20, 30, 40], dtype=float)
    sums = np.ones((4, 6), dtype=float) * 5
    squared_sums = np.ones((4, 6), dtype=float) * 3
    return counts, sums, squared_sums


def test_statistics_sensitivity():
    sensitivity = StatisticsSensitivity(
        num_classes=4,
        num_features=6,
    )

    sensitivity.validate()

    assert np.isclose(sensitivity.l2_sensitivity, np.sqrt(13))


def test_invalid_sensitivity_dimensions():
    with pytest.raises(ValueError):
        StatisticsSensitivity(1, 6).validate()

    with pytest.raises(ValueError):
        StatisticsSensitivity(4, 0).validate()

    with pytest.raises(ValueError):
        StatisticsSensitivity(4, 2.5).validate()


def test_pack_unpack_round_trip():
    counts, sums, squared_sums = valid_statistics()

    packed = pack_statistics(counts, sums, squared_sums)

    unpacked = unpack_statistics(
        packed,
        num_classes=4,
        num_features=6,
    )

    assert np.allclose(unpacked["class_counts"], counts)
    assert np.allclose(unpacked["feature_sums"], sums)
    assert np.allclose(unpacked["feature_squared_sums"], squared_sums)


def test_analytic_gaussian_calibration_matches_library():
    params = PrivacyParameters(epsilon=1.0, delta=1e-5)
    sensitivity = np.sqrt(13)

    mechanism = GaussianMechanism(params, sensitivity)

    reference = GaussianAnalytic(
        epsilon=1.0,
        delta=1e-5,
        sensitivity=sensitivity,
        random_state=None,
    )

    expected_sigma = np.sqrt(reference.variance(0.0))

    assert np.isclose(mechanism.sigma, expected_sigma)
    assert mechanism.sigma > 0


@pytest.mark.parametrize("epsilon", [0.1, 0.5, 1.0, 5.0])
def test_analytic_calibration_supports_epsilon_range(epsilon):
    params = PrivacyParameters(epsilon=epsilon, delta=1e-5)
    mechanism = GaussianMechanism(params, np.sqrt(13))

    assert np.isfinite(mechanism.sigma)
    assert mechanism.sigma > 0


@pytest.mark.parametrize("epsilon", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_epsilon_rejected(epsilon):
    with pytest.raises(ValueError):
        PrivacyParameters(epsilon=epsilon, delta=1e-5).validate()


@pytest.mark.parametrize("delta", [0, 1, -1, np.nan, np.inf])
def test_invalid_delta_rejected(delta):
    with pytest.raises(ValueError):
        PrivacyParameters(epsilon=1.0, delta=delta).validate()


@pytest.mark.parametrize("sensitivity", [0, -1, np.nan, np.inf])
def test_invalid_gaussian_sensitivity_rejected(sensitivity):
    with pytest.raises(ValueError):
        GaussianMechanism(
            PrivacyParameters(epsilon=1.0, delta=1e-5),
            sensitivity,
        )


def test_gaussian_mechanism_output_shape_and_finiteness():
    mechanism = GaussianMechanism(
        PrivacyParameters(epsilon=1.0, delta=1e-5),
        np.sqrt(13),
    )

    values = np.zeros((4, 13))
    result = mechanism.add_noise(values)

    assert result.shape == values.shape
    assert np.isfinite(result).all()


def test_gaussian_mechanism_rejects_non_finite_input():
    mechanism = GaussianMechanism(
        PrivacyParameters(epsilon=1.0, delta=1e-5),
        np.sqrt(13),
    )

    with pytest.raises(ValueError):
        mechanism.add_noise(np.array([1.0, np.nan]))


def test_privatize_statistics_output_and_calibration():
    counts, sums, squared_sums = valid_statistics()
    params = PrivacyParameters(epsilon=1.0, delta=1e-5)

    result = privatize_statistics(
        class_counts=counts,
        feature_sums=sums,
        feature_squared_sums=squared_sums,
        params=params,
    )

    assert result["class_counts"].shape == (4,)
    assert result["feature_sums"].shape == (4, 6)
    assert result["feature_squared_sums"].shape == (4, 6)

    for key in (
        "class_counts",
        "feature_sums",
        "feature_squared_sums",
    ):
        assert np.isfinite(result[key]).all()

    reference = GaussianAnalytic(
        epsilon=1.0,
        delta=1e-5,
        sensitivity=np.sqrt(13),
    )

    assert np.isclose(
        result["sigma"],
        np.sqrt(reference.variance(0.0)),
    )
    assert result["epsilon"] == 1.0
    assert result["delta"] == 1e-5


def test_privatize_rejects_invalid_feature_statistics():
    counts, sums, squared_sums = valid_statistics()

    sums[0, 0] = -1

    with pytest.raises(ValueError):
        privatize_statistics(
            counts,
            sums,
            squared_sums,
            PrivacyParameters(),
        )


def test_privatize_rejects_squared_sums_above_sums():
    counts, sums, squared_sums = valid_statistics()

    squared_sums[0, 0] = sums[0, 0] + 1

    with pytest.raises(ValueError):
        privatize_statistics(
            counts,
            sums,
            squared_sums,
            PrivacyParameters(),
        )


def test_unpack_rejects_wrong_vector_size():
    with pytest.raises(ValueError):
        unpack_statistics(
            np.zeros(5),
            num_classes=4,
            num_features=6,
        )


def test_pack_rejects_non_finite_statistics():
    counts, sums, squared_sums = valid_statistics()
    sums[0, 0] = np.inf

    with pytest.raises(ValueError):
        pack_statistics(counts, sums, squared_sums)
