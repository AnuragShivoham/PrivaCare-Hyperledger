"""
MediBELL Differentially Private Federated GNB statistics.

Mechanism:
- Record-level add/remove adjacency.
- Features are clipped and normalized to [0, 1].
- One joint L2-bounded release of class counts, sums and squared sums.
- Analytic Gaussian calibration (Balle and Wang).
- OS-backed randomness through diffprivlib.

Scope:
One release per client. Repeated releases require privacy accounting.
"""

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Dict

import numpy as np
from diffprivlib.mechanisms import GaussianAnalytic


@dataclass
class PrivacyParameters:
    epsilon: float = 1.0
    delta: float = 1e-5

    def validate(self):
        try:
            epsilon = float(self.epsilon)
            delta = float(self.delta)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("epsilon and delta must be numeric") from exc

        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and > 0")

        if not isfinite(delta) or not 0 < delta < 1:
            raise ValueError("delta must be finite and between 0 and 1")


@dataclass
class StatisticsSensitivity:
    num_classes: int
    num_features: int

    def validate(self):
        if (
            isinstance(self.num_classes, bool)
            or not isinstance(self.num_classes, (int, np.integer))
            or self.num_classes < 2
        ):
            raise ValueError("num_classes must be an integer >= 2")

        if (
            isinstance(self.num_features, bool)
            or not isinstance(self.num_features, (int, np.integer))
            or self.num_features < 1
        ):
            raise ValueError("num_features must be an integer >= 1")

    @property
    def l2_sensitivity(self) -> float:
        """
        Add/remove-one-record L2 sensitivity of:

            [class_counts, feature_sums, feature_squared_sums]

        For one record with d features x_j in [0, 1]:

            ||v||_2^2
              = 1 + sum(x_j^2) + sum(x_j^4)
              <= 1 + 2d

        Therefore:

            sensitivity = sqrt(1 + 2d)
        """
        self.validate()
        return sqrt(1 + 2 * self.num_features)


class GaussianMechanism:
    """
    Analytically calibrated Gaussian mechanism.

    GaussianAnalytic uses SystemRandom when random_state=None.
    This preserves OS-backed randomness rather than using a
    reproducible experiment seed for privacy noise.
    """

    def __init__(self, params: PrivacyParameters, sensitivity: float):
        params.validate()

        try:
            sensitivity = float(sensitivity)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Sensitivity must be numeric") from exc

        if not isfinite(sensitivity) or sensitivity <= 0:
            raise ValueError("Sensitivity must be finite and positive")

        self.params = params
        self.sensitivity = sensitivity

        self._mechanism = GaussianAnalytic(
            epsilon=float(params.epsilon),
            delta=float(params.delta),
            sensitivity=self.sensitivity,
            random_state=None,
        )

        # Obtain sigma through the mechanism's public variance API.
        self.sigma = sqrt(float(self._mechanism.variance(0.0)))

        if not isfinite(self.sigma) or self.sigma <= 0:
            raise RuntimeError("Analytic Gaussian calibration produced invalid sigma")

    def add_noise(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError("Cannot privatize non-finite statistics")

        # Use the library's randomise method for every coordinate.
        # This retains its OS-backed SystemRandom instance.
        noisy_values = np.fromiter(
            (
                self._mechanism.randomise(float(value))
                for value in values.flat
            ),
            dtype=np.float64,
            count=values.size,
        )

        noisy_values = noisy_values.reshape(values.shape)

        if not np.isfinite(noisy_values).all():
            raise RuntimeError("Gaussian mechanism produced non-finite output")

        return noisy_values


def pack_statistics(
    class_counts: np.ndarray,
    feature_sums: np.ndarray,
    feature_squared_sums: np.ndarray,
) -> np.ndarray:
    """Flatten sufficient statistics into one joint vector."""

    class_counts = np.asarray(class_counts, dtype=np.float64)
    feature_sums = np.asarray(feature_sums, dtype=np.float64)
    feature_squared_sums = np.asarray(
        feature_squared_sums, dtype=np.float64
    )

    if class_counts.ndim != 1 or class_counts.size < 2:
        raise ValueError("class_counts must be a 1D array with >= 2 classes")

    if feature_sums.ndim != 2:
        raise ValueError("feature_sums must be 2D")

    if feature_squared_sums.ndim != 2:
        raise ValueError("feature_squared_sums must be 2D")

    if feature_sums.shape != feature_squared_sums.shape:
        raise ValueError("Feature sum shapes must match")

    if feature_sums.shape[0] != class_counts.size:
        raise ValueError("Class dimensions do not match")

    if feature_sums.shape[1] < 1:
        raise ValueError("At least one feature is required")

    for array in (class_counts, feature_sums, feature_squared_sums):
        if not np.isfinite(array).all():
            raise ValueError("Statistics contain non-finite values")

    return np.concatenate([
        class_counts.ravel(),
        feature_sums.ravel(),
        feature_squared_sums.ravel(),
    ])


def unpack_statistics(
    noisy_vector: np.ndarray,
    num_classes: int,
    num_features: int,
) -> Dict[str, np.ndarray]:
    """Reconstruct sufficient statistics from a joint vector."""

    if (
        isinstance(num_classes, bool)
        or not isinstance(num_classes, (int, np.integer))
        or num_classes < 1
    ):
        raise ValueError("num_classes must be a positive integer")

    if (
        isinstance(num_features, bool)
        or not isinstance(num_features, (int, np.integer))
        or num_features < 1
    ):
        raise ValueError("num_features must be a positive integer")

    noisy_vector = np.asarray(noisy_vector, dtype=np.float64)

    expected_size = num_classes + 2 * num_classes * num_features

    if noisy_vector.ndim != 1 or noisy_vector.size != expected_size:
        raise ValueError(
            f"Expected a 1D vector of {expected_size} values, "
            f"got shape {noisy_vector.shape}"
        )

    if not np.isfinite(noisy_vector).all():
        raise ValueError("Noisy vector contains non-finite values")

    offset = 0

    noisy_counts = noisy_vector[offset:offset + num_classes]
    offset += num_classes

    noisy_sums = noisy_vector[
        offset:offset + num_classes * num_features
    ].reshape(num_classes, num_features)

    offset += num_classes * num_features

    noisy_squared_sums = noisy_vector[
        offset:offset + num_classes * num_features
    ].reshape(num_classes, num_features)

    return {
        "class_counts": noisy_counts,
        "feature_sums": noisy_sums,
        "feature_squared_sums": noisy_squared_sums,
    }


def privatize_statistics(
    class_counts: np.ndarray,
    feature_sums: np.ndarray,
    feature_squared_sums: np.ndarray,
    params: PrivacyParameters,
) -> Dict[str, np.ndarray]:
    """
    Apply one analytic Gaussian mechanism to the joint statistics.

    Guarantee scope:
    One release, record-level add/remove adjacency, assuming each
    record's features are bounded in [0, 1].

    This function does not implement composition across rounds.
    """

    params.validate()

    packed = pack_statistics(
        class_counts,
        feature_sums,
        feature_squared_sums,
    )

    class_counts = np.asarray(class_counts, dtype=np.float64)
    feature_sums = np.asarray(feature_sums, dtype=np.float64)
    feature_squared_sums = np.asarray(
        feature_squared_sums, dtype=np.float64
    )

    # Verify the input is consistent with bounded [0, 1] features.
    tolerance = 1e-9

    if np.any(class_counts < 0):
        raise ValueError("Class counts cannot be negative")

    if np.any(feature_sums < -tolerance):
        raise ValueError("Feature sums cannot be negative")

    if np.any(feature_squared_sums < -tolerance):
        raise ValueError("Squared feature sums cannot be negative")

    if np.any(feature_sums > class_counts[:, None] + tolerance):
        raise ValueError("Feature sums exceed class counts")

    if np.any(feature_squared_sums > feature_sums + tolerance):
        raise ValueError(
            "Squared feature sums exceed feature sums for [0, 1] features"
        )

    sensitivity_config = StatisticsSensitivity(
        num_classes=class_counts.size,
        num_features=feature_sums.shape[1],
    )

    mechanism = GaussianMechanism(
        params=params,
        sensitivity=sensitivity_config.l2_sensitivity,
    )

    noisy_packed = mechanism.add_noise(packed)

    result = unpack_statistics(
        noisy_packed,
        num_classes=class_counts.size,
        num_features=feature_sums.shape[1],
    )

    result["sigma"] = np.asarray(mechanism.sigma)
    result["epsilon"] = np.asarray(float(params.epsilon))
    result["delta"] = np.asarray(float(params.delta))

    return result
