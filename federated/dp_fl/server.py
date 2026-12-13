
"""
MediBELL Federated GNB Server.

The server receives only DP-protected sufficient statistics.
It aggregates client contributions and constructs a global GNB.
"""

from dataclasses import dataclass
from typing import List

import numpy as np

try:
    from .config import GNBConfig
    from .client import ClientContribution
except ImportError:
    from config import GNBConfig
    from client import ClientContribution


@dataclass
class GlobalGNBModel:
    classes: np.ndarray
    class_counts: np.ndarray
    class_priors: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    feature_names: list

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.shape[1] != self.means.shape[1]:
            raise ValueError("Input feature dimension mismatch")

        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN or infinity")

        n_samples = X.shape[0]
        n_classes = len(self.classes)

        log_probs = np.zeros((n_samples, n_classes), dtype=np.float64)

        for class_idx in range(n_classes):
            variance = self.variances[class_idx]
            mean = self.means[class_idx]

            log_prior = np.log(
                max(self.class_priors[class_idx], 1e-15)
            )

            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * variance)
                + ((X - mean) ** 2 / variance),
                axis=1,
            )

            log_probs[:, class_idx] = log_prior + log_likelihood

        # Normalize using log-sum-exp
        max_log = np.max(log_probs, axis=1, keepdims=True)

        log_normalizer = max_log + np.log(
            np.sum(np.exp(log_probs - max_log), axis=1, keepdims=True)
        )

        return log_probs - log_normalizer

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return self.classes[np.argmax(probabilities, axis=1)]


class FederatedGNBServer:
    """Aggregator and global GNB model builder."""

    def __init__(self, model_config: GNBConfig):
        model_config.validate()

        self.model_config = model_config
        self.classes = np.asarray(model_config.class_labels)
        self.num_classes = len(self.classes)
        self.num_features = len(model_config.feature_names)

    def aggregate(
        self,
        contributions: List[ClientContribution],
    ) -> GlobalGNBModel:
        if not contributions:
            raise ValueError("No client contributions supplied")

        # Ensure contributions belong to one federated round
        rounds = {c.round_id for c in contributions}

        if len(rounds) != 1:
            raise ValueError("Contributions contain mixed rounds")

        client_ids = [c.client_id for c in contributions]

        if len(client_ids) != len(set(client_ids)):
            raise ValueError("Duplicate client contribution detected")

        # Validate every contribution
        for contribution in contributions:
            contribution.validate(
                num_classes=self.num_classes,
                num_features=self.num_features,
            )

        # Aggregate only DP-protected statistics
        total_counts = np.sum(
            [c.class_counts for c in contributions],
            axis=0,
        )

        total_sums = np.sum(
            [c.feature_sums for c in contributions],
            axis=0,
        )

        total_squared_sums = np.sum(
            [c.feature_squared_sums for c in contributions],
            axis=0,
        )

        # Gaussian noise can produce negative class counts.
        # Clamping is post-processing of DP outputs.
        safe_counts = np.maximum(total_counts, 0.0)

        if safe_counts.sum() <= 0:
            raise ValueError(
                "All aggregated class counts are non-positive. "
                "Cannot construct a model from this round."
            )

        # Avoid divide-by-zero for classes whose noisy count is zero.
        safe_denominators = np.maximum(safe_counts, 1e-12)

        means = total_sums / safe_denominators[:, np.newaxis]

        variances = (
            total_squared_sums / safe_denominators[:, np.newaxis]
            - np.square(means)
        )

        # Numerical post-processing
        variance_floor = self.model_config.variance_floor
        variances = np.maximum(variances, variance_floor)

        # Classes with effectively zero noisy count receive
        # a conservative fallback to avoid unstable parameters.
        zero_count_mask = safe_counts <= 1e-12

        if np.any(zero_count_mask):
            means[zero_count_mask] = 0.5
            variances[zero_count_mask] = np.maximum(
                0.25, variance_floor
            )

        class_priors = safe_counts / safe_counts.sum()

        return GlobalGNBModel(
            classes=self.classes.copy(),
            class_counts=safe_counts.copy(),
            class_priors=class_priors,
            means=means,
            variances=variances,
            feature_names=list(self.model_config.feature_names),
        )
