
"""
MediBELL DP-FL Gaussian Naive Bayes Configuration

Central configuration for the first federated-learning baseline.
Clinical feature ranges must be replaced/validated against the selected dataset.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class DPConfig:
    # Privacy parameters (initial experimental values, not final guarantees)
    epsilon: float = 1.0
    delta: float = 1e-5

    # Noise multiplier will be calibrated by the privacy mechanism
    noise_multiplier: float = 1.0

    # One-shot federated aggregation for the first baseline
    federated_rounds: int = 1

    def validate(self) -> None:
        if self.epsilon <= 0:
            raise ValueError("epsilon must be greater than 0")

        if not (0 < self.delta < 1):
            raise ValueError("delta must be between 0 and 1")

        if self.noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be greater than 0")

        if self.federated_rounds < 1:
            raise ValueError("federated_rounds must be at least 1")


@dataclass
class FederatedConfig:
    num_clients: int = 4
    random_seed: int = 42
    partition_type: str = "iid"

    def validate(self) -> None:
        if self.num_clients < 2:
            raise ValueError("Federated learning requires at least 2 clients")

        if self.partition_type not in {"iid", "non_iid"}:
            raise ValueError("partition_type must be 'iid' or 'non_iid'")


@dataclass
class GNBConfig:
    # Set these after selecting the dataset.
    feature_names: List[str] = field(default_factory=list)

    # Mapping: feature -> (minimum, maximum)
    feature_bounds: Dict[str, tuple] = field(default_factory=dict)

    # Dataset-specific class labels
    class_labels: List[int] = field(default_factory=list)

    # Minimum variance to prevent numerical instability
    variance_floor: float = 1e-6

    def validate(self) -> None:
        if not self.feature_names:
            raise ValueError("feature_names must be configured for the dataset")

        if not self.class_labels:
            raise ValueError("class_labels must be configured for the dataset")

        if set(self.feature_names) != set(self.feature_bounds):
            raise ValueError(
                "Every feature must have exactly one configured clipping bound"
            )

        for feature, bounds in self.feature_bounds.items():
            if len(bounds) != 2:
                raise ValueError(f"Invalid bounds for feature: {feature}")

            lower, upper = bounds

            if lower >= upper:
                raise ValueError(f"Lower bound must be less than upper bound: {feature}")

        if self.variance_floor <= 0:
            raise ValueError("variance_floor must be greater than 0")


@dataclass
class MediBELLGNBConfig:
    dp: DPConfig = field(default_factory=DPConfig)
    federation: FederatedConfig = field(default_factory=FederatedConfig)
    model: GNBConfig = field(default_factory=GNBConfig)

    def validate(self) -> None:
        self.dp.validate()
        self.federation.validate()
        self.model.validate()
