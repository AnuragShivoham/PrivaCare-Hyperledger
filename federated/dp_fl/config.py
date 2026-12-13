
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class DPConfig:
    epsilon: float = 1.0
    delta: float = 1e-5
    random_seed: int = 42

    def validate(self):
        if self.epsilon <= 0:
            raise ValueError("epsilon must be > 0")

        if not 0 < self.delta < 1:
            raise ValueError("delta must be between 0 and 1")


@dataclass
class FederatedConfig:
    num_clients: int = 4
    random_seed: int = 42
    partition_type: str = "iid"

    def validate(self):
        if self.num_clients < 2:
            raise ValueError("num_clients must be >= 2")

        if self.partition_type not in ("iid", "non_iid"):
            raise ValueError("partition_type must be iid or non_iid")


@dataclass
class GNBConfig:
    feature_names: List[str] = field(default_factory=lambda: [
        "glucose_level",
        "stress_level",
        "heart_rate",
        "blood_pressure_systolic",
        "gender_female",
        "gender_male",
    ])

    feature_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "glucose_level": (30.0, 300.0),
            "stress_level": (0.0, 1.0),
            "heart_rate": (30.0, 220.0),
            "blood_pressure_systolic": (60.0, 250.0),
            "gender_female": (0.0, 1.0),
            "gender_male": (0.0, 1.0),
        }
    )

    class_labels: List[int] = field(
        default_factory=lambda: [0, 1, 2, 3]
    )

    variance_floor: float = 1e-6

    def validate(self):
        if not self.feature_names:
            raise ValueError("Feature list cannot be empty")

        if len(self.feature_names) != len(set(self.feature_names)):
            raise ValueError("Feature names must be unique")

        if set(self.feature_names) != set(self.feature_bounds):
            raise ValueError(
                "feature_names and feature_bounds must contain identical keys"
            )

        if not self.class_labels:
            raise ValueError("Class labels cannot be empty")

        if len(self.class_labels) != len(set(self.class_labels)):
            raise ValueError("Class labels must be unique")

        for name, (lower, upper) in self.feature_bounds.items():
            if lower >= upper:
                raise ValueError(f"Invalid bounds for {name}")

        if self.variance_floor <= 0:
            raise ValueError("variance_floor must be positive")


@dataclass
class MediBELLGNBConfig:
    dp: DPConfig = field(default_factory=DPConfig)
    federation: FederatedConfig = field(default_factory=FederatedConfig)
    model: GNBConfig = field(default_factory=GNBConfig)

    def validate(self):
        self.dp.validate()
        self.federation.validate()
        self.model.validate()


if __name__ == "__main__":
    config = MediBELLGNBConfig()
    config.validate()

    print("MediBELL GNB configuration validated.")
    print("Features:", config.model.feature_names)
    print("Classes:", config.model.class_labels)
    print("Clients:", config.federation.num_clients)
