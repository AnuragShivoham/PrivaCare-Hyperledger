
"""
MediBELL Federated Gaussian Naive Bayes Client.

Patient records remain local.
Only DP-protected sufficient statistics are returned.
"""

from dataclasses import dataclass
import hashlib
import json
import numpy as np
import pandas as pd

try:
    from .config import GNBConfig, DPConfig
    from .preprocessing import preprocess_features
    from .privacy import PrivacyParameters, privatize_statistics
except ImportError:
    from config import GNBConfig, DPConfig
    from preprocessing import preprocess_features
    from privacy import PrivacyParameters, privatize_statistics


@dataclass
class ClientContribution:
    client_id: str
    round_id: int
    class_counts: np.ndarray
    feature_sums: np.ndarray
    feature_squared_sums: np.ndarray
    epsilon: float
    delta: float
    noise_sigma: float

    def validate(self, num_classes: int, num_features: int):
        if self.class_counts.shape != (num_classes,):
            raise ValueError("Invalid class_counts shape")

        expected_shape = (num_classes, num_features)

        if self.feature_sums.shape != expected_shape:
            raise ValueError("Invalid feature_sums shape")

        if self.feature_squared_sums.shape != expected_shape:
            raise ValueError("Invalid feature_squared_sums shape")

        for arr in (
            self.class_counts,
            self.feature_sums,
            self.feature_squared_sums,
        ):
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite values in contribution")

        if self.epsilon <= 0:
            raise ValueError("Invalid epsilon")

        if not 0 < self.delta < 1:
            raise ValueError("Invalid delta")


    def canonical_json(self) -> str:
        """Return deterministic JSON for this DP-protected contribution."""
        payload = {
            "client_id": self.client_id,
            "round_id": int(self.round_id),
            "class_counts": np.asarray(self.class_counts).tolist(),
            "feature_sums": np.asarray(self.feature_sums).tolist(),
            "feature_squared_sums": np.asarray(
                self.feature_squared_sums
            ).tolist(),
            "epsilon": float(self.epsilon),
            "delta": float(self.delta),
            "noise_sigma": float(self.noise_sigma),
        }

        try:
            return json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Contribution contains non-JSON or non-finite values"
            ) from exc

    def sha256(self) -> str:
        """Return SHA-256 commitment of the canonical contribution JSON."""
        canonical_bytes = self.canonical_json().encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()


class FederatedGNBClient:

    def __init__(
        self,
        client_id: str,
        model_config: GNBConfig,
        dp_config: DPConfig,
        round_id: int = 1,
    ):
        if not client_id:
            raise ValueError("client_id cannot be empty")

        if round_id < 1:
            raise ValueError("round_id must be >= 1")

        model_config.validate()
        dp_config.validate()

        self.client_id = client_id
        self.model_config = model_config
        self.dp_config = dp_config
        self.round_id = round_id

        self.classes = list(model_config.class_labels)
        self.num_classes = len(self.classes)
        self.num_features = len(model_config.feature_names)

        self.class_to_index = {
            label: idx for idx, label in enumerate(self.classes)
        }

    def compute_local_statistics(
        self,
        df: pd.DataFrame,
        target_column: str,
    ):
        """Compute raw local statistics. Never transmit these directly."""

        if target_column not in df.columns:
            raise ValueError(f"Missing target column: {target_column}")

        X = preprocess_features(df, self.model_config)
        y = df[target_column].to_numpy()

        if len(X) != len(y):
            raise ValueError("X and y sample count mismatch")

        if pd.isna(y).any():
            raise ValueError("Target contains missing values")

        unknown = set(y.tolist()) - set(self.classes)

        if unknown:
            raise ValueError(f"Unknown class labels: {unknown}")

        counts = np.zeros(self.num_classes, dtype=np.float64)

        sums = np.zeros(
            (self.num_classes, self.num_features),
            dtype=np.float64,
        )

        squared_sums = np.zeros_like(sums)

        for label, class_index in self.class_to_index.items():
            mask = y == label
            X_class = X[mask]

            counts[class_index] = len(X_class)

            if len(X_class):
                sums[class_index] = np.sum(X_class, axis=0)
                squared_sums[class_index] = np.sum(
                    np.square(X_class), axis=0
                )

        return counts, sums, squared_sums

    def create_private_contribution(
        self,
        df: pd.DataFrame,
        target_column: str,
    ) -> ClientContribution:
        """Create a DP-protected contribution."""

        counts, sums, squared_sums = self.compute_local_statistics(
            df, target_column
        )

        privacy_params = PrivacyParameters(
            epsilon=self.dp_config.epsilon,
            delta=self.dp_config.delta,
        )

        protected = privatize_statistics(
            class_counts=counts,
            feature_sums=sums,
            feature_squared_sums=squared_sums,
            params=privacy_params,
        )

        contribution = ClientContribution(
            client_id=self.client_id,
            round_id=self.round_id,
            class_counts=protected["class_counts"],
            feature_sums=protected["feature_sums"],
            feature_squared_sums=protected["feature_squared_sums"],
            epsilon=float(protected["epsilon"]),
            delta=float(protected["delta"]),
            noise_sigma=float(protected["sigma"]),
        )

        contribution.validate(
            num_classes=self.num_classes,
            num_features=self.num_features,
        )

        return contribution
