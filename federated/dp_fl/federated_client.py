"""Framework-independent local federated training client."""

from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .fedavg import ClientUpdate


class FederatedClient:

    def __init__(
        self,
        client_id: str,
        target_column: str,
        feature_transform: Callable,
        local_train_fn: Callable,
    ):
        if not client_id or not target_column:
            raise ValueError("Client ID and target column are required")

        self.client_id = client_id
        self.target_column = target_column
        self.feature_transform = feature_transform
        self.local_train_fn = local_train_fn

    def fit(
        self,
        local_data: pd.DataFrame,
        global_parameters: Mapping[str, np.ndarray],
    ) -> ClientUpdate:

        if not isinstance(local_data, pd.DataFrame) or local_data.empty:
            raise ValueError("Local dataset must be a non-empty DataFrame")

        if self.target_column not in local_data.columns:
            raise ValueError(
                f"Missing target column: {self.target_column}"
            )

        if local_data[self.target_column].isnull().any():
            raise ValueError("Target column contains missing values")

        X = np.asarray(
            self.feature_transform(local_data), dtype=np.float64
        )
        y = local_data[self.target_column].to_numpy(copy=True)

        if X.ndim != 2 or X.shape[0] != len(local_data):
            raise ValueError("Invalid transformed feature dimensions")

        if X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("Features must be non-empty and finite")

        if not np.issubdtype(y.dtype, np.number):
            raise ValueError("Target values must be numeric")

        if not np.isfinite(y).all():
            raise ValueError("Target values must be finite")

        initial_parameters = {
            name: np.asarray(value).copy()
            for name, value in global_parameters.items()
        }

        trained_parameters = self.local_train_fn(
            X.copy(), y.copy(), initial_parameters
        )

        if not isinstance(trained_parameters, Mapping):
            raise ValueError("Training function must return a parameter mapping")

        parameters = {}

        for name, value in trained_parameters.items():
            array = np.asarray(value)

            if array.dtype.kind not in "iuf":
                raise ValueError(f"Invalid parameter type: {name}")

            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite trained parameter: {name}")

            parameters[name] = array.copy()

        return ClientUpdate(
            client_id=self.client_id,
            num_examples=len(local_data),
            parameters=parameters,
        )
