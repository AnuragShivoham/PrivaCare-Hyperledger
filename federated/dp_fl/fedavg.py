"""Generic sample-weighted FedAvg aggregation engine."""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ClientUpdate:
    client_id: str
    num_examples: int
    parameters: Mapping[str, np.ndarray]


class FedAvgAggregator:

    @staticmethod
    def _validate_update(update: ClientUpdate):
        if not update.client_id:
            raise ValueError("client_id cannot be empty")

        if not isinstance(update.num_examples, int) or isinstance(
            update.num_examples, bool
        ) or update.num_examples <= 0:
            raise ValueError("num_examples must be a positive integer")

        if not update.parameters:
            raise ValueError("Client parameters cannot be empty")

        validated = {}

        for name, value in update.parameters.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Parameter names must be non-empty strings")

            array = np.asarray(value)

            if array.dtype.kind not in "iuf":
                raise ValueError(f"Parameter {name} must be numeric")

            if not np.all(np.isfinite(array)):
                raise ValueError(f"Parameter {name} contains NaN or Inf")

            validated[name] = array.astype(np.float64, copy=True)

        return validated

    def aggregate(
        self, updates: Sequence[ClientUpdate]
    ) -> dict:
        """Aggregate client parameters weighted by local sample counts."""

        if not updates:
            raise ValueError("At least one client update is required")

        client_ids = [update.client_id for update in updates]

        if len(client_ids) != len(set(client_ids)):
            raise ValueError("Duplicate client updates are not allowed")

        validated = [
            self._validate_update(update) for update in updates
        ]

        reference_keys = set(validated[0])

        for index, parameters in enumerate(validated[1:], start=1):
            if set(parameters) != reference_keys:
                raise ValueError(
                    f"Parameter keys mismatch for client "
                    f"{updates[index].client_id}"
                )

            for name in reference_keys:
                if parameters[name].shape != validated[0][name].shape:
                    raise ValueError(
                        f"Shape mismatch for parameter {name} "
                        f"from client {updates[index].client_id}"
                    )

        total_examples = sum(u.num_examples for u in updates)
        result = {}

        for name in sorted(reference_keys):
            weighted_sum = np.zeros_like(
                validated[0][name], dtype=np.float64
            )

            for update, parameters in zip(updates, validated):
                weight = update.num_examples / total_examples
                weighted_sum += weight * parameters[name]

            result[name] = weighted_sum

        return result


class FedAvgServer:

    def __init__(self, initial_parameters=None):
        self.global_parameters = None
        self.round_number = 0
        self.aggregator = FedAvgAggregator()

        if initial_parameters is not None:
            self.initialize(initial_parameters)

    def initialize(self, parameters: Mapping[str, np.ndarray]):
        if self.round_number:
            raise RuntimeError("Cannot reinitialize after training starts")

        update = ClientUpdate(
            client_id="initialization",
            num_examples=1,
            parameters=parameters,
        )
        self.global_parameters = self.aggregator._validate_update(update)

    def aggregate_round(
        self, updates: Sequence[ClientUpdate]
    ) -> dict:
        if self.global_parameters is None:
            raise RuntimeError("Server must be initialized first")

        # Validate and aggregate before changing server state.
        candidate = self.aggregator.aggregate(updates)

        if set(candidate) != set(self.global_parameters):
            raise ValueError("Global model parameter keys mismatch")

        for name in candidate:
            if candidate[name].shape != self.global_parameters[name].shape:
                raise ValueError(
                    f"Global model shape mismatch for {name}"
                )

        self.global_parameters = candidate
        self.round_number += 1

        return {
            name: value.copy()
            for name, value in self.global_parameters.items()
        }
