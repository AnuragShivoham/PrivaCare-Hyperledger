"""Four-hospital federated round coordinator."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .fedavg import ClientUpdate, FedAvgServer


@dataclass(frozen=True)
class RoundResult:
    round_number: int
    participating_clients: tuple
    total_examples: int
    global_parameters: dict


class FederatedServer:

    def __init__(self, initial_parameters, expected_clients):
        clients = tuple(expected_clients)

        if not clients or len(clients) != len(set(clients)):
            raise ValueError("Expected clients must be non-empty and unique")

        if any(not isinstance(c, str) or not c for c in clients):
            raise ValueError("Invalid expected client ID")

        self.expected_clients = frozenset(clients)
        self.engine = FedAvgServer(initial_parameters)

    @property
    def round_number(self):
        return self.engine.round_number

    @property
    def global_parameters(self):
        if self.engine.global_parameters is None:
            return None
        return {
            name: value.copy()
            for name, value in self.engine.global_parameters.items()
        }

    def run_round(self, updates: Sequence[ClientUpdate]) -> RoundResult:
        if not updates:
            raise ValueError("No client updates received")

        received = [u.client_id for u in updates]

        if len(received) != len(set(received)):
            raise ValueError("Duplicate hospital update")

        if set(received) != self.expected_clients:
            missing = self.expected_clients - set(received)
            unexpected = set(received) - self.expected_clients
            raise ValueError(
                f"Client participation mismatch: missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )

        parameters = self.engine.aggregate_round(updates)

        return RoundResult(
            round_number=self.round_number,
            participating_clients=tuple(sorted(received)),
            total_examples=sum(u.num_examples for u in updates),
            global_parameters=parameters,
        )
