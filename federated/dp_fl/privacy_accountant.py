"""Conservative privacy accounting for repeated client releases."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PrivacyRelease:
    client_id: str
    release_id: str
    epsilon: float
    delta: float


class SequentialPrivacyAccountant:

    def __init__(self, disjoint_clients=False):
        self.disjoint_clients = bool(disjoint_clients)
        self._releases = {}

    def record_release(self, client_id, release_id, epsilon, delta):
        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("Invalid client ID")

        if not isinstance(release_id, str) or not release_id.strip():
            raise ValueError("Invalid release ID")

        try:
            epsilon = float(epsilon)
            delta = float(delta)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid privacy parameters") from exc

        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Epsilon must be finite and positive")

        if not isfinite(delta) or not 0 < delta < 1:
            raise ValueError("Delta must be between 0 and 1")

        key = (client_id, release_id)

        if key in self._releases:
            raise ValueError("Duplicate privacy release")

        self._releases[key] = PrivacyRelease(
            client_id, release_id, epsilon, delta
        )

        return self.summary()

    def summary(self):
        per_client = {}

        for release in self._releases.values():
            totals = per_client.setdefault(
                release.client_id,
                {"epsilon": 0.0, "delta": 0.0, "releases": 0},
            )
            totals["epsilon"] += release.epsilon
            totals["delta"] += release.delta
            totals["releases"] += 1

        if self.disjoint_clients:
            global_epsilon = max(
                (v["epsilon"] for v in per_client.values()),
                default=0.0,
            )
            global_delta = max(
                (v["delta"] for v in per_client.values()),
                default=0.0,
            )
            scope = "parallel_composition_assuming_disjoint_clients"
        else:
            global_epsilon = sum(
                v["epsilon"] for v in per_client.values()
            )
            global_delta = sum(
                v["delta"] for v in per_client.values()
            )
            scope = "conservative_sequential_composition"

        return {
            "per_client": per_client,
            "global_epsilon_bound": global_epsilon,
            "global_delta_bound": global_delta,
            "accounting_scope": scope,
            "composition": "basic",
            "release_count": len(self._releases),
        }
