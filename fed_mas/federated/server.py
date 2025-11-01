"""Federated aggregation server for Fed-MAS."""
from __future__ import annotations

from typing import Iterable, List

from .client import ClientUpdate
from .model import LogisticModel


class FederatedServer:
    """Aggregates model updates from multiple clients."""

    def __init__(self, model: LogisticModel) -> None:
        self.model = model

    def aggregate(self, updates: Iterable[ClientUpdate]) -> None:
        deltas_w: List[List[float]] = []
        deltas_b: List[float] = []
        weights: List[int] = []
        for update in updates:
            deltas_w.append(update.delta_w)
            deltas_b.append(update.delta_b)
            weights.append(update.num_samples)
        if not deltas_w:
            return
        total_samples = sum(weights)
        avg_delta_w = [0.0 for _ in deltas_w[0]]
        avg_delta_b = 0.0
        for delta_w, delta_b, n in zip(deltas_w, deltas_b, weights):
            weight = n / total_samples
            for idx, value in enumerate(delta_w):
                avg_delta_w[idx] += value * weight
            avg_delta_b += delta_b * weight
        self.model.apply_update(avg_delta_w, avg_delta_b)

    def broadcast(self) -> LogisticModel:
        return self.model.clone()
