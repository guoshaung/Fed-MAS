"""Federated client implementation for the Fed-MAS demo."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from ..utils import l2_norm, zeros
from .model import LogisticModel


@dataclass
class ClientUpdate:
    delta_w: List[float]
    delta_b: float
    num_samples: int


class FederatedClient:
    """Performs local updates on behalf of a learner."""

    def __init__(
        self,
        student_id: str,
        model: LogisticModel,
        features: List[List[float]],
        labels: List[int],
        learning_rate: float = 0.1,
        local_epochs: int = 1,
        clipping_norm: float | None = None,
    ) -> None:
        self.student_id = student_id
        self.model = model
        self.features = features
        self.labels = labels
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.clipping_norm = clipping_norm

    def _compute_gradient(self, weights: Sequence[float], bias: float) -> Tuple[List[float], float]:
        grad_w = zeros(len(weights))
        grad_b = 0.0
        for row, label in zip(self.features, self.labels):
            logits = sum(w * x for w, x in zip(weights, row)) + bias
            prob = 1 / (1 + math.exp(-logits))
            error = prob - label
            for idx, value in enumerate(row):
                grad_w[idx] += value * error
            grad_b += error
        grad_w = [g / len(self.features) for g in grad_w]
        grad_b /= len(self.features)
        return grad_w, grad_b

    def _clip(self, grad_w: List[float], grad_b: float) -> Tuple[List[float], float]:
        if self.clipping_norm is None:
            return grad_w, grad_b
        norm = l2_norm(grad_w, grad_b)
        if norm <= self.clipping_norm:
            return grad_w, grad_b
        scale = self.clipping_norm / (norm + 1e-8)
        return [g * scale for g in grad_w], grad_b * scale

    def compute_update(self) -> ClientUpdate:
        weights, bias = self.model.parameters()
        for _ in range(self.local_epochs):
            grad_w, grad_b = self._compute_gradient(weights, bias)
            grad_w, grad_b = self._clip(grad_w, grad_b)
            weights = [w - self.learning_rate * g for w, g in zip(weights, grad_w)]
            bias -= self.learning_rate * grad_b
        delta_w = [w - m for w, m in zip(weights, self.model.weights)]
        delta_b = bias - self.model.bias
        return ClientUpdate(delta_w=delta_w, delta_b=delta_b, num_samples=len(self.features))

    def apply_update(self, update: ClientUpdate) -> None:
        self.model.apply_update(update.delta_w, update.delta_b)
