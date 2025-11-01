"""Lightweight logistic model used for the privacy-preserving simulations."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from ..utils import dot, sigmoid, vector_add


@dataclass
class LogisticModel:
    """Simple logistic regression implemented with numpy."""

    weights: List[float]
    bias: float = 0.0

    @classmethod
    def initialize(cls, dimension: int, seed: int | None = None) -> "LogisticModel":
        rng = random.Random(seed)
        weights = [rng.gauss(0, 0.1) for _ in range(dimension)]
        bias = rng.gauss(0, 0.1)
        return cls(weights=weights, bias=float(bias))

    def predict_proba(self, features: Sequence[Sequence[float]]) -> List[float]:
        probabilities: List[float] = []
        for row in features:
            logits = dot(row, self.weights) + self.bias
            probabilities.append(sigmoid(logits))
        return probabilities

    def predict(self, features: Sequence[Sequence[float]]) -> List[int]:
        return [1 if prob > 0.5 else 0 for prob in self.predict_proba(features)]

    def parameters(self) -> Tuple[List[float], float]:
        return list(self.weights), float(self.bias)

    def load_parameters(self, weights: Sequence[float], bias: float) -> None:
        self.weights = list(weights)
        self.bias = float(bias)

    def apply_update(self, delta_w: Sequence[float], delta_b: float) -> None:
        self.weights = vector_add(self.weights, delta_w)
        self.bias += delta_b

    def clone(self) -> "LogisticModel":
        return LogisticModel(weights=list(self.weights), bias=self.bias)
