"""Performance evaluation utilities based on pure Python math."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence

from ..federated.model import LogisticModel


@dataclass
class PerformanceReport:
    accuracy: float
    loss: float


def logistic_loss(model: LogisticModel, features: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    logits = model.predict_proba(features)
    loss = 0.0
    for prob, label in zip(logits, labels):
        prob = min(max(prob, 1e-7), 1 - 1e-7)
        if label == 1:
            loss -= math.log(prob)
        else:
            loss -= math.log(1 - prob)
    return loss / len(labels)


def accuracy(model: LogisticModel, features: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    predictions = model.predict(features)
    correct = sum(int(pred == label) for pred, label in zip(predictions, labels))
    return correct / len(labels)


def evaluate_models(models: Dict[str, LogisticModel], features: Sequence[Sequence[float]], labels: Sequence[int]) -> Dict[str, PerformanceReport]:
    reports: Dict[str, PerformanceReport] = {}
    for name, model in models.items():
        reports[name] = PerformanceReport(
            accuracy=accuracy(model, features, labels),
            loss=logistic_loss(model, features, labels),
        )
    return reports
