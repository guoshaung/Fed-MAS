"""Utility math helpers without external dependencies."""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple


def zeros(dimension: int) -> List[float]:
    return [0.0 for _ in range(dimension)]


def vector_add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def vector_sub(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]


def scalar_multiply(scalar: float, vector: Sequence[float]) -> List[float]:
    return [scalar * x for x in vector]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def l2_norm(vector: Sequence[float], bias: float | None = None) -> float:
    total = sum(x * x for x in vector)
    if bias is not None:
        total += bias * bias
    return math.sqrt(total)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def transpose(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*matrix)]


def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> List[float]:
    return [dot(row, vector) for row in matrix]


def stack_rows(matrices: Sequence[Sequence[Sequence[float]]]) -> List[List[float]]:
    result: List[List[float]] = []
    for matrix in matrices:
        result.extend(matrix)
    return result


def concat_vectors(vectors: Sequence[Sequence[int]]) -> List[int]:
    result: List[int] = []
    for vec in vectors:
        result.extend(vec)
    return result
