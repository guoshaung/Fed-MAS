"""Configuration data structures for the Fed-MAS project."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List


@dataclass
class LLMConfig:
    """Configuration for a large language model endpoint."""

    provider: str
    model: str
    base_url: str | None = None
    headers: Dict[str, str] | None = None
    generation_kwargs: Dict[str, object] = field(default_factory=dict)


@dataclass
class FederatedConfig:
    """Configuration describing a federated learning experiment."""

    rounds: int = 5
    local_epochs: int = 1
    learning_rate: float = 0.1
    clipping_norm: float | None = None
    seed: int | None = 2025


@dataclass
class StudentProfile:
    """Basic metadata describing a learner node in the federation."""

    identifier: str
    conversation_style: str
    locale: str = "zh-CN"
    objectives: Iterable[str] = ()


@dataclass
class SimulationConfig:
    """Top-level configuration used by the demo pipelines."""

    students: List[StudentProfile]
    federated: FederatedConfig
    local_llm: LLMConfig
    teacher_llm: LLMConfig
