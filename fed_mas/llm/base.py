"""Abstractions for chat model clients used in the Fed-MAS framework."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass
class ChatMessage:
    role: str
    content: str


class ChatModel(Protocol):
    """Protocol describing a chat completion interface."""

    def generate(self, messages: Sequence[ChatMessage], **kwargs: object) -> str:
        ...
