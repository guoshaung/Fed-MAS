"""Shared agent utilities for Fed-MAS."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from ..config import StudentProfile
from ..llm.base import ChatMessage, ChatModel


@dataclass
class DialogueTurn:
    role: str
    content: str


@dataclass
class ConversationLog:
    student: StudentProfile
    turns: List[DialogueTurn] = field(default_factory=list)

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append(DialogueTurn(role=role, content=content))

    def to_messages(self) -> Sequence[ChatMessage]:
        return [ChatMessage(role=turn.role, content=turn.content) for turn in self.turns]


class ConversationalAgent:
    """Wraps an LLM client to support simple dialogues."""

    def __init__(self, profile: StudentProfile, model: ChatModel) -> None:
        self.profile = profile
        self.model = model
        self.log = ConversationLog(student=profile)

    def send(self, prompt: str, system_prompt: str | None = None, **kwargs: Dict[str, object]) -> str:
        if system_prompt:
            self.log.add_turn("system", system_prompt)
        self.log.add_turn("user", prompt)
        response = self.model.generate(self.log.to_messages(), **kwargs)
        self.log.add_turn("assistant", response)
        return response

    def history(self) -> Sequence[ChatMessage]:
        return self.log.to_messages()
