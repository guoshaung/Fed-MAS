"""Teacher and planner agents that operate on the global server."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..config import StudentProfile
from ..llm.base import ChatMessage, ChatModel


@dataclass
class TeacherAgent:
    """Orchestrates feedback generation using a remote LLM."""

    model: ChatModel
    system_prompt: str = (
        "你是一名负责全局教学质量的教师代理，需要结合联邦学习聚合的模型信息，"
        "为每个学生提供高层次的学习建议，并遵守隐私保护规范。"
    )

    def plan_feedback(self, profile: StudentProfile, summary: str) -> str:
        messages: Sequence[ChatMessage] = [
            ChatMessage(role="system", content=self.system_prompt),
            ChatMessage(
                role="user",
                content=(
                    f"学生ID: {profile.identifier}\n对话风格: {profile.conversation_style}\n"
                    f"学习表现摘要: {summary}\n请以中文给出下一阶段教学建议。"
                ),
            ),
        ]
        return self.model.generate(messages)
