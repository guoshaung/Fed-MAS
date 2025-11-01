"""Client for interacting with a local Ollama instance."""
from __future__ import annotations

import json
from typing import Sequence

import httpx

from .base import ChatMessage, ChatModel


class OllamaChat(ChatModel):
    """Minimal chat wrapper for Ollama's HTTP API."""

    def __init__(self, model: str = "deepseek-r1:8b", base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, messages: Sequence[ChatMessage], **kwargs: object) -> str:
        payload = {
            "model": self.model,
            "messages": [message.__dict__ for message in messages],
        }
        if kwargs:
            payload.update(kwargs)
        response = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        if "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content", "")
        if "response" in data:
            return str(data["response"])
        return json.dumps(data)
