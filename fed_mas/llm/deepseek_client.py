"""HTTP client for the DeepSeek API used as the global teacher."""
from __future__ import annotations

import os
from typing import Dict, Sequence

import httpx

from .base import ChatMessage, ChatModel


class DeepSeekChat(ChatModel):
    """Thin wrapper over the DeepSeek chat completion endpoint."""

    def __init__(
        self,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com/v1",
        api_key_env: str = "DEEPSEEK_API_KEY",
        extra_headers: Dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.extra_headers = extra_headers or {}

    def _headers(self) -> Dict[str, str]:
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"Environment variable {self.api_key_env} is required for DeepSeekChat")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        headers.update(self.extra_headers)
        return headers

    def generate(self, messages: Sequence[ChatMessage], **kwargs: object) -> str:
        payload = {
            "model": self.model,
            "messages": [message.__dict__ for message in messages],
        }
        if kwargs:
            payload.update(kwargs)
        response = httpx.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        if data.get("choices"):
            return data["choices"][0].get("message", {}).get("content", "")
        return ""
