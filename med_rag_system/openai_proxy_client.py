"""
Клиент OpenAI-совместимого API (ProxyAPI и аналоги): чат и эмбеддинги.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

DEFAULT_BASE_URL = "https://openai.api.proxyapi.ru/v1"


class OpenAIProxyClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        chat_model: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY не установлен")
        raw_base = (base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        self.base_url = raw_base if raw_base.endswith("/v1") else f"{raw_base}/v1"
        self.chat_model = chat_model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.embedding_model = embedding_model or os.getenv(
            "OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-small",
        )
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> str:
        name = model or self.chat_model
        r = self._client.chat.completions.create(
            model=name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = r.choices[0].message.content
        if content is None:
            return ""
        return content.strip()

    def get_embeddings(self, texts: List[str], model: Optional[str] = None) -> List[List[float]]:
        name = model or self.embedding_model
        r = self._client.embeddings.create(model=name, input=texts)
        return [item.embedding for item in r.data]

    def verify_reachable(self) -> None:
        """Проверка доступности API при старте (список моделей)."""
        try:
            self._client.models.list()
        except Exception as e:
            raise RuntimeError(f"OpenAI-compatible API недоступен: {e}") from e
