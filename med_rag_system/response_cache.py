"""
Постоянный кэш ответов в cache.json (точное совпадение текста вопроса).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ResponseCache:
    """Кэш пар «вопрос → ответ и источник» с немедленной записью на диск."""

    def __init__(self, path: str | Path = "cache.json") -> None:
        self.path = Path(path)
        self._root: Dict[str, Any] = {"version": 1, "entries": {}}

    def load(self) -> int:
        """Загрузить cache.json с диска. Возвращает число записей."""
        if not self.path.is_file():
            self._root = {"version": 1, "entries": {}}
            return 0
        try:
            with self.path.open(encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("ожидался объект JSON")
            entries = data.get("entries")
            if not isinstance(entries, dict):
                entries = {}
            self._root = {"version": int(data.get("version", 1)), "entries": entries}
        except (json.JSONDecodeError, OSError, ValueError) as e:
            logger.warning("Не удалось прочитать %s: %s — создан новый кэш", self.path, e)
            self._root = {"version": 1, "entries": {}}
            self._persist()
            return 0
        return len(self._root["entries"])

    def get(self, question: str) -> Optional[Dict[str, str]]:
        """Возвращает {"answer", "source"} или None."""
        entry = self._root["entries"].get(question)
        if not isinstance(entry, dict):
            return None
        answer = entry.get("answer")
        source = entry.get("source")
        if answer is None or source is None:
            return None
        return {"answer": str(answer), "source": str(source)}

    def set(self, question: str, answer: str, source: str) -> None:
        """Сохранить ответ и сразу записать cache.json."""
        self._root["entries"][question] = {"answer": answer, "source": source}
        self._persist()

    def count(self) -> int:
        return len(self._root["entries"])

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self._root, f, ensure_ascii=False, indent=2)

