"""Conversation history management for multi-turn Campus AI sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConversationManager:
    """Stores chat messages per session with a bounded rolling window."""

    max_messages: int = 20
    messages: list[dict[str, Any]] = field(default_factory=list)

    def add_user(self, content: str) -> None:
        self._append("user", content)

    def add_assistant(self, content: str) -> None:
        self._append("assistant", content)

    def _append(self, role: str, content: str) -> None:
        text = (content or "").strip()
        if not text:
            return
        self.messages.append({"role": role, "content": text})
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages :]

    def build_messages(self, system_prompt: str, current_user_message: str | None = None) -> list[dict[str, Any]]:
        """Assemble system prompt + bounded history (+ optional pending user turn)."""
        assembled: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        assembled.extend(self.messages)
        if current_user_message is not None:
            assembled.append({"role": "user", "content": current_user_message.strip()})
        return assembled

    def clear(self) -> None:
        self.messages.clear()
