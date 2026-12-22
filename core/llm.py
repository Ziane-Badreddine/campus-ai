"""Swappable LLM provider layer (default: Groq).

Provides two entry points:
- ``generate(system, user) -> str``: matches Badr's ``rag/qa.py`` callable signature.
- ``client.chat(messages, tools=..., tool_choice=...) -> LLMResponse``: used by ``core/agent.py``
  for tool-calling orchestration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

import config


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = "{}"


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    """Minimal provider-agnostic interface for text generation and tool calling."""

    def generate(self, system: str, user: str) -> str:
        ...

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> LLMResponse:
        ...


def _parse_tool_arguments(raw: str | dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    raw_str = (raw or "{}").strip() or "{}"
    try:
        parsed = json.loads(raw_str)
        return (parsed if isinstance(parsed, dict) else {}), raw_str
    except json.JSONDecodeError:
        return {}, raw_str


class GroqLLMClient:
    """Groq API implementation with lazy client initialization."""

    provider_name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        self.api_key = api_key if api_key is not None else config.GROQ_API_KEY
        self.model = model or config.GROQ_MODEL
        self.temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        self.max_tokens = config.LLM_MAX_TOKENS if max_tokens is None else max_tokens
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "GROQ_API_KEY manquant : configurez votre clé API dans le fichier .env."
                )
            from groq import Groq

            self._client = Groq(api_key=self.api_key)
        return self._client

    def generate(self, system: str, user: str) -> str:
        response = self.chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        return response.content

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        completion = self.client.chat.completions.create(**kwargs)
        choice = completion.choices[0].message

        parsed_calls: list[ToolCall] = []
        for call in choice.tool_calls or []:
            args, raw_args = _parse_tool_arguments(call.function.arguments)
            parsed_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=args,
                    raw_arguments=raw_args,
                )
            )

        usage = getattr(completion, "usage", None)
        return LLMResponse(
            content=(choice.content or "").strip(),
            tool_calls=parsed_calls,
            model=getattr(completion, "model", self.model) or self.model,
            provider=self.provider_name,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    """Return the configured LLM provider client."""
    provider = config.LLM_PROVIDER
    if provider == "groq":
        return GroqLLMClient()
    raise ValueError(
        f"Fournisseur LLM non supporté : {provider!r}. Fournisseurs disponibles : 'groq'."
    )


def generate(system: str, user: str) -> str:
    """Convenience wrapper matching ``rag.qa.LLMCallable``: ``(system, user) -> str``."""
    return get_llm_client().generate(system, user)
