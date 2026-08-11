"""Abstract base classes for LLM provider clients."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """A parsed tool-use request from the LLM."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    """Unified response from any LLM provider."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""  # "end_turn", "tool_use", "max_tokens", "stop_sequence"
    input_tokens: int = 0
    output_tokens: int = 0


class BaseLLMClient(ABC):
    """Abstract interface for LLM providers.

    Even though Phase 1 only supports Anthropic, isolating behind this
    interface makes it easy to add OpenAI/other providers in Phase 3.
    """

    @abstractmethod
    async def send_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 8000,
    ) -> LLMResponse:
        """Send messages to the LLM and get a complete (non-streaming) response.

        Args:
            system_prompt: The system prompt string.
            messages: List of message dicts in Anthropic format
                      [{"role": "user", "content": ...}, ...].
            tools: List of tool definitions in Anthropic format.
            max_tokens: Maximum output tokens for this turn.

        Returns:
            LLMResponse with text, tool calls, stop reason, and token usage.
        """
        ...
