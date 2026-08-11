"""Anthropic API client implementation."""

import logging
from typing import Any

from anthropic import AsyncAnthropic, AsyncAnthropicBedrock, AsyncAnthropicVertex

from mini_code_agent.llm.base import BaseLLMClient, LLMResponse, ToolCall

logger = logging.getLogger(__name__)

# Standard headers for tool-use beta
TOOL_USE_HEADERS = {"anthropic-beta": "max-tokens-3-5-sonnet-2025-03-31"}


class AnthropicClient(BaseLLMClient):
    """LLM client backed by the Anthropic AsyncAnthropic SDK.

    Supports custom base_url for Anthropic-compatible APIs (e.g. DeepSeek).
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-5-20250929",
        base_url: str | None = None,
    ):
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "default_headers": TOOL_USE_HEADERS,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = AsyncAnthropic(**client_kwargs)
        self._model = model

    async def send_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 8000,
    ) -> LLMResponse:
        """Send a non-streaming message to the Anthropic API."""
        logger.debug(
            "Sending message: model=%s messages=%d tools=%d max_tokens=%d",
            self._model,
            len(messages),
            len(tools),
            max_tokens,
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "system": system_prompt,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools

        response = await self._client.messages.create(**kwargs)

        return self._parse_response(response)

    def _parse_response(self, response: Any) -> LLMResponse:
        """Parse an Anthropic API response into our internal LLMResponse."""
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        input=block.input,
                    )
                )

        return LLMResponse(
            text="\n".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=response.stop_reason,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def _build_assistant_content(
        self, text: str, tool_calls: list[ToolCall]
    ) -> list[dict[str, Any]]:
        """Build the assistant message content blocks for Anthropic API.

        This is a utility used by the agent loop to construct the correct
        content blocks to append to the message history.
        """
        blocks: list[dict[str, Any]] = []
        if text:
            blocks.append({"type": "text", "text": text})
        for tc in tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.input,
                }
            )
        return blocks
