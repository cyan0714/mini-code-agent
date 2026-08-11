"""Core agent loop: the think-act-observe cycle."""

import logging
from dataclasses import dataclass, field
from typing import Any

from mini_code_agent.llm import BaseLLMClient, LLMResponse
from mini_code_agent.tools import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """You are a coding agent — an AI assistant that helps with software engineering tasks.

You have access to tools that let you:
- Read files (read_file)
- Write files (write_file)
- Run shell commands (bash)

## Guidelines
1. When asked to do something, think step-by-step and use the appropriate tools.
2. Read files before editing them — understand the existing code first.
3. Use bash to explore the project, run tests, and verify your changes.
4. When writing files, provide complete, working code. Incomplete code with placeholders causes problems.
5. If you make a mistake, read the error output, understand what went wrong, and fix it.
6. Be concise — don't narrate every step unless it helps clarify your reasoning.
7. When you've completed the task, provide a brief summary of what you did.
8. If you're unsure about something, ask before acting.
"""

# Maximum allowed iterations to prevent infinite loops
MAX_ITERATIONS = 50


@dataclass
class AgentConfig:
    """Configuration for the agent."""

    model: str = "claude-sonnet-4-5-20250929"
    max_iterations: int = MAX_ITERATIONS
    max_tokens_per_turn: int = 8000
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass
class AgentResult:
    """Result of a complete agent run."""

    text: str
    iterations: int
    input_tokens: int = 0
    output_tokens: int = 0


class Agent:
    """Core agent that manages the think-act-observe loop.

    The loop:
    1. Send user message + history to LLM with tool definitions
    2. If LLM responds with text only (stop_reason="end_turn") → done
    3. If LLM requests tool calls (stop_reason="tool_use") → execute tools
    4. Append assistant message + tool results to history
    5. Repeat
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        tool_registry: ToolRegistry,
        config: AgentConfig | None = None,
    ):
        self._llm = llm_client
        self._tools = tool_registry
        self._config = config or AgentConfig()
        self._messages: list[dict[str, Any]] = []

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Current conversation history."""
        return self._messages

    async def run(self, user_message: str) -> AgentResult:
        """Run the agent loop for a single user message.

        Args:
            user_message: The user's natural language request.

        Returns:
            AgentResult with the final text response and usage stats.
        """
        # Start fresh conversation for each run in Phase 1
        self._messages = [
            {"role": "user", "content": user_message},
        ]

        tool_definitions = self._tools.to_anthropic_format()
        total_input_tokens = 0
        total_output_tokens = 0

        for iteration in range(1, self._config.max_iterations + 1):
            logger.info(
                "Iteration %d: sending %d messages to LLM",
                iteration,
                len(self._messages),
            )

            # Ask the LLM
            response = await self._llm.send_message(
                system_prompt=self._config.system_prompt,
                messages=self._messages,
                tools=tool_definitions,
                max_tokens=self._config.max_tokens_per_turn,
            )

            total_input_tokens += response.input_tokens
            total_output_tokens += response.output_tokens

            # Record assistant message in conversation history
            assistant_content = self._build_assistant_blocks(response)
            self._messages.append({"role": "assistant", "content": assistant_content})

            logger.info(
                "Iteration %d: stop_reason=%s text_len=%d tool_calls=%d tokens=%d+%d",
                iteration,
                response.stop_reason,
                len(response.text),
                len(response.tool_calls),
                response.input_tokens,
                response.output_tokens,
            )

            # If the model is done (no tool calls), return the response
            if response.stop_reason == "end_turn":
                return AgentResult(
                    text=response.text,
                    iterations=iteration,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                )

            # If max_tokens reached, the model might have more to say
            if response.stop_reason == "max_tokens":
                logger.warning(
                    "Hit max_tokens limit on iteration %d — model may be cut off",
                    iteration,
                )
                # Continue the loop — the model might request tools or finish
                if not response.tool_calls:
                    return AgentResult(
                        text=response.text
                        + "\n\n[Warning: Response was cut off due to token limit]",
                        iterations=iteration,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                    )

            # If no tool calls but stop_reason is something else (stop_sequence),
            # treat as done
            if not response.tool_calls:
                return AgentResult(
                    text=response.text,
                    iterations=iteration,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                )

            # Execute tool calls and collect results
            tool_result_blocks: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                logger.info("Executing tool: %s(%s)", tc.name, _summarize_input(tc.input))
                result = await self._tools.execute(tc.name, tc.input)
                logger.info(
                    "Tool %s result: error=%s len=%d",
                    tc.name,
                    result.is_error,
                    len(result.output),
                )

                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.id,
                        "content": result.output,
                        "is_error": result.is_error,
                    }
                )

            # Append tool results as a user message (Anthropic API requirement)
            self._messages.append({"role": "user", "content": tool_result_blocks})

        # Hit max iterations
        return AgentResult(
            text=(
                f"Reached maximum iterations ({self._config.max_iterations}) "
                "without completing the task. The agent may be stuck in a loop. "
                "Try breaking your request into smaller steps."
            ),
            iterations=self._config.max_iterations,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )

    def _build_assistant_blocks(self, response: LLMResponse) -> list[dict[str, Any]]:
        """Build Anthropic-format content blocks for an assistant message."""
        blocks: list[dict[str, Any]] = []
        if response.text:
            blocks.append({"type": "text", "text": response.text})
        for tc in response.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.input,
                }
            )
        return blocks


def _summarize_input(input_data: dict[str, Any]) -> str:
    """Create a short summary of tool input for logging."""
    items: list[str] = []
    for k, v in input_data.items():
        s = str(v)
        if len(s) > 80:
            s = s[:77] + "..."
        items.append(f"{k}={s}")
    return ", ".join(items)
