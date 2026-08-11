"""Base classes for the tool system."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    """Result returned from tool execution."""

    output: str
    is_error: bool = False
    truncated: bool = False


class BaseTool(ABC):
    """Abstract base class for all tools.

    Each tool defines its name, description, parameter schema (Anthropic format),
    and an async execute method.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier (e.g. 'read_file', 'bash')."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description sent to the LLM."""
        ...

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema for the tool's input parameters (Anthropic tool-use format)."""
        ...

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given keyword arguments.

        Returns a ToolResult. Must NOT raise exceptions — errors should be
        returned as ToolResult(output=..., is_error=True) so the model can
        self-correct.
        """
        ...

    def to_anthropic_format(self) -> dict[str, Any]:
        """Convert the tool to Anthropic's API tool format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


class ToolRegistry:
    """Holds all registered tools and dispatches execution by name."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        """Get a tool by name, or None if not found."""
        return self._tools.get(name)

    def all_tools(self) -> list[BaseTool]:
        """Return all registered tools."""
        return list(self._tools.values())

    def to_anthropic_format(self) -> list[dict[str, Any]]:
        """Return all tools in Anthropic API format."""
        return [tool.to_anthropic_format() for tool in self._tools.values()]

    async def execute(self, name: str, input_data: dict[str, Any]) -> ToolResult:
        """Execute a tool by name. Returns error result if tool not found."""
        tool = self.get(name)
        if tool is None:
            return ToolResult(
                output=f"Error: Unknown tool '{name}'. "
                f"Available tools: {', '.join(self._tools.keys())}",
                is_error=True,
            )
        try:
            return await tool.execute(**input_data)
        except Exception as e:
            return ToolResult(
                output=f"Error executing {name}: {type(e).__name__}: {e}",
                is_error=True,
            )
