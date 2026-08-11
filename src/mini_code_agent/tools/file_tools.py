"""File operation tools: read_file, write_file."""

import os
from pathlib import Path
from typing import Any

from mini_code_agent.tools.base import BaseTool, ToolResult

# Maximum lines per read to avoid blowing up context
MAX_READ_LINES = 2000


def _resolve_path(file_path: str) -> Path:
    """Resolve and validate a file path. Returns absolute, resolved Path."""
    p = Path(file_path).expanduser().resolve()
    return p


class ReadFileTool(BaseTool):
    """Read contents of a file, with optional offset/limit for large files."""

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return (
            "Read the contents of a file. "
            "Use offset and limit parameters to read specific portions of large files. "
            "Returns the file content with line numbers (format: 'line_number|content')."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The absolute path to the file to read.",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line number to start reading from (1-indexed). "
                    "Use when reading large files in chunks.",
                },
                "limit": {
                    "type": "integer",
                    "description": f"Maximum number of lines to read (default: {MAX_READ_LINES}).",
                },
            },
            "required": ["file_path"],
        }

    async def execute(
        self,
        file_path: str,
        offset: int | None = None,
        limit: int | None = None,
    ) -> ToolResult:
        p = _resolve_path(file_path)

        if not p.exists():
            return ToolResult(
                output=f"Error: File not found: {file_path}",
                is_error=True,
            )
        if not p.is_file():
            return ToolResult(
                output=f"Error: Path is not a file: {file_path}",
                is_error=True,
            )

        # Detect binary files
        try:
            with open(p, "rb") as f:
                chunk = f.read(1024)
            if b"\x00" in chunk:
                return ToolResult(
                    output=f"Error: File appears to be binary: {file_path}",
                    is_error=True,
                )
        except OSError:
            pass  # Fall through and try text read

        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except OSError as e:
            return ToolResult(
                output=f"Error reading file: {e}",
                is_error=True,
            )

        total_lines = len(lines)

        # Apply offset/limit
        start = max(0, (offset or 1) - 1)
        cap = min(limit or MAX_READ_LINES, MAX_READ_LINES)
        end = min(start + cap, total_lines)
        selected = lines[start:end]

        # Build output with line numbers
        output_parts: list[str] = []
        for i, line in enumerate(selected, start=start + 1):
            # Strip trailing newline but keep the line content
            output_parts.append(f"{i:6d}|{line.rstrip('\n\r')}")

        result = "\n".join(output_parts)

        truncated = end < total_lines
        if truncated:
            result += (
                f"\n\n[Showing lines {start + 1}-{end} of {total_lines} total. "
                f"Use offset={end + 1} to read more.]"
            )

        return ToolResult(output=result, truncated=truncated)


class WriteFileTool(BaseTool):
    """Write or overwrite a file, creating parent directories if needed."""

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return (
            "Write content to a file. "
            "Creates the file if it doesn't exist, overwrites if it does. "
            "Parent directories are created automatically."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The absolute path to the file to write.",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file.",
                },
            },
            "required": ["file_path", "content"],
        }

    async def execute(self, file_path: str, content: str) -> ToolResult:
        p = _resolve_path(file_path)

        # Create parent directories
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return ToolResult(
                output=f"Error creating parent directories: {e}",
                is_error=True,
            )

        # Note if overwriting
        existed = p.exists()
        action = "Updated" if existed else "Created"

        try:
            with open(p, "w", encoding="utf-8") as f:
                f.write(content)
        except OSError as e:
            return ToolResult(
                output=f"Error writing file: {e}",
                is_error=True,
            )

        line_count = content.count("\n") + (1 if content else 0)
        size = len(content.encode("utf-8"))
        return ToolResult(
            output=f"{action} {file_path} ({line_count} lines, {size} bytes)"
        )
