"""Shell command execution tool: bash."""

import asyncio
import shlex
from typing import Any

from mini_code_agent.tools.base import BaseTool, ToolResult

# Safety limits
DEFAULT_TIMEOUT = 60  # seconds
MAX_OUTPUT_BYTES = 50 * 1024  # 50KB
MAX_STDERR_BYTES = 10 * 1024  # 10KB

# Dangerous command patterns to warn about
DANGEROUS_PATTERNS = [
    "rm -rf /",
    "rm -rf ~",
    "rm -rf .",
    "sudo ",
    "chmod 777",
    "> /dev/sda",
    "mkfs.",
    "dd if=",
    ":(){ :|:& };:",  # fork bomb
    "curl ",
    "wget ",
]


def _is_dangerous(command: str) -> str | None:
    """Check if command matches dangerous patterns. Returns the pattern or None."""
    cmd_lower = command.lower()
    for pattern in DANGEROUS_PATTERNS:
        if pattern.lower() in cmd_lower:
            return pattern
    return None


class BashTool(BaseTool):
    """Execute a shell command and return its output."""

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "bash"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command and return its output. "
            "Use for running scripts, listing files, building projects, "
            "running tests, installing packages, etc. "
            f"Commands have a {self._timeout}s timeout. "
            "Avoid destructive commands (rm, force push, etc)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                },
            },
            "required": ["command"],
        }

    async def execute(self, command: str) -> ToolResult:
        # Check for dangerous commands
        danger = _is_dangerous(command)
        warning = ""
        if danger:
            warning = f"[Warning: command matches dangerous pattern '{danger}']\n"

        # Check for rm commands specifically
        if command.strip().startswith("rm "):
            warning = (
                "[Warning: 'rm' command detected. "
                "Be careful not to delete important files.]\n"
            )

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                # Use the current working directory
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=self._timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return ToolResult(
                    output=f"Error: Command timed out after {self._timeout}s: {command}",
                    is_error=True,
                )

            # Decode output
            stdout = stdout_bytes.decode("utf-8", errors="replace")
            stderr = stderr_bytes.decode("utf-8", errors="replace")

            # Truncate if needed
            stdout_truncated = False
            if len(stdout_bytes) > MAX_OUTPUT_BYTES:
                stdout = stdout[:MAX_OUTPUT_BYTES]
                stdout_truncated = True

            if len(stderr_bytes) > MAX_STDERR_BYTES:
                stderr = stderr[:MAX_STDERR_BYTES]

            # Build output
            parts: list[str] = []
            if warning:
                parts.append(warning)

            if stdout:
                if stdout_truncated:
                    stdout += f"\n\n[stdout truncated: showing first {MAX_OUTPUT_BYTES} bytes]"
                parts.append(stdout)

            if stderr:
                parts.append(f"[stderr]\n{stderr}")

            if proc.returncode is not None and proc.returncode != 0:
                parts.append(f"[Exit code: {proc.returncode}]")

            if not parts:
                parts.append(f"[Command completed with exit code {proc.returncode}]")

            return ToolResult(
                output="\n".join(parts),
                is_error=proc.returncode != 0,
                truncated=stdout_truncated,
            )

        except FileNotFoundError as e:
            return ToolResult(
                output=f"Error: Command not found or invalid shell: {e}",
                is_error=True,
            )
        except OSError as e:
            return ToolResult(
                output=f"Error executing command: {e}",
                is_error=True,
            )
