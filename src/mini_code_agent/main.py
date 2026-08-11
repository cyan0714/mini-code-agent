"""Entry point for the mini-code-agent CLI."""

import argparse
import asyncio
import logging
import os
import sys

from dotenv import load_dotenv

from mini_code_agent.core.agent import Agent, AgentConfig
from mini_code_agent.llm.anthropic_client import AnthropicClient
from mini_code_agent.tools import ToolRegistry
from mini_code_agent.tools.file_tools import ReadFileTool, WriteFileTool
from mini_code_agent.tools.shell_tools import BashTool


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def create_agent(model: str | None = None) -> Agent:
    """Create and configure the agent with all tools.

    Reads configuration from environment variables:
    - ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN: API key
    - ANTHROPIC_BASE_URL: Custom API base URL (for compatible APIs like DeepSeek)
    - ANTHROPIC_MODEL: Model name

    Args:
        model: Override the model from env var ANTHROPIC_MODEL.

    Returns:
        Configured Agent instance.

    Raises:
        SystemExit: If no API key is found.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
    if not api_key:
        print(
            "Error: No API key found.\n"
            "Please set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN in your environment:\n"
            '  export ANTHROPIC_API_KEY="sk-ant-..."\n'
            "Or create a .env file with:\n"
            "  ANTHROPIC_API_KEY=sk-ant-...",
            file=sys.stderr,
        )
        sys.exit(1)

    model_name = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
    base_url = os.getenv("ANTHROPIC_BASE_URL")

    # Build LLM client
    llm_client = AnthropicClient(
        api_key=api_key,
        model=model_name,
        base_url=base_url,
    )

    # Register tools
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    registry.register(WriteFileTool())
    registry.register(BashTool())

    # Build agent config
    config = AgentConfig(model=model_name)

    return Agent(llm_client=llm_client, tool_registry=registry, config=config)


async def run_single_prompt(agent: Agent, prompt: str, show_tokens: bool = False) -> None:
    """Run the agent for a single prompt and print the result."""
    print(f"\n{'-'*60}")
    result = await agent.run(prompt)
    print(result.text)
    print(f"{'-'*60}")
    if show_tokens:
        print(
            f"[Tokens: {result.input_tokens} in / {result.output_tokens} out, "
            f"{result.iterations} iterations]"
        )
    print()


async def run_interactive(agent: Agent) -> None:
    """Run the agent in interactive REPL mode (basic, no rich yet)."""
    print("Mini Code Agent - interactive mode")
    print('Type your request, or /exit to quit, /help for help.\n')

    show_tokens = False

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower()

            if cmd == "/exit" or cmd == "/quit":
                print("Goodbye!")
                break
            elif cmd == "/help":
                print(
                    "\nCommands:\n"
                    "  /exit, /quit    Exit the agent\n"
                    "  /help           Show this help\n"
                    "  /tokens         Toggle token usage display\n"
                    "  /clear          Start a fresh conversation\n"
                    "  /system         Show current system prompt\n"
                )
            elif cmd == "/tokens":
                show_tokens = not show_tokens
                print(f"Token display: {'on' if show_tokens else 'off'}")
            elif cmd == "/clear":
                # Conversation resets per-run in Phase 1, so this is a no-op
                print("Conversation cleared (each prompt starts fresh in Phase 1).")
            elif cmd == "/system":
                print(f"\nSystem prompt:\n{agent._config.system_prompt}\n")
            else:
                print(f"Unknown command: {cmd}. Type /help for available commands.")
            continue

        # Run the agent
        try:
            await run_single_prompt(agent, user_input, show_tokens=show_tokens)
        except Exception as e:
            error_msg = str(e)
            print(f"\n[red]Error:[/red] {error_msg}", file=sys.stderr)

            # Provide helpful diagnostics for common API errors
            if "403" in error_msg or "401" in error_msg or "forbidden" in error_msg.lower():
                base_url = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
                print(
                    f"\n[yellow]Tip:[/yellow] Authentication failed. Check:\n"
                    f"  1. API key is correct (currently using: "
                    f"{os.getenv('ANTHROPIC_API_KEY', os.getenv('ANTHROPIC_AUTH_TOKEN', ''))[:20]}...)\n"
                    f"  2. Base URL matches your provider: {base_url}\n"
                    f"  3. If using DeepSeek, ensure ANTHROPIC_BASE_URL="
                    f"https://api.deepseek.com/anthropic is set in .env",
                    file=sys.stderr,
                )
            elif "not found" in error_msg.lower() or "404" in error_msg:
                print(
                    f"\n[yellow]Tip:[/yellow] Model or endpoint not found. "
                    f"Check ANTHROPIC_MODEL and ANTHROPIC_BASE_URL in your .env file.",
                    file=sys.stderr,
                )

            logging.getLogger(__name__).exception("Agent run failed")


def main() -> None:
    """Main entry point."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        prog="mini-code-agent",
        description="A minimal AI coding agent",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="The task to perform. If omitted, starts interactive mode.",
    )
    parser.add_argument(
        "--model", "-m",
        help="Anthropic model to use (overrides ANTHROPIC_MODEL env var)",
    )
    parser.add_argument(
        "--tokens", "-t",
        action="store_true",
        help="Show token usage after each response",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--version", "-V",
        action="version",
        version="%(prog)s 0.1.0",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    agent = create_agent(model=args.model)

    if args.prompt:
        # Single prompt mode
        asyncio.run(run_single_prompt(agent, args.prompt, show_tokens=args.tokens))
    else:
        # Interactive mode
        asyncio.run(run_interactive(agent))


if __name__ == "__main__":
    main()
