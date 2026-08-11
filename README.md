# Mini Code Agent

A minimal AI coding agent — a simplified Claude Code built in Python.

## Quick Start

```bash
# Install
pip install -e .

# Set your API key
export ANTHROPIC_API_KEY="sk-ant-..."

# Single prompt mode
mini-code-agent "List all Python files and summarize what they do"

# Interactive mode
mini-code-agent
```

## Features (Phase 1 MVP)

- **3 tools**: `read_file`, `write_file`, `bash`
- **Anthropic API** integration (Claude models)
- **Single prompt** and **interactive REPL** modes
- **Agent loop**: think → act → observe, up to 50 iterations

## Architecture

```
User → CLI (main.py) → Agent Loop (core/agent.py) → Anthropic Client (llm/anthropic_client.py)
                                    ↕
                           Tool Registry (tools/)
```

## Project Structure

```
src/mini_code_agent/
    main.py              # CLI entry point
    core/
        agent.py         # Core think-act-observe loop
    llm/
        base.py          # Abstract LLM client interface
        anthropic_client.py  # Anthropic implementation
    tools/
        base.py          # BaseTool, ToolResult, ToolRegistry
        file_tools.py    # read_file, write_file
        shell_tools.py   # bash
```

## Roadmap

- **Phase 1** ✅ Bare MVP — working agent loop with 3 tools
- **Phase 2** 🚧 Streaming, Rich REPL, more tools, permissions
- **Phase 3** 📋 Config file, multi-provider, sessions, CLAUDE.md
- **Phase 4** 📋 MCP, sub-agents, hooks, worktree

## License

MIT
