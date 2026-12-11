"""Simple local coding agent backed by LM Studio."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Protocol

from lm_client import LMStudioClient, LMStudioError
from tools import TOOL_SCHEMAS, WorkspaceTools

# Instructions
SYSTEM_PROMPT = """You are a helpful local coding agent.
You operate strictly inside the user's current workspace directory.
Use the provided tools to inspect files, write or edit code, and run commands.

Rules:
1. Read relevant files before modifying them.
2. Never attempt to read, write, or execute commands affecting paths outside the current directory.
3. All `run_command` calls require explicit user approval; if the user denies permission, accept it and propose an alternative or ask the user how to proceed.
4. Keep changes clean, concise, and verified with tests or commands when appropriate."""


class ChatClient(Protocol):
    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...


class CodingAgent:
    """Multi-step tool-calling agent communicating with LM Studio."""

    def __init__(
        self,
        client: ChatClient,
        tools: WorkspaceTools,
        *,
        max_steps: int = 15,
        verbose: bool = True,
    ) -> None:
        self.client = client
        self.tools = tools
        self.max_steps = max_steps
        self.verbose = verbose
        self.messages: list[dict[str, Any]] = []
        self.reset()

    def reset(self) -> None:
        """Reset conversation history to the initial system prompt."""
        # Instructions (more like labelling)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def run_turn(self, user_prompt: str) -> str:
        """Send a user prompt and run the tool loop until a final response."""
        # Instructions (more like labelling)
        self.messages.append({"role": "user", "content": user_prompt})

        for _ in range(self.max_steps):
            assistant_msg = self.client.chat_completion(self.messages, tools=TOOL_SCHEMAS)
            stored_msg: dict[str, Any] = {
                "role": assistant_msg.get("role", "assistant"),
                "content": assistant_msg.get("content") or "",
            }
            # Tooling
            tool_calls = assistant_msg.get("tool_calls") or []
            if tool_calls:
                stored_msg["tool_calls"] = tool_calls
            self.messages.append(stored_msg)

            if not tool_calls:
                return stored_msg["content"]

            for idx, call in enumerate(tool_calls):
                call_id = call.get("id") or f"call_{idx}"
                fn = call.get("function") or {}
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", "{}")

                if self.verbose:
                    print(f"[tool] {fn_name}({fn_args})")

                result = self.tools.execute(fn_name, fn_args)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": fn_name,
                        "content": result,
                    }
                )

        return f"Stopped after reaching max_steps ({self.max_steps}) without a final response."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simple coding agent powered by a local LM Studio server."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
        help="LM Studio OpenAI-compatible base URL (default: http://localhost:1234/v1).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("LM_STUDIO_MODEL"),
        help="Model ID in LM Studio (auto-detected from /v1/models if omitted).",
    )
    parser.add_argument(
        "--workdir",
        default=".",
        help="Workspace directory to restrict the agent to (default: current directory).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=15,
        help="Maximum tool-calling iterations per prompt (default: 15).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP request timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        help="Run a single prompt non-interactively and exit.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress intermediate tool call logs.",
    )
    return parser


def _print_help() -> None:
    print(
        "Commands:\n"
        "  /help    Show this help message\n"
        "  /models  List models loaded in LM Studio\n"
        "  /reset   Clear conversation history\n"
        "  /exit    Quit the agent"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    workspace_root = Path(args.workdir).resolve()
    if not workspace_root.is_dir():
        print(f"Error: workspace directory does not exist: {workspace_root}", file=sys.stderr)
        return 1

    client = LMStudioClient(
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        timeout=args.timeout,
    )
    # Tooling
    tools = WorkspaceTools(workspace_root=workspace_root)
    # Model
    agent = CodingAgent(
        client=client,
        tools=tools,
        max_steps=args.max_steps,
        verbose=not args.quiet,
    )

    if args.prompt:
        try:
            reply = agent.run_turn(args.prompt)
        except LMStudioError as exc:
            print(f"LM Studio error: {exc}", file=sys.stderr)
            return 1
        print(reply)
        return 0

    print(f"Local Coding Agent (workspace: {workspace_root})")
    print(f"LM Studio endpoint: {client.base_url} | Type /help for commands.")

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            print("Exiting.")
            return 0
        if user_input == "/help":
            _print_help()
            continue
        if user_input == "/reset":
            agent.reset()
            print("Conversation history cleared.")
            continue
        if user_input == "/models":
            try:
                models = client.list_models()
                print("Loaded models:", ", ".join(models) if models else "(none)")
            except LMStudioError as exc:
                print(f"LM Studio error: {exc}", file=sys.stderr)
            continue

        try:
            reply = agent.run_turn(user_input)
        except LMStudioError as exc:
            print(f"LM Studio error: {exc}", file=sys.stderr)
            continue

        print(f"\n{reply}")


if __name__ == "__main__":
    raise SystemExit(main())
