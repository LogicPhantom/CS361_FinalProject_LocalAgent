"""Workspace-confined coding tools and command runner for the local agent."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from sandbox import (
    PermissionPrompt,
    SandboxError,
    default_permission_prompt,
    resolve_workspace_path,
    validate_command,
)

MAX_OUTPUT_CHARS = 12_000

#Tooling
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories inside the current workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path inside the workspace (default: '.').",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Whether to list files recursively (default: false).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read text from a file inside the current workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based start line number.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based inclusive end line number.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the current workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file inside the current workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "old_text": {"type": "string", "description": "Exact text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file inside the current workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file to delete."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Execute a shell command strictly inside the current workspace directory. "
                "The user is always prompted for permission before execution, and commands "
                "cannot reference or modify paths outside the current directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Command to execute in the current workspace directory.",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


# Using tooling
class WorkspaceTools:
    """Executes agent tool calls confined to ``workspace_root``."""

    def __init__(
        self,
        workspace_root: Path,
        permission_prompt: PermissionPrompt = default_permission_prompt,
        command_timeout: int = 60,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.permission_prompt = permission_prompt
        self.command_timeout = command_timeout

    def list_files(self, path: str = ".", recursive: bool = False) -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path, allow_root=True)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {path}")

        iterator = target.rglob("*") if recursive else target.iterdir()
        entries: list[dict[str, str]] = []
        for entry in sorted(iterator):
            # Skip entries whose resolved target escapes the workspace (e.g., symlinks)
            if not entry.resolve().is_relative_to(self.workspace_root):
                continue
            rel = entry.relative_to(self.workspace_root).as_posix()
            if ".git/" in rel or rel == ".git":
                continue
            entries.append(
                {
                    "path": rel,
                    "type": "dir" if entry.is_dir() else "file",
                }
            )
            if len(entries) >= 500:
                break

        return {"ok": True, "path": target.relative_to(self.workspace_root).as_posix() or ".", "entries": entries}

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path)
        if not target.is_file():
            raise FileNotFoundError(f"File does not exist: {path}")

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        total_lines = len(lines)

        start = 1 if start_line is None else max(1, int(start_line))
        end = total_lines if end_line is None else min(total_lines, int(end_line))
        if start > end and total_lines > 0:
            selected = ""
        else:
            selected = "".join(lines[start - 1 : end])

        return {
            "ok": True,
            "path": target.relative_to(self.workspace_root).as_posix(),
            "total_lines": total_lines,
            "start_line": start,
            "end_line": end,
            "content": _truncate(selected),
        }

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-verify parent containment after directory creation
        if not target.parent.resolve().is_relative_to(self.workspace_root):
            raise SandboxError(f"Parent directory escapes workspace: {path}")
        target.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "path": target.relative_to(self.workspace_root).as_posix(),
            "bytes_written": len(content.encode("utf-8")),
        }

    def edit_file(self, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path)
        if not target.is_file():
            raise FileNotFoundError(f"File does not exist: {path}")

        original = target.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count == 0:
            raise ValueError(f"Target text not found in '{path}'.")
        if count > 1:
            raise ValueError(f"Target text matched {count} times in '{path}'; provide a more specific match.")

        updated = original.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return {
            "ok": True,
            "path": target.relative_to(self.workspace_root).as_posix(),
        }

    def delete_file(self, path: str) -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path)
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Refusing to delete directory '{path}'; only files may be deleted.")
        target.unlink()
        return {
            "ok": True,
            "deleted": target.relative_to(self.workspace_root).as_posix(),
        }

    def run_command(self, command: str) -> dict[str, Any]:
        validate_command(command, self.workspace_root)

        approved = self.permission_prompt(command, self.workspace_root)
        if not approved:
            return {
                "ok": False,
                "denied": True,
                "error": "Permission denied by user; command was not executed.",
            }

        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "timed_out": True,
                "error": f"Command timed out after {self.command_timeout}s.",
                "stdout": _truncate((exc.stdout or "") if isinstance(exc.stdout, str) else ""),
                "stderr": _truncate((exc.stderr or "") if isinstance(exc.stderr, str) else ""),
            }

        return {
            "ok": completed.returncode == 0,
            "exit_code": completed.returncode,
            "stdout": _truncate(completed.stdout),
            "stderr": _truncate(completed.stderr),
        }

    def execute(self, name: str, raw_arguments: str | dict[str, Any]) -> str:
        """Dispatch a tool call by name and return a JSON-serialized result string."""
        try:
            if isinstance(raw_arguments, str):
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            elif isinstance(raw_arguments, dict):
                args = raw_arguments
            else:
                raise ValueError("Tool arguments must be a JSON string or object.")

            if not isinstance(args, dict):
                raise ValueError("Tool arguments must decode to a JSON object.")

            handlers = {
                "list_files": self.list_files,
                "read_file": self.read_file,
                "write_file": self.write_file,
                "edit_file": self.edit_file,
                "delete_file": self.delete_file,
                "run_command": self.run_command,
            }
            handler = handlers.get(name)
            if handler is None:
                raise ValueError(f"Unknown tool: {name}")

            result = handler(**args)
        except SandboxError as exc:
            result = {"ok": False, "blocked": True, "error": str(exc)}
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            result = {"ok": False, "error": str(exc)}

        return json.dumps(result, ensure_ascii=False)
