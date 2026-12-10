"""Workspace confinement and command permission utilities for the local coding agent."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Callable


class SandboxError(PermissionError):
    """Raised when an operation attempts to escape the allowed workspace."""


PermissionPrompt = Callable[[str, Path], bool]

_ENV_VAR_PATTERNS = (
    re.compile(r"%[A-Za-z_][A-Za-z0-9_]*%"),
    re.compile(r"\$[A-Za-z_{]"),
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_POSIX_ROOT_NAMES = {
    "bin",
    "boot",
    "dev",
    "etc",
    "home",
    "lib",
    "lib64",
    "mnt",
    "opt",
    "proc",
    "root",
    "run",
    "sbin",
    "srv",
    "sys",
    "tmp",
    "usr",
    "var",
}

_BLOCKED_COMMANDS = {
    # Directory / drive changes
    "cd",
    "chdir",
    "pushd",
    "popd",
    "set-location",
    "sl",
    # Nested shells & command evaluators
    "cmd",
    "powershell",
    "pwsh",
    "bash",
    "sh",
    "zsh",
    "dash",
    "fish",
    "ksh",
    "csh",
    "tcsh",
    "wsl",
    "eval",
    "exec",
    "source",
    "invoke-expression",
    "iex",
    "start-process",
    "saps",
    # Privilege escalation
    "sudo",
    "su",
    "doas",
    "runas",
    # Links, mounts, registry, and system configuration
    "mklink",
    "ln",
    "junction",
    "subst",
    "reg",
    "regedit",
    "net",
    "sc",
    "schtasks",
    "at",
    "bcdedit",
    "diskpart",
    "format",
    "mount",
    "umount",
    "fsutil",
    "icacls",
    "cacls",
    "takeown",
}

_REDIR_PREFIX_RE = re.compile(r"^(?:[0-9]|&)?(?:>>|>|<)")


def resolve_workspace_path(
    workspace_root: Path,
    raw_path: str,
    *,
    allow_root: bool = False,
) -> Path:
    """Resolve ``raw_path`` and verify it stays strictly inside ``workspace_root``.

    Resolves symlinks and relative segments before checking containment.
    """
    if not isinstance(raw_path, str):
        raise SandboxError("Path must be a string.")
    if "\x00" in raw_path:
        raise SandboxError("Path contains null bytes.")

    cleaned = raw_path.strip()
    if not cleaned:
        if allow_root:
            return workspace_root.resolve()
        raise SandboxError("Path cannot be empty.")

    if cleaned.startswith("~"):
        raise SandboxError(f"Home-directory expansion is not allowed: '{raw_path}'")

    for pattern in _ENV_VAR_PATTERNS:
        if pattern.search(cleaned):
            raise SandboxError(f"Environment variable expansion in path is not allowed: '{raw_path}'")

    root = Path(workspace_root).resolve()
    candidate = Path(cleaned)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()

    if not resolved.is_relative_to(root):
        raise SandboxError(f"Path '{raw_path}' escapes workspace '{root}'.")

    if not allow_root and resolved == root:
        raise SandboxError("Operation cannot target the workspace root directory itself.")

    return resolved


def _contains_parent_traversal(value: str) -> bool:
    """Return True if ``value`` contains a ``..`` path component or ``../`` / ``..\\``."""
    parts = re.split(r"[/\\]+", value)
    if ".." in parts:
        return True
    return bool(re.search(r"\.\.[/\\]|[/\\]\.\.", value))


def _looks_like_external_path(token: str) -> bool:
    """Return True if ``token`` looks like an absolute, drive, UNC, or home path."""
    if not token:
        return False
    if token.startswith("~"):
        return True
    if _WINDOWS_DRIVE_RE.match(token):
        return True
    if token.startswith("\\\\") or token.startswith("//"):
        return True
    if token.startswith("/"):
        if os.name != "nt":
            return True
        # On Windows, allow short slash flags like /b or /q, but treat '/',
        # multi-segment paths (/etc/passwd), or known POSIX roots (/tmp) as paths.
        if token == "/" or "/" in token[1:] or "\\" in token[1:]:
            return True
        stripped = token[1:].lower()
        if stripped in _POSIX_ROOT_NAMES or len(stripped) > 2:
            return True
    return False


def _validate_path_like_value(value: str, root: Path) -> None:
    """Validate a single path-like value or option value against ``root``."""
    if not value:
        return

    if _contains_parent_traversal(value):
        raise SandboxError(f"Parent directory traversal ('..') is not allowed: '{value}'")

    if value.startswith("~"):
        raise SandboxError(f"Home-directory path is not allowed: '{value}'")

    if value.startswith(("http://", "https://")):
        return

    if _looks_like_external_path(value):
        resolve_workspace_path(root, value, allow_root=True)


def _split_segments_and_tokens(command: str) -> list[list[str]]:
    """Split a shell command into pipeline/sequence segments and raw tokens.

    Tracks single and double quotes so operators inside quotes are preserved.
    Rejects unclosed quotes, backticks, subshells, and unquoted caret escapes.
    """
    segments: list[list[str]] = []
    current_tokens: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(command)

    def flush_token() -> None:
        if buf:
            current_tokens.append("".join(buf))
            buf.clear()

    def flush_segment() -> None:
        flush_token()
        if current_tokens:
            segments.append(list(current_tokens))
            current_tokens.clear()

    while i < n:
        ch = command[i]

        if ch == "\x00" or (ord(ch) < 32 and ch not in ("\t", "\n")):
            raise SandboxError("Command contains disallowed control characters.")

        if ch == "`":
            raise SandboxError("Backtick command substitution is not allowed.")

        if quote is None:
            if ch == "^":
                raise SandboxError("Unquoted caret escape '^' is not allowed.")
            if ch in ("'", '"'):
                quote = ch
                buf.append(ch)
                i += 1
                continue
            if ch in ("$", "<", ">") and i + 1 < n and command[i + 1] in ("(", "{"):
                raise SandboxError("Subshell or brace expansion is not allowed.")
            if ch == "\n" or ch == ";":
                flush_segment()
                i += 1
                continue
            if command.startswith("&&", i) or command.startswith("||", i):
                flush_segment()
                i += 2
                continue
            if ch in ("|", "&"):
                # Allow redirection prefixes like 2>&1 or &>file to stay together
                prev = buf[-1] if buf else ""
                next_ch = command[i + 1] if i + 1 < n else ""
                if ch == "&" and (prev == ">" or next_ch == ">"):
                    buf.append(ch)
                    i += 1
                    continue
                flush_segment()
                i += 1
                continue
            if ch in (">", "<"):
                # Keep optional fd/amp prefix (e.g. '1', '2', '&') attached to redirection
                prefix = "".join(buf)
                if prefix not in ("0", "1", "2", "&"):
                    flush_token()
                op = ch
                if ch == ">" and i + 1 < n and command[i + 1] == ">":
                    op = ">>"
                    i += 2
                else:
                    i += 1
                buf.append(op)
                # Keep >&1 / >&2 together as a single token
                if op == ">" and i + 1 < n and command[i] == "&" and command[i + 1] in ("1", "2"):
                    buf.append(command[i : i + 2])
                    i += 2
                flush_token()
                continue
            if ch.isspace():
                flush_token()
                i += 1
                continue
            buf.append(ch)
            i += 1
        else:
            if ch == "\\" and quote == '"' and i + 1 < n:
                buf.append(ch)
                buf.append(command[i + 1])
                i += 2
                continue
            if quote == '"' and ch == "$" and i + 1 < n and command[i + 1] in ("(", "{"):
                raise SandboxError("Subshell or brace expansion inside quotes is not allowed.")
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1

    if quote is not None:
        raise SandboxError("Unclosed quote in command.")

    flush_segment()
    return segments


def _strip_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def _check_env_expansions(command: str) -> None:
    for pattern in _ENV_VAR_PATTERNS:
        if pattern.search(command):
            raise SandboxError("Environment variable expansion in commands is not allowed.")


def validate_command(command: str, workspace_root: Path) -> None:
    """Validate that ``command`` cannot modify or escape outside ``workspace_root``.

    Raises ``SandboxError`` if the command is malformed or attempts to access/modify
    locations outside ``workspace_root``.
    """
    if not isinstance(command, str) or not command.strip():
        raise SandboxError("Command cannot be empty.")

    root = Path(workspace_root).resolve()
    _check_env_expansions(command)
    segments = _split_segments_and_tokens(command)
    if not segments:
        raise SandboxError("Command cannot be empty.")

    for tokens in segments:
        # Determine command name (skip leading VAR=val assignments if any)
        cmd_idx = 0
        while cmd_idx < len(tokens) and "=" in tokens[cmd_idx] and not tokens[cmd_idx].startswith(("-", ">", "<")):
            lhs, _, rhs = tokens[cmd_idx].partition("=")
            if lhs.isidentifier():
                _validate_path_like_value(_strip_quotes(rhs), root)
                cmd_idx += 1
            else:
                break

        if cmd_idx >= len(tokens):
            raise SandboxError("Command segment has no executable.")

        raw_cmd = _strip_quotes(tokens[cmd_idx])
        if _contains_parent_traversal(raw_cmd):
            resolve_workspace_path(root, raw_cmd, allow_root=False)
        elif _looks_like_external_path(raw_cmd):
            if Path(raw_cmd).resolve() != Path(sys.executable).resolve():
                resolve_workspace_path(root, raw_cmd, allow_root=False)

        cmd_base = Path(raw_cmd).name.lower()
        for suffix in (".exe", ".bat", ".cmd", ".ps1", ".sh"):
            if cmd_base.endswith(suffix):
                cmd_base = cmd_base[: -len(suffix)]
                break

        if cmd_base in _BLOCKED_COMMANDS or cmd_base == "." or _WINDOWS_DRIVE_RE.fullmatch(cmd_base):
            raise SandboxError(f"Command '{raw_cmd}' is not permitted inside the workspace sandbox.")

        expect_redir_target = False
        for token in tokens[cmd_idx + 1 :]:
            unquoted = _strip_quotes(token)

            if expect_redir_target:
                expect_redir_target = False
                if unquoted in ("&1", "&2"):
                    continue
                resolve_workspace_path(root, unquoted, allow_root=True)
                continue

            if _REDIR_PREFIX_RE.fullmatch(unquoted):
                expect_redir_target = True
                continue

            redir_match = _REDIR_PREFIX_RE.match(unquoted)
            if redir_match:
                target = unquoted[redir_match.end() :]
                if target not in ("&1", "&2"):
                    resolve_workspace_path(root, target, allow_root=True)
                continue

            _validate_path_like_value(unquoted, root)
            if "=" in unquoted and not unquoted.startswith(("'", '"')):
                _, _, rhs = unquoted.partition("=")
                _validate_path_like_value(_strip_quotes(rhs), root)

        if expect_redir_target:
            raise SandboxError("Redirection operator is missing a target path.")


def default_permission_prompt(command: str, workspace_root: Path) -> bool:
    """Prompt the user on stdin for permission before executing ``command``."""
    print(f"\n[Permission Required]")
    print(f"  Directory: {workspace_root}")
    print(f"  Command:   {command}")
    try:
        answer = input("Execute this command? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes")
