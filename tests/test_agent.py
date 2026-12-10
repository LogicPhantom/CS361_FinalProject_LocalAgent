"""Unit tests for the local LM Studio coding agent."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import CodingAgent
from lm_client import LMStudioClient, LMStudioError
from sandbox import SandboxError, default_permission_prompt, resolve_workspace_path, validate_command
from tools import WorkspaceTools


class SandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_resolve_workspace_path_allows_relative_and_nested(self) -> None:
        resolved = resolve_workspace_path(self.root, "src/app.py")
        self.assertEqual(resolved, self.root / "src" / "app.py")

    def test_resolve_workspace_path_blocks_traversal_and_external(self) -> None:
        with self.assertRaises(SandboxError):
            resolve_workspace_path(self.root, "../outside.txt")
        with self.assertRaises(SandboxError):
            resolve_workspace_path(self.root, "~/secret.txt")
        with self.assertRaises(SandboxError):
            resolve_workspace_path(self.root, "%USERPROFILE%/secret.txt")
        with self.assertRaises(SandboxError):
            resolve_workspace_path(self.root, "$HOME/secret.txt")

        external = self.root.parent / "outside.txt"
        with self.assertRaises(SandboxError):
            resolve_workspace_path(self.root, str(external))

    def test_resolve_workspace_path_blocks_root_unless_allowed(self) -> None:
        with self.assertRaises(SandboxError):
            resolve_workspace_path(self.root, ".")
        self.assertEqual(resolve_workspace_path(self.root, ".", allow_root=True), self.root)

    def test_resolve_workspace_path_blocks_symlink_escape(self) -> None:
        outside_dir = Path(tempfile.mkdtemp())
        try:
            link = self.root / "escape_link"
            try:
                os.symlink(outside_dir, link, target_is_directory=True)
            except OSError:
                self.skipTest("OS does not permit creating symlinks without elevated privileges.")
            with self.assertRaises(SandboxError):
                resolve_workspace_path(self.root, "escape_link/evil.txt")
        finally:
            outside_dir.rmdir()

    def test_validate_command_allows_safe_commands(self) -> None:
        validate_command("python -m unittest", self.root)
        validate_command("pytest -q tests/test_app.py", self.root)
        validate_command("echo hello > out.txt", self.root)
        validate_command("python app.py > log.txt 2>&1", self.root)
        validate_command("git status", self.root)

    def test_validate_command_blocks_escapes_and_dangerous_constructs(self) -> None:
        bad_commands = [
            "",
            "cd ..",
            "pushd ..",
            "cat ../secret.txt",
            "echo hi > ../evil.txt",
            "echo hi>../evil.txt",
            "echo hi>/tmp/evil.txt",
            r"echo hi>C:\evil.txt",
            "rm -rf /",
            "powershell -Command Get-ChildItem",
            "cmd /c dir",
            "bash -c 'ls'",
            "echo `whoami`",
            "echo $(whoami)",
            "echo ${HOME}",
            "echo %USERPROFILE%",
            "c^d ..",
            "python -c 'unclosed",
            "python -c \"open('../evil.txt', 'w').write('x')\"",
            "mklink link ..\\target",
        ]
        for cmd in bad_commands:
            with self.subTest(cmd=cmd):
                with self.assertRaises(SandboxError):
                    validate_command(cmd, self.root)


class WorkspaceToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_file_tools_crud_within_workspace(self) -> None:
        tools = WorkspaceTools(self.root, permission_prompt=lambda c, r: False)

        write_res = json.loads(tools.execute("write_file", {"path": "pkg/hello.py", "content": "x = 1\n"}))
        self.assertTrue(write_res["ok"])

        list_res = json.loads(tools.execute("list_files", {"recursive": True}))
        self.assertTrue(list_res["ok"])
        paths = [e["path"] for e in list_res["entries"]]
        self.assertIn("pkg/hello.py", paths)

        edit_res = json.loads(
            tools.execute("edit_file", {"path": "pkg/hello.py", "old_text": "x = 1", "new_text": "x = 2"})
        )
        self.assertTrue(edit_res["ok"])

        read_res = json.loads(tools.execute("read_file", {"path": "pkg/hello.py"}))
        self.assertEqual(read_res["content"], "x = 2\n")

        del_res = json.loads(tools.execute("delete_file", {"path": "pkg/hello.py"}))
        self.assertTrue(del_res["ok"])
        self.assertFalse((self.root / "pkg" / "hello.py").exists())

    def test_file_tools_block_outside_workspace(self) -> None:
        tools = WorkspaceTools(self.root, permission_prompt=lambda c, r: False)
        res = json.loads(tools.execute("write_file", {"path": "../escape.txt", "content": "nope"}))
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("blocked"))
        self.assertFalse((self.root.parent / "escape.txt").exists())

    def test_run_command_requires_permission_and_runs_in_workdir(self) -> None:
        prompts: list[tuple[str, Path]] = []

        def deny_prompt(cmd: str, wd: Path) -> bool:
            prompts.append((cmd, wd))
            return False

        tools_deny = WorkspaceTools(self.root, permission_prompt=deny_prompt)
        denied = json.loads(
            tools_deny.execute(
                "run_command",
                {"command": f'"{sys.executable}" -c "open(\'created.txt\', \'w\').write(\'hi\')"'},
            )
        )
        self.assertFalse(denied["ok"])
        self.assertTrue(denied["denied"])
        self.assertEqual(len(prompts), 1)
        self.assertFalse((self.root / "created.txt").exists())

        def allow_prompt(cmd: str, wd: Path) -> bool:
            prompts.append((cmd, wd))
            return True

        tools_allow = WorkspaceTools(self.root, permission_prompt=allow_prompt)
        allowed = json.loads(
            tools_allow.execute(
                "run_command",
                {"command": f'"{sys.executable}" -c "import pathlib; pathlib.Path(\'ok.txt\').write_text(\'done\')"'},
            )
        )
        self.assertTrue(allowed["ok"])
        self.assertEqual(allowed["exit_code"], 0)
        self.assertEqual((self.root / "ok.txt").read_text(encoding="utf-8"), "done")

    def test_blocked_command_does_not_even_prompt(self) -> None:
        called = False

        def prompt(cmd: str, wd: Path) -> bool:
            nonlocal called
            called = True
            return True

        tools = WorkspaceTools(self.root, permission_prompt=prompt)
        res = json.loads(tools.execute("run_command", {"command": "cd .."}))
        self.assertFalse(res["ok"])
        self.assertTrue(res["blocked"])
        self.assertFalse(called)


class LMStudioClientAndAgentTests(unittest.TestCase):
    def test_lm_studio_client_http_roundtrip(self) -> None:
        received_requests: list[tuple[str, str, dict[str, Any] | None]] = []

        class FakeResponse:
            def __init__(self, body: dict[str, Any]) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def fake_urlopen(req: Any, timeout: float = 120.0) -> FakeResponse:
            payload = json.loads(req.data.decode("utf-8")) if req.data else None
            received_requests.append((req.get_method(), req.full_url, payload))
            if req.full_url.endswith("/models"):
                return FakeResponse({"data": [{"id": "qwen2.5-coder"}]})
            return FakeResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Hello from LM Studio!",
                            }
                        }
                    ]
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client = LMStudioClient(base_url="http://localhost:1234/v1")
            self.assertEqual(client.list_models(), ["qwen2.5-coder"])
            msg = client.chat_completion([{"role": "user", "content": "hi"}])
            self.assertEqual(msg["content"], "Hello from LM Studio!")
            self.assertEqual(received_requests[0][0], "GET")
            self.assertEqual(received_requests[-1][0], "POST")
            self.assertEqual(received_requests[-1][2]["model"], "qwen2.5-coder")

    def test_default_permission_prompt(self) -> None:
        root = Path(".").resolve()
        with patch("builtins.input", return_value="y"):
            self.assertTrue(default_permission_prompt("python --version", root))
        with patch("builtins.input", return_value="n"):
            self.assertFalse(default_permission_prompt("python --version", root))
        with patch("builtins.input", return_value=""):
            self.assertFalse(default_permission_prompt("python --version", root))

    def test_lm_studio_connection_error(self) -> None:
        client = LMStudioClient(base_url="http://localhost:1234/v1", model="test", timeout=1.0)
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")):
            with self.assertRaises(LMStudioError):
                client.chat_completion([{"role": "user", "content": "hi"}])

    def test_coding_agent_tool_loop_with_permission_prompt(self) -> None:
        class FakeClient:
            def __init__(self) -> None:
                self.turn = 0

            def chat_completion(
                self,
                messages: list[dict[str, Any]],
                tools: list[dict[str, Any]] | None = None,
            ) -> dict[str, Any]:
                self.turn += 1
                if self.turn == 1:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "greet.py", "content": "print('hello workspace')\n"}
                                    ),
                                },
                            }
                        ],
                    }
                if self.turn == 2:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "run_command",
                                    "arguments": json.dumps({"command": f'"{sys.executable}" greet.py'}),
                                },
                            }
                        ],
                    }
                last_tool = json.loads(messages[-1]["content"])
                return {
                    "role": "assistant",
                    "content": f"Ran greet.py -> {last_tool['stdout'].strip()}",
                }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            prompted: list[str] = []

            def approve(cmd: str, wd: Path) -> bool:
                prompted.append(cmd)
                return True

            tools = WorkspaceTools(root, permission_prompt=approve)
            agent = CodingAgent(FakeClient(), tools, verbose=False)
            reply = agent.run_turn("Create and run greet.py")

            self.assertEqual(reply, "Ran greet.py -> hello workspace")
            self.assertEqual(len(prompted), 1)
            self.assertTrue((root / "greet.py").exists())


if __name__ == "__main__":
    unittest.main()
