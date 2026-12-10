# Local Coding Agent (LM Studio)

A zero-dependency Python coding agent that connects to a local **LM Studio** server, confines all file and command operations to the current directory, and prompts the user for permission before executing any shell command.

## Features

- **LM Studio integration** ([lm_client.py](lm_client.py)): Communicates with LM Studio's OpenAI-compatible local REST API (`http://localhost:1234/v1`) using Python's standard library (`urllib.request`), with automatic model discovery from `/v1/models`.
- **Current-directory confinement** ([sandbox.py](sandbox.py)):
  - All file tools (`list_files`, `read_file`, `write_file`, `edit_file`, `delete_file`) resolve paths and symlinks strictly within the workspace root and reject `..` traversal, home/environment expansions, or external paths.
  - All `run_command` commands run with `cwd` set to the workspace root and pass a pre-execution validator that blocks directory changes (`cd`, `pushd`, `Set-Location`), `..` traversal, external/home/env paths, redirections outside the workspace, subshells, and nested shells.
- **Explicit permission prompt** ([sandbox.py](sandbox.py), [tools.py](tools.py)): Before executing any validated shell command, the agent prints the working directory and exact command and asks `Execute this command? [y/N]:`.

## Usage

1. Start **LM Studio**, load a tool-capable coding model (for example, Qwen2.5-Coder or Llama 3.x Instruct), and start the **Local Server** (default port `1234`).
2. Run the agent in the directory you want it to work on:

```bash
python agent.py
```

Optional flags:

```bash
python agent.py --base-url http://localhost:1234/v1 --model your-model-id --workdir .
python agent.py -p "Create a hello.py script and run it"
```

Interactive commands:

- `/help` — Show available slash commands
- `/models` — List models currently loaded in LM Studio
- `/reset` — Clear conversation history
- `/exit` — Quit the agent

## Running Tests

```bash
python -m unittest discover -s tests -v
```
