# OpenCrowd

OpenCrowd is a lightweight multi-agent orchestration runtime built around one orchestrator, stage planning, worker execution, validation, and compact session memory.

This public repository is intentionally sanitized. It includes only the core runtime, prompt/config templates, a CLI entrypoint, and a small test surface. It does not include private logs, runtime state, credentials, local session artifacts, or internal benchmark outputs.

## What Is Included

- `src/`
  Core runtime, orchestrator, worker execution paths, provider abstraction, session and memory handling.
- `config/`
  Public-safe prompt templates and a default runtime config.
- `scripts/cli.py`
  Simple shim for local CLI execution from source.
- `tests/`
  Core regression tests for session memory and orchestrator/worker coordination.

## What Is Excluded

- Any API keys, tokens, cookies, or personal authentication state
- Runtime logs, session history, memory snapshots, and task artifacts
- Local virtual environments, caches, and machine-specific state
- Internal benchmark results, exploratory notes, and non-core dev outputs

## Quick Start

### 1. Requirements

- Python `3.11+`
- An OpenAI-compatible chat completion endpoint
- A model name available on that endpoint

### 2. Create a Virtual Environment

```bash
cd /path/to/opencrowd
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -e .
```

### 3. Configure the Runtime

OpenCrowd supports two safe setup paths:

#### Option A: Environment variables

```bash
export OPENCROWD_API_KEY="your_api_key"
export OPENCROWD_BASE_URL="https://api.openai.com/v1"
export OPENCROWD_MODEL="gpt-4.1"
```

Optional:

```bash
export OPENCROWD_WORKER_MODEL="gpt-4.1-mini"
export BRAVE_API_KEY="optional_brave_search_key"
```

#### Option B: Local YAML config

Copy the example file and fill in your own values:

```bash
mkdir -p ~/.opencrowd
cp config/llm_config.example.yaml ~/.opencrowd/llm_config.yaml
```

Example schema:

```yaml
api_key: "your_api_key"
base_url: "https://api.openai.com/v1"
model: "gpt-4.1"
model_worker: "gpt-4.1-mini"
```

### 4. Review the System Config

The default runtime config is [config/system_config.yaml](/root/codex/opencrowd-public/config/system_config.yaml:1).

Key paths and behaviors:

- `llm_config_path`
  Where OpenCrowd looks for the YAML model config if environment variables are not provided.
- `runtime_dir`
  Where sessions, state, and task artifacts are written during execution.
- `skillbase_dir`
  Optional directory for local reusable skills.
- `prompt_dir`
  Directory containing orchestrator and worker prompt templates.
- `worker_backend`
  Defaults to `eva`, the local worker execution path included in this repo.

If you want a project-local runtime instead of `~/.opencrowd/runtime`, copy the config and point `runtime_dir` to a repo-local path such as `./.opencrowd/runtime`.

### 5. Run It

Check resolved config and runtime status:

```bash
opencrowd status
opencrowd config show
```

Run a single task:

```bash
opencrowd run "Summarize the repository structure and write a concise plan."
```

Start the interactive REPL:

```bash
opencrowd repl
```

Run in a specific workspace:

```bash
mkdir -p /tmp/opencrowd-demo
opencrowd run --workspace /tmp/opencrowd-demo "Create report.md with a short execution summary."
```

### 6. Run Tests

```bash
pytest -q
```

Or run the main orchestration regression directly:

```bash
pytest tests/test_orchestrator_tool_and_skill_management.py -q
```

## Notes

- If `~/.opencrowd/llm_config.yaml` does not exist, OpenCrowd falls back to `OPENCROWD_API_KEY`, `OPENCROWD_BASE_URL`, and `OPENCROWD_MODEL`.
- The default runtime writes state under `~/.opencrowd/runtime`.
- `BRAVE_API_KEY` is only needed if you want the optional Brave-backed web search tool.
- This repo is source-first. No private runtime history is required to start it from scratch.
