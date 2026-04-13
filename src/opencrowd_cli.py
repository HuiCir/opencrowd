from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import typer

MODULE_DIR = Path(__file__).resolve().parent


def _find_project_root() -> Path:
    candidates = [
        Path.cwd(),
        MODULE_DIR,
        MODULE_DIR.parent,
    ]
    for root in candidates:
        if (root / "src" / "orchestrator_system.py").exists() and (root / "config" / "system_config.yaml").exists():
            return root
    return MODULE_DIR


PROJECT_ROOT = _find_project_root()
SRC_DIR = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, SRC_DIR):
    text = str(candidate)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)


def _resolve_default_config_path() -> Path:
    env_value = os.getenv("OPENCROWD_CONFIG", "").strip()
    if env_value:
        return Path(env_value).expanduser().resolve()

    candidates = [
        Path.cwd() / "config" / "system_config.yaml",
        PROJECT_ROOT / "config" / "system_config.yaml",
        MODULE_DIR / "config" / "system_config.yaml",
        MODULE_DIR / "opencrowd_data" / "config" / "system_config.yaml",
        Path.home() / ".opencrowd" / "system_config.yaml",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    return candidates[-2].resolve()


DEFAULT_CONFIG_PATH = _resolve_default_config_path()
DEVTOOLS_DIR = PROJECT_ROOT / "devtools"

app = typer.Typer(
    name="opencrowd-cli",
    help="OpenCrowd orchestrator CLI",
    no_args_is_help=True,
)
benchmark_app = typer.Typer(help="Run benchmark suites.")
trace_app = typer.Typer(help="Run trace and replay scripts.")
config_app = typer.Typer(help="Inspect orchestrator configuration.")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(trace_app, name="trace")
app.add_typer(config_app, name="config")


def _load_engine_from_config(
    config_path: Path,
    model_key: str | None = None,
    model_name: str | None = None,
    workspace: Path | None = None,
):
    from orchestrator_system import load_engine_from_config

    return load_engine_from_config(config_path, model_key=model_key, model_name=model_name, task_workspace=workspace)


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=_json_default)


def _write_json_out(path: Path | None, value: Any) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump_json(value), encoding="utf-8")


def _run_python_script(script_name: str, extra_args: list[str]) -> None:
    script_path = DEVTOOLS_DIR / script_name
    if not script_path.exists():
        raise typer.BadParameter(f"script not found: {script_path}")
    cmd = [sys.executable, str(script_path), *extra_args]
    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    raise typer.Exit(completed.returncode)


async def _repl_main(
    config_path: Path,
    session_key: str,
    model_key: str | None,
    model_name: str | None,
    workspace: Path | None,
) -> int:
    engine = _load_engine_from_config(config_path, model_key=model_key, model_name=model_name, workspace=workspace)
    await engine.start()

    current_session = session_key
    help_text = """Commands:
  /help                Show this help
  /status              Show orchestrator runtime status
  /session <key>       Switch current conversation session
  /memory              Print long-term memory tail
  /exit                Exit runtime

Any non-command input is treated as a user task and will be orchestrated.
"""

    try:
        print("opencrowd orchestrator is running.")
        print(f"config: {config_path}")
        print(f"session: {current_session}")
        print(help_text)
        while True:
            raw = (await asyncio.to_thread(input, "opencrowd> ")).strip()
            if not raw:
                continue
            if raw == "/help":
                print(help_text)
                continue
            if raw == "/exit":
                break
            if raw == "/status":
                print(_dump_json(engine.status()))
                continue
            if raw == "/memory":
                memory_text = engine.get_memory_text().strip()
                print(memory_text[-2000:] if memory_text else "(empty)")
                continue
            if raw.startswith("/session "):
                next_session = raw.split(" ", 1)[1].strip()
                if not next_session:
                    print("session key cannot be empty")
                    continue
                current_session = next_session
                print(f"switched session -> {current_session}")
                continue

            result = await engine.run_task(session_key=current_session, user_task=raw)
            print(f"task_id: {result.task_id}")
            print(f"success: {result.success}")
            print("answer:")
            print(result.final_answer)
    finally:
        await engine.stop()
    return 0


@app.command("repl")
def repl(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", exists=True, dir_okay=False, readable=True),
    session: str = typer.Option("cli:default", "--session"),
    model_key: str | None = typer.Option(None, "--model-key"),
    model_name: str | None = typer.Option(None, "--model-name"),
    workspace: Path | None = typer.Option(None, "--workspace", file_okay=False, dir_okay=True),
) -> None:
    """Start an interactive orchestrator REPL."""
    raise typer.Exit(asyncio.run(_repl_main(config, session, model_key, model_name, workspace)))


@app.command("run")
def run_task_command(
    task: str = typer.Argument(..., help="User task to execute."),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", exists=True, dir_okay=False, readable=True),
    session: str = typer.Option("cli:default", "--session"),
    model_key: str | None = typer.Option(None, "--model-key"),
    model_name: str | None = typer.Option(None, "--model-name"),
    workspace: Path | None = typer.Option(None, "--workspace", file_okay=False, dir_okay=True),
    json_out: Path | None = typer.Option(None, "--json-out", dir_okay=False),
) -> None:
    """Run one orchestrated task and print the final answer."""

    async def _run() -> int:
        engine = _load_engine_from_config(config, model_key=model_key, model_name=model_name, workspace=workspace)
        await engine.start()
        try:
            result = await engine.run_task(session_key=session, user_task=task)
        finally:
            await engine.stop()
        _write_json_out(json_out, result)
        print(f"task_id: {result.task_id}")
        print(f"success: {result.success}")
        print(result.final_answer)
        return 0 if result.success else 1

    raise typer.Exit(asyncio.run(_run()))


@app.command("status")
def status_command(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", exists=True, dir_okay=False, readable=True),
    model_key: str | None = typer.Option(None, "--model-key"),
    model_name: str | None = typer.Option(None, "--model-name"),
) -> None:
    """Show orchestrator runtime status."""
    engine = _load_engine_from_config(config, model_key=model_key, model_name=model_name)
    print(_dump_json(engine.status()))


@app.command("memory")
def memory_command(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", exists=True, dir_okay=False, readable=True),
    tail_chars: int = typer.Option(2000, "--tail-chars", min=1),
    model_key: str | None = typer.Option(None, "--model-key"),
    model_name: str | None = typer.Option(None, "--model-name"),
) -> None:
    """Print the tail of long-term memory."""
    engine = _load_engine_from_config(config, model_key=model_key, model_name=model_name)
    memory_text = engine.get_memory_text().strip()
    print(memory_text[-tail_chars:] if memory_text else "(empty)")


@config_app.command("show")
def show_config(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", exists=True, dir_okay=False, readable=True),
    model_key: str | None = typer.Option(None, "--model-key"),
    model_name: str | None = typer.Option(None, "--model-name"),
) -> None:
    """Show resolved config path and current status view."""
    engine = _load_engine_from_config(config, model_key=model_key, model_name=model_name)
    payload = {
        "config_path": str(config),
        "status": engine.status(),
    }
    print(_dump_json(payload))


@benchmark_app.command("workers")
def benchmark_workers(
    mode: str = typer.Option("both", "--mode"),
    case: list[str] | None = typer.Option(None, "--case"),
    model: list[str] | None = typer.Option(None, "--model"),
    worker_backend: list[str] | None = typer.Option(None, "--worker-backend"),
    output: Path = typer.Option(Path("/tmp/worker_model_case_benchmark.json"), "--output", dir_okay=False),
    timeout_sec: int = typer.Option(900, "--timeout-sec", min=1),
) -> None:
    """Run worker-model benchmarks."""
    args = ["--mode", mode, "--output", str(output), "--timeout-sec", str(timeout_sec)]
    if case:
        args.extend(["--cases", *case])
    if model:
        args.extend(["--models", *model])
    if worker_backend:
        args.extend(["--worker-backends", *worker_backend])
    _run_python_script("benchmarks/benchmark_worker_models.py", args)


@benchmark_app.command("skills")
def benchmark_skills(
    tasks_root: Path = typer.Option(PROJECT_ROOT / "skillsbench" / "tasks", "--tasks-root"),
    skill_root: list[Path] | None = typer.Option(None, "--skill-root"),
    multi_limit: int = typer.Option(6, "--multi-limit", min=1),
    json_out: Path | None = typer.Option(None, "--json-out", dir_okay=False),
    details_limit: int = typer.Option(12, "--details-limit", min=1),
) -> None:
    """Run skill-matching benchmark."""
    args = [
        "--tasks-root",
        str(tasks_root),
        "--multi-limit",
        str(multi_limit),
        "--details-limit",
        str(details_limit),
    ]
    for item in skill_root or []:
        args.extend(["--skill-root", str(item)])
    if json_out is not None:
        args.extend(["--json-out", str(json_out)])
    _run_python_script("benchmarks/benchmark_skill_matching.py", args)


@benchmark_app.command("lite-task")
def benchmark_lite_task(
    case: list[str] | None = typer.Option(None, "--case"),
    model: str = typer.Option("", "--model"),
    worker_backend: str = typer.Option("eva", "--worker-backend"),
    output: Path = typer.Option(Path("/tmp/opencrowd_lite_bench_task_skills.json"), "--output", dir_okay=False),
    timeout_sec: int = typer.Option(900, "--timeout-sec", min=1),
) -> None:
    """Run the 5-case lite-bench task-skill suite with task-provided skills only."""
    args = [
        "--worker-backend",
        worker_backend,
        "--output",
        str(output),
        "--timeout-sec",
        str(timeout_sec),
    ]
    if model:
        args.extend(["--model", model])
    if case:
        args.extend(["--cases", *case])
    _run_python_script("benchmarks/benchmark_lite_bench_task_skills.py", args)


@trace_app.command("exploratory")
def trace_exploratory(
    case: str = typer.Option("fix-visual-stability", "--case"),
    max_rounds: int = typer.Option(2, "--max-rounds", min=1),
    output: Path = typer.Option(Path("/tmp/opencrowd_exploratory_trace.json"), "--output", dir_okay=False),
) -> None:
    """Run one exploratory trace case."""
    _run_python_script(
        "traces/run_exploratory_trace.py",
        ["--case", case, "--max-rounds", str(max_rounds), "--output", str(output)],
    )


@trace_app.command("human-five")
def trace_human_five(
    case: str = typer.Option("offer-letter-generator", "--case"),
    output: Path = typer.Option(Path("/tmp/opencrowd_human5_trace.json"), "--output", dir_okay=False),
    max_parallel_bots: int = typer.Option(1, "--max-parallel-bots", min=1),
) -> None:
    """Run the five-turn human trace."""
    _run_python_script(
        "traces/run_human_five_turn_trace.py",
        ["--case", case, "--output", str(output), "--max-parallel-bots", str(max_parallel_bots)],
    )


@trace_app.command("human-stress")
def trace_human_stress(
    case: str = typer.Option("offer-letter-generator", "--case"),
    turns: int = typer.Option(5, "--turns", min=1),
    output: Path = typer.Option(Path("/tmp/opencrowd_human_stress_trace.json"), "--output", dir_okay=False),
    max_parallel_bots: int = typer.Option(1, "--max-parallel-bots", min=1),
) -> None:
    """Run the human stress trace."""
    _run_python_script(
        "traces/run_human_stress_trace.py",
        [
            "--case",
            case,
            "--turns",
            str(turns),
            "--output",
            str(output),
            "--max-parallel-bots",
            str(max_parallel_bots),
        ],
    )


@trace_app.command("replay-three")
def trace_replay_three(
    case: list[str] | None = typer.Option(None, "--case"),
    output: Path = typer.Option(Path("/tmp/opencrowd_three_case_replay.json"), "--output", dir_okay=False),
) -> None:
    """Run three-case replay."""
    args = ["--output", str(output)]
    if case:
        args.extend(["--cases", *case])
    _run_python_script("traces/run_three_case_replay.py", args)


if __name__ == "__main__":
    app()
