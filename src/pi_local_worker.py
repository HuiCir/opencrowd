from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Import UTF-8 safe I/O utilities
try:
    from utils.io_helpers import read_text_safe, write_text_safe, subprocess_run_utf8
except ImportError:
    # Fallback if io_helpers not available
    def read_text_safe(path, encoding='utf-8'):
        return Path(path).read_text(encoding=encoding)
    
    def write_text_safe(path, content, encoding='utf-8', mkdir_parents=True):
        if mkdir_parents:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content, encoding=encoding)
    
    def subprocess_run_utf8(*args, **kwargs):
        kwargs.setdefault('encoding', 'utf-8')
        kwargs.setdefault('errors', 'replace')
        return subprocess.run(*args, **kwargs)

from opencrowd_runtime.tools.base import Tool
from opencrowd_runtime.tools.registry import ToolRegistry
from opencrowd_runtime.tools.web import WebFetchTool, WebSearchTool


def clip_text(value: Any, limit: int = 240) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def estimate_tokens(text: Any) -> int:
    if text is None:
        return 0
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False)
        except Exception:
            text = str(text)
    text = str(text)
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def extract_root_paths(text: str) -> list[str]:
    if not text:
        return []
    found = re.findall(r"(/(?:root|app)/[^\s`\"'(),;，。；：]+)", text)
    cleaned: list[str] = []
    for item in found:
        value = item.strip().rstrip(".，。；：")
        if value and value not in cleaned:
            cleaned.append(value)
    return cleaned


def looks_like_error_text(text: str) -> bool:
    if not text:
        return False
    low = text.strip().lower()
    markers = [
        "error:",
        "exception",
        "traceback",
        "quota exceeded",
        "timed out",
        "timeout",
        "not found",
        "failed",
        "invalid",
        "blocked",
    ]
    return any(marker in low for marker in markers)


def looks_like_incomplete_progress(text: str) -> bool:
    if not text:
        return False
    low = text.strip().lower()
    markers = [
        "searching",
        "looking for",
        "checking",
        "loading",
        "inspecting",
        "exploring",
        "let me",
        "i need to",
        "first, let me",
    ]
    return any(low.startswith(marker) or marker in low for marker in markers)


def parse_validation_signal(text: str) -> dict[str, str]:
    raw = str(text or "")
    result_match = re.search(r"VALIDATION_RESULT:\s*(passed|failed|soft_fail)", raw, re.IGNORECASE)
    summary_match = re.search(r"VALIDATION_SUMMARY:\s*(.+)", raw, re.IGNORECASE)
    notes_match = re.search(r"VALIDATION_NOTES:\s*(.+)", raw, re.IGNORECASE)
    return {
        "result": str(result_match.group(1)).strip().lower() if result_match else "",
        "summary": str(summary_match.group(1)).strip() if summary_match else "",
        "notes": str(notes_match.group(1)).strip() if notes_match else "",
    }


def _strip_frontmatter(content: str) -> str:
    if content.startswith("---"):
        match = re.match(r"^---\n.*?\n---\n?", content, flags=re.S)
        if match:
            return content[match.end():].strip()
    return content.strip()


def _parse_skill_metadata(skill_md: Path) -> tuple[str, str]:
    # Use UTF-8 safe read to prevent encoding issues on Windows
    raw = read_text_safe(skill_md)
    body = raw
    name = skill_md.parent.name
    description = ""
    if raw.startswith("---"):
        match = re.match(r"^---\n(.*?)\n---\n?(.*)$", raw, flags=re.S)
        if match:
            frontmatter = match.group(1)
            body = match.group(2)
            name_match = re.search(r"^name:\s*(.+)$", frontmatter, flags=re.M)
            desc_match = re.search(r"^description:\s*(.+)$", frontmatter, flags=re.M)
            if name_match:
                name = name_match.group(1).strip()
            if desc_match:
                description = desc_match.group(1).strip()
    if not description:
        for line in _strip_frontmatter(body).splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                description = stripped
                break
    return name, clip_text(description, 420)


def discover_openclaw_skill_roots() -> list[Path]:
    roots: list[Path] = []
    env_path = os.getenv("OPENCLAW_SKILLS_DIR", "").strip()
    if env_path:
        path = Path(env_path).expanduser().resolve()
        if path.exists():
            roots.append(path)
    which = shutil.which("openclaw")
    if which:
        candidate = Path(which).resolve().parent / ".." / "lib" / "node_modules" / "openclaw" / "skills"
        candidate = candidate.resolve()
        if candidate.exists() and candidate not in roots:
            roots.append(candidate)
    return roots


@dataclass
class SkillReference:
    name: str
    description: str
    file_path: str
    source: str


def build_skill_snapshot(
    *,
    workspace_skill_paths: dict[str, Path],
    extra_skill_roots: list[Path] | None = None,
    max_workspace_skills: int = 8,
    max_reference_skills: int = 0,
) -> tuple[str, list[SkillReference]]:
    refs: dict[str, SkillReference] = {}

    def _register(skill_md: Path, source: str) -> None:
        if not skill_md.exists():
            return
        try:
            name, description = _parse_skill_metadata(skill_md)
        except Exception:
            return
        key = re.sub(r"[^a-z0-9_]", "", name.strip().lower().replace("-", "_").replace(" ", "_"))
        if not key:
            return
        refs.setdefault(
            key,
            SkillReference(
                name=name,
                description=description,
                file_path=str(skill_md),
                source=source,
            ),
        )

    for name, path in workspace_skill_paths.items():
        _register(path / "SKILL.md", "workspace")

    for root in extra_skill_roots or []:
        if not root.exists():
            continue
        for skill_md in sorted(root.glob("*/SKILL.md")):
            _register(skill_md, "reference")

    workspace_refs = sorted(
        [item for item in refs.values() if item.source == "workspace"],
        key=lambda item: item.name.lower(),
    )
    reference_refs = sorted(
        [item for item in refs.values() if item.source != "workspace"],
        key=lambda item: item.name.lower(),
    )
    ordered = [
        *workspace_refs[: max(1, int(max_workspace_skills or 1))],
        *reference_refs[: max(0, int(max_reference_skills or 0))],
    ]
    if not ordered:
        return "[No skills available]", []

    omitted_count = max(0, len(workspace_refs) - len(workspace_refs[: max(1, int(max_workspace_skills or 1))])) + max(
        0,
        len(reference_refs) - len(reference_refs[: max(0, int(max_reference_skills or 0))]),
    )

    prompt = [
        "The following installed skills provide specialized instructions for specific tasks.",
        "Use the read tool to load a skill's file when the task matches its description.",
        "When a skill file references a relative path, resolve it against the skill directory (parent of SKILL.md / dirname of the path) and use that absolute path in tool commands.",
        "",
        "<available_skills>",
    ]
    for item in ordered:
        prompt.extend(
            [
                "  <skill>",
                f"    <name>{item.name}</name>",
                f"    <description>{item.description}</description>",
                f"    <location>{item.file_path}</location>",
                "  </skill>",
            ]
        )
    prompt.append("</available_skills>")
    if omitted_count:
        prompt.append(f"[{omitted_count} additional skills omitted from this prompt snapshot]")
    return "\n".join(prompt), ordered


_CORE_TOOL_SUMMARIES = {
    "read": "Read file contents",
    "write": "Create or overwrite files",
    "edit": "Make precise edits to files",
    "apply_patch": "Apply multi-file patches",
    "grep": "Search file contents for patterns",
    "find": "Find files by glob pattern",
    "ls": "List directory contents",
    "exec": "Run shell commands (supports timeout and background execution)",
    "process": "Manage background exec sessions",
    "web_search": "Search the web. Returns titles, URLs, and snippets.",
    "web_fetch": "Fetch URL and extract readable content (HTML to markdown/text).",
    "session_status": "Show current worker runtime status, usage, and tracked artifacts",
}


def _build_progressive_capsule(text: str, *, limit: int = 520, max_lines: int = 6) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    lines: list[str] = []
    in_code = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        normalized = stripped.lstrip("#").strip() if stripped.startswith("#") else stripped
        if normalized.startswith("- "):
            normalized = normalized[2:].strip()
        if not normalized:
            continue
        lines.append(normalized)
        if len(lines) >= max_lines:
            break
    return clip_text(" | ".join(lines) or raw, limit)


def build_local_pi_system_prompt(
    *,
    workspace_dir: Path,
    tool_names: list[str],
    tool_summaries: dict[str, str],
    skills_prompt: str,
    runtime_info: dict[str, Any],
    worker_protocol_text: str,
    worker_skill_context: str,
) -> str:
    available = [name for name in tool_names if name]
    tool_lines: list[str] = []
    seen: set[str] = set()
    ordered_names = [
        "read",
        "write",
        "edit",
        "apply_patch",
        "grep",
        "find",
        "ls",
        "exec",
        "process",
        "web_search",
        "web_fetch",
        "session_status",
    ]
    for name in ordered_names + sorted(name for name in available if name not in ordered_names):
        if name in seen or name not in available:
            continue
        seen.add(name)
        summary = clip_text(tool_summaries.get(name) or _CORE_TOOL_SUMMARIES.get(name, ""), 220)
        tool_lines.append(f"- {name}: {summary}" if summary else f"- {name}")

    runtime_line = " | ".join(
        part
        for part in [
            f"agent={runtime_info.get('agent_id', '')}" if runtime_info.get("agent_id") else "",
            f"model={runtime_info.get('model', '')}" if runtime_info.get("model") else "",
            f"default_model={runtime_info.get('default_model', '')}" if runtime_info.get("default_model") else "",
            f"workspace={workspace_dir}",
            f"shell={runtime_info.get('shell', '')}" if runtime_info.get("shell") else "",
            f"thinking={runtime_info.get('thinking', 'off')}",
        ]
        if part
    )
    lines = [
        "You are OpenCrowd's local Pi-style worker.",
        "",
        "## Tooling",
        "Use the available tools directly for inspection, edits, commands, focused web lookup, and background work.",
        "\n".join(tool_lines),
        "",
        "## Execution Rules",
        "- Tool names are case-sensitive. Prefer tools over prose.",
        "- Keep narration minimal and do not stop at planning when edits or outputs are required.",
        "- For longer commands, prefer `exec` with `yield_ms` or background `process` polling.",
        "- Do not claim success when required artifacts or delivery bundle files are missing.",
        "- Prefer one focused write/edit step followed by one focused validation step.",
        "",
        "## Skills (mandatory)",
        "- First inspect <available_skills>, then read the most relevant SKILL.md when the task matches it.",
        "- Resolve relative skill paths against the skill directory and reuse bundled scripts/templates before reimplementing logic.",
        "- If inherited bundle skills are already installed in the worker workspace, treat them as your default implementation baseline and invoke/adapt them before writing one-off replacements.",
        "- When you improve a reusable workflow, reflect that improvement in the current delivery bundle so later Evolver turns inherit it automatically.",
        "- If no skill clearly applies, continue without loading extra skill files.",
        skills_prompt,
        "",
        "## Workspace",
        f"- worker_workspace={workspace_dir}",
        "- Treat /app and /root as task-facing roots when the stage already references them.",
        "- Consult the payload file when you need exact structured metadata, repair hints, or defect history.",
        "",
        "## OpenCrowd Worker Protocol",
        worker_protocol_text.strip() or "- No extra worker protocol loaded.",
    ]
    if worker_skill_context.strip():
        lines.extend(
            [
                "",
                "## Loaded Worker Skill Context",
                worker_skill_context.strip(),
            ]
        )
    lines.extend(
        [
            "",
            "## Runtime",
            f"- {runtime_line}",
            "- Validation stages must end with:",
            "  VALIDATION_RESULT: passed|failed|soft_fail",
            "  VALIDATION_SUMMARY: one short sentence",
            "  VALIDATION_NOTES: concise issue list or 'none'",
        ]
    )
    return "\n".join(line for line in lines if line)


def _json_error(message: str) -> str:
    return f"Error: {message}"


def _ensure_within_allowed_roots(path: Path, allowed_roots: list[Path]) -> None:
    resolved = path.resolve()
    for root in allowed_roots:
        root_resolved = root.resolve()
        try:
            resolved.relative_to(root_resolved)
            return
        except ValueError:
            continue
    raise PermissionError(f"path {resolved} is outside allowed roots")


def _resolve_runtime_path(path_str: str, *, default_cwd: Path, allowed_roots: list[Path]) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (default_cwd / path).resolve()
    else:
        path = path.resolve()
    _ensure_within_allowed_roots(path, allowed_roots)
    return path


async def _run_command(
    command: str,
    *,
    cwd: Path,
    timeout_sec: int,
) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, f"TIMEOUT: {command}"
    stdout = out.decode("utf-8", errors="replace") if out else ""
    stderr = err.decode("utf-8", errors="replace") if err else ""
    text = stdout + (("\nSTDERR:\n" + stderr) if stderr.strip() else "")
    if proc.returncode != 0:
        text += f"\nEXIT_CODE: {proc.returncode}"
    if len(text) > 12000:
        text = text[:12000] + "\n...(truncated)"
    return proc.returncode, text or "(no output)"


@dataclass
class ManagedProcess:
    session_id: str
    command: str
    cwd: str
    process: asyncio.subprocess.Process
    created_at: float = field(default_factory=time.time)
    completed_output: str = ""
    completed_rc: int | None = None


class ProcessRegistry:
    def __init__(self) -> None:
        self._items: dict[str, ManagedProcess] = {}

    async def spawn(self, command: str, *, cwd: Path) -> ManagedProcess:
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        item = ManagedProcess(
            session_id=uuid.uuid4().hex[:12],
            command=command,
            cwd=str(cwd),
            process=process,
        )
        self._items[item.session_id] = item
        return item

    async def _collect_if_done(self, item: ManagedProcess) -> None:
        if item.completed_rc is not None:
            return
        if item.process.returncode is None:
            return
        out, err = await item.process.communicate()
        stdout = out.decode("utf-8", errors="replace") if out else ""
        stderr = err.decode("utf-8", errors="replace") if err else ""
        text = stdout + (("\nSTDERR:\n" + stderr) if stderr.strip() else "")
        if item.process.returncode != 0:
            text += f"\nEXIT_CODE: {item.process.returncode}"
        item.completed_output = text or "(no output)"
        item.completed_rc = item.process.returncode

    async def poll(self, session_id: str, timeout_ms: int = 0) -> str:
        item = self._items.get(session_id)
        if item is None:
            return _json_error(f"unknown process session_id={session_id}")
        if item.process.returncode is None and timeout_ms > 0:
            try:
                await asyncio.wait_for(item.process.wait(), timeout=max(0, timeout_ms) / 1000.0)
            except asyncio.TimeoutError:
                pass
        if item.process.returncode is None:
            return json.dumps(
                {
                    "session_id": session_id,
                    "status": "running",
                    "command": item.command,
                    "cwd": item.cwd,
                },
                ensure_ascii=False,
            )
        await self._collect_if_done(item)
        return json.dumps(
            {
                "session_id": session_id,
                "status": "completed",
                "return_code": item.completed_rc,
                "output": clip_text(item.completed_output, 8000),
            },
            ensure_ascii=False,
        )

    async def terminate(self, session_id: str) -> str:
        item = self._items.get(session_id)
        if item is None:
            return _json_error(f"unknown process session_id={session_id}")
        if item.process.returncode is None:
            item.process.terminate()
            try:
                await asyncio.wait_for(item.process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                item.process.kill()
                await item.process.wait()
        await self._collect_if_done(item)
        return json.dumps(
            {
                "session_id": session_id,
                "status": "terminated",
                "return_code": item.completed_rc,
            },
            ensure_ascii=False,
        )

    async def write(self, session_id: str, data: str) -> str:
        item = self._items.get(session_id)
        if item is None:
            return _json_error(f"unknown process session_id={session_id}")
        if item.process.returncode is not None:
            return _json_error(f"process {session_id} is not running")
        if item.process.stdin is None:
            return _json_error(f"process {session_id} has no stdin")
        item.process.stdin.write(data.encode("utf-8"))
        await item.process.stdin.drain()
        return json.dumps({"session_id": session_id, "status": "input_sent"}, ensure_ascii=False)

    async def list(self) -> str:
        rows = []
        for item in self._items.values():
            rows.append(
                {
                    "session_id": item.session_id,
                    "status": "running" if item.process.returncode is None else "completed",
                    "command": item.command,
                    "cwd": item.cwd,
                }
            )
        return json.dumps(rows, ensure_ascii=False)


class PiReadTool(Tool):
    def __init__(self, *, default_cwd: Path, allowed_roots: list[Path]) -> None:
        self.default_cwd = default_cwd
        self.allowed_roots = allowed_roots

    @property
    def name(self) -> str:
        return "read"

    @property
    def description(self) -> str:
        return "Read file contents from disk."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to read"},
            },
            "required": ["path"],
        }

    async def execute(self, path: str, **kwargs: Any) -> str:
        try:
            file_path = _resolve_runtime_path(path, default_cwd=self.default_cwd, allowed_roots=self.allowed_roots)
            if not file_path.exists():
                return _json_error(f"file not found: {path}")
            if not file_path.is_file():
                return _json_error(f"not a file: {path}")
            content = file_path.read_text(encoding="utf-8")
            if len(content) > 128000:
                content = content[:128000] + "\n...(truncated)"
            return content
        except Exception as exc:
            return _json_error(str(exc))


class PiWriteTool(Tool):
    def __init__(self, *, default_cwd: Path, allowed_roots: list[Path]) -> None:
        self.default_cwd = default_cwd
        self.allowed_roots = allowed_roots

    @property
    def name(self) -> str:
        return "write"

    @property
    def description(self) -> str:
        return "Create or overwrite a file with full content."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        }

    async def execute(self, path: str, content: str, **kwargs: Any) -> str:
        try:
            file_path = _resolve_runtime_path(path, default_cwd=self.default_cwd, allowed_roots=self.allowed_roots)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")
            return f"WROTE {file_path} bytes={len(content.encode('utf-8'))}"
        except Exception as exc:
            return _json_error(str(exc))


class PiEditTool(Tool):
    def __init__(self, *, default_cwd: Path, allowed_roots: list[Path]) -> None:
        self.default_cwd = default_cwd
        self.allowed_roots = allowed_roots

    @property
    def name(self) -> str:
        return "edit"

    @property
    def description(self) -> str:
        return "Replace exact text within an existing file."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        }

    async def execute(self, path: str, old_text: str, new_text: str, **kwargs: Any) -> str:
        try:
            file_path = _resolve_runtime_path(path, default_cwd=self.default_cwd, allowed_roots=self.allowed_roots)
            if not file_path.exists():
                return _json_error(f"file not found: {path}")
            content = file_path.read_text(encoding="utf-8")
            if old_text not in content:
                return _json_error(f"old_text not found in {file_path}")
            count = content.count(old_text)
            if count > 1:
                return _json_error(f"old_text appears {count} times in {file_path}; provide more context")
            file_path.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
            return f"EDITED {file_path}"
        except Exception as exc:
            return _json_error(str(exc))


class PiApplyPatchTool(Tool):
    def __init__(self, *, default_cwd: Path) -> None:
        self.default_cwd = default_cwd

    @property
    def name(self) -> str:
        return "apply_patch"

    @property
    def description(self) -> str:
        return "Apply a multi-file patch using apply_patch."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "patch": {"type": "string", "description": "Full apply_patch patch text"},
            },
            "required": ["patch"],
        }

    async def execute(self, patch: str, **kwargs: Any) -> str:
        try:
            proc = await asyncio.create_subprocess_exec(
                "apply_patch",
                cwd=str(self.default_cwd),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await proc.communicate(input=patch.encode("utf-8"))
            stdout = out.decode("utf-8", errors="replace") if out else ""
            stderr = err.decode("utf-8", errors="replace") if err else ""
            text = stdout + (("\nSTDERR:\n" + stderr) if stderr.strip() else "")
            if proc.returncode != 0:
                text += f"\nEXIT_CODE: {proc.returncode}"
            return text or "(no output)"
        except Exception as exc:
            return _json_error(str(exc))


class PiGrepTool(Tool):
    def __init__(self, *, default_cwd: Path, allowed_roots: list[Path]) -> None:
        self.default_cwd = default_cwd
        self.allowed_roots = allowed_roots

    @property
    def name(self) -> str:
        return "grep"

    @property
    def description(self) -> str:
        return "Search file contents for a pattern."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
            },
            "required": ["pattern"],
        }

    async def execute(self, pattern: str, path: str = ".", glob: str = "", **kwargs: Any) -> str:
        try:
            search_root = _resolve_runtime_path(path or ".", default_cwd=self.default_cwd, allowed_roots=self.allowed_roots)
            rg = shutil.which("rg")
            if rg:
                command = [rg, "-n", pattern, str(search_root)]
                if glob.strip():
                    command.extend(["-g", glob.strip()])
                proc = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, err = await proc.communicate()
                stdout = out.decode("utf-8", errors="replace") if out else ""
                stderr = err.decode("utf-8", errors="replace") if err else ""
                text = stdout or stderr or "(no matches)"
                return clip_text(text, 12000)
            results: list[str] = []
            regex = re.compile(pattern)
            candidates = search_root.rglob(glob.strip() or "*")
            for item in candidates:
                if not item.is_file():
                    continue
                try:
                    for index, line in enumerate(item.read_text(encoding="utf-8").splitlines(), start=1):
                        if regex.search(line):
                            results.append(f"{item}:{index}:{line}")
                            if len(results) >= 120:
                                break
                except Exception:
                    continue
                if len(results) >= 120:
                    break
            return "\n".join(results) if results else "(no matches)"
        except Exception as exc:
            return _json_error(str(exc))


class PiFindTool(Tool):
    def __init__(self, *, default_cwd: Path, allowed_roots: list[Path]) -> None:
        self.default_cwd = default_cwd
        self.allowed_roots = allowed_roots

    @property
    def name(self) -> str:
        return "find"

    @property
    def description(self) -> str:
        return "Find files by glob pattern."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        }

    async def execute(self, pattern: str, path: str = ".", **kwargs: Any) -> str:
        try:
            root = _resolve_runtime_path(path or ".", default_cwd=self.default_cwd, allowed_roots=self.allowed_roots)
            hits = [str(item) for item in sorted(root.rglob(pattern)) if item.exists()]
            return "\n".join(hits[:400]) if hits else "(no matches)"
        except Exception as exc:
            return _json_error(str(exc))


class PiListTool(Tool):
    def __init__(self, *, default_cwd: Path, allowed_roots: list[Path]) -> None:
        self.default_cwd = default_cwd
        self.allowed_roots = allowed_roots

    @property
    def name(self) -> str:
        return "ls"

    @property
    def description(self) -> str:
        return "List directory contents."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"path": {"type": "string"}},
        }

    async def execute(self, path: str = ".", **kwargs: Any) -> str:
        try:
            root = _resolve_runtime_path(path or ".", default_cwd=self.default_cwd, allowed_roots=self.allowed_roots)
            if not root.exists():
                return _json_error(f"path not found: {root}")
            if not root.is_dir():
                return _json_error(f"not a directory: {root}")
            lines = []
            for item in sorted(root.iterdir()):
                prefix = "d" if item.is_dir() else "f"
                lines.append(f"{prefix} {item.name}")
            return "\n".join(lines) if lines else "(empty)"
        except Exception as exc:
            return _json_error(str(exc))


class PiExecTool(Tool):
    def __init__(
        self,
        *,
        default_cwd: Path,
        process_registry: ProcessRegistry,
        default_timeout_sec: int,
    ) -> None:
        self.default_cwd = default_cwd
        self.process_registry = process_registry
        self.default_timeout_sec = default_timeout_sec

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return "Run shell commands. Supports timeout, working_dir, and background execution."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_dir": {"type": "string"},
                "timeout_sec": {"type": "integer", "minimum": 1},
                "yield_ms": {"type": "integer", "minimum": 0},
                "background": {"type": "boolean"},
                "pty": {"type": "boolean"},
            },
            "required": ["command"],
        }

    async def execute(
        self,
        command: str,
        working_dir: str = "",
        timeout_sec: int | None = None,
        yield_ms: int = 0,
        background: bool = False,
        pty: bool = False,
        **kwargs: Any,
    ) -> str:
        del pty
        cwd = Path(working_dir).expanduser() if working_dir else self.default_cwd
        if not cwd.is_absolute():
            cwd = (self.default_cwd / cwd).resolve()
        if background:
            item = await self.process_registry.spawn(command, cwd=cwd)
            return json.dumps(
                {
                    "session_id": item.session_id,
                    "status": "running",
                    "command": command,
                    "cwd": str(cwd),
                },
                ensure_ascii=False,
            )
        if yield_ms > 0:
            item = await self.process_registry.spawn(command, cwd=cwd)
            try:
                await asyncio.wait_for(item.process.wait(), timeout=yield_ms / 1000.0)
            except asyncio.TimeoutError:
                return json.dumps(
                    {
                        "session_id": item.session_id,
                        "status": "running",
                        "command": command,
                        "cwd": str(cwd),
                    },
                    ensure_ascii=False,
                )
            return await self.process_registry.poll(item.session_id)
        rc, out = await _run_command(command, cwd=cwd, timeout_sec=int(timeout_sec or self.default_timeout_sec))
        if rc == 0:
            return out
        return out


class PiProcessTool(Tool):
    def __init__(self, registry: ProcessRegistry) -> None:
        self.registry = registry

    @property
    def name(self) -> str:
        return "process"

    @property
    def description(self) -> str:
        return "Manage background exec sessions."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "poll", "write", "terminate"]},
                "session_id": {"type": "string"},
                "input": {"type": "string"},
                "timeout_ms": {"type": "integer", "minimum": 0},
            },
            "required": ["action"],
        }

    async def execute(
        self,
        action: str,
        session_id: str = "",
        input: str = "",
        timeout_ms: int = 0,
        **kwargs: Any,
    ) -> str:
        if action == "list":
            return await self.registry.list()
        if action == "poll":
            if not session_id:
                return _json_error("session_id is required for process poll")
            return await self.registry.poll(session_id, timeout_ms=timeout_ms)
        if action == "write":
            if not session_id:
                return _json_error("session_id is required for process write")
            return await self.registry.write(session_id, input)
        if action == "terminate":
            if not session_id:
                return _json_error("session_id is required for process terminate")
            return await self.registry.terminate(session_id)
        return _json_error(f"unsupported process action={action}")


class PiSessionStatusTool(Tool):
    def __init__(self, state_ref: dict[str, Any]) -> None:
        self.state_ref = state_ref

    @property
    def name(self) -> str:
        return "session_status"

    @property
    def description(self) -> str:
        return "Show current worker runtime status, usage, and tracked artifacts."

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        payload = {
            "turn": self.state_ref.get("turn", 0),
            "usage": self.state_ref.get("usage", {}),
            "tracked_artifacts": self.state_ref.get("artifacts", []),
            "default_cwd": str(self.state_ref.get("default_cwd", "")),
            "workspace": str(self.state_ref.get("workspace", "")),
        }
        return json.dumps(payload, ensure_ascii=False)


@dataclass
class LocalPiRunResult:
    success: bool
    summary: str
    artifacts: list[str]
    trace_steps: list[dict[str, Any]]
    raw_output: str
    error: str
    validation_status: str
    usage: dict[str, int]
    usage_source: str
    turn_count: int


class LocalPiExecutionUnit:
    def __init__(
        self,
        *,
        provider: Any,
        model: str,
        system_prompt: str,
        workspace: Path,
        default_cwd: Path,
        expected_outputs: list[str],
        delivery_contract: dict[str, Any] | None,
        max_turns: int,
        max_tokens: int,
        temperature: float | None,
        llm_timeout_sec: int,
        command_timeout_sec: int,
        worker_id: str,
        extra_allowed_roots: list[Path] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.system_prompt = system_prompt
        self.workspace = workspace
        self.default_cwd = default_cwd
        self.expected_outputs = [str(Path(path)) for path in expected_outputs if str(path).strip()]
        self.delivery_contract = delivery_contract or {}
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.llm_timeout_sec = llm_timeout_sec
        self.command_timeout_sec = command_timeout_sec
        self.worker_id = worker_id
        self.process_registry = ProcessRegistry()
        self.runtime_state: dict[str, Any] = {
            "turn": 0,
            "usage": {},
            "artifacts": [],
            "default_cwd": str(default_cwd),
            "workspace": str(workspace),
            "delivery_contract": dict(self.delivery_contract),
        }
        allowed_roots: list[Path] = [workspace, default_cwd, Path("/app"), Path("/root")]
        for root in extra_allowed_roots or []:
            allowed_roots.append(Path(root))
        for raw in self.expected_outputs:
            path = Path(raw)
            if not path.is_absolute():
                path = (default_cwd / path).resolve()
            allowed_roots.append(path.parent)
            allowed_roots.append(path.parent.resolve())
        deduped_roots: list[Path] = []
        seen_roots: set[str] = set()
        for root in allowed_roots:
            for candidate in [root, root.resolve()]:
                key = str(candidate)
                if key in seen_roots:
                    continue
                seen_roots.add(key)
                deduped_roots.append(candidate)
        allowed_roots = deduped_roots
        self.registry = ToolRegistry()
        for tool in [
            PiReadTool(default_cwd=default_cwd, allowed_roots=allowed_roots),
            PiWriteTool(default_cwd=default_cwd, allowed_roots=allowed_roots),
            PiEditTool(default_cwd=default_cwd, allowed_roots=allowed_roots),
            PiApplyPatchTool(default_cwd=default_cwd),
            PiGrepTool(default_cwd=default_cwd, allowed_roots=allowed_roots),
            PiFindTool(default_cwd=default_cwd, allowed_roots=allowed_roots),
            PiListTool(default_cwd=default_cwd, allowed_roots=allowed_roots),
            PiExecTool(
                default_cwd=default_cwd,
                process_registry=self.process_registry,
                default_timeout_sec=command_timeout_sec,
            ),
            PiProcessTool(self.process_registry),
            WebSearchTool(),
            WebFetchTool(),
            PiSessionStatusTool(self.runtime_state),
        ]:
            self.registry.register(tool)

    def tool_names(self) -> list[str]:
        return self.registry.tool_names

    def tool_summaries(self) -> dict[str, str]:
        summaries: dict[str, str] = {}
        for name in self.registry.tool_names:
            tool = self.registry.get(name)
            if tool is not None:
                summaries[name] = tool.description
        return summaries

    def _append_usage(self, usage_total: dict[str, int], usage: dict[str, int]) -> None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage_total[key] = int(usage_total.get(key, 0) or 0) + int(usage.get(key, 0) or 0)

    def _assistant_tool_message(self, response: Any) -> dict[str, Any]:
        tool_calls = []
        for item in response.tool_calls:
            tool_calls.append(
                {
                    "id": item.id,
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "arguments": json.dumps(item.arguments or {}, ensure_ascii=False),
                    },
                }
            )
        return {
            "role": "assistant",
            "content": response.content or None,
            "tool_calls": tool_calls,
        }

    def _refresh_known_artifacts(self, known: list[str], text: str) -> None:
        candidates = [*extract_root_paths(text), *self.expected_outputs]
        for raw in candidates:
            path = Path(str(raw))
            if not path.is_absolute():
                path = (self.default_cwd / path).resolve()
            if path.exists():
                value = str(path)
                if value not in known:
                    known.append(value)
        self.runtime_state["artifacts"] = known[-12:]

    def _bundle_required_paths(self) -> list[str]:
        return [
            str(path).strip()
            for path in (self.delivery_contract.get("required_paths") or [])
            if str(path).strip()
        ]

    def _bundle_ready(self) -> bool:
        required_paths = self._bundle_required_paths()
        return all(Path(path).exists() for path in required_paths) if required_paths else True

    def _outputs_ready(self, known_artifacts: list[str]) -> bool:
        if not self.expected_outputs:
            return bool(known_artifacts)
        return all(Path(path).exists() for path in self.expected_outputs)

    def _scan_workspace_for_new_files(self) -> list[str]:
        """Scan workspace directory for files created during this stage execution.
        
        This is a fallback mechanism to detect artifacts when expected_outputs is empty
        and the LLM didn't explicitly mention created files in its response text.
        
        Returns:
            List of absolute paths to files found in workspace (excluding system dirs)
        """
        new_files = []
        try:
            # Scan the worker's session workspace
            scan_dirs = [self.default_cwd]
            
            # Also check runs directory if it exists
            runs_dir = self.default_cwd / "runs"
            if runs_dir.exists():
                scan_dirs.append(runs_dir)
            
            exclude_patterns = {'.git', '__pycache__', '.pytest_cache', 'node_modules'}
            
            for scan_dir in scan_dirs:
                if not scan_dir.exists():
                    continue
                    
                for file_path in scan_dir.rglob("*"):
                    if file_path.is_file():
                        # Skip excluded directories
                        if any(excluded in file_path.parts for excluded in exclude_patterns):
                            continue
                        
                        # Skip very large files (>10MB) - likely not task outputs
                        try:
                            if file_path.stat().st_size > 10 * 1024 * 1024:
                                continue
                        except OSError:
                            continue
                        
                        # Check if file was modified recently (within last 5 minutes)
                        try:
                            mtime = file_path.stat().st_mtime
                            import time
                            if time.time() - mtime < 300:  # 5 minutes
                                abs_path = str(file_path.resolve())
                                if abs_path not in new_files:
                                    new_files.append(abs_path)
                        except OSError:
                            continue
            
            # Limit to most recent 10 files to avoid overwhelming context
            return sorted(new_files, key=lambda p: Path(p).stat().st_mtime, reverse=True)[:10]
            
        except Exception as e:
            # Don't fail stage completion due to scanning errors
            append_log(self.system_log, f"WORKSPACE_SCAN_ERROR: {e}")
            return []

    def _build_retry_message(self, *, final_text: str, validation_result: dict[str, str], outputs_ready: bool) -> str:
        issues: list[str] = []
        missing = [path for path in self.expected_outputs if not Path(path).exists()]
        if missing:
            issues.append(f"missing expected outputs: {', '.join(missing[:4])}")
        missing_bundle = [
            path
            for path in (self.delivery_contract.get("required_paths") or [])
            if str(path).strip() and not Path(str(path)).exists()
        ]
        if missing_bundle:
            issues.append(f"missing delivery bundle files: {', '.join(str(path) for path in missing_bundle[:4])}")
        if validation_result.get("result") == "failed":
            issues.append(f"validation failed: {validation_result.get('notes') or validation_result.get('summary')}")
        if final_text and looks_like_incomplete_progress(final_text):
            issues.append("your last response still described in-progress work")
        if final_text and looks_like_error_text(final_text) and not outputs_ready:
            issues.append(f"your last response looked like an error: {clip_text(final_text, 180)}")
        if not issues:
            issues.append("stage is not complete yet")
        return (
            "Continue the stage. Do not stop yet.\n"
            f"Issues to resolve: {' | '.join(issues)}\n"
            "Use tools to finish the work, create the missing artifacts and delivery bundle, and run the minimum necessary validation."
        )

    def _assess_completion(
        self,
        *,
        final_text: str,
        known_artifacts: list[str],
        is_validation_stage: bool,
    ) -> tuple[bool, str, str, str]:
        validation = parse_validation_signal(final_text) if is_validation_stage else {"result": "", "summary": "", "notes": ""}
        outputs_ready = self._outputs_ready(known_artifacts)
        bundle_ready = self._bundle_ready()
        
        # CRITICAL FIX: When expected_outputs is empty, check filesystem for ANY created files
        # This prevents false "stage_incomplete" errors when worker creates files but doesn't mention them in text
        if not self.expected_outputs and not known_artifacts:
            # Scan workspace for recently created files
            workspace_files = self._scan_workspace_for_new_files()
            if workspace_files:
                known_artifacts.extend(workspace_files)
                outputs_ready = True
        
        deliverable_ready = outputs_ready and bundle_ready
        validation_status = validation.get("result", "") or ("passed" if outputs_ready else "missing")
        if is_validation_stage and validation_status == "failed":
            summary = validation.get("summary") or clip_text(final_text, 220)
            error = validation.get("notes") or summary or "validation failed"
            return False, summary, error, validation_status
        if self.expected_outputs and not outputs_ready:
            summary = clip_text(final_text, 220)
            error = f"missing_outputs: {', '.join(self.expected_outputs[:4])}"
            return False, summary, error, validation_status
        if outputs_ready and not bundle_ready:
            summary = clip_text(final_text, 220) or "expected outputs created; delivery bundle still incomplete"
            error = f"delivery_bundle_missing: {', '.join(self._bundle_required_paths()[:4])}"
            return False, summary, error, validation_status
        if not final_text and not deliverable_ready:
            return False, "", "empty_final_response", validation_status
        if looks_like_error_text(final_text) and not deliverable_ready:
            return False, clip_text(final_text, 220), clip_text(final_text, 220), validation_status
        summary = validation.get("summary") or clip_text(final_text, 220) or "completed local pi worker stage"
        if validation_status not in {"passed", "soft_fail", "missing", "not_required"}:
            validation_status = "passed" if outputs_ready else "missing"
        return deliverable_ready, summary, ("" if deliverable_ready else "stage_incomplete"), validation_status

    async def run(
        self,
        *,
        user_prompt: str,
        is_validation_stage: bool = False,
    ) -> LocalPiRunResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        trace_steps: list[dict[str, Any]] = []
        known_artifacts: list[str] = []
        final_text = ""
        last_error = ""
        usage_source = "provider"

        for turn in range(1, self.max_turns + 1):
            self.runtime_state["turn"] = turn
            try:
                response = await asyncio.wait_for(
                    self.provider.chat(
                        model=self.model,
                        messages=messages,
                        tools=self.registry.get_definitions(),
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                    ),
                    timeout=self.llm_timeout_sec,
                )
            except asyncio.TimeoutError:
                last_error = "worker_llm_timeout"
                usage_source = "estimated"
                break

            usage = getattr(response, "usage", {}) or {}
            if usage:
                self._append_usage(usage_total, usage)
            else:
                usage_source = "estimated"
                estimate = {
                    "prompt_tokens": sum(estimate_tokens(msg.get("content")) for msg in messages),
                    "completion_tokens": estimate_tokens(getattr(response, "content", "") or ""),
                    "total_tokens": 0,
                }
                estimate["total_tokens"] = estimate["prompt_tokens"] + estimate["completion_tokens"]
                self._append_usage(usage_total, estimate)
            self.runtime_state["usage"] = dict(usage_total)

            if getattr(response, "tool_calls", None):
                messages.append(self._assistant_tool_message(response))
                for tool_call in response.tool_calls:
                    started = time.perf_counter()
                    result = await self.registry.execute(tool_call.name, tool_call.arguments or {})
                    self._refresh_known_artifacts(known_artifacts, result)
                    trace_steps.append(
                        {
                            "kind": tool_call.name,
                            "detail": clip_text(result, 220),
                            "status": "ok" if not str(result).startswith("Error:") else "error",
                            "duration_ms": int((time.perf_counter() - started) * 1000),
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
                continue

            final_text = str(getattr(response, "content", "") or "").strip()
            self._refresh_known_artifacts(known_artifacts, final_text)
            success, summary, error, validation_status = self._assess_completion(
                final_text=final_text,
                known_artifacts=known_artifacts,
                is_validation_stage=is_validation_stage,
            )
            if success:
                return LocalPiRunResult(
                    success=True,
                    summary=summary,
                    artifacts=known_artifacts,
                    trace_steps=trace_steps[-12:],
                    raw_output=final_text,
                    error="",
                    validation_status=validation_status,
                    usage=usage_total,
                    usage_source=usage_source,
                    turn_count=turn,
                )
            last_error = error or "stage_incomplete"
            if turn < self.max_turns:
                messages.append({"role": "assistant", "content": final_text or "(no content)"})
                messages.append(
                    {
                        "role": "user",
                        "content": self._build_retry_message(
                            final_text=final_text,
                            validation_result=parse_validation_signal(final_text),
                            outputs_ready=self._outputs_ready(known_artifacts),
                        ),
                    }
                )

        success, summary, error, validation_status = self._assess_completion(
            final_text=final_text,
            known_artifacts=known_artifacts,
            is_validation_stage=is_validation_stage,
        )
        return LocalPiRunResult(
            success=success,
            summary=summary,
            artifacts=known_artifacts,
            trace_steps=trace_steps[-12:],
            raw_output=final_text,
            error=error or last_error,
            validation_status=validation_status,
            usage=usage_total,
            usage_source=usage_source,
            turn_count=self.max_turns,
        )
