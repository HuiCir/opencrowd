from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def parse_json_obj(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)

    candidates: list[str] = [s]
    depth = 0
    start_idx: int | None = None
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(s[start_idx : i + 1])

    def _try(raw: str) -> dict[str, Any] | None:
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    for cand in candidates:
        parsed = _try(cand)
        if parsed is not None:
            return parsed

        repaired = (
            cand.replace("“", "\"")
            .replace("”", "\"")
            .replace("’", "'")
            .replace("‘", "'")
        )
        repaired = re.sub(r",(\s*[}\]])", r"\1", repaired)
        parsed = _try(repaired)
        if parsed is not None:
            return parsed
    return None


def response_text_parts(resp: Any) -> tuple[str, str]:
    content = (getattr(resp, "content", None) or "").strip()
    reasoning = (getattr(resp, "reasoning_content", None) or "").strip()
    return content, reasoning


def extract_commands_from_text(text: str) -> list[str]:
    if not text:
        return []
    cmds: list[str] = []
    in_bash = False
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("```"):
            tag = stripped.strip("`").strip().lower()
            in_bash = tag in {"bash", "sh", "shell"}
            continue
        if stripped.startswith("$"):
            cmd = stripped[1:].strip()
            if cmd:
                cmds.append(cmd)
            continue
        if in_bash and stripped and not stripped.startswith("#"):
            cmds.append(line)
    return cmds


def extract_root_paths(text: str) -> list[str]:
    if not text:
        return []
    found = re.findall(r"(/(?:root|app)/[^\s`\"'(),;]+)", text)
    cleaned: list[str] = []
    for p in found:
        q = p.strip().rstrip(".")
        if q not in cleaned:
            cleaned.append(q)
    return cleaned


def infer_expected_outputs(text: str) -> list[str]:
    if not text:
        return []
    low = text.lower()
    output_verbs = ["save", "saved", "output", "write", "written", "create", "created", "generate", "generated", "export", "生成", "输出", "写入", "保存", "导出", "创建"]
    input_markers = ["input", "source", "template", "read", "given", "from", "using", "基于", "输入", "模板", "读取", "给定", "来源"]
    if not any(v in low for v in output_verbs):
        return []
    outputs: list[str] = []
    path_pattern = re.compile(r"(/(?:root|app)/[^\s`\"'(),;]+)")
    for match in path_pattern.finditer(text):
        raw = match.group(1).strip().rstrip(".")
        if not raw:
            continue
        start = max(0, match.start() - 120)
        end = min(len(text), match.end() + 40)
        before = low[start:match.start()]
        after = low[match.end():end]
        last_output = max((before.rfind(token) for token in output_verbs if token in before), default=-1)
        last_input = max((before.rfind(token) for token in input_markers if token in before), default=-1)
        if last_output < 0:
            continue
        if last_input > last_output and not any(token in after for token in output_verbs):
            continue
        if raw not in outputs:
            outputs.append(raw)
    return outputs


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def looks_like_error_text(text: str) -> bool:
    if not text:
        return False
    low = text.strip().lower()
    error_markers = [
        "error:",
        "exception",
        "traceback",
        "quota exceeded",
        "timed out",
        "timeout",
        "not found",
        "failed",
        "missing_output",
        "command_failed",
        "invalid_json",
        "blocked",
    ]
    return any(marker in low for marker in error_markers)


def looks_like_incomplete_progress(text: str) -> bool:
    if not text:
        return False
    low = text.strip().lower()
    progress_markers = [
        "searching",
        "looking for",
        "checking",
        "loading",
        "inspecting",
        "exploring",
        "let me",
        "i need to",
        "first, let me",
        "准备",
        "先检查",
        "先读取",
    ]
    return any(low.startswith(marker) or marker in low for marker in progress_markers)


def command_is_discovery_only(command: str) -> bool:
    stripped = command.strip().lower()
    discovery_prefixes = (
        "ls ",
        "find ",
        "cat ",
        "head ",
        "tail ",
        "pwd",
        "file ",
        "wc ",
        "rg ",
        "grep ",
    )
    return stripped.startswith(discovery_prefixes) or stripped in {"ls", "pwd"}


async def run_shell(command: str, cwd: Path, timeout_sec: int = 240) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await proc.wait()
        except ProcessLookupError:
            pass
        return 124, f"TIMEOUT: {command}"

    stdout = out.decode("utf-8", errors="replace") if out else ""
    stderr = err.decode("utf-8", errors="replace") if err else ""
    text = stdout + (("\nSTDERR:\n" + stderr) if stderr.strip() else "")
    if proc.returncode != 0:
        text += f"\nEXIT_CODE: {proc.returncode}"
    if len(text) > 4000:
        text = text[:4000] + "\n...(truncated)"
    return proc.returncode, text


def run_file_action(
    *,
    action_type: str,
    path: str,
    content: str = "",
    old_text: str = "",
    new_text: str = "",
    cwd: Path,
) -> tuple[int, str]:
    if not path.strip():
        return 1, f"Missing path for action_type={action_type}\nEXIT_CODE: 1"
    target = Path(path)
    if not target.is_absolute():
        target = (cwd / target).resolve()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if action_type == "write_file":
            target.write_text(content, encoding="utf-8")
            return 0, f"WROTE {target} bytes={len(content.encode('utf-8'))}"
        if action_type == "append_file":
            with target.open("a", encoding="utf-8") as fh:
                fh.write(content)
            return 0, f"APPENDED {target} bytes={len(content.encode('utf-8'))}"
        if action_type == "replace_in_file":
            if not target.exists():
                return 1, f"Target file does not exist: {target}\nEXIT_CODE: 1"
            if not old_text:
                return 1, f"Missing old_text for replace_in_file on {target}\nEXIT_CODE: 1"
            original = target.read_text(encoding="utf-8")
            count = original.count(old_text)
            if count <= 0:
                return 1, f"Pattern not found in {target}\nEXIT_CODE: 1"
            target.write_text(original.replace(old_text, new_text), encoding="utf-8")
            return 0, f"REPLACED {target} occurrences={count}"
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}\nEXIT_CODE: 1"
    return 1, f"Unsupported file action: {action_type}\nEXIT_CODE: 1"


@dataclass
class ExecutionUnitResult:
    success: bool
    summary: str
    artifacts: list[str]
    commands: list[str]
    handoff: dict[str, Any]
    error: str
    duration_sec: float
    turn_count: int


@dataclass
class RollingExecutionState:
    summary_lines: list[str] = field(default_factory=list)
    recent_steps: list[dict[str, Any]] = field(default_factory=list)
    observation_cards: list[dict[str, Any]] = field(default_factory=list)
    known_artifacts: list[str] = field(default_factory=list)
    consecutive_discovery_turns: int = 0
    repeated_command_count: dict[str, int] = field(default_factory=dict)
    write_turns: int = 0
    validation_turns: int = 0
    last_result_text: str = ""
    last_finish_result_text: str = ""
    last_error: str = ""


class SingleRunExecutionUnit:
    def __init__(
        self,
        *,
        worker_id: str,
        provider: Any,
        model: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float | None,
        llm_timeout_sec: int,
        log_fn: Any,
        root_cwd: Path | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.provider = provider
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.llm_timeout_sec = llm_timeout_sec
        self.log_fn = log_fn
        self.root_cwd = root_cwd or Path("/root")

    def _log(self, text: str) -> None:
        self.log_fn(text)

    def _delivery_bundle_ready(self, delivery_contract: dict[str, Any] | None) -> bool:
        if not isinstance(delivery_contract, dict) or not delivery_contract:
            return True
        required_paths = [
            str(path).strip()
            for path in (delivery_contract.get("required_paths") or [])
            if str(path).strip()
        ]
        if not required_paths:
            return True
        return all(Path(path).exists() for path in required_paths)

    def _delivery_bundle_artifacts(self, delivery_contract: dict[str, Any] | None) -> list[str]:
        if not isinstance(delivery_contract, dict) or not delivery_contract:
            return []
        found: list[str] = []
        bundle_root = str(delivery_contract.get("bundle_root", "")).strip()
        if bundle_root and Path(bundle_root).exists():
            found.append(bundle_root)
        for raw in delivery_contract.get("required_paths", []) or []:
            path = str(raw).strip()
            if path and Path(path).exists() and path not in found:
                found.append(path)
        return found

    @staticmethod
    def _clip_text(value: Any, limit: int = 180) -> str:
        return " ".join(str(value or "").split())[:limit]

    def _compact_session_context(self, session_context: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(session_context, dict):
            return {}
        snapshot = session_context.get("snapshot") if isinstance(session_context.get("snapshot"), dict) else {}
        compact_snapshot = {
            "current_focus": self._clip_text(snapshot.get("current_focus", ""), 180),
            "active_facts": [self._clip_text(item, 140) for item in (snapshot.get("active_facts") or [])[:3]],
            "open_loops": [self._clip_text(item, 140) for item in (snapshot.get("open_loops") or [])[:3]],
            "recent_task_briefs": [
                {
                    "task_id": self._clip_text(item.get("task_id", ""), 80),
                    "summary": self._clip_text(item.get("summary", ""), 140),
                    "artifacts": [Path(str(path)).name for path in (item.get("artifacts") or [])[:2]],
                }
                for item in (snapshot.get("recent_task_briefs") or [])[:2]
                if isinstance(item, dict)
            ],
            "worker_briefs": [
                {
                    "worker_id": self._clip_text(item.get("worker_id", ""), 40),
                    "skills": list((item.get("skills") or [])[:3]),
                    "recent_defects": [self._clip_text(part, 120) for part in (item.get("recent_defects") or [])[:1]],
                }
                for item in (snapshot.get("worker_briefs") or [])[:2]
                if isinstance(item, dict)
            ],
        }
        return {
            "session_key": self._clip_text(session_context.get("session_key", ""), 80),
            "snapshot": compact_snapshot,
            "recent_turns": [
                {
                    "role": self._clip_text(item.get("role", ""), 24),
                    "content": self._clip_text(item.get("content", ""), 180),
                }
                for item in (session_context.get("recent_turns") or [])[-2:]
                if isinstance(item, dict)
            ],
        }

    def _compact_stage_payload(self, stage: dict[str, Any], expected_outputs: list[str]) -> dict[str, Any]:
        return {
            "stage_id": self._clip_text(stage.get("stage_id", ""), 80),
            "title": self._clip_text(stage.get("title", ""), 120),
            "description": self._clip_text(stage.get("description", ""), 260),
            "skill_group_id": self._clip_text(stage.get("skill_group_id", ""), 80),
            "required_skills": list((stage.get("required_skills") or [])[:3]),
            "depends_on": list((stage.get("depends_on") or [])[:4]),
            "success_criteria": [self._clip_text(item, 120) for item in (stage.get("success_criteria") or [])[:3]],
            "artifact_targets": list(expected_outputs[:4]),
        }

    def _compact_upstream_context(
        self,
        dependency_handoffs: list[dict[str, Any]],
        broadcasts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        compact_handoffs = []
        for handoff in dependency_handoffs[:3]:
            if not isinstance(handoff, dict):
                continue
            compact_handoffs.append(
                {
                    "stage_id": self._clip_text(handoff.get("stage_id", ""), 80),
                    "success": bool(handoff.get("success", False)),
                    "summary": self._clip_text(handoff.get("summary", "") or handoff.get("error", ""), 160),
                    "artifacts": [Path(str(path)).name for path in (handoff.get("artifacts") or [])[:2]],
                    "validation": self._clip_text(((handoff.get("handoff") or {}).get("validation", "")), 80),
                    "bundle_skills": [
                        self._clip_text(item.get("skill_name", ""), 48)
                        for item in ((handoff.get("bundle_exports") or [])[:2])
                        if isinstance(item, dict) and str(item.get("skill_name", "")).strip()
                    ],
                }
            )
        compact_broadcasts = []
        for item in broadcasts[-2:]:
            if not isinstance(item, dict):
                continue
            compact_broadcasts.append(
                {
                    "task_id": self._clip_text(item.get("task_id", ""), 80),
                    "stage_id": self._clip_text(item.get("stage_id", ""), 80),
                    "summary": self._clip_text(item.get("summary", "") or item.get("error", ""), 140),
                    "artifacts": [Path(str(path)).name for path in (item.get("artifacts") or [])[:2]],
                }
            )
        return {
            "dependency_handoffs": compact_handoffs,
            "recent_broadcasts": compact_broadcasts,
        }

    async def _repair_action_output(self, raw_text: str, reasoning_text: str = "") -> dict[str, Any] | None:
        prompt = {
            "raw_worker_output": raw_text,
            "reasoning_context": reasoning_text,
            "required_schema": {
                "analysis": "string",
                "action_type": "shell|write_file|append_file|replace_in_file|finish",
                "command": "string",
                "path": "string",
                "content": "string",
                "old_text": "string",
                "new_text": "string",
                "result": "string",
                "artifacts": ["string"],
            },
            "rules": [
                "Return strict JSON only",
                "If the worker wants to run a command, use action_type=shell",
                "If the worker wants to edit a file directly, use write_file, append_file, or replace_in_file",
                "If the worker is done, use action_type=finish",
                "If a field is missing, use an empty value",
            ],
        }
        messages = [
            {"role": "system", "content": "Convert text into strict JSON with the required schema."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ]
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=400,
                    temperature=0.0,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=self.llm_timeout_sec,
            )
            repaired_content, repaired_reasoning = response_text_parts(resp)
            return parse_json_obj(repaired_content) or parse_json_obj(repaired_reasoning)
        except Exception:
            return None

    def _normalize_action(self, parsed: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(parsed, dict):
            return None

        if isinstance(parsed.get("action"), dict):
            action = parsed.get("action", {})
            action_type = str(action.get("type", "")).strip().lower()
            return {
                "analysis": str(parsed.get("analysis", "")).strip(),
                "action_type": action_type or str(parsed.get("action_type", "")).strip().lower(),
                "command": str(action.get("command", "") or parsed.get("command", "")).strip(),
                "path": _safe_text(action.get("path", parsed.get("path", ""))).strip(),
                "content": _safe_text(action.get("content", parsed.get("content", ""))),
                "old_text": _safe_text(action.get("old_text", parsed.get("old_text", ""))),
                "new_text": _safe_text(action.get("new_text", parsed.get("new_text", ""))),
                "result": str(action.get("result", "") or parsed.get("result", "")).strip(),
                "artifacts": action.get("artifacts", parsed.get("artifacts", [])),
            }

        if "action_type" in parsed:
            return {
                "analysis": str(parsed.get("analysis", "")).strip(),
                "action_type": str(parsed.get("action_type", "")).strip().lower(),
                "command": str(parsed.get("command", "")).strip(),
                "path": _safe_text(parsed.get("path", "")).strip(),
                "content": _safe_text(parsed.get("content", "")),
                "old_text": _safe_text(parsed.get("old_text", "")),
                "new_text": _safe_text(parsed.get("new_text", "")),
                "result": str(parsed.get("result", "")).strip(),
                "artifacts": parsed.get("artifacts", []),
            }

        commands = parsed.get("commands", []) if isinstance(parsed.get("commands", []), list) else []
        if commands:
            return {
                "analysis": str(parsed.get("analysis", "")).strip(),
                "action_type": "shell",
                "command": str(commands[0]).strip(),
                "path": "",
                "content": "",
                "old_text": "",
                "new_text": "",
                "result": str(parsed.get("result", "")).strip(),
                "artifacts": parsed.get("artifacts", []),
            }
        if parsed.get("done") is not None or parsed.get("result"):
            return {
                "analysis": str(parsed.get("analysis", "")).strip(),
                "action_type": "finish",
                "command": "",
                "path": "",
                "content": "",
                "old_text": "",
                "new_text": "",
                "result": str(parsed.get("result", "")).strip(),
                "artifacts": parsed.get("artifacts", []),
            }
        return None

    def _resolve_existing_paths(self, paths: list[str], expected_outputs: list[str]) -> list[str]:
        resolved: list[str] = []
        candidates = [*paths, *expected_outputs]
        for raw in candidates:
            pp = Path(str(raw))
            if not pp.is_absolute():
                pp = (self.root_cwd / pp).resolve()
            if pp.exists():
                out = str(pp)
                if out not in resolved:
                    resolved.append(out)
        return resolved

    def _flat(self, text: str, limit: int = 160) -> str:
        return " ".join(text.strip().split())[:limit]

    def _extract_output_points(self, output: str) -> list[str]:
        lines = [self._flat(ln, limit=180) for ln in output.splitlines() if ln.strip()]
        if not lines:
            return []
        if len(lines) <= 3:
            return lines
        picked = [lines[0], lines[1], lines[-1]]
        uniq: list[str] = []
        for item in picked:
            if item and item not in uniq:
                uniq.append(item)
        return uniq[:3]

    def _command_likely_writes_state(self, command: str, expected_outputs: list[str]) -> bool:
        low = command.lower()
        write_markers = [
            " > ",
            ">>",
            "tee ",
            "to_csv(",
            "to_excel(",
            ".save(",
            "save(",
            "write(",
            "write_text(",
            "write_bytes(",
            "touch ",
            "mkdir ",
            "cp ",
            "mv ",
            "sed -i",
            "open(",
        ]
        if any(marker in low for marker in write_markers):
            return True
        return any(path.lower() in low for path in expected_outputs)

    def _command_likely_validates_state(self, command: str, expected_outputs: list[str]) -> bool:
        low = command.lower()
        validation_markers = [
            "pytest",
            "unittest",
            "test -f ",
            "[ -f ",
            "stat ",
            "diff ",
            "cmp ",
            "md5sum ",
            "sha256sum ",
            "validate",
            "verification",
            "check ",
            "grep -q",
            "rg -n",
            "jq ",
            "json.load(",
            "document(",
            "openpyxl",
            "csv.reader",
            "csv.dictreader",
        ]
        if any(marker in low for marker in validation_markers):
            return True
        return bool(expected_outputs) and any(path.lower() in low for path in expected_outputs) and not self._command_likely_writes_state(command, expected_outputs)

    def _command_kind(self, command: str, expected_outputs: list[str]) -> str:
        writes_state = self._command_likely_writes_state(command, expected_outputs)
        validates_state = self._command_likely_validates_state(command, expected_outputs)
        if writes_state and validates_state:
            return "write_and_validate"
        if writes_state:
            return "write"
        if validates_state:
            return "validate"
        if command_is_discovery_only(command):
            return "discover"
        return "execute"

    def _command_is_large_inline_script(self, command: str) -> bool:
        low = command.lower()
        line_count = command.count("\n") + 1
        is_inline_script = "<<" in command or "python -c" in low or "python3 -c" in low or line_count > 1
        return is_inline_script and (len(command) > 700 or line_count > 18)

    def _build_observation_card(
        self,
        *,
        turn: int,
        command: str,
        rc: int,
        output: str,
        artifacts: list[str],
        expected_outputs: list[str],
    ) -> dict[str, Any]:
        kind = self._command_kind(command, expected_outputs)
        outputs_ready = all(Path(p).exists() for p in expected_outputs) if expected_outputs else bool(artifacts)
        if rc != 0:
            implication = "command_failed_adjust_next_step"
        elif kind in {"write", "write_and_validate"} and artifacts:
            implication = "artifact_written_or_touched"
        elif kind in {"validate", "write_and_validate"}:
            implication = "validation_signal_captured"
        elif kind == "discover":
            implication = "evidence_gathered_only"
        else:
            implication = "state_changed_or_progressed"
        return {
            "turn": turn,
            "kind": kind,
            "status": "ok" if rc == 0 else f"rc={rc}",
            "command_preview": self._flat(command, limit=140),
            "evidence": self._extract_output_points(output),
            "artifacts": artifacts,
            "expected_outputs_ready": outputs_ready,
            "implication": implication,
        }

    def _observation_card_to_line(self, card: dict[str, Any]) -> str:
        parts = [
            str(card.get("status", "")),
            str(card.get("kind", "")),
            str(card.get("command_preview", "")),
        ]
        evidence = card.get("evidence", []) if isinstance(card.get("evidence", []), list) else []
        if evidence:
            parts.append("; ".join(str(x) for x in evidence[:2]))
        artifacts = card.get("artifacts", []) if isinstance(card.get("artifacts", []), list) else []
        if artifacts:
            parts.append(f"artifacts={','.join(str(x) for x in artifacts[:2])}")
        return " | ".join(p for p in parts if p)[:420]

    def _append_summary(self, state: RollingExecutionState, line: str) -> None:
        cleaned = line.strip()
        if not cleaned:
            return
        state.summary_lines.append(cleaned[:420])
        state.summary_lines = state.summary_lines[-6:]

    def _append_recent_step(self, state: RollingExecutionState, payload: dict[str, Any]) -> None:
        state.recent_steps.append(payload)
        state.recent_steps = state.recent_steps[-4:]

    def _append_observation_card(self, state: RollingExecutionState, card: dict[str, Any]) -> None:
        state.observation_cards.append(card)
        state.observation_cards = state.observation_cards[-5:]

    def _stage_requires_artifact(self, stage: dict[str, Any], expected_outputs: list[str]) -> bool:
        if expected_outputs:
            return True
        text = " ".join(
            [
                str(stage.get("description", "")),
                " ".join(stage.get("success_criteria", []) or []),
            ]
        ).lower()
        verbs = ["save", "write", "create", "generate", "export", "生成", "输出", "写入", "保存", "导出"]
        return any(v in text for v in verbs)

    def _build_observation_summary(
        self,
        *,
        state: RollingExecutionState,
        requires_artifact: bool,
        expected_outputs: list[str],
        turn: int,
        max_turns: int,
    ) -> dict[str, Any]:
        outputs_ready = all(Path(p).exists() for p in expected_outputs) if expected_outputs else bool(state.known_artifacts)
        if state.last_error == "oversized_inline_script_for_artifact_stage":
            next_required = "use_write_file_append_file_replace_in_file_or_short_script_now"
        elif requires_artifact and not outputs_ready:
            next_required = "write_or_validate_expected_output_now"
        elif requires_artifact and state.validation_turns <= 0:
            next_required = "run_validation_before_finish"
        else:
            next_required = "finish_if_deliverable_is_complete"
        return {
            "stage_mode": "artifact" if requires_artifact else "read_only",
            "turn_state": {
                "current": turn,
                "remaining": max_turns - turn + 1,
                "discovery_streak": state.consecutive_discovery_turns,
                "write_turns": state.write_turns,
                "validation_turns": state.validation_turns,
            },
            "confirmed_facts": state.summary_lines[-6:],
            "recent_observations": state.observation_cards[-4:],
            "recent_steps": state.recent_steps[-4:],
            "known_artifacts": state.known_artifacts[-6:],
            "latest_error": state.last_error,
            "next_required": next_required,
        }

    def _build_stage_handoff(
        self,
        *,
        stage: dict[str, Any],
        state: RollingExecutionState,
        success: bool,
        summary: str,
        artifacts: list[str],
        expected_outputs: list[str],
        requires_artifact: bool,
        error: str,
    ) -> dict[str, Any]:
        outputs_ready = all(Path(p).exists() for p in expected_outputs) if expected_outputs else bool(artifacts) or not requires_artifact
        if not requires_artifact:
            validation = "not_required"
        elif outputs_ready and state.validation_turns > 0:
            validation = "passed"
        elif outputs_ready:
            validation = "missing"
        else:
            validation = "pending"
        return {
            "protocol_version": "orchestrator.stage.v2",
            "stage_id": str(stage.get("stage_id", "stage")),
            "stage_mode": "artifact" if requires_artifact else "read_only",
            "status": "completed" if success else "failed",
            "summary": summary,
            "artifacts": artifacts,
            "expected_outputs": expected_outputs,
            "outputs_ready": outputs_ready,
            "validation": validation,
            "next_inputs": artifacts or expected_outputs,
            "confirmed_facts": state.summary_lines[-4:],
            "last_observation": state.observation_cards[-1] if state.observation_cards else {},
            "error": error,
        }

    def _build_user_payload(
        self,
        *,
        objective: str,
        stage: dict[str, Any],
        session_context: dict[str, Any],
        dependency_handoffs: list[dict[str, Any]],
        broadcasts: list[dict[str, Any]],
        expected_outputs: list[str],
        requires_artifact: bool,
        state: RollingExecutionState,
        turn: int,
        max_turns: int,
        delivery_contract: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        stall_signal = ""
        if state.consecutive_discovery_turns >= 2:
            stall_signal = (
                "You have already spent multiple turns only reading or searching. "
                "Stop exploring and perform the transformation, validation, or write step now."
            )
        repeated_commands = [
            {"command": cmd[:160], "count": count}
            for cmd, count in state.repeated_command_count.items()
            if count > 1
        ]
        stage_mode = "artifact" if requires_artifact else "read_only"
        return {
            "task_objective": self._clip_text(objective, 420),
            "stage": self._compact_stage_payload(stage, expected_outputs),
            "session_context": self._compact_session_context(session_context),
            "turn_context": {
                "turn": turn,
                "max_turns": max_turns,
                "stage_mode": stage_mode,
                "expected_outputs": expected_outputs,
                "requires_artifact": requires_artifact,
                "stall_signal": stall_signal,
                "repeated_commands": repeated_commands,
            },
            "upstream_context": self._compact_upstream_context(dependency_handoffs, broadcasts),
            "observation_summary": self._build_observation_summary(
                state=state,
                requires_artifact=requires_artifact,
                expected_outputs=expected_outputs,
                turn=turn,
                max_turns=max_turns,
            ),
            "artifact_policy": {
                "mode": stage_mode,
                "discovery_budget": 2 if requires_artifact else 4,
                "preferred_sequence": ["read_minimally", "write", "validate", "finish"] if requires_artifact else ["read", "summarize", "finish"],
                "short_script_rule": "Prefer short commands. If a script would be long, write a helper script file first, then execute it on the next turn.",
                "validation_rule": "Artifact stages should produce validation evidence before finish.",
                "delivery_contract": delivery_contract or {},
            },
            "communication_protocol": {
                "observation_summary_format": {
                    "confirmed_facts": "stable facts only",
                    "recent_observations": "turn-indexed observation cards",
                    "known_artifacts": "existing validated paths only",
                    "next_required": "one concrete next requirement",
                },
                "broadcast_format": {
                    "protocol_version": "orchestrator.stage.v2",
                    "required_fields": ["task_id", "stage_id", "worker_id", "success", "summary", "artifacts", "error", "handoff"],
                },
                "handoff_format": {
                    "required_fields": [
                        "protocol_version",
                        "stage_id",
                        "stage_mode",
                        "status",
                        "summary",
                        "artifacts",
                        "validation",
                        "next_inputs",
                    ],
                },
            },
            "action_contract": {
                "analysis": "short tactical reasoning using one of discover/write/validate/finish",
                "action_type": "shell, write_file, append_file, replace_in_file, or finish",
                "command": "single bash command only; used only when action_type=shell",
                "path": "target file path for write_file, append_file, replace_in_file",
                "content": "full file content for write_file or appended content for append_file",
                "old_text": "required old text for replace_in_file",
                "new_text": "replacement text for replace_in_file",
                "result": "structured short summary such as completed|validated|blocked",
                "artifacts": ["absolute or relative paths that already exist or were just created"],
            },
            "rules": [
                "Return strict JSON only",
                "Choose exactly one action for this turn",
                "If action_type=shell, provide one executable bash command",
                "If action_type=write_file, provide path and full content; leave command empty",
                "If action_type=append_file, provide path and appended content; leave command empty",
                "If action_type=replace_in_file, provide path, old_text, and new_text; leave command empty",
                "If action_type=finish, the stage must actually be complete",
                "Do not repeat exploratory commands unless the previous observation changed the plan",
                "Prefer performing work over describing work",
                "Artifact stages are short multi-step loops: minimal reading, then write, then validate, then finish",
                "If artifact_policy.delivery_contract is present, the stage is not complete until that minimal skill-style bundle exists",
                "Avoid oversized inline scripts; split them into helper-script write and execution/validation turns",
            ],
        }

    async def run(
        self,
        *,
        objective: str,
        stage: dict[str, Any],
        session_context: dict[str, Any],
        dependency_handoffs: list[dict[str, Any]],
        broadcasts: list[dict[str, Any]],
        worker_max_turns: int,
        command_timeout_sec: int,
        task_stats: dict[str, int],
    ) -> ExecutionUnitResult:
        started = time.perf_counter()
        commands_run: list[str] = []
        state = RollingExecutionState()
        expected_outputs = [str(path).strip() for path in stage.get("artifact_targets", []) if str(path).strip()]
        delivery_contract = stage.get("delivery_contract", {}) if isinstance(stage.get("delivery_contract", {}), dict) else {}
        if not expected_outputs:
            expected_outputs = sorted(
                set(
                    infer_expected_outputs(str(stage.get("description", "")))
                    + infer_expected_outputs(" ".join(stage.get("success_criteria", []) or []))
                )
            )
        requires_artifact = self._stage_requires_artifact(stage, expected_outputs)
        self._append_summary(
            state,
            f"Stage start: {str(stage.get('stage_id', 'stage'))} | requires_artifact={requires_artifact} | expected_outputs={expected_outputs or 'none'}",
        )

        for turn in range(1, worker_max_turns + 1):
            payload = self._build_user_payload(
                objective=objective,
                stage=stage,
                session_context=session_context,
                dependency_handoffs=dependency_handoffs,
                broadcasts=broadcasts,
                expected_outputs=expected_outputs,
                requires_artifact=requires_artifact,
                state=state,
                turn=turn,
                max_turns=worker_max_turns,
                delivery_contract=delivery_contract,
            )
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]

            try:
                resp = await asyncio.wait_for(
                    self.provider.chat(
                        model=self.model,
                        messages=messages,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        tools=None,
                        response_format={"type": "json_object"},
                    ),
                    timeout=self.llm_timeout_sec,
                )
            except asyncio.TimeoutError:
                task_stats["worker_llm_timeouts"] += 1
                state.last_error = "worker_llm_timeout"
                self._append_summary(state, "Worker LLM timed out; retrying next turn.")
                self._log(f"STAGE_LLM_TIMEOUT stage={stage.get('stage_id')} turn={turn}")
                continue

            raw, reasoning_text = response_text_parts(resp)
            if reasoning_text:
                self._log(f"STAGE_LLM_REASONING stage={stage.get('stage_id')} turn={turn} raw={reasoning_text[:800]}")
            self._log(f"STAGE_LLM stage={stage.get('stage_id')} turn={turn} raw={raw[:800]}")
            parsed = parse_json_obj(raw)
            if not parsed and reasoning_text:
                parsed = parse_json_obj(reasoning_text)
                if parsed:
                    task_stats["worker_reasoning_json_fallbacks"] += 1
            normalized = self._normalize_action(parsed) if parsed else None

            if not normalized:
                task_stats["worker_parse_failures"] += 1
                task_stats["worker_repair_attempts"] += 1
                repaired = await self._repair_action_output(raw, reasoning_text)
                normalized = self._normalize_action(repaired) if repaired else None
                if normalized:
                    task_stats["worker_repair_success"] += 1

            if not normalized:
                extracted = extract_commands_from_text(raw or reasoning_text)
                if extracted:
                    task_stats["worker_command_extract_fallbacks"] += 1
                    normalized = {
                        "analysis": "fallback_command_extraction",
                        "action_type": "shell",
                        "command": extracted[0],
                        "result": "",
                        "artifacts": [],
                    }

            if not normalized:
                fallback_text = raw.strip() or reasoning_text.strip()
                if fallback_text:
                    if looks_like_error_text(fallback_text):
                        state.last_error = fallback_text[:240]
                        self._append_summary(state, "Model/provider returned error text instead of an action; retrying if turns remain.")
                        if turn == worker_max_turns:
                            break
                        continue
                    raw_low = fallback_text.lower()
                    looks_like_broken_action = (
                        fallback_text.startswith("{")
                        or fallback_text.startswith("```")
                        or "\"action_type\"" in raw_low
                        or "\"command\"" in raw_low
                        or "\"commands\"" in raw_low
                        or "\"done\"" in raw_low
                    )
                    if looks_like_broken_action:
                        state.last_error = "invalid_json_from_model"
                        self._append_summary(state, "Model returned malformed action JSON; requesting another turn.")
                        continue
                    task_stats["worker_raw_text_fallbacks"] += 1
                    normalized = {
                        "analysis": "fallback_raw_text_result",
                        "action_type": "finish",
                        "command": "",
                        "result": fallback_text[:1500],
                        "artifacts": [],
                    }
                else:
                    state.last_error = "invalid_json_from_model"
                    self._append_summary(state, "Model returned invalid empty output.")
                    continue

            action_type = str(normalized.get("action_type", "")).strip().lower()
            command = str(normalized.get("command", "")).strip()
            target_path = str(normalized.get("path", "")).strip()
            content = _safe_text(normalized.get("content", ""))
            old_text = _safe_text(normalized.get("old_text", ""))
            new_text = _safe_text(normalized.get("new_text", ""))
            result_text = str(normalized.get("result", "")).strip()
            declared_artifacts = normalized.get("artifacts", []) if isinstance(normalized.get("artifacts", []), list) else []
            if result_text:
                state.last_result_text = result_text

            if action_type not in {"shell", "write_file", "append_file", "replace_in_file", "finish"}:
                state.last_error = f"invalid_action_type:{action_type}"
                self._append_summary(state, f"Invalid action_type received: {action_type}")
                continue

            if action_type == "shell":
                if not command:
                    state.last_error = "empty_shell_command"
                    self._append_summary(state, "Model returned shell action without command.")
                    continue

                discovery_only = command_is_discovery_only(command)
                writes_state = self._command_likely_writes_state(command, expected_outputs)
                validates_state = self._command_likely_validates_state(command, expected_outputs)
                outputs_ready_before = all(Path(p).exists() for p in expected_outputs) if expected_outputs else bool(state.known_artifacts)
                if requires_artifact and self._command_is_large_inline_script(command) and not outputs_ready_before:
                    state.last_error = "oversized_inline_script_for_artifact_stage"
                    self._append_summary(
                        state,
                        "Rejected oversized inline script. Use a short helper script write turn first, then execute or validate on the next turn.",
                    )
                    self._append_recent_step(
                        state,
                        {
                            "turn": turn,
                            "action_type": "shell_rejected",
                            "reason": "oversized_inline_script",
                            "command": command[:220],
                        },
                    )
                    continue
                if requires_artifact and state.consecutive_discovery_turns >= 2 and not writes_state and not validates_state:
                    state.last_error = "stalled_in_exploration"
                    state.consecutive_discovery_turns += 1
                    self._append_summary(
                        state,
                        f"Rejected read-only command because this stage must create or validate {expected_outputs or 'an artifact'}.",
                    )
                    self._append_recent_step(
                        state,
                        {
                            "turn": turn,
                            "action_type": "shell_rejected",
                            "command": command[:220],
                            "observation": "Rejected because stage requires a write or validation step, not more inspection.",
                        },
                    )
                    continue

                commands_run.append(command)
                state.repeated_command_count[command] = state.repeated_command_count.get(command, 0) + 1
                rc, out = await run_shell(command, cwd=self.root_cwd, timeout_sec=command_timeout_sec)
                observed_artifacts = self._resolve_existing_paths(
                    [*declared_artifacts, *self._delivery_bundle_artifacts(delivery_contract), *extract_root_paths(out)],
                    expected_outputs=expected_outputs,
                )
                for artifact in observed_artifacts:
                    if artifact not in state.known_artifacts:
                        state.known_artifacts.append(artifact)
                if writes_state and rc == 0:
                    state.write_turns += 1
                if validates_state and rc == 0:
                    state.validation_turns += 1
                if requires_artifact and not writes_state and not validates_state and not observed_artifacts:
                    state.consecutive_discovery_turns += 1
                elif discovery_only and not observed_artifacts:
                    state.consecutive_discovery_turns += 1
                else:
                    state.consecutive_discovery_turns = 0

                if rc != 0:
                    state.last_error = f"command_failed: {command}"
                else:
                    state.last_error = ""

                observation_card = self._build_observation_card(
                    turn=turn,
                    command=command,
                    rc=rc,
                    output=out,
                    artifacts=observed_artifacts,
                    expected_outputs=expected_outputs,
                )
                observation_summary = self._observation_card_to_line(observation_card)
                self._append_observation_card(state, observation_card)
                self._append_summary(state, observation_summary)
                self._append_recent_step(
                    state,
                    {
                        "turn": turn,
                        "action_type": "shell",
                        "command": command[:220],
                        "rc": rc,
                        "kind": observation_card["kind"],
                        "observation": observation_card,
                        "artifacts": observed_artifacts,
                    },
                )
                self._log(f"CMD stage={stage.get('stage_id')} rc={rc} cmd={command}")
                if rc != 0:
                    self._log(f"CMD_ERR {out[:700]}")
                continue

            if action_type in {"write_file", "append_file", "replace_in_file"}:
                if not target_path:
                    state.last_error = f"missing_path:{action_type}"
                    self._append_summary(state, f"Model returned {action_type} without path.")
                    continue
                if action_type in {"write_file", "append_file"} and not content:
                    state.last_error = f"missing_content:{action_type}"
                    self._append_summary(state, f"Model returned {action_type} without content.")
                    continue
                if action_type == "replace_in_file" and not old_text:
                    state.last_error = "missing_old_text:replace_in_file"
                    self._append_summary(state, "Model returned replace_in_file without old_text.")
                    continue

                action_preview = action_type
                if action_type == "write_file":
                    action_preview = f"write_file {target_path} bytes={len(content.encode('utf-8'))}"
                elif action_type == "append_file":
                    action_preview = f"append_file {target_path} bytes={len(content.encode('utf-8'))}"
                else:
                    action_preview = (
                        f"replace_in_file {target_path} "
                        f"old_bytes={len(old_text.encode('utf-8'))} new_bytes={len(new_text.encode('utf-8'))}"
                    )
                commands_run.append(action_preview)
                state.repeated_command_count[action_preview] = state.repeated_command_count.get(action_preview, 0) + 1
                rc, out = run_file_action(
                    action_type=action_type,
                    path=target_path,
                    content=content,
                    old_text=old_text,
                    new_text=new_text,
                    cwd=self.root_cwd,
                )
                observed_artifacts = self._resolve_existing_paths(
                    [target_path, *declared_artifacts, *self._delivery_bundle_artifacts(delivery_contract), *extract_root_paths(out)],
                    expected_outputs=expected_outputs,
                )
                for artifact in observed_artifacts:
                    if artifact not in state.known_artifacts:
                        state.known_artifacts.append(artifact)
                if rc == 0:
                    state.write_turns += 1
                    state.consecutive_discovery_turns = 0
                    state.last_error = ""
                else:
                    state.last_error = f"{action_type}_failed:{target_path}"

                observation_card = self._build_observation_card(
                    turn=turn,
                    command=action_preview,
                    rc=rc,
                    output=out,
                    artifacts=observed_artifacts,
                    expected_outputs=expected_outputs,
                )
                observation_summary = self._observation_card_to_line(observation_card)
                self._append_observation_card(state, observation_card)
                self._append_summary(state, observation_summary)
                self._append_recent_step(
                    state,
                    {
                        "turn": turn,
                        "action_type": action_type,
                        "path": target_path,
                        "rc": rc,
                        "observation": observation_card,
                        "artifacts": observed_artifacts,
                    },
                )
                self._log(f"FILE_ACTION stage={stage.get('stage_id')} type={action_type} rc={rc} path={target_path}")
                if rc != 0:
                    self._log(f"FILE_ACTION_ERR {out[:700]}")
                continue

            artifacts = self._resolve_existing_paths(
                [*declared_artifacts, *state.known_artifacts, *self._delivery_bundle_artifacts(delivery_contract)],
                expected_outputs=expected_outputs,
            )
            outputs_ready = all(Path(p).exists() for p in expected_outputs) if expected_outputs else bool(artifacts) or not requires_artifact
            bundle_ready = self._delivery_bundle_ready(delivery_contract)
            deliverable_ready = outputs_ready and bundle_ready
            incomplete = looks_like_incomplete_progress(result_text)
            blocked = looks_like_error_text(result_text)
            has_work_evidence = bool(commands_run or dependency_handoffs)
            has_validation_evidence = state.validation_turns > 0 or not requires_artifact

            self._append_recent_step(
                state,
                {
                    "turn": turn,
                    "action_type": "finish",
                    "result": result_text[:240],
                    "artifacts": artifacts,
                },
            )
            state.last_finish_result_text = result_text

            if requires_artifact and not outputs_ready:
                state.last_error = f"expected_outputs_missing: {expected_outputs}"
                self._append_summary(state, f"Finish rejected because expected outputs are missing: {expected_outputs}")
                if turn == worker_max_turns:
                    break
                continue

            if requires_artifact and outputs_ready and not bundle_ready:
                required_paths = [
                    str(path).strip()
                    for path in (delivery_contract.get("required_paths") or [])
                    if str(path).strip()
                ]
                state.last_error = f"delivery_bundle_missing: {required_paths}"
                self._append_summary(state, f"Finish rejected because delivery bundle is missing: {required_paths}")
                if turn == worker_max_turns:
                    break
                continue

            if requires_artifact and outputs_ready and not has_validation_evidence:
                state.last_error = "finish_without_validation_signal"
                self._append_summary(state, "Finish rejected because artifact exists but no validation step has been observed yet.")
                if turn == worker_max_turns:
                    break
                continue

            if incomplete and not deliverable_ready:
                state.last_error = f"incomplete_progress_result: {result_text[:160]}"
                self._append_summary(state, "Finish rejected because result still describes in-progress work.")
                if turn == worker_max_turns:
                    break
                continue

            if blocked:
                state.last_error = result_text[:240]
                break

            if not deliverable_ready and not has_work_evidence:
                state.last_error = "finish_without_evidence"
                self._append_summary(state, "Finish rejected because there is no execution evidence yet.")
                if turn == worker_max_turns:
                    break
                continue

            summary = result_text or f"stage {stage.get('stage_id', 'stage')} completed"
            handoff = self._build_stage_handoff(
                stage=stage,
                state=state,
                success=True,
                summary=summary,
                artifacts=artifacts,
                expected_outputs=expected_outputs,
                requires_artifact=requires_artifact,
                error="",
            )
            return ExecutionUnitResult(
                success=True,
                summary=summary,
                artifacts=artifacts,
                commands=commands_run,
                handoff=handoff,
                error="",
                duration_sec=round(time.perf_counter() - started, 3),
                turn_count=turn,
            )

        artifacts = self._resolve_existing_paths(
            [*state.known_artifacts, *self._delivery_bundle_artifacts(delivery_contract)],
            expected_outputs=expected_outputs,
        )
        outputs_ready = all(Path(p).exists() for p in expected_outputs) if expected_outputs else bool(artifacts) or not requires_artifact
        bundle_ready = self._delivery_bundle_ready(delivery_contract)
        if state.last_finish_result_text and outputs_ready and bundle_ready and (state.validation_turns > 0 or not requires_artifact):
            summary = state.last_finish_result_text
            handoff = self._build_stage_handoff(
                stage=stage,
                state=state,
                success=True,
                summary=summary,
                artifacts=artifacts,
                expected_outputs=expected_outputs,
                requires_artifact=requires_artifact,
                error="",
            )
            return ExecutionUnitResult(
                success=True,
                summary=summary,
                artifacts=artifacts,
                commands=commands_run,
                handoff=handoff,
                error="",
                duration_sec=round(time.perf_counter() - started, 3),
                turn_count=worker_max_turns,
            )

        if (
            not requires_artifact
            and state.recent_steps
            and not state.last_error
            and not (state.last_finish_result_text and looks_like_error_text(state.last_finish_result_text))
        ):
            summary = f"Completed read-only stage {stage.get('stage_id', 'stage')} and gathered the required execution context."
            handoff = self._build_stage_handoff(
                stage=stage,
                state=state,
                success=True,
                summary=summary,
                artifacts=artifacts,
                expected_outputs=expected_outputs,
                requires_artifact=requires_artifact,
                error="",
            )
            return ExecutionUnitResult(
                success=True,
                summary=summary,
                artifacts=artifacts,
                commands=commands_run,
                handoff=handoff,
                error="",
                duration_sec=round(time.perf_counter() - started, 3),
                turn_count=worker_max_turns,
            )

        error = state.last_error or "stage_timeout_or_no_valid_finish"
        handoff = self._build_stage_handoff(
            stage=stage,
            state=state,
            success=False,
            summary="",
            artifacts=artifacts,
            expected_outputs=expected_outputs,
            requires_artifact=requires_artifact,
            error=error,
        )
        return ExecutionUnitResult(
            success=False,
            summary="",
            artifacts=artifacts,
            commands=commands_run,
            handoff=handoff,
            error=error,
            duration_sec=round(time.perf_counter() - started, 3),
            turn_count=worker_max_turns,
        )
