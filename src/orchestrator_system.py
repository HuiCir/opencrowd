#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import importlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import yaml

try:
    import numpy as np
except Exception:
    np = None

try:
    from fastembed import TextEmbedding
except Exception:
    TextEmbedding = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from execution_unit import SingleRunExecutionUnit
    from pi_local_worker import (
        LocalPiExecutionUnit,
        build_local_pi_system_prompt,
        build_skill_snapshot as build_local_pi_skill_snapshot,
        discover_openclaw_skill_roots,
    )
    from specialized_tasks import detect_specialized_task, execute_specialized_task
except ModuleNotFoundError:
    from .execution_unit import SingleRunExecutionUnit
    from .pi_local_worker import (
        LocalPiExecutionUnit,
        build_local_pi_system_prompt,
        build_skill_snapshot as build_local_pi_skill_snapshot,
        discover_openclaw_skill_roots,
    )
    from .specialized_tasks import detect_specialized_task, execute_specialized_task

from opencrowd_runtime.memory import MemoryStore
from opencrowd_runtime.skills import SkillsLoader
from opencrowd_runtime.providers.custom import CustomProvider
from opencrowd_runtime.session import SessionManager
from opencrowd_runtime.utils import safe_filename
from orchestrator import (
    DagBlueprint,
    PlanStage,
    PlannerHumanReactRequired,
    PlanningPreview,
    SessionWorkerRecord,
    SkillGroupProposal,
    StageOutcome,
    TaskArchetypeDecision,
    TaskPlan,
    TaskResult,
    TaskSkillProposal,
    apply_dag_diff,
    as_runtime_task_skill_context,
    compact_selection_strategy,
    build_dag_blueprint,
    build_skeleton_hint,
    build_task_contract,
    compact_task_skill_proposal,
    extract_task_skill_proposal_dict,
    logical_stage_id,
    logicalize_plan,
    proposal_from_dict,
    route_hint_from_contract,
    task_skill_proposal_record,
    task_skill_proposal_request,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_worker_backend_name(raw_value: Any) -> str:
    text = str(raw_value or "single_run").strip().lower()
    if text == "pi_agent_local":
        return "eva"
    return text or "single_run"


def default_worker_communication_mode(backend: str) -> str:
    normalized = normalize_worker_backend_name(backend)
    if normalized in {"forwarded_cli", "pi_agent_cli"}:
        return "third_party_collab"
    return "native_multi_agent"


def normalize_worker_communication_mode(raw_value: Any, *, backend: str) -> str:
    text = str(raw_value or "").strip().lower()
    alias_map = {
        "": "",
        "auto": "",
        "native": "native_multi_agent",
        "native_multi_agent": "native_multi_agent",
        "third_party": "third_party_collab",
        "third_party_collab": "third_party_collab",
        "thirdparty": "third_party_collab",
        "external": "third_party_collab",
    }
    normalized = alias_map.get(text, text)
    if not normalized:
        return default_worker_communication_mode(backend)
    if normalized not in {"native_multi_agent", "third_party_collab"}:
        raise ValueError(f"unsupported worker communication mode: {raw_value}")
    return normalized


_CODEX_SDK_COMPONENTS: dict[str, Any] | None = None


def locate_openai_codex_sdk_python_dir() -> Path | None:
    raw = str(os.getenv("OPENAI_CODEX_SDK_PYTHON_DIR", "")).strip()
    candidates: list[Path] = []
    if raw:
        candidates.append(Path(raw).expanduser().resolve())
    candidates.append((REPO_ROOT / "openai-codex" / "sdk" / "python").resolve())
    for candidate in candidates:
        if (candidate / "src" / "codex_app_server").exists():
            return candidate
    return None


def load_openai_codex_sdk_components() -> dict[str, Any]:
    global _CODEX_SDK_COMPONENTS
    if _CODEX_SDK_COMPONENTS is not None:
        return _CODEX_SDK_COMPONENTS
    try:
        from codex_app_server import Codex, SkillInput, TextInput, Thread
        from codex_app_server.client import AppServerConfig
        from codex_app_server.generated.v2_all import SkillsListResponse, ThreadMetadataUpdateResponse

        _CODEX_SDK_COMPONENTS = {
            "Codex": Codex,
            "AppServerConfig": AppServerConfig,
            "Thread": Thread,
            "TextInput": TextInput,
            "SkillInput": SkillInput,
            "SkillsListResponse": SkillsListResponse,
            "ThreadMetadataUpdateResponse": ThreadMetadataUpdateResponse,
        }
        return _CODEX_SDK_COMPONENTS
    except ImportError:
        sdk_python_dir = locate_openai_codex_sdk_python_dir()
        if sdk_python_dir is None:
            raise RuntimeError(
                "OpenAI Codex Python SDK not found. Set OPENAI_CODEX_SDK_PYTHON_DIR or place openai-codex beside opencrowd."
            )
        sdk_python_text = str(sdk_python_dir)
        sdk_src_text = str((sdk_python_dir / "src").resolve())
        if sdk_python_text not in sys.path:
            sys.path.insert(0, sdk_python_text)
        runtime_setup = importlib.import_module("_runtime_setup")
        runtime_setup.ensure_runtime_package_installed(sys.executable, sdk_python_dir)
        if sdk_src_text not in sys.path:
            sys.path.insert(0, sdk_src_text)
        from codex_app_server import Codex, SkillInput, TextInput, Thread
        from codex_app_server.client import AppServerConfig
        from codex_app_server.generated.v2_all import SkillsListResponse, ThreadMetadataUpdateResponse

        _CODEX_SDK_COMPONENTS = {
            "Codex": Codex,
            "AppServerConfig": AppServerConfig,
            "Thread": Thread,
            "TextInput": TextInput,
            "SkillInput": SkillInput,
            "SkillsListResponse": SkillsListResponse,
            "ThreadMetadataUpdateResponse": ThreadMetadataUpdateResponse,
        }
        return _CODEX_SDK_COMPONENTS


def append_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"[{now_iso()}] {text}\n")


def parse_json_obj(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\\s*", "", s)
        s = re.sub(r"\\s*```$", "", s)

    candidates: list[str] = [s]
    # Balanced {} extraction to handle verbose wrappers.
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

        # Common lightweight repairs.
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
    return max(1, math.ceil(len(text) / 4))


def message_token_estimate(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += estimate_tokens(msg.get("content"))
    return total


def response_usage(resp: Any, *, messages: list[dict[str, Any]] | None = None) -> tuple[dict[str, int], str]:
    usage = getattr(resp, "usage", None) or {}
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", 0) or 0)
        if prompt_tokens or completion_tokens or total_tokens:
            if total_tokens <= 0:
                total_tokens = prompt_tokens + completion_tokens
            return {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }, "provider"
    content, reasoning = response_text_parts(resp)
    prompt_tokens = message_token_estimate(messages or [])
    completion_tokens = estimate_tokens(content) + estimate_tokens(reasoning)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }, "estimated"


def extract_commands_from_text(text: str) -> list[str]:
    if not text:
        return []
    cmds: list[str] = []
    in_bash = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            tag = line.strip("`").strip().lower()
            in_bash = tag in {"bash", "sh", "shell"}
            continue
        if line.startswith("$"):
            cmd = line[1:].strip()
            if cmd:
                cmds.append(cmd)
            continue
        if in_bash and line and not line.startswith("#"):
            cmds.append(line)
    return cmds


def extract_root_paths(text: str) -> list[str]:
    if not text:
        return []
    found = re.findall(r"(/(?:root|app)/[^\s`\"'(),;，。；：]+)", text)
    cleaned: list[str] = []
    for p in found:
        q = p.strip().rstrip(".，。；：")
        if q not in cleaned:
            cleaned.append(q)
    return cleaned


def infer_expected_outputs(text: str) -> list[str]:
    if not text:
        return []
    low = text.lower()
    output_verbs = ["save", "saved", "output", "write", "written", "create", "created", "generate", "generated", "export", "生成", "输出", "写入", "保存", "创建", "导出"]
    input_markers = ["input", "source", "template", "read", "given", "from", "using", "基于", "输入", "模板", "读取", "给定", "来源"]
    if not any(v in low for v in output_verbs):
        return []
    outputs: list[str] = []
    path_pattern = re.compile(r"(/(?:root|app)/[^\s`\"'(),;，。；：]+)")
    for match in path_pattern.finditer(text):
        raw = match.group(1).strip().rstrip(".，。；：")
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


def normalize_expected_output_path(raw_path: str, *, workspace: Path | None = None) -> str:
    text = str(raw_path or "").strip()
    if not text:
        return ""
    path = Path(text)
    if path.is_absolute():
        return str(path)

    candidate_bases: list[Path] = []
    if workspace is not None:
        candidate_bases.append(workspace)
    candidate_bases.extend([Path("/app/environment"), Path("/root"), Path("/app")])

    seen: set[str] = set()
    for base in candidate_bases:
        candidate = (base / text).resolve()
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return key

    filename = path.name or text
    for base in candidate_bases:
        candidate = (base / filename).resolve()
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return key

    fallback_base = workspace or Path("/root")
    return str((fallback_base / filename).resolve())


def infer_output_workspace(
    text: str,
    *,
    workspace: Path | None = None,
    referenced_paths: list[str] | None = None,
) -> Path:
    source = str(text or "")
    for raw in (referenced_paths or []):
        path = Path(str(raw or "").strip())
        parts = path.parts
        if len(parts) >= 2 and parts[0] == "/" and parts[1] in {"app", "root"}:
            return Path("/") / parts[1]
    if "/app" in source:
        return Path("/app")
    if "/root" in source:
        return Path("/root")
    if workspace is not None:
        return workspace.resolve()
    return Path("/root")


def extract_output_contract_snippet(text: str, *, max_lines: int = 12, max_chars: int = 720) -> str:
    source = str(text or "").strip()
    if not source:
        return ""

    fenced_blocks = re.findall(r"```(?:json|text|yaml|txt)?\s*(.*?)```", source, flags=re.I | re.S)
    for block in fenced_blocks:
        cleaned_lines = [line.rstrip() for line in block.strip().splitlines() if line.strip()]
        if not cleaned_lines:
            continue
        candidate = "\n".join(cleaned_lines[:max_lines]).strip()
        if "{" in candidate or ":" in candidate:
            return candidate[:max_chars]

    format_match = re.search(
        r"(?:following format|output file should be in the following format|format)\s*:?\s*(.*)$",
        source,
        flags=re.I | re.S,
    )
    if not format_match:
        return ""
    tail = format_match.group(1).strip()
    if not tail:
        return ""
    selected: list[str] = []
    started = False
    for raw_line in tail.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            if started:
                break
            continue
        if not started and not any(token in line for token in ("{", "[", ":")):
            continue
        started = True
        selected.append(line)
        if len(selected) >= max_lines:
            break
    return "\n".join(selected)[:max_chars].strip()


def infer_contract_root_keys(contract_snippet: str, *, max_keys: int = 8) -> list[str]:
    keys: list[str] = []
    for raw_line in str(contract_snippet or "").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped in {"{", "}", "[", "]"}:
            continue
        match = re.match(r'["\']?([A-Za-z0-9_]+)["\']?\s*:', stripped)
        if not match:
            continue
        key = match.group(1).strip()
        if key and key not in keys:
            keys.append(key)
        if len(keys) >= max_keys:
            break
    return keys


def repair_expected_output_candidate(candidate: str, explicit_outputs: list[str]) -> str:
    cleaned = str(candidate or "").strip()
    if not cleaned:
        return ""
    if cleaned in explicit_outputs or not explicit_outputs:
        return cleaned

    candidate_name = Path(cleaned).name.rstrip(".")
    candidate_stem = Path(candidate_name).stem.lower()
    candidate_prefix = cleaned.rstrip(".")
    matches: list[str] = []
    for output in explicit_outputs:
        normalized = str(output or "").strip()
        if not normalized:
            continue
        output_name = Path(normalized).name.lower()
        output_stem = Path(normalized).stem.lower()
        if (
            normalized == candidate_prefix
            or normalized.startswith(candidate_prefix + ".")
            or (candidate_name and output_name.startswith(candidate_name.lower() + "."))
            or (candidate_stem and output_stem == candidate_stem)
        ):
            matches.append(normalized)

    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) == 1:
        return unique_matches[0]
    if len(unique_matches) > 1:
        return ""
    return cleaned


def infer_stage_default_cwd(stage: Any, *, workspace: Path | None = None) -> Path:
    candidates: list[str] = []
    for raw in getattr(stage, "artifact_targets", []) or []:
        value = str(raw or "").strip()
        if value:
            candidates.append(value)
    for raw in infer_expected_outputs(str(getattr(stage, "description", "") or "")):
        if raw:
            candidates.append(raw)
    for raw in infer_expected_outputs(" ".join(getattr(stage, "success_criteria", []) or [])):
        if raw:
            candidates.append(raw)
    for raw in candidates:
        path = Path(str(raw))
        parts = path.parts
        if len(parts) >= 2 and parts[0] == "/" and parts[1] in {"app", "root"}:
            return Path("/") / parts[1]
    stage_text = " ".join(
        [
            str(getattr(stage, "title", "") or ""),
            str(getattr(stage, "description", "") or ""),
            " ".join(getattr(stage, "success_criteria", []) or []),
            " ".join(getattr(stage, "artifact_targets", []) or []),
        ]
    )
    if "/app" in stage_text:
        return Path("/app")
    if "/root" in stage_text:
        return Path("/root")
    if workspace is not None:
        return workspace.resolve()
    return Path("/root")


def stage_allows_inferred_outputs(stage: Any) -> bool:
    explicit_targets = [
        str(path).strip()
        for path in (getattr(stage, "artifact_targets", []) or [])
        if str(path).strip()
    ]
    if explicit_targets:
        return True
    stage_role_text = " ".join(
        [
            str(getattr(stage, "stage_id", "") or ""),
            str(getattr(stage, "title", "") or ""),
        ]
    ).lower()
    blocked_markers = ("prepare", "input", "analy", "inspect", "discover", "read_only", "preflight")
    required_markers = ("produce", "artifact", "write", "generate", "export", "repair", "validate", "output")
    if any(marker in stage_role_text for marker in blocked_markers) and not any(marker in stage_role_text for marker in required_markers):
        return False
    return any(marker in stage_role_text for marker in required_markers)


def resolve_stage_expected_outputs(stage: Any, *, workspace: Path | None = None) -> list[str]:
    default_cwd = infer_stage_default_cwd(stage, workspace=workspace)
    explicit = [
        normalize_expected_output_path(str(path).strip(), workspace=default_cwd)
        for path in (getattr(stage, "artifact_targets", []) or [])
        if str(path).strip()
    ]
    explicit = list(dict.fromkeys(path for path in explicit if path))
    inferred = []
    if stage_allows_inferred_outputs(stage):
        inferred = [
            *infer_expected_outputs(str(getattr(stage, "description", "") or "")),
            *infer_expected_outputs(" ".join(getattr(stage, "success_criteria", []) or [])),
        ]
    merged = list(explicit)
    for raw in inferred:
        if not str(raw).strip():
            continue
        normalized = normalize_expected_output_path(raw, workspace=default_cwd)
        repaired = repair_expected_output_candidate(normalized, explicit)
        if repaired and repaired not in merged:
            merged.append(repaired)
    return merged


def build_stage_delivery_bundle(stage: Any, stage_dir: Path, expected_outputs: list[str]) -> dict[str, Any]:
    stage_name = str(getattr(stage, "stage_id", "") or getattr(stage, "title", "") or "stage").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stage_name).strip("_") or "stage"
    bundle_root = stage_dir / "delivery_skill" / slug
    skill_name = f"stage_{slug}"
    readme_path = bundle_root / "README.md"
    skill_md_path = bundle_root / "SKILL.md"
    scripts_dir = bundle_root / "scripts"
    example_command = (
        f"python3 {scripts_dir / 'run.py'} --output {expected_outputs[0]}"
        if expected_outputs
        else f"python3 {scripts_dir / 'run.py'}"
    )
    return {
        "mode": "skill_bundle",
        "skill_name": skill_name,
        "bundle_root": str(bundle_root),
        "readme_path": str(readme_path),
        "skill_md_path": str(skill_md_path),
        "scripts_dir": str(scripts_dir),
        "manifest_path": str(bundle_root / "bundle_manifest.json"),
        "required_paths": [
            str(readme_path),
            str(skill_md_path),
            str(scripts_dir),
        ],
        "expected_outputs": list(expected_outputs),
        "requirements": [
            "Create a minimal reusable tool/skill bundle instead of only dropping final outputs",
            "Place executable helper scripts under scripts/",
            "Write README.md with what the tool produces, how to run it, and at least one concrete example command",
            "Write SKILL.md with concise usage guidance that explicitly points to scripts/run.py or the scripts/ directory using relative paths",
            "Keep the bundle thin: one script plus README/SKILL is enough unless the task clearly needs more structure",
        ],
        "example_command_hint": example_command,
    }


def should_emit_delivery_bundle(stage: Any, plan_stages: list[Any]) -> bool:
    stage_id = str(getattr(stage, "stage_id", "") or "").strip()
    if not stage_id:
        return False
    if OrchestratorEngine._is_validation_stage(stage):
        return False
    stage_kind = str(getattr(stage, "stage_kind", "") or "").strip().lower()
    if stage_kind in {"prepare", "analysis"}:
        return False
    downstream = [
        item
        for item in (plan_stages or [])
        if stage_id in {str(dep).strip() for dep in (getattr(item, "depends_on", []) or []) if str(dep).strip()}
    ]
    if not downstream:
        return False
    if not any(not OrchestratorEngine._is_validation_stage(item) for item in downstream):
        return False
    expected_outputs = resolve_stage_expected_outputs(stage)
    if expected_outputs:
        return True
    return bool([str(skill).strip() for skill in (getattr(stage, "required_skills", []) or []) if str(skill).strip()])


def build_execution_contract(
    *,
    objective: str,
    expected_outputs: list[str],
    delivery_bundle: dict[str, Any] | None,
    validation_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    contract_snippet = extract_output_contract_snippet(objective)
    root_keys = infer_contract_root_keys(contract_snippet)
    validator_command = str((validation_context or {}).get("command", "")).strip()
    rules = [
        "task_contract_overrides_skill_output_schema",
        "write_primary_outputs_before_bundle",
        "do_not_add_wrapper_objects_unless_explicitly_required",
        "keep_extra_evidence_outside_required_output_file",
    ]
    if validator_command:
        rules.append("run_authoritative_validator_once_after_writing_outputs")
    return {
        "primary_output": expected_outputs[0] if expected_outputs else "",
        "expected_outputs": expected_outputs[:4],
        "output_contract_excerpt": contract_snippet,
        "root_keys_hint": root_keys,
        "validator_command": validator_command,
        "delivery_bundle_root": str((delivery_bundle or {}).get("bundle_root", "")),
        "rules": rules,
    }


def build_stage_execution_envelope(
    *,
    objective: str,
    stage: Any,
    expected_outputs: list[str],
    resolved_skills: list[str],
    inherited_bundle_exports: list[dict[str, Any]] | None,
    dependency_handoffs: list[dict[str, Any]],
    delivery_bundle: dict[str, Any] | None,
    execution_contract: dict[str, Any],
    capability_spec: dict[str, Any] | None = None,
    worker_mapping: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "stage_execution_envelope.v1",
        "task_objective": clip_text(objective, 600),
        "stage_spec": {
            "stage_id": str(getattr(stage, "stage_id", "") or "").strip(),
            "title": clip_text(getattr(stage, "title", ""), 120),
            "description": clip_text(getattr(stage, "description", ""), 260),
            "skill_group_id": str(getattr(stage, "skill_group_id", "") or "").strip(),
            "depends_on": [str(item).strip() for item in (getattr(stage, "depends_on", []) or [])[:6] if str(item).strip()],
            "success_criteria": [clip_text(item, 160) for item in (getattr(stage, "success_criteria", []) or [])[:4] if clip_text(item, 160)],
        },
        "allowed_skills": [normalize_skill_name(skill) for skill in resolved_skills if normalize_skill_name(skill)][:6],
        "required_outputs": list(expected_outputs[:4]),
        "capability_spec": dict(capability_spec or {}),
        "dependency_handoffs": [
            {
                "stage_id": str(item.get("stage_id", "")).strip(),
                "summary": clip_text(item.get("summary", "") or item.get("error", ""), 200),
                "artifacts": list((item.get("artifacts") or [])[:3]),
                "bundle_exports": list((item.get("bundle_exports") or [])[:2]),
            }
            for item in (dependency_handoffs or [])[:4]
            if isinstance(item, dict)
        ],
        "execution_contract": dict(execution_contract or {}),
        "bundle_policy": {
            "bundle_required": bool(delivery_bundle),
            "bundle_root": str((delivery_bundle or {}).get("bundle_root", "")).strip(),
            "skill_name": str((delivery_bundle or {}).get("skill_name", "")).strip(),
            "required_paths": list(((delivery_bundle or {}).get("required_paths") or [])[:6]),
            "example_command_hint": str((delivery_bundle or {}).get("example_command_hint", "")).strip(),
            "inherited_bundle_exports": [
                {
                    "export_id": str(item.get("export_id", "")).strip(),
                    "skill_name": normalize_skill_name(item.get("skill_name", "")),
                    "bundle_root": clip_text(item.get("bundle_root", ""), 260),
                }
                for item in (inherited_bundle_exports or [])[:4]
                if isinstance(item, dict)
            ],
        },
        "evolution_policy": {
            "child_may_propose": True,
            "orchestrator_must_accept": True,
            "mutation_scope": "current_stage_bundle_only",
            "allow_dag_mutation": False,
        },
        "worker_mapping": dict(worker_mapping or {}),
    }


def validate_delivery_bundle(delivery_bundle: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(delivery_bundle, dict) or not delivery_bundle:
        return {
            "valid": True,
            "missing_paths": [],
            "script_paths": [],
            "readme_has_usage": False,
            "readme_has_example": False,
            "skill_mentions_scripts": False,
            "errors": [],
        }
    required_paths = [str(path).strip() for path in (delivery_bundle.get("required_paths") or []) if str(path).strip()]
    missing_paths = [path for path in required_paths if not Path(path).exists()]
    scripts_dir = Path(str(delivery_bundle.get("scripts_dir", "")).strip())
    script_paths = (
        [str(path) for path in sorted(scripts_dir.glob("*")) if path.is_file()]
        if scripts_dir.exists()
        else []
    )
    readme_text = Path(str(delivery_bundle.get("readme_path", "")).strip()).read_text(encoding="utf-8") if Path(str(delivery_bundle.get("readme_path", "")).strip()).exists() else ""
    skill_text = Path(str(delivery_bundle.get("skill_md_path", "")).strip()).read_text(encoding="utf-8") if Path(str(delivery_bundle.get("skill_md_path", "")).strip()).exists() else ""
    low_readme = readme_text.lower()
    low_skill = skill_text.lower()
    readme_has_usage = (
        "usage" in low_readme
        or "how to run" in low_readme
        or "quick start" in low_readme
        or "run.py" in low_readme
        or "用法" in readme_text
    )
    readme_has_example = "example" in low_readme or "示例" in readme_text or "python3 " in readme_text
    skill_mentions_scripts = "scripts/" in skill_text or "`scripts" in skill_text or "run.py" in low_skill
    errors: list[str] = []
    if missing_paths:
        errors.append("missing required bundle paths")
    if not script_paths:
        errors.append("bundle scripts directory has no executable file")
    if not readme_has_usage:
        errors.append("README.md is missing usage instructions")
    if not readme_has_example:
        errors.append("README.md is missing an executable example")
    if not skill_mentions_scripts:
        errors.append("SKILL.md does not point to the bundled scripts")
    return {
        "valid": not errors,
        "missing_paths": missing_paths,
        "script_paths": script_paths[:8],
        "readme_has_usage": readme_has_usage,
        "readme_has_example": readme_has_example,
        "skill_mentions_scripts": skill_mentions_scripts,
        "errors": errors,
    }


def bundle_export_record(
    *,
    delivery_bundle: dict[str, Any],
    stage: Any,
    task_id: str,
    validation: dict[str, Any],
) -> dict[str, Any]:
    bundle_root = str(delivery_bundle.get("bundle_root", "")).strip()
    manifest_path = str(delivery_bundle.get("manifest_path", "")).strip()
    export_id = f"{task_id}:{str(getattr(stage, 'stage_id', '') or '').strip()}:{str(delivery_bundle.get('skill_name', '')).strip()}"
    return {
        "schema_version": "skill_bundle.export.v1",
        "export_id": export_id,
        "task_id": task_id,
        "source_stage_id": str(getattr(stage, "stage_id", "") or "").strip(),
        "source_stage_title": str(getattr(stage, "title", "") or "").strip(),
        "skill_name": str(delivery_bundle.get("skill_name", "")).strip(),
        "bundle_root": bundle_root,
        "manifest_path": manifest_path,
        "skill_md_path": str(delivery_bundle.get("skill_md_path", "")).strip(),
        "readme_path": str(delivery_bundle.get("readme_path", "")).strip(),
        "scripts_dir": str(delivery_bundle.get("scripts_dir", "")).strip(),
        "script_paths": list(validation.get("script_paths", [])[:8]),
        "expected_outputs": list((delivery_bundle.get("expected_outputs") or [])[:8]),
        "example_command_hint": str(delivery_bundle.get("example_command_hint", "")).strip(),
        "inheritance_policy": {
            "same_turn": "dag_dependency_order",
            "cross_turn": "orchestrator_redistribute",
        },
        "validation": {
            "valid": bool(validation.get("valid", False)),
            "errors": list((validation.get("errors") or [])[:6]),
        },
    }


def write_delivery_bundle_manifest(
    *,
    delivery_bundle: dict[str, Any] | None,
    stage: Any,
    task_id: str,
    validation: dict[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(delivery_bundle, dict) or not delivery_bundle:
        return None
    manifest_path = Path(str(delivery_bundle.get("manifest_path", "")).strip())
    if not manifest_path:
        return None
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    record = bundle_export_record(
        delivery_bundle=delivery_bundle,
        stage=stage,
        task_id=task_id,
        validation=validation,
    )
    manifest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def collect_delivery_bundle_artifacts(delivery_bundle: dict[str, Any] | None) -> list[str]:
    if not isinstance(delivery_bundle, dict) or not delivery_bundle:
        return []
    artifacts: list[str] = []
    bundle_root = str(delivery_bundle.get("bundle_root", "")).strip()
    if bundle_root:
        root_path = Path(bundle_root)
        if root_path.exists():
            artifacts.append(str(root_path))
    for raw in delivery_bundle.get("required_paths", []) or []:
        path = Path(str(raw))
        if path.exists():
            value = str(path)
            if value not in artifacts:
                artifacts.append(value)
    manifest_path = Path(str(delivery_bundle.get("manifest_path", "")).strip())
    if str(manifest_path).strip() and manifest_path.exists():
        value = str(manifest_path)
        if value not in artifacts:
            artifacts.append(value)
    return artifacts


def normalize_evolution_candidate(
    raw: Any,
    *,
    delivery_bundle: dict[str, Any] | None,
    stage: Any,
    task_id: str,
) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    bundle_root = clip_text(raw.get("bundle_root", ""), 320)
    skill_name = normalize_skill_name(raw.get("skill_name", ""))
    if not bundle_root:
        bundle_root = str((delivery_bundle or {}).get("bundle_root", "")).strip()
    if not skill_name:
        skill_name = normalize_skill_name((delivery_bundle or {}).get("skill_name", ""))
    if not bundle_root or not skill_name:
        return None
    changed_files = [
        clip_text(item, 320)
        for item in (raw.get("changed_files") or [])
        if clip_text(item, 320)
    ][:12] if isinstance(raw.get("changed_files"), list) else []
    return {
        "candidate_id": clip_text(
            raw.get("candidate_id", "") or f"{task_id}:{str(getattr(stage, 'stage_id', '') or '').strip()}:{skill_name}",
            160,
        ),
        "source_stage_id": str(getattr(stage, "stage_id", "") or "").strip(),
        "skill_name": skill_name,
        "bundle_root": bundle_root,
        "changed_files": changed_files,
        "why_reusable": clip_text(raw.get("why_reusable", ""), 260),
        "compatibility_notes": clip_text(raw.get("compatibility_notes", ""), 220),
        "expected_outputs": [
            clip_text(item, 260)
            for item in (raw.get("expected_outputs") or [])
            if clip_text(item, 260)
        ][:6] if isinstance(raw.get("expected_outputs"), list) else [],
        "source": clip_text(raw.get("source", ""), 40) or "child_reported",
    }


def fallback_evolution_candidate(
    *,
    delivery_bundle: dict[str, Any] | None,
    stage: Any,
    task_id: str,
) -> dict[str, Any] | None:
    if not isinstance(delivery_bundle, dict) or not delivery_bundle:
        return None
    return normalize_evolution_candidate(
        {
            "candidate_id": f"{task_id}:{str(getattr(stage, 'stage_id', '') or '').strip()}:{str(delivery_bundle.get('skill_name', '')).strip()}:default",
            "skill_name": str(delivery_bundle.get("skill_name", "")).strip(),
            "bundle_root": str(delivery_bundle.get("bundle_root", "")).strip(),
            "changed_files": collect_delivery_bundle_artifacts(delivery_bundle),
            "why_reusable": "bundle satisfied the orchestrator bundle contract",
            "compatibility_notes": "synthetic fallback candidate created by orchestrator",
            "expected_outputs": list((delivery_bundle.get("expected_outputs") or [])[:6]),
            "source": "orchestrator_default",
        },
        delivery_bundle=delivery_bundle,
        stage=stage,
        task_id=task_id,
    )


def gate_evolution_candidates(
    *,
    candidates: list[dict[str, Any]],
    delivery_bundle: dict[str, Any] | None,
    validation: dict[str, Any],
    stage: Any,
) -> dict[str, Any]:
    bundle_root = str((delivery_bundle or {}).get("bundle_root", "")).strip()
    skill_name = normalize_skill_name((delivery_bundle or {}).get("skill_name", ""))
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate in candidates:
        errors: list[str] = []
        if not bool(validation.get("valid", False)):
            errors.append("delivery_bundle_invalid")
        if bundle_root and str(candidate.get("bundle_root", "")).strip() != bundle_root:
            errors.append("bundle_root_mismatch")
        if skill_name and normalize_skill_name(candidate.get("skill_name", "")) != skill_name:
            errors.append("skill_name_mismatch")
        if str(candidate.get("source_stage_id", "")).strip() != str(getattr(stage, "stage_id", "") or "").strip():
            errors.append("source_stage_mismatch")
        normalized = dict(candidate)
        normalized["accepted"] = not errors
        normalized["errors"] = errors[:6]
        if errors:
            rejected.append(normalized)
        else:
            accepted.append(normalized)
    return {
        "accepted": accepted[:4],
        "rejected": rejected[:6],
    }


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
    ]
    return any(marker in low for marker in error_markers)


def looks_like_runtime_fault(text: str) -> bool:
    if not text:
        return False
    low = str(text).strip().lower()
    runtime_markers = [
        "runtime_fault:",
        "last few gcs",
        "heap out of memory",
        "allocation failure",
        "javascript heap out of memory",
        "fatal process out of memory",
        "openclaw agents list --json",
        "agent registry unavailable",
        "enomem",
        "gc(",
    ]
    return any(marker in low for marker in runtime_markers)


def looks_like_schema_placeholder(text: str) -> bool:
    normalized = normalize_skill_name(str(text or ""))
    return normalized in {
        "",
        "string",
        "number",
        "integer",
        "boolean",
        "object",
        "array",
        "null",
        "items",
        "properties",
        "title",
        "description",
    }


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
    ]
    return any(low.startswith(marker) or marker in low for marker in progress_markers)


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


def summarize_trace_steps(trace_steps: list[dict[str, Any]], *, limit: int = 2, text_limit: int = 120) -> list[str]:
    lines: list[str] = []
    for item in trace_steps[: max(1, limit)]:
        if not isinstance(item, dict):
            continue
        kind = clip_text(item.get("kind", ""), 32)
        detail = clip_text(item.get("detail", ""), text_limit)
        if not detail:
            path = clip_text(item.get("path", ""), text_limit)
            status = clip_text(item.get("status", ""), 32)
            if path and status:
                detail = f"{path} ({status})"
            else:
                detail = path or status
        text = " | ".join(part for part in [kind, detail] if part)
        if text:
            lines.append(text)
    return lines


def _extract_forwarded_payload_texts(text: str, *, limit: int = 6) -> list[str]:
    parsed = parse_json_obj(text)
    if not isinstance(parsed, dict):
        return []
    payloads = parsed.get("payloads")
    if not isinstance(payloads, list):
        return []
    items: list[str] = []
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        raw = str(payload.get("text", "") or "").strip()
        if not raw:
            continue
        compact = clip_text(" ".join(raw.split()), 220)
        if compact and compact not in items:
            items.append(compact)
        if len(items) >= max(1, limit):
            break
    return items


def extract_trace_steps(text: str, *, limit: int = 6) -> list[dict[str, Any]]:
    if not text:
        return []
    steps: list[dict[str, Any]] = []
    seen: set[str] = set()
    forwarded_payload_texts = _extract_forwarded_payload_texts(text, limit=limit)
    if forwarded_payload_texts:
        for item in forwarded_payload_texts[: max(1, limit)]:
            key = f"payload:{item}"
            if key in seen:
                continue
            seen.add(key)
            kind = "artifact" if extract_root_paths(item) else "worker_note"
            steps.append({"kind": kind, "detail": item})
        return steps[: max(1, limit)]
    for raw in str(text).splitlines():
        line = " ".join(raw.split())
        if not line or line == "STDERR:":
            continue
        if line in {"{", "}", "[", "]"}:
            continue
        lowered = line.lower()
        if line.startswith('"payloads"') or line.startswith('"mediaUrl"') or line.startswith('"text"'):
            continue
        lowered = line.lower()
        if lowered.startswith("exit_code:"):
            kind = "exit_code"
        elif looks_like_error_text(line):
            kind = "error"
        elif "pytest" in lowered or "passed" in lowered or "failed" in lowered or "error" in lowered:
            kind = "validation"
        elif extract_root_paths(line):
            kind = "artifact"
        else:
            kind = "observation"
        detail = clip_text(line, 220)
        key = f"{kind}:{detail}"
        if key in seen:
            continue
        seen.add(key)
        steps.append({"kind": kind, "detail": detail})
        if len(steps) >= max(1, limit):
            break
    return steps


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
        proc.kill()
        await proc.wait()
        return 124, f"TIMEOUT: {command}"

    stdout = out.decode("utf-8", errors="replace") if out else ""
    stderr = err.decode("utf-8", errors="replace") if err else ""
    text = stdout + (("\nSTDERR:\n" + stderr) if stderr.strip() else "")
    if proc.returncode != 0:
        text += f"\nEXIT_CODE: {proc.returncode}"
    if len(text) > 4000:
        text = text[:4000] + "\n...(truncated)"
    return proc.returncode, text


def normalize_skill_name(name: str) -> str:
    s = name.strip().lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^a-z0-9_]", "", s)
    return s


def strip_frontmatter(content: str) -> str:
    if content.startswith("---"):
        match = re.match(r"^---\n.*?\n---\n?", content, re.DOTALL)
        if match:
            return content[match.end():].strip()
    return content.strip()


def sanitize_runtime_component(value: str, fallback: str = "item") -> str:
    compact = normalize_skill_name(str(value or ""))
    return compact or fallback


def clip_text(value: Any, limit: int = 240) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


class PromptLibrary:
    def __init__(self, prompt_dir: Path):
        self.prompt_dir = prompt_dir
        self._cache: dict[str, str] = {}

    def render(self, name: str, **kwargs: str) -> str:
        template = self._cache.get(name)
        if template is None:
            path = self.prompt_dir / name
            template = path.read_text(encoding="utf-8")
            self._cache[name] = template
        rendered = template
        for key, value in kwargs.items():
            rendered = rendered.replace(f"<<{key.upper()}>>", value)
        return rendered


class SkillVectorIndex:
    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._documents: list[tuple[str, str]] = []
        self._matrix: Any | None = None
        self._embedder: Any | None = None
        self._embedder_failed: bool = False
        self._ready = False

    @property
    def available(self) -> bool:
        if self._embedder_failed:
            return False
        return bool(TextEmbedding is not None and np is not None)

    def set_documents(self, documents: list[tuple[str, str]]) -> None:
        if documents == self._documents:
            return
        self._documents = documents
        self._matrix = None
        self._ready = False

    def _get_embedder(self) -> Any | None:
        if not self.available:
            return None
        if self._embedder is None:
            try:
                cache_dir = str(self.cache_dir) if self.cache_dir else None
                self._embedder = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=cache_dir,
                    threads=1,
                    providers=["CPUExecutionProvider"],
                    lazy_load=True,
                )
            except Exception:
                # If embedding model cannot be loaded (e.g., network/proxy issues),
                # mark embedder as failed and return None
                self._embedder_failed = True
                return None
        return self._embedder

    def _build(self) -> bool:
        if self._ready:
            return self._matrix is not None
        embedder = self._get_embedder()
        if embedder is None or not self._documents:
            self._ready = True
            self._matrix = None
            return False
        try:
            vectors = [
                np.asarray(vec, dtype=np.float32)
                for vec in embedder.passage_embed([text for _, text in self._documents])
            ]
        except Exception:
            self._ready = True
            self._matrix = None
            return False
        if not vectors:
            self._ready = True
            self._matrix = None
            return False
        matrix = np.vstack(vectors)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self._matrix = matrix / norms
        self._ready = True
        return True

    def search(self, query: str, limit: int = 4) -> list[tuple[str, float]]:
        if not query.strip():
            return []
        if not self._build() or self._matrix is None:
            return []
        embedder = self._get_embedder()
        if embedder is None:
            return []
        try:
            query_vec = next(embedder.query_embed([query]))
        except Exception:
            return []
        vector = np.asarray(query_vec, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            return []
        scores = self._matrix @ (vector / norm)
        ranked = sorted(
            (
                (self._documents[idx][0], float(score))
                for idx, score in enumerate(scores.tolist())
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:limit]


class SkillCatalog:
    def __init__(self, skillbase_dir: Path | list[Path]):
        roots = skillbase_dir if isinstance(skillbase_dir, list) else [skillbase_dir]
        self.skill_roots = [Path(root) for root in roots]
        self.skillbase_dir = self.skill_roots[-1] if self.skill_roots else Path(".")
        self._variants: dict[str, list[Path]] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._vector_index = SkillVectorIndex(
            cache_dir=Path("/tmp/opencrowd-skill-vectors"),
        )
        self._scan()

    def _scan(self) -> None:
        self._variants.clear()
        self._records.clear()
        for index, root in enumerate(self.skill_roots):
            if not root.exists():
                continue
            for p in sorted(root.glob("*/SKILL.md")):
                stem = p.parent.name
                base = stem.split("__", 1)[0]
                key = normalize_skill_name(base)
                self._variants.setdefault(key, []).append(p)
                if key not in self._records:
                    content = p.read_text(encoding="utf-8")
                    frontmatter = self._parse_frontmatter(content)
                    body = strip_frontmatter(content)
                    aliases = [
                        key,
                        normalize_skill_name(base),
                        normalize_skill_name(str(frontmatter.get("name", ""))),
                        *self._extract_body_aliases(body),
                    ]
                    description = str(frontmatter.get("description", "")).strip()
                    body_excerpt = body[:4000]
                    source_scope = "task" if index < max(len(self.skill_roots) - 1, 0) else "global"
                    self._records[key] = {
                        "path": p,
                        "aliases": [alias for alias in dict.fromkeys(aliases) if alias],
                        "description": description,
                        "description_tokens": self._tokenize(description),
                        "body_tokens": self._tokenize(body_excerpt),
                        "body_excerpt": body_excerpt,
                        "source_root": str(root),
                        "source_scope": source_scope,
                    }
        self._vector_index.set_documents(
            [
                (name, self._build_skill_match_text(name, record))
                for name, record in sorted(self._records.items())
            ]
        )

    @staticmethod
    def _parse_frontmatter(content: str) -> dict[str, Any]:
        if not content.startswith("---"):
            return {}
        match = re.match(r"^---\n(.*?)\n---\n?", content, re.DOTALL)
        if not match:
            return {}
        try:
            parsed = yaml.safe_load(match.group(1))
        except Exception:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9_]{3,}", normalize_skill_name(text).replace("_", " "))
        stopwords = {
            "the", "and", "for", "with", "that", "this", "from", "into", "when",
            "then", "your", "have", "using", "used", "tool", "tools", "skill",
            "skills", "agent", "task", "file", "files", "read", "write",
        }
        return {token for token in tokens if token not in stopwords}

    @staticmethod
    def _extract_body_aliases(body: str) -> list[str]:
        aliases: list[str] = []
        generic_aliases = {
            "quick_start",
            "installation",
            "examples",
            "full_rules",
            "rules",
            "overview",
            "workflow",
            "reference",
            "tips",
            "usage",
        }
        for raw_line in body.splitlines():
            line = raw_line.strip().strip("#").strip()
            if not line:
                continue
            if not raw_line.lstrip().startswith("#"):
                continue
            normalized = normalize_skill_name(line)
            if (
                normalized
                and normalized not in aliases
                and normalized not in generic_aliases
                and len(normalized.split("_")) >= 2
            ):
                aliases.append(normalized)
        return aliases[:8]

    @staticmethod
    def _build_skill_match_text(name: str, record: dict[str, Any]) -> str:
        alias_text = ", ".join(alias.replace("_", " ") for alias in record.get("aliases", []))
        body_excerpt = str(record.get("body_excerpt", "")).strip()
        return "\n".join(
            part
            for part in [
                f"name: {name.replace('_', ' ')}",
                f"aliases: {alias_text}",
                f"description: {record.get('description', '')}",
                body_excerpt,
            ]
            if part.strip()
        )

    @staticmethod
    def _char_ngrams(text: str, size: int = 3) -> set[str]:
        normalized = normalize_skill_name(text).replace("_", " ")
        compact = re.sub(r"\s+", " ", normalized).strip()
        if not compact:
            return set()
        if len(compact) <= size:
            return {compact}
        return {compact[i : i + size] for i in range(len(compact) - size + 1)}

    def _soft_semantic_search(
        self,
        query: str,
        *,
        limit: int = 8,
        allowed_skills: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        normalized_query = " ".join(query.split()).strip().lower()
        if not normalized_query:
            return []
        query_tokens = self._tokenize(normalized_query)
        query_ngrams = self._char_ngrams(normalized_query)
        ranked: list[tuple[str, float]] = []
        for name, record in self._records.items():
            if allowed_skills and name not in allowed_skills:
                continue
            alias_texts = [alias.replace("_", " ") for alias in record.get("aliases", [])]
            description = str(record.get("description", ""))
            body_excerpt = str(record.get("body_excerpt", ""))[:1200]
            corpus = " ".join([name.replace("_", " "), *alias_texts, description, body_excerpt]).strip().lower()
            if not corpus:
                continue
            corpus_tokens = self._tokenize(corpus)
            corpus_ngrams = self._char_ngrams(corpus)
            token_overlap = len(query_tokens & corpus_tokens)
            token_union = len(query_tokens | corpus_tokens) or 1
            token_score = token_overlap / token_union
            ngram_overlap = len(query_ngrams & corpus_ngrams)
            ngram_union = len(query_ngrams | corpus_ngrams) or 1
            ngram_score = ngram_overlap / ngram_union
            alias_ratio = max(
                (SequenceMatcher(None, normalized_query, alias.lower()).ratio() for alias in alias_texts),
                default=0.0,
            )
            corpus_ratio = SequenceMatcher(None, normalized_query, corpus[:400]).ratio()
            score = max(alias_ratio, corpus_ratio * 0.85) + (token_score * 0.7) + (ngram_score * 0.6)
            if record.get("source_scope") == "task":
                score += 0.08
            has_meaningful_signal = (
                alias_ratio >= 0.44
                or corpus_ratio >= 0.32
                or token_score >= 0.08
                or ngram_score >= 0.12
            )
            if has_meaningful_signal and score >= 0.32:
                ranked.append((name, score))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:limit]

    def list_names(self, limit: int | None = None) -> list[str]:
        names = sorted(self._variants.keys())
        return names[:limit] if limit else names

    def list_names_by_scope(self, source_scope: str) -> list[str]:
        scope = str(source_scope or "").strip().lower()
        return sorted(
            name for name, record in self._records.items()
            if str(record.get("source_scope", "")).strip().lower() == scope
        )

    def describe_skill(self, name: str) -> dict[str, Any]:
        resolved = self.resolve(name)
        if not resolved:
            return {}
        canonical, _ = resolved
        record = self._records.get(canonical, {})
        return {
            "name": canonical,
            "description": str(record.get("description", "")).strip(),
            "source_scope": str(record.get("source_scope", "global")).strip() or "global",
            "aliases": list(record.get("aliases", [])),
        }

    def resolve(self, requested: str) -> tuple[str, Path] | None:
        key = normalize_skill_name(requested)
        if key in self._variants:
            return key, self._variants[key][0]

        for cand in self._variants:
            if key and (key in cand or cand in key):
                return cand, self._variants[cand][0]
        for cand, record in self._records.items():
            for alias in record.get("aliases", []):
                alias_key = normalize_skill_name(alias)
                if key and alias_key and (key == alias_key or key in alias_key or alias_key in key):
                    return cand, self._variants[cand][0]
        return None

    def load_text(self, requested: str) -> str:
        resolved = self.resolve(requested)
        if not resolved:
            return ""
        _, src = resolved
        return strip_frontmatter(src.read_text(encoding="utf-8"))

    def install_to_workspace(self, workspace: Path, requested_skills: list[str]) -> list[str]:
        installed: list[str] = []
        skills_dir = workspace / "skills"
        skills_dir.mkdir(parents=True, exist_ok=True)

        for raw in requested_skills:
            resolved = self.resolve(raw)
            if not resolved:
                continue
            skill_name, src = resolved
            dst = skills_dir / skill_name
            shutil.copytree(src.parent, dst, dirs_exist_ok=True)
            installed.append(skill_name)

        return sorted(set(installed))

    def match_skills(
        self,
        text: str,
        *,
        query_text: str = "",
        limit: int = 4,
        min_score: float = 2.0,
        allowed_skills: list[str] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        vector_available = bool(getattr(self._vector_index, "available", False))
        allowed_set = {
            normalize_skill_name(item)
            for item in (allowed_skills or [])
            if normalize_skill_name(item)
        }
        if not text.strip():
            return [], {
                "lexical_candidates": [],
                "semantic_candidates": [],
                "semantic_strategy": "disabled",
                "vector_available": vector_available,
                "records_considered": len(allowed_set) if allowed_set else len(self._records),
                "task_hits": [],
            }
        low = text.lower()
        combined_query = "\n".join(part for part in [query_text, text] if str(part).strip())
        query_tokens = self._tokenize(combined_query)
        normalized_text = normalize_skill_name(text)
        normalized_query = normalize_skill_name(combined_query)
        candidate_scores: dict[str, float] = {}
        scored: dict[str, float] = {}
        alias_hits: list[str] = []
        lexical_ranked: list[tuple[str, float]] = []
        for name, record in self._records.items():
            if allowed_set and name not in allowed_set:
                continue
            score = 0.0
            for alias in record["aliases"]:
                alias_key = normalize_skill_name(alias)
                alias_text = alias_key.replace("_", " ")
                alias_tokens = self._tokenize(alias_text)
                if alias_key and (alias_key in normalized_text or alias_key in normalized_query):
                    score += 12.0
                    alias_hits.append(name)
                elif alias_text and alias_text in low:
                    score += 8.0
                    alias_hits.append(name)
                overlap = len(query_tokens & alias_tokens)
                if overlap:
                    score += overlap * 3.0
                    if alias_tokens and overlap == len(alias_tokens):
                        score += 2.0
            desc_overlap = len(query_tokens & record["description_tokens"])
            body_overlap = len(query_tokens & record["body_tokens"])
            score += min(desc_overlap * 1.5, 6.0)
            score += min(body_overlap * 0.25, 3.0)
            if record.get("source_scope") == "task":
                score += 0.75
            if score > 0:
                candidate_scores[name] = score
                lexical_ranked.append((name, score))
            if score >= min_score:
                scored[name] = max(scored.get(name, 0.0), score)

        vector_query = query_text.strip() or text
        semantic_candidates: list[tuple[str, float]]
        semantic_strategy = "fastembed" if vector_available else "soft_semantic"
        if vector_available:
            semantic_candidates = self._vector_index.search(vector_query, limit=max(limit * 3, 12))
            if allowed_set:
                semantic_candidates = [item for item in semantic_candidates if item[0] in allowed_set]
            top_similarity = semantic_candidates[0][1] if semantic_candidates else 0.0
            for name, similarity in semantic_candidates:
                prior_score = scored.get(name, 0.0)
                min_similarity = 0.45 if prior_score < min_score else 0.22
                if similarity < min_similarity:
                    continue
                if prior_score < min_score and (top_similarity - similarity) > 0.16:
                    continue
                scored[name] = max(prior_score, 0.5) + (similarity * 8.0)
        else:
            semantic_candidates = self._soft_semantic_search(
                vector_query,
                limit=max(limit * 3, 12),
                allowed_skills=allowed_set or None,
            )
            for name, similarity in semantic_candidates:
                prior_score = scored.get(name, 0.0)
                if similarity < 0.24 and prior_score < min_score:
                    continue
                scored[name] = max(prior_score, 0.5) + (similarity * 6.0)

        ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
        top_score = ranked[0][1] if ranked else 0.0
        keep_threshold = max(min_score, top_score * 0.45) if top_score else min_score
        filtered_ranked = [item for item in ranked if item[1] >= keep_threshold]
        task_hits = [name for name, _ in filtered_ranked if self._records.get(name, {}).get("source_scope") == "task"]
        diagnostics = {
            "alias_hits": sorted(set(alias_hits)),
            "lexical_candidates": [name for name, _ in sorted(lexical_ranked, key=lambda item: (-item[1], item[0]))[: max(limit * 3, 12)]],
            "semantic_candidates": [name for name, _ in semantic_candidates[: max(limit * 2, 8)]],
            "semantic_strategy": semantic_strategy,
            "vector_available": vector_available,
            "records_considered": len(allowed_set) if allowed_set else len(self._records),
            "keep_threshold": round(keep_threshold, 3),
            "task_hits": task_hits[:limit],
        }
        return [name for name, _ in filtered_ranked[:limit]], diagnostics

    def _lexical_match_skills(
        self,
        text: str,
        *,
        query_text: str = "",
        limit: int = 4,
        min_score: float = 2.0,
        allowed_skills: set[str] | None = None,
    ) -> tuple[list[tuple[str, float]], dict[str, Any]]:
        if not text.strip():
            return [], {
                "alias_hits": [],
                "lexical_candidates": [],
                "keep_threshold": min_score,
                "records_considered": len(allowed_skills or []) or len(self._records),
            }
        low = text.lower()
        combined_query = "\n".join(part for part in [query_text, text] if str(part).strip())
        query_tokens = self._tokenize(combined_query)
        normalized_text = normalize_skill_name(text)
        normalized_query = normalize_skill_name(combined_query)
        alias_hits: list[str] = []
        lexical_ranked: list[tuple[str, float]] = []
        for name, record in self._records.items():
            if allowed_skills and name not in allowed_skills:
                continue
            score = 0.0
            for alias in record["aliases"]:
                alias_key = normalize_skill_name(alias)
                alias_text = alias_key.replace("_", " ")
                alias_tokens = self._tokenize(alias_text)
                if alias_key and (alias_key in normalized_text or alias_key in normalized_query):
                    score += 12.0
                    alias_hits.append(name)
                elif alias_text and alias_text in low:
                    score += 8.0
                    alias_hits.append(name)
                overlap = len(query_tokens & alias_tokens)
                if overlap:
                    score += overlap * 3.0
                    if alias_tokens and overlap == len(alias_tokens):
                        score += 2.0
            desc_overlap = len(query_tokens & record["description_tokens"])
            body_overlap = len(query_tokens & record["body_tokens"])
            score += min(desc_overlap * 1.5, 6.0)
            score += min(body_overlap * 0.25, 3.0)
            if record.get("source_scope") == "task":
                score += 0.75
            if score > 0:
                lexical_ranked.append((name, score))

        ranked = sorted(lexical_ranked, key=lambda item: (-item[1], item[0]))
        top_score = ranked[0][1] if ranked else 0.0
        keep_threshold = max(min_score, top_score * 0.45) if top_score else min_score
        filtered_ranked = [item for item in ranked if item[1] >= keep_threshold]
        diagnostics = {
            "alias_hits": sorted(set(alias_hits)),
            "lexical_candidates": [name for name, _ in ranked[: max(limit * 3, 12)]],
            "keep_threshold": round(keep_threshold, 3),
            "records_considered": len(allowed_skills or []) or len(self._records),
        }
        return filtered_ranked[:limit], diagnostics

    def task2vec_match(
        self,
        text: str,
        *,
        query_text: str = "",
        limit: int = 3,
        allowed_skills: list[str] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        vector_available = bool(getattr(self._vector_index, "available", False))
        allowed_set = {
            normalize_skill_name(item)
            for item in (allowed_skills or [])
            if normalize_skill_name(item)
        }
        if not text.strip():
            return [], {
                "task2vec_candidates": [],
                "task2vec_strategy": "disabled",
                "vector_available": vector_available,
                "records_considered": len(allowed_set) if allowed_set else len(self._records),
                "task_hits": [],
            }
        vector_query = query_text.strip() or text
        strategy = "fastembed" if vector_available else "soft_semantic"
        if vector_available:
            semantic_candidates = self._vector_index.search(vector_query, limit=max(limit * 3, 9))
            if allowed_set:
                semantic_candidates = [item for item in semantic_candidates if item[0] in allowed_set]
            top_similarity = semantic_candidates[0][1] if semantic_candidates else 0.0
            keep_threshold = max(0.45, top_similarity - 0.16) if top_similarity else 0.45
        else:
            semantic_candidates = self._soft_semantic_search(
                vector_query,
                limit=max(limit * 3, 9),
                allowed_skills=allowed_set or None,
            )
            top_similarity = semantic_candidates[0][1] if semantic_candidates else 0.0
            keep_threshold = max(0.24, top_similarity - 0.18) if top_similarity else 0.24
        filtered = [name for name, similarity in semantic_candidates if similarity >= keep_threshold]
        task_hits = [name for name in filtered if self._records.get(name, {}).get("source_scope") == "task"]
        return filtered[:limit], {
            "task2vec_candidates": [name for name, _ in semantic_candidates[: max(limit * 2, 6)]],
            "task2vec_strategy": strategy,
            "vector_available": vector_available,
            "records_considered": len(allowed_set) if allowed_set else len(self._records),
            "keep_threshold": round(keep_threshold, 3),
            "task_hits": task_hits[:limit],
        }

    def find_skills_inbase(
        self,
        text: str,
        *,
        query_text: str = "",
        limit: int = 4,
        min_score: float = 2.0,
    ) -> list[str]:
        matches, _ = self._lexical_match_skills(
            text,
            query_text=query_text,
            limit=limit,
            min_score=min_score,
        )
        return [name for name, _ in matches]


class WorkerAgent:
    def __init__(
        self,
        worker_id: str,
        provider: CustomProvider,
        model: str,
        workspace: Path,
        skill_catalog: SkillCatalog,
        requested_skills: list[str],
        default_skills: list[str],
        max_tokens: int,
        temperature: float | None,
        llm_timeout_sec: int,
        prompt_library: PromptLibrary,
        worker_protocol_text: str,
        inherited_bundle_exports: list[dict[str, Any]] | None = None,
        execution_backend: str = "single_run",
        communication_mode: str = "",
        evolver_model: str = "",
        codex_thread_model: str = "gpt-5.4",
        codex_session_key: str = "",
        codex_thread_id: str = "",
        task_workspace: Path | None = None,
        forwarded_command_template: str = "",
    ) -> None:
        self.worker_id = worker_id
        self.provider = provider
        self.model = model
        self.workspace = workspace
        if self.workspace.exists():
            shutil.rmtree(self.workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.log_path = self.workspace / "actions.log"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.llm_timeout_sec = llm_timeout_sec
        self.prompt_library = prompt_library
        self.worker_protocol_text = worker_protocol_text
        self.inherited_bundle_exports = [item for item in (inherited_bundle_exports or []) if isinstance(item, dict)]
        self.execution_backend = normalize_worker_backend_name(execution_backend)
        self.communication_mode = normalize_worker_communication_mode(
            communication_mode,
            backend=self.execution_backend,
        )
        self.evolver_model = str(evolver_model or model).strip() or model
        self.codex_thread_model = str(codex_thread_model or "gpt-5.4").strip() or "gpt-5.4"
        self.codex_session_key = str(codex_session_key or "").strip()
        self.codex_thread_id = str(codex_thread_id or "").strip()
        self.forwarded_command_template = str(forwarded_command_template or "").strip()
        self.task_workspace = Path(task_workspace).expanduser().resolve() if task_workspace is not None else None
        self.default_skills = [normalize_skill_name(s) for s in default_skills if normalize_skill_name(s)]
        self.requested_skills = [normalize_skill_name(s) for s in requested_skills if normalize_skill_name(s)]
        if self.execution_backend not in {"single_run", "forwarded_cli", "pi_agent_cli", "eva", "codex_thread"}:
            raise ValueError(f"unsupported worker execution_backend: {self.execution_backend}")

        combined_skills = list(dict.fromkeys([*self.default_skills, *self.requested_skills]))
        self.skills = skill_catalog.install_to_workspace(self.workspace, combined_skills)
        self.inherited_skill_names = self._install_inherited_bundle_skills(self.inherited_bundle_exports)
        self.skills = sorted(set([*self.skills, *self.inherited_skill_names]))
        self.loader = SkillsLoader(workspace=self.workspace)
        self.skill_texts = {s: (self.loader.load_skill(s) or "") for s in self.skills}
        self.skill_paths = {s: self.workspace / "skills" / s for s in self.skills}
        self.broadcasts: list[dict[str, Any]] = []
        self._codex_runtime: Any | None = None
        self._codex_thread: Any | None = None
        self._codex_thread_cwd: str = ""
        self._codex_resume_count = 0
        self._codex_start_count = 0
        self._codex_compact_count = 0
        self._codex_last_compacted_at = ""
        self._codex_last_compact_requested_at = ""
        self._codex_last_read_at = ""
        self._codex_last_turn_count = 0
        self._codex_last_item_count = 0
        self._codex_native_skill_root = ""
        self._codex_visible_skill_names: list[str] = []
        self._codex_execution_mode = "native_spawn_agent"
        self._codex_parent_thread_id = ""
        self._codex_agent_ref = ""
        self._codex_agent_role = ""
        self._codex_agent_nickname = ""
        self._codex_subagent_thread_id = ""
        self._codex_subagent_status = "unmapped"

        append_log(
            self.log_path,
            f"INIT worker={self.worker_id} backend={self.execution_backend} mode={self.communication_mode} evolver_model={self.evolver_model} skills={self.skills}",
        )

    def close(self) -> None:
        codex_runtime = self._codex_runtime
        self._codex_runtime = None
        self._codex_thread = None
        self._codex_thread_cwd = ""
        if codex_runtime is None:
            return
        try:
            codex_runtime.close()
        except Exception:
            pass

    def codex_short_memory_state(self) -> dict[str, Any]:
        thread_id = ""
        if self._codex_thread is not None:
            thread_id = str(getattr(self._codex_thread, "id", "") or "").strip()
        if not thread_id:
            thread_id = self.codex_thread_id
        return {
            "session_thread_id": thread_id,
            "short_memory_mode": "codex_thread_compact",
            "use_codex_short_memory": True,
            "orchestrator_binding_mode": "session_thread_root",
            "worker_binding_mode": "subagent_reference",
            "thread_model": self.codex_thread_model,
            "thread_cwd": self._codex_thread_cwd,
            "thread_status": "loaded" if thread_id else "not_started",
            "resume_count": self._codex_resume_count,
            "start_count": self._codex_start_count,
            "compact_count": self._codex_compact_count,
            "last_compacted_at": self._codex_last_compacted_at,
            "last_compact_requested_at": self._codex_last_compact_requested_at,
            "last_read_at": self._codex_last_read_at,
            "last_turn_count": self._codex_last_turn_count,
            "last_item_count": self._codex_last_item_count,
            "native_skill_mode": "codex_repo_agents_skills",
            "native_skill_root": self._codex_native_skill_root,
            "visible_skill_names": list(self._codex_visible_skill_names[:8]),
            "extended_history_enabled": True,
            "updated_at": now_iso(),
        }

    @staticmethod
    def _codex_agent_role_for_stage(stage: Any, resolved_skills: list[str] | None = None) -> str:
        resolved = [normalize_skill_name(item) for item in (resolved_skills or []) if normalize_skill_name(item)]
        if OrchestratorEngine._is_validation_stage(stage):
            return "reviewer"
        if resolved:
            return resolved[0]
        group_id = normalize_skill_name(getattr(stage, "skill_group_id", ""))
        if group_id:
            return group_id
        return normalize_skill_name(getattr(stage, "stage_id", "")) or "worker"

    @staticmethod
    def _codex_agent_nickname_for_worker(worker_id: str, stage: Any) -> str:
        stage_hint = normalize_skill_name(getattr(stage, "stage_id", "")) or "stage"
        worker_hint = normalize_skill_name(worker_id) or "worker"
        return f"{worker_hint}_{stage_hint}"[:48]

    def configure_codex_worker_mapping(
        self,
        *,
        worker_key: str,
        stage: Any,
        resolved_skills: list[str] | None = None,
        session_thread_id: str = "",
    ) -> dict[str, str]:
        self._codex_execution_mode = "native_spawn_agent"
        self._codex_parent_thread_id = str(session_thread_id or self.codex_thread_id or "").strip()
        self._codex_agent_role = self._codex_agent_role_for_stage(stage, resolved_skills)
        self._codex_agent_nickname = self._codex_agent_nickname_for_worker(self.worker_id, stage)
        stage_ref = normalize_skill_name(getattr(stage, "stage_id", "")) or "stage"
        key_ref = normalize_skill_name(worker_key) or normalize_skill_name(self.worker_id) or "worker"
        self._codex_agent_ref = f"{key_ref}:{stage_ref}"[:120]
        if not self._codex_subagent_thread_id:
            self._codex_subagent_thread_id = ""
        self._codex_subagent_status = "mapped"
        return self.codex_worker_mapping_state()

    def codex_worker_mapping_state(self) -> dict[str, str]:
        return {
            "execution_mode": str(self._codex_execution_mode or "native_spawn_agent"),
            "parent_thread_id": str(self._codex_parent_thread_id or self.codex_thread_id or "").strip(),
            "agent_ref": str(self._codex_agent_ref or "").strip(),
            "agent_role": str(self._codex_agent_role or "").strip(),
            "agent_nickname": str(self._codex_agent_nickname or "").strip(),
            "subagent_thread_id": str(self._codex_subagent_thread_id or "").strip(),
            "subagent_status": str(self._codex_subagent_status or "unmapped").strip(),
        }

    def _update_codex_subagent_mapping_from_items(self, items: list[Any]) -> None:
        def _enum_text(value: Any) -> str:
            if value is None:
                return ""
            raw = getattr(value, "value", value)
            return str(raw or "").strip()

        for item in items:
            obj = item.root if hasattr(item, "root") else item
            item_type = str(getattr(obj, "type", "") or "").strip()
            if item_type != "collabAgentToolCall":
                continue
            tool = _enum_text(getattr(obj, "tool", ""))
            if tool not in {"spawnAgent", "spawn_agent"}:
                continue
            receiver_ids = list(getattr(obj, "receiver_thread_ids", []) or getattr(obj, "receiverThreadIds", []) or [])
            if receiver_ids:
                self._codex_subagent_thread_id = str(receiver_ids[0] or "").strip()
            status = _enum_text(getattr(obj, "status", ""))
            if status:
                self._codex_subagent_status = status
            prompt = str(getattr(obj, "prompt", "") or "").strip()
            if prompt and not self._codex_agent_ref:
                self._codex_agent_ref = clip_text(prompt, 120)

    def _build_codex_spawn_agent_prompt(
        self,
        *,
        worker_prompt: str,
        worker_mapping: dict[str, str],
        skill_inputs: list[Any],
        execution_envelope: dict[str, Any] | None = None,
    ) -> str:
        skill_lines: list[str] = []
        for item in skill_inputs[:4]:
            name = str(getattr(item, "name", "") or "").strip()
            path = str(getattr(item, "path", "") or "").strip()
            if name and path:
                skill_lines.append(f"- skill `{name}` at `{path}`")
        if not skill_lines:
            skill_lines.append("- no explicit stage skills were attached")
        envelope_text = json.dumps(execution_envelope or {}, ensure_ascii=False, indent=2)
        return "\n".join(
            [
                "Use Codex native collaboration for this stage.",
                "You must use the `spawn_agent` tool exactly once for the main execution of this stage.",
                f"Spawn the child with role `{worker_mapping.get('agent_role', '') or 'worker'}` and nickname `{worker_mapping.get('agent_nickname', '') or self.worker_id}` if the tool arguments allow it.",
                "Pass the stage execution envelope to the child, include the explicit skill items listed below when possible, then wait for the child to finish and synthesize the final result yourself.",
                "Do not solve the task inline unless spawn_agent fails or is unavailable.",
                "After the child finishes, return only the required JSON object.",
                "Treat `allowed_skills`, `required_outputs`, `bundle_policy`, and `evolution_policy` in the envelope as hard constraints.",
                "",
                "Explicit skills to pass to the child when possible:",
                *skill_lines,
                "",
                "Stage execution envelope:",
                envelope_text,
                "",
                "Worker stage brief follows.",
                worker_prompt,
            ]
        )

    def _refresh_loaded_skills(self) -> None:
        self.skills = sorted(set([*self.skills, *self.inherited_skill_names]))
        self.loader = SkillsLoader(workspace=self.workspace)
        self.skill_texts = {s: (self.loader.load_skill(s) or "") for s in self.skills}
        self.skill_paths = {s: self.workspace / "skills" / s for s in self.skills}

    @staticmethod
    def _codex_client(runtime: Any) -> Any | None:
        return getattr(runtime, "_client", None) if runtime is not None else None

    def _codex_native_skill_root_for_cwd(self, cwd: Path) -> Path:
        return cwd / ".agents" / "skills"

    def _sync_codex_native_skill_root(self, cwd: Path) -> Path:
        native_root = self._codex_native_skill_root_for_cwd(cwd)
        native_root.mkdir(parents=True, exist_ok=True)
        for skill_name, src in self.skill_paths.items():
            if not src.exists():
                continue
            dst = native_root / skill_name
            shutil.copytree(src, dst, dirs_exist_ok=True)
        self._codex_native_skill_root = str(native_root)
        return native_root

    def _build_codex_skill_inputs(self, cwd: Path) -> list[Any]:
        components = load_openai_codex_sdk_components()
        skill_input_cls = components.get("SkillInput")
        if skill_input_cls is None:
            return []
        native_root = self._sync_codex_native_skill_root(cwd)
        selected_skills = [
            skill
            for skill in [*self.requested_skills, *self.inherited_skill_names]
            if skill in self.skill_paths
        ]
        selected_skills = list(dict.fromkeys(selected_skills))[:4]
        items: list[Any] = []
        for skill_name in selected_skills:
            skill_md = native_root / skill_name / "SKILL.md"
            if not skill_md.exists():
                continue
            items.append(skill_input_cls(name=skill_name, path=str(skill_md)))
        return items

    def _codex_request(self, method: str, payload: dict[str, Any], *, response_model: Any) -> Any | None:
        client = self._codex_client(self._codex_runtime)
        if client is None or not hasattr(client, "request"):
            return None
        return client.request(method, payload, response_model=response_model)

    def _collect_git_metadata_for_thread(self, cwd: Path) -> dict[str, Any]:
        def _run_git(args: list[str]) -> str:
            try:
                proc = subprocess.run(
                    ["git", *args],
                    cwd=str(cwd),
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except Exception:
                return ""
            if proc.returncode != 0:
                return ""
            return str(proc.stdout or "").strip()

        if _run_git(["rev-parse", "--is-inside-work-tree"]).lower() != "true":
            return {}
        patch: dict[str, Any] = {}
        sha = _run_git(["rev-parse", "HEAD"])
        branch = _run_git(["branch", "--show-current"])
        origin_url = _run_git(["remote", "get-url", "origin"])
        if sha:
            patch["sha"] = sha
        if branch:
            patch["branch"] = branch
        if origin_url:
            patch["originUrl"] = origin_url
        return patch

    def _update_codex_thread_metadata(self, cwd: Path) -> None:
        if not self.codex_thread_id:
            return
        components = load_openai_codex_sdk_components()
        response_model = components.get("ThreadMetadataUpdateResponse")
        if response_model is None:
            return
        git_info = self._collect_git_metadata_for_thread(cwd)
        if not git_info:
            return
        try:
            self._codex_request(
                "thread/metadata/update",
                {
                    "threadId": self.codex_thread_id,
                    "gitInfo": git_info,
                },
                response_model=response_model,
            )
        except Exception as exc:
            append_log(
                self.log_path,
                f"CODEX_THREAD_METADATA_FAIL worker={self.worker_id} thread_id={self.codex_thread_id} err={type(exc).__name__}:{exc}",
            )

    def _refresh_codex_skills_registry(self, cwd: Path, *, force_reload: bool = False) -> None:
        components = load_openai_codex_sdk_components()
        response_model = components.get("SkillsListResponse")
        if response_model is None:
            return
        try:
            response = self._codex_request(
                "skills/list",
                {
                    "cwds": [str(cwd)],
                    "forceReload": bool(force_reload),
                },
                response_model=response_model,
            )
        except Exception as exc:
            append_log(
                self.log_path,
                f"CODEX_SKILLS_LIST_FAIL worker={self.worker_id} cwd={cwd} err={type(exc).__name__}:{exc}",
            )
            return
        names: list[str] = []
        for entry in getattr(response, "data", []) or []:
            if str(getattr(entry, "cwd", "") or "").strip() != str(cwd):
                continue
            for skill in getattr(entry, "skills", []) or []:
                name = str(getattr(skill, "name", "") or "").strip()
                if name and name not in names:
                    names.append(name)
        self._codex_visible_skill_names = names[:12]

    def _refresh_codex_thread_snapshot(self, *, include_turns: bool = False) -> None:
        if self._codex_thread is None:
            return
        try:
            persisted = self._codex_thread.read(include_turns=include_turns)
        except Exception as exc:
            append_log(
                self.log_path,
                f"CODEX_THREAD_READ_FAIL worker={self.worker_id} thread_id={self.codex_thread_id} err={type(exc).__name__}:{exc}",
            )
            return
        thread_obj = getattr(persisted, "thread", None)
        turns = list(getattr(thread_obj, "turns", []) or []) if include_turns and thread_obj is not None else []
        item_count = 0
        for turn in turns:
            item_count += len(list(getattr(turn, "items", []) or []))
        self._codex_last_turn_count = len(turns)
        self._codex_last_item_count = item_count
        self._codex_last_read_at = now_iso()

    def _install_inherited_bundle_skills(self, bundle_exports: list[dict[str, Any]]) -> list[str]:
        installed: list[str] = []
        if not bundle_exports:
            return installed
        skills_dir = self.workspace / "skills"
        skills_dir.mkdir(parents=True, exist_ok=True)
        for item in bundle_exports:
            skill_name = normalize_skill_name(str(item.get("skill_name", "")).strip())
            bundle_root = Path(str(item.get("bundle_root", "")).strip())
            if not skill_name or not bundle_root.exists():
                continue
            dst = skills_dir / skill_name
            shutil.copytree(bundle_root, dst, dirs_exist_ok=True)
            installed.append(skill_name)
        return list(dict.fromkeys(installed))

    def sync_inherited_bundle_exports(self, bundle_exports: list[dict[str, Any]] | None) -> list[str]:
        if not bundle_exports:
            return []
        existing_ids = {
            str(item.get("export_id", "")).strip()
            for item in self.inherited_bundle_exports
            if isinstance(item, dict)
        }
        new_exports: list[dict[str, Any]] = []
        for item in bundle_exports:
            if not isinstance(item, dict):
                continue
            export_id = str(item.get("export_id", "")).strip()
            if export_id and export_id in existing_ids:
                continue
            new_exports.append(item)
            if export_id:
                existing_ids.add(export_id)
        if not new_exports:
            return []
        self.inherited_bundle_exports.extend(new_exports)
        installed = self._install_inherited_bundle_skills(new_exports)
        if installed:
            self.inherited_skill_names = list(dict.fromkeys([*self.inherited_skill_names, *installed]))
            self._refresh_loaded_skills()
            append_log(
                self.log_path,
                "INHERITED_BUNDLES "
                + json.dumps(
                    {
                        "export_ids": [
                            str(item.get("export_id", "")).strip()
                            for item in new_exports
                            if str(item.get("export_id", "")).strip()
                        ],
                        "skills": installed,
                    },
                    ensure_ascii=False,
                ),
            )
        return installed

    def receive_broadcast(self, payload: dict[str, Any]) -> None:
        self.broadcasts.append(payload)
        self.broadcasts = self.broadcasts[-40:]
        append_log(self.log_path, "BROADCAST " + json.dumps(payload, ensure_ascii=False))

    def _build_dependency_handoffs(
        self,
        *,
        task_id: str,
        upstream_outputs: dict[str, StageOutcome],
        depends_on: list[str],
    ) -> list[dict[str, Any]]:
        handoffs: list[dict[str, Any]] = []
        for sid in depends_on:
            out = upstream_outputs.get(sid)
            if not out:
                continue
            handoffs.append(
                {
                    "protocol_version": "orchestrator.stage.v2",
                    "task_id": task_id,
                    "stage_id": sid,
                    "worker_id": out.worker_id,
                    "success": out.success,
                    "summary": out.summary,
                    "artifacts": out.artifacts,
                    "bundle_exports": list(((out.handoff or {}).get("bundle_exports") or [])[:6]),
                    "error": out.error,
                    "handoff": out.handoff or {},
                }
            )
        return handoffs

    def _build_skill_context(self) -> str:
        context_skills = [
            s
            for s in [*self.requested_skills, *self.inherited_skill_names]
            if s in self.skill_texts and s != "orchestrator_task_protocols"
        ]
        if not context_skills:
            return "[No domain-specific skill loaded]"
        visible_skills = context_skills[:4]
        blocks = []
        for s in visible_skills:
            text = self.skill_texts.get(s, "")
            brief = self._build_skill_brief(text, limit=320)
            skill_dir = self.skill_paths.get(s, self.workspace / "skills" / s)
            script_dir = skill_dir / "scripts"
            script_paths = (
                sorted(path.name for path in script_dir.glob("*") if path.is_file())[:3]
                if script_dir.exists()
                else []
            )
            script_line = ", ".join(script_paths) if script_paths else "[No bundled scripts]"
            origin = "inherited_bundle" if s in self.inherited_skill_names else "requested_skill"
            blocks.append(
                "\n".join(
                    [
                        f"[Skill:{s}]",
                        f"Origin: {origin}",
                        f"Skill directory: {skill_dir}",
                        f"Scripts: {script_line}",
                        "Reuse these assets before reimplementing logic from scratch.",
                        brief,
                    ]
                )
            )
        omitted = len(context_skills) - len(visible_skills)
        if omitted > 0:
            blocks.append(f"[+{omitted} additional loaded skills omitted from inline context]")
        return "\n\n".join(blocks)

    def _is_claude_forwarded_backend(self) -> bool:
        if self.execution_backend != "forwarded_cli":
            return False
        template = str(self.forwarded_command_template or "").strip().lower()
        return bool(re.search(r"(^|[\s/])claude($|[\s-])", template))

    def _build_worker_payload(
        self,
        *,
        objective: str,
        stage: PlanStage,
        session_context: dict[str, Any],
        dependency_handoffs: list[dict[str, Any]],
        expected_outputs: list[str],
        stage_dir: Path,
        delivery_bundle: dict[str, Any],
        execution_contract: dict[str, Any],
        execution_envelope: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.communication_mode == "third_party_collab":
            return {
                "communication_mode": self.communication_mode,
                "task_objective": clip_text(objective, 2400),
                "stage": {
                    **asdict(stage),
                    "artifact_targets": expected_outputs[:8],
                },
                "session_context": session_context,
                "dependency_handoffs": dependency_handoffs,
                "expected_outputs": expected_outputs,
                "worker_id": self.worker_id,
                "worker_backend": self.execution_backend,
                "evolver_model": self.evolver_model,
                "worker_workspace": str(self.workspace),
                "stage_dir": str(stage_dir),
                "skills_dir": str(self.workspace / "skills"),
                "skill_paths": {name: str(path) for name, path in self.skill_paths.items()},
                "delivery_bundle": delivery_bundle,
                "execution_contract": execution_contract,
                "stage_execution_envelope": execution_envelope or {},
            }

        compact_session_context = self._compact_forwarded_session_context(session_context)
        compact_dependency_handoffs = [
            {
                "stage_id": handoff.get("stage_id", ""),
                "success": bool(handoff.get("success", False)),
                "summary": clip_text(handoff.get("summary", "") or handoff.get("error", ""), 180),
                "artifacts": list((handoff.get("artifacts") or [])[:3]),
                "validation": str(((handoff.get("handoff") or {}).get("validation", ""))).strip(),
            }
            for handoff in dependency_handoffs[:3]
            if isinstance(handoff, dict)
        ]
        return {
            "communication_mode": self.communication_mode,
            "task_objective": clip_text(objective, 600),
            "stage": {
                "stage_id": stage.stage_id,
                "title": stage.title,
                "description": clip_text(stage.description, 260),
                "skill_group_id": stage.skill_group_id,
                "required_skills": list(stage.required_skills[:3]),
                "depends_on": list(stage.depends_on[:4]),
                "success_criteria": [clip_text(item, 140) for item in stage.success_criteria[:3]],
                "artifact_targets": expected_outputs[:4],
            },
            "session_context": compact_session_context,
            "dependency_handoffs": compact_dependency_handoffs,
            "expected_outputs": expected_outputs,
            "worker_id": self.worker_id,
            "worker_backend": self.execution_backend,
            "evolver_model": self.evolver_model,
            "worker_workspace": str(self.workspace),
            "stage_dir": str(stage_dir),
            "skills_dir": str(self.workspace / "skills"),
            "skill_paths": {name: str(path) for name, path in self.skill_paths.items()},
            "delivery_bundle": delivery_bundle,
            "execution_contract": execution_contract,
            "stage_execution_envelope": execution_envelope or {},
        }

    @staticmethod
    def _clip_text(value: Any, limit: int = 240) -> str:
        return " ".join(str(value or "").split())[:limit]

    def _finalize_delivery_bundle(
        self,
        *,
        task_id: str,
        stage: PlanStage,
        outcome: StageOutcome,
        delivery_bundle: dict[str, Any] | None,
    ) -> StageOutcome:
        if not delivery_bundle:
            return outcome
        validation = validate_delivery_bundle(delivery_bundle)
        export_record = write_delivery_bundle_manifest(
            delivery_bundle=delivery_bundle,
            stage=stage,
            task_id=task_id,
            validation=validation,
        )
        bundle_artifacts = collect_delivery_bundle_artifacts(delivery_bundle)
        artifacts = list(dict.fromkeys([*outcome.artifacts, *bundle_artifacts]))
        handoff = dict(outcome.handoff or {})
        raw_candidates = handoff.get("evolution_candidates") if isinstance(handoff.get("evolution_candidates"), list) else []
        normalized_candidates = [
            item
            for item in (
                normalize_evolution_candidate(
                    candidate,
                    delivery_bundle=delivery_bundle,
                    stage=stage,
                    task_id=task_id,
                )
                for candidate in raw_candidates
            )
            if item is not None
        ]
        if not normalized_candidates:
            fallback_candidate = fallback_evolution_candidate(
                delivery_bundle=delivery_bundle,
                stage=stage,
                task_id=task_id,
            )
            if fallback_candidate is not None:
                normalized_candidates = [fallback_candidate]
        candidate_gate = gate_evolution_candidates(
            candidates=normalized_candidates,
            delivery_bundle=delivery_bundle,
            validation=validation,
            stage=stage,
        )
        accepted_candidates = candidate_gate.get("accepted", [])
        handoff["bundle_exports"] = [export_record] if export_record and accepted_candidates else []
        handoff["delivery_bundle_validation"] = validation
        handoff["evolution_candidates"] = normalized_candidates[:4]
        handoff["accepted_evolution_candidates"] = accepted_candidates[:4]
        handoff["rejected_evolution_candidates"] = list(candidate_gate.get("rejected", [])[:6])
        if export_record and export_record.get("manifest_path"):
            artifacts = list(dict.fromkeys([*artifacts, str(export_record["manifest_path"])]))
        bundle_required = self.communication_mode == "native_multi_agent"
        gate_valid = bool(validation.get("valid", False)) and bool(accepted_candidates)
        success = outcome.success and (gate_valid if bundle_required else True)
        error = outcome.error
        summary = outcome.summary
        if bundle_required and outcome.success and not gate_valid:
            candidate_errors = [
                *[str(item) for item in (validation.get("errors") or [])[:4]],
                *[
                    ";".join(item.get("errors", [])[:3])
                    for item in candidate_gate.get("rejected", [])[:2]
                    if isinstance(item, dict) and item.get("errors")
                ],
            ]
            error = "evolution_gate_failed: " + "; ".join([item for item in candidate_errors if item][:4])
            summary = self._clip_text(" ".join(part for part in [summary, "evolution acceptance gate failed"] if part), 220)
        elif (not bundle_required) and outcome.success and not validation.get("valid", False):
            summary = self._clip_text(
                " ".join(part for part in [summary, "bundle validation deferred for third_party_collab"] if part),
                220,
            )
        return StageOutcome(
            stage_id=outcome.stage_id,
            worker_id=outcome.worker_id,
            success=success,
            summary=summary,
            artifacts=artifacts,
            commands=list(outcome.commands),
            duration_sec=outcome.duration_sec,
            error=error,
            handoff=handoff,
            usage=dict(outcome.usage or {}),
        )

    @staticmethod
    def _build_skill_brief(text: str, *, limit: int = 360) -> str:
        raw = str(text or "").strip()
        if not raw:
            return "[No skill guidance available]"
        frontmatter = ""
        body = raw
        if raw.startswith("---"):
            match = re.match(r"^---\n(.*?)\n---\n?(.*)$", raw, flags=re.S)
            if match:
                frontmatter = match.group(1)
                body = match.group(2)
        description = ""
        if frontmatter:
            desc_match = re.search(r"^description:\s*(.+)$", frontmatter, flags=re.M)
            if desc_match:
                description = desc_match.group(1).strip()
        snippets: list[str] = []
        if description:
            snippets.append(description)
        in_code = False
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            normalized = stripped.lstrip("#").strip() if stripped.startswith("#") else stripped
            if not normalized:
                continue
            if normalized.startswith("- "):
                normalized = normalized[2:].strip()
            elif stripped.startswith("#"):
                normalized = f"Section: {normalized}"
            elif len(snippets) >= 3:
                continue
            if normalized and normalized not in snippets:
                snippets.append(normalized)
            joined = " | ".join(snippets)
            if len(joined) >= limit:
                return clip_text(joined, limit)
        return clip_text(" | ".join(snippets) or raw, limit)

    def _summarize_dependency_handoffs(self, dependency_handoffs: list[dict[str, Any]]) -> list[str]:
        lines: list[str] = []
        for handoff in dependency_handoffs[:3]:
            stage_id = clip_text(handoff.get("stage_id", ""), 48)
            summary = clip_text(handoff.get("summary", "") or handoff.get("error", ""), 140)
            artifacts = [Path(str(path)).name for path in (handoff.get("artifacts") or [])[:2] if str(path).strip()]
            bundle_skills = [
                clip_text(item.get("skill_name", ""), 48)
                for item in ((handoff.get("bundle_exports") or [])[:2])
                if isinstance(item, dict) and str(item.get("skill_name", "")).strip()
            ]
            parts = [f"- {stage_id}"]
            if summary:
                parts.append(summary)
            if artifacts:
                parts.append("artifacts=" + ", ".join(artifacts))
            if bundle_skills:
                parts.append("bundle_skills=" + ", ".join(bundle_skills))
            lines.append(" | ".join(parts))
        return lines

    def _compact_forwarded_session_context(self, session_context: dict[str, Any]) -> dict[str, Any]:
        compact: dict[str, Any] = {}
        if not isinstance(session_context, dict):
            return compact
        session_key = str(session_context.get("session_key", "")).strip()
        if session_key:
            compact["session_key"] = session_key
        feedback = session_context.get("feedback_context") or session_context.get("remediation_feedback")
        if isinstance(feedback, dict) and feedback:
            compact_feedback: dict[str, Any] = {}
            for key, value in feedback.items():
                if not isinstance(key, str) or value is None:
                    continue
                if key == "mutation_context" and isinstance(value, dict):
                    compact_feedback[key] = {
                        "freeze_completed_nodes": bool(value.get("freeze_completed_nodes")),
                        "allow_add_nodes": bool(value.get("allow_add_nodes")),
                        "allow_delete_nodes": bool(value.get("allow_delete_nodes")),
                        "allow_merge_nodes": bool(value.get("allow_merge_nodes")),
                        "frozen_stage_ids": [clip_text(item, 80) for item in (value.get("frozen_stage_ids") or [])[:6]],
                        "mutable_stage_ids": [clip_text(item, 80) for item in (value.get("mutable_stage_ids") or [])[:6]],
                        "frozen_artifacts": [Path(str(item)).name for item in (value.get("frozen_artifacts") or [])[:4]],
                        "frozen_stage_notes": [
                            {
                                "stage_id": clip_text(item.get("stage_id", ""), 80),
                                "summary": clip_text(item.get("summary", ""), 120),
                                "artifacts": [Path(str(path)).name for path in (item.get("artifacts") or [])[:2]],
                            }
                            for item in (value.get("frozen_stage_notes") or [])[:4]
                            if isinstance(item, dict)
                        ],
                    }
                elif key == "previous_task_skill_proposal" and isinstance(value, dict):
                    compact_feedback[key] = {
                        "allowed_skills": list((value.get("allowed_skills") or [])[:6]),
                        "skill_groups": [
                            {
                                "group_id": item.get("group_id", ""),
                                "skills": list((item.get("skills") or [])[:3]),
                            }
                            for item in (value.get("skill_groups") or [])[:4]
                            if isinstance(item, dict)
                        ],
                    }
                elif isinstance(value, list):
                    compact_feedback[key] = [clip_text(item, 160) for item in value[:6]]
                elif isinstance(value, dict):
                    compact_feedback[key] = {sub_key: clip_text(sub_val, 160) for sub_key, sub_val in list(value.items())[:6]}
                else:
                    compact_feedback[key] = clip_text(value, 220)
            compact["feedback_context"] = compact_feedback
        worker_context = session_context.get("worker_context")
        if isinstance(worker_context, dict) and worker_context:
            compact["worker_context"] = {
                "worker_id": worker_context.get("worker_id", ""),
                "skills": list((worker_context.get("skills") or [])[:3]),
                "inherited_skills": list((worker_context.get("inherited_skills") or [])[:3]),
                "recent_defects": [clip_text(item, 160) for item in (worker_context.get("recent_defects") or [])[:3]],
                "stage_history": [clip_text(item, 120) for item in (worker_context.get("stage_history") or [])[-2:]],
                "capability_spec": {
                    "allowed_skills": list((((worker_context.get("capability_spec") or {}).get("allowed_skills")) or [])[:4]),
                    "resume_policy": clip_text(((worker_context.get("capability_spec") or {}).get("resume_policy", "")), 60),
                    "context_window_mode": clip_text(((worker_context.get("capability_spec") or {}).get("context_window_mode", "")), 60),
                },
            }
        evolution_context = session_context.get("evolution_context")
        if isinstance(evolution_context, dict) and evolution_context:
            compact["evolution_context"] = {
                "mode": clip_text(evolution_context.get("mode", ""), 60),
                "installed_inherited_skills": list((evolution_context.get("installed_inherited_skills") or [])[:4]),
                "available_bundle_skills": [
                    {
                        "skill_name": clip_text(item.get("skill_name", ""), 80),
                        "source_stage_id": clip_text(item.get("source_stage_id", ""), 80),
                        "scripts": [clip_text(part, 80) for part in (item.get("scripts") or [])[:2]],
                        "expected_outputs": [clip_text(part, 80) for part in (item.get("expected_outputs") or [])[:2]],
                    }
                    for item in (evolution_context.get("available_bundle_skills") or [])[:3]
                    if isinstance(item, dict)
                ],
            }
        global_context = session_context.get("global_context")
        if isinstance(global_context, dict) and global_context:
            task_contract = global_context.get("task_contract") if isinstance(global_context.get("task_contract"), dict) else {}
            current_stage = global_context.get("current_stage_position") if isinstance(global_context.get("current_stage_position"), dict) else {}
            compact["global_context"] = {
                "objective": clip_text(task_contract.get("objective", ""), 260),
                "planner_notes": clip_text(task_contract.get("planner_notes", ""), 140),
                "current_stage_position": {
                    "stage_id": current_stage.get("stage_id", ""),
                    "depends_on": list((current_stage.get("depends_on") or [])[:3]),
                },
                "completed_stage_briefs": [
                    {
                        "stage_id": item.get("stage_id", ""),
                        "summary": clip_text(item.get("summary", ""), 120),
                        "artifacts": [Path(str(path)).name for path in (item.get("artifacts") or [])[:2]],
                        "trace_excerpt": [clip_text(part, 90) for part in (item.get("trace_excerpt") or [])[:1]],
                    }
                    for item in (global_context.get("completed_stage_briefs") or [])[:2]
                    if isinstance(item, dict)
                ],
                "recent_session_broadcasts": [
                    {
                        "stage_id": item.get("stage_id", ""),
                        "summary": clip_text(item.get("summary", ""), 100),
                        "trace_excerpt": [clip_text(part, 80) for part in (item.get("trace_excerpt") or [])[:1]],
                    }
                    for item in (global_context.get("recent_session_broadcasts") or [])[:1]
                    if isinstance(item, dict)
                ],
            }
        validation_context = session_context.get("validation_context")
        if isinstance(validation_context, dict) and validation_context:
            compact["validation_context"] = {
                "mode": validation_context.get("mode", ""),
                "command": clip_text(validation_context.get("command", ""), 200),
                "source": clip_text(validation_context.get("source", ""), 120),
                "max_runtime_sec": validation_context.get("max_runtime_sec", 0),
            }
        return compact

    def _build_toolset_context(self) -> str:
        lines = [
            "Execution toolset:",
            f"- One shell command per turn executed from /root unless command changes directory explicitly",
            "- File editing primitives are available via action_type=`write_file`, `append_file`, and `replace_in_file`",
            "- Prefer `write_file` for creating or rewriting a full source file, `append_file` for small tail additions, and `replace_in_file` for targeted repairs after concrete errors",
            "- Python 3 is available via `python3`; use `python3 -S` when sitecustomize noise obscures the real error",
            "- You can read and write files under `/app`, `/root`, and the installed worker skill directories",
            "- Preferred code workflow for generated source files: write file -> run `python3 -S -m py_compile <file>` -> run focused behavior validation",
            "- If a shell heredoc or inline script would be long, switch to file editing primitives instead of sending a giant shell command",
            "- If stderr contains both environment noise and a concrete SyntaxError/Traceback in the target file, fix the target file first",
        ]
        if self.execution_backend in {"forwarded_cli", "pi_agent_cli"}:
            lines.extend(
                [
                    f"- Worker execution is forwarded to an external CLI backend: `{self.execution_backend}`",
                    "- The forwarded agent should execute the whole stage directly using its own tool runtime instead of the local JSON action loop",
                ]
            )
        if self.execution_backend == "eva":
            lines.extend(
                [
                    "- Worker execution uses the local OpenCrowd EVA tool runtime",
                    "- Available tool names mirror OpenClaw's coding-oriented primitives where practical: `read`, `write`, `edit`, `apply_patch`, `grep`, `find`, `ls`, `exec`, `process`, `web_search`, `web_fetch`, `session_status`",
                    "- The local worker loop uses provider-native tool calling; tool execution, artifacts, and validation are controlled inside OpenCrowd rather than forwarded to OpenClaw",
                ]
            )
        return "\n".join(
            lines
        )

    def _infer_stage_default_cwd(self, stage: PlanStage, expected_outputs: list[str]) -> Path:
        if expected_outputs:
            synthetic_stage = PlanStage(
                stage_id=stage.stage_id,
                title=stage.title,
                description=stage.description,
                skill_group_id=stage.skill_group_id,
                required_skills=list(stage.required_skills),
                depends_on=list(stage.depends_on),
                success_criteria=list(stage.success_criteria),
                skill_query=stage.skill_query,
                artifact_targets=list(expected_outputs),
            )
            return infer_stage_default_cwd(synthetic_stage, workspace=self.task_workspace)
        return infer_stage_default_cwd(stage, workspace=self.task_workspace)

    def _collect_stage_environment_roots(
        self,
        *,
        stage: PlanStage,
        expected_outputs: list[str],
        dependency_handoffs: list[dict[str, Any]],
    ) -> list[Path]:
        roots: list[Path] = []
        raw_paths: list[str] = []
        raw_paths.extend(expected_outputs)
        raw_paths.extend(extract_root_paths(stage.description))
        raw_paths.extend(extract_root_paths(" ".join(stage.success_criteria)))
        raw_paths.extend(extract_root_paths(" ".join(stage.artifact_targets)))
        for handoff in dependency_handoffs:
            if not isinstance(handoff, dict):
                continue
            for key in ("artifacts", "next_inputs", "expected_outputs"):
                for raw in handoff.get(key, []) or []:
                    value = str(raw).strip()
                    if value:
                        raw_paths.append(value)

        seen: set[str] = set()
        for raw in raw_paths:
            path = Path(str(raw).strip())
            if not str(path):
                continue
            candidates: list[Path] = []
            try:
                candidates.append(path if path.is_absolute() else path.resolve())
            except Exception:
                candidates.append(path)
            try:
                candidates.append(path.resolve())
            except Exception:
                pass
            for candidate in candidates:
                root = candidate if candidate.is_dir() else candidate.parent
                for item in [root, root.resolve()]:
                    key = str(item)
                    if key in seen:
                        continue
                    seen.add(key)
                    roots.append(item)
        return roots

    def _build_forwarded_cli_prompt(
        self,
        *,
        objective: str,
        stage: PlanStage,
        session_context: dict[str, Any],
        dependency_handoffs: list[dict[str, Any]],
        stage_dir: Path,
    ) -> str:
        expected_outputs = resolve_stage_expected_outputs(stage, workspace=self.task_workspace)
        bundle_enabled = bool((session_context or {}).get("delivery_bundle_enabled", True))
        delivery_bundle = build_stage_delivery_bundle(stage, stage_dir, expected_outputs) if bundle_enabled else {}
        execution_contract = build_execution_contract(
            objective=objective,
            expected_outputs=expected_outputs,
            delivery_bundle=delivery_bundle,
            validation_context=session_context.get("validation_context") if isinstance(session_context, dict) else {},
        )
        payload = self._build_worker_payload(
            objective=objective,
            stage=stage,
            session_context=session_context,
            dependency_handoffs=dependency_handoffs,
            expected_outputs=expected_outputs,
            stage_dir=stage_dir,
            delivery_bundle=delivery_bundle,
            execution_contract=execution_contract,
        )
        if self.execution_backend == "pi_agent_cli":
            runtime_context_lines = [
                "Native runtime context:",
                "- Worker execution is handled by OpenClaw embedded Pi agent tools",
                "- Use the tools that OpenClaw exposes in-session; do not assume the local JSON action loop or custom file primitives are available",
                "- Treat OpenClaw's read/write/edit/exec/apply_patch workflow as the authoritative tool runtime",
                "- Reuse installed skill scripts or modules before reimplementing logic from scratch",
                "- If follow-up feedback or prior worker defects are present in the payload, repair those exact issues before broad refactors",
            ]
        elif self.execution_backend == "eva":
            runtime_context_lines = [
                "Native runtime context:",
                "- Worker execution is handled by OpenCrowd EVA's local tool runtime",
                "- Use the local tool names directly: `read`, `write`, `edit`, `apply_patch`, `grep`, `find`, `ls`, `exec`, `process`, `web_search`, `web_fetch`, `session_status`",
                "- The runtime is function-call driven and stage-bounded; create the requested artifacts, run focused validation, then stop",
                "- Reuse installed skill scripts or modules before reimplementing logic from scratch",
                "- If follow-up feedback or prior worker defects are present in the payload, repair those exact issues before broad refactors",
            ]
        else:
            runtime_context_lines = [
                "Toolset and runtime context:",
                self._build_toolset_context(),
            ]
        dependency_lines = self._summarize_dependency_handoffs(dependency_handoffs)
        validation_lines: list[str] = []
        stage_execution_lines: list[str] = []
        stage_validation_context = session_context.get("validation_context") if isinstance(session_context, dict) else {}
        stage_verifier_command = str((stage_validation_context or {}).get("command", "")).strip()
        contract_excerpt = str(execution_contract.get("output_contract_excerpt", "")).strip()
        contract_root_keys = list(execution_contract.get("root_keys_hint") or [])
        contract_lines: list[str] = []
        if expected_outputs:
            contract_lines = [
                "",
                "Strict output contract:",
                f"- Primary output path: `{expected_outputs[0]}`",
                "- The task contract overrides any richer intermediate schema suggested by loaded skills.",
                "- Do not add wrapper objects such as `answers`, `result`, `data`, `metadata`, or `evidence` unless the task explicitly requires them.",
                "- Keep extra notes or evidence outside the required output file.",
            ]
            if contract_root_keys:
                contract_lines.append(
                    f"- Match the top-level keys literally when you write structured output: {', '.join(contract_root_keys[:6])}"
                )
            if contract_excerpt:
                contract_lines.append("- The task instruction includes this concrete output shape. Match it literally:")
                contract_lines.extend([f"  {line}" for line in contract_excerpt.splitlines()])
            if stage_verifier_command:
                contract_lines.append(
                    f"- After writing the output, run the authoritative verifier once: `{stage_verifier_command}`. If it reports a concrete contract mismatch, repair exactly once."
                )
            if self.communication_mode == "native_multi_agent":
                contract_lines.append("- Complete the required outputs before spending effort on delivery packaging or optional extras.")
        if OrchestratorEngine._is_validation_stage(stage):
            validation_lines = [
                "",
                "Independent validation rules:",
                "- You are the independent validator for this stage. Re-check the artifact directly.",
                "- Do not trust upstream worker summaries unless you independently verified them.",
                "- Prefer focused executable checks over textual assurances.",
                "- Do not chase perfect proof. Reject only clearly unusable outputs or concrete failed checks.",
                "- Keep the validation pass short and decisive. Do not spiral into extra repair work.",
                "- If you find weaker concerns or ambiguous issues, report them as soft_fail instead of looping forever.",
                "- End your response with explicit markers:",
                "  VALIDATION_RESULT: passed|failed|soft_fail",
                "  VALIDATION_SUMMARY: one short sentence",
                "  VALIDATION_NOTES: concise list of concrete issues or 'none'",
            ]
            if stage_verifier_command:
                validation_lines.extend(
                    [
                        f"- A task-provided verifier is available and should be treated as authoritative: `{stage_verifier_command}`",
                        "- Run that verifier first, before broad manual analysis.",
                        "- After the verifier, do at most one fast spot-check if an obvious blind spot remains.",
                        "- If the verifier fails, report failed with the concrete failure reason and stop.",
                    ]
                )
            else:
                validation_lines.extend(
                    [
                        "- No authoritative verifier script is available.",
                        "- Build at most two lightweight checks or smoke tests yourself.",
                        "- Use soft_fail for suspicious but non-blocking concerns that the orchestrator may choose to revisit next round.",
                    ]
                )
        elif expected_outputs:
            stage_execution_lines = [
                "",
                "Artifact-stage completion rules:",
                "- Your job is to produce the artifact, do one focused self-check, and stop.",
                "- Do not spiral into repeated debugging once the expected outputs exist and a targeted sanity check has passed.",
                "- If an authoritative validator exists elsewhere in the task, leave deep verification to that validator stage.",
                "- If a concrete local failure is obvious, repair it once. Otherwise stop after the focused self-check and let the validator decide.",
                "- Prefer one write step and one short verification step over long exploratory loops.",
            ]
            if delivery_bundle:
                stage_execution_lines.extend(
                    [
                        "- This stage must also leave behind a minimal reusable skill-style bundle after the primary outputs exist.",
                        f"- Write the reusable bundle under `{delivery_bundle.get('bundle_root', stage_dir / 'delivery_skill')}`.",
                        f"- Bundle minimum: `scripts/`, `README.md`, `SKILL.md`; README must include usage and a concrete example such as `{delivery_bundle.get('example_command_hint', '')}`.",
                        "- `SKILL.md` must explicitly mention the bundled script entrypoint with a relative path such as `scripts/run.py`.",
                        "- Keep the bundle thin. Usually one script plus concise README/SKILL is enough.",
                        "- If session_context.evolution_context lists inherited bundle skills, treat them as the default implementation baseline and reuse those installed scripts before creating one-off logic.",
                        "- If you improve a reusable workflow, encode that improvement in this stage's delivery bundle so the next Evolver turn inherits it automatically.",
                    ]
                )
            if stage_verifier_command:
                stage_execution_lines.append(
                    f"- A task-provided authoritative verifier exists for later validation: `{stage_verifier_command}`"
                )
        if self.communication_mode == "third_party_collab":
            prompt = [
                f"You are collaborator worker {self.worker_id}.",
                "Execute the assigned stage using your own native agent workflow, planning, and tools.",
                "Do not emulate EVA's native local tool loop. Keep your native collaboration behavior intact.",
                "Work on the real filesystem. The primary application workspace is `/app`.",
                f"Your worker workspace is `{self.workspace}` and installed stage skills are under `{self.workspace / 'skills'}`.",
                f"Use Evolver model hint `{self.evolver_model}` if your runtime supports explicit model selection.",
                "Read the payload file first. It preserves the fuller orchestrator context for third-party collaboration mode.",
                "The task objective and stage contract are authoritative. Loaded skills are helpers, not schema overrides.",
                "Do not coordinate directly with other workers. Use only dependency handoffs and orchestrator-provided context.",
                "Do not create extra reports or meta commentary unless explicitly required as outputs.",
                "",
                *runtime_context_lines,
                "",
                f"Task objective: {clip_text(objective, 1200)}",
                f"Current stage: `{stage.stage_id}` | {clip_text(stage.title, 200)}",
                f"Stage goal: {clip_text(stage.description, 520)}",
                f"Required skills: {', '.join(stage.required_skills[:6]) if stage.required_skills else 'none explicitly requested'}",
                f"Expected outputs: {', '.join(expected_outputs[:8]) if expected_outputs else '[none]'}",
                f"Success criteria: {' | '.join(clip_text(item, 180) for item in stage.success_criteria[:5]) if stage.success_criteria else '[none]'}",
                f"Payload file: `{stage_dir / 'forwarded_payload.json'}`",
                "",
                "Dependency handoffs:",
                *(dependency_lines or ["- none"]),
                *contract_lines,
                *validation_lines,
                "",
                "Loaded skill context:",
                self._build_skill_context(),
                "",
                "Prioritize task completion first. If a delivery bundle is requested in the payload, treat it as a secondary handoff requirement after the primary outputs are correct.",
                "At the end, print only a short completion line with the files you changed or created.",
            ]
        else:
            prompt = [
                f"You are forwarded worker {self.worker_id}.",
                "Complete the assigned stage directly using your own agent runtime and tool use.",
                "Do not return a plan. Execute the work, create the required files, and perform only the validation needed for this stage before exiting.",
                "Work on the real filesystem. The primary application workspace is `/app`.",
                f"Your worker workspace is `{self.workspace}` and installed stage skills are under `{self.workspace / 'skills'}`.",
                "Do not coordinate directly with other workers. Use only dependency handoffs and orchestrator-provided session context.",
                "Reuse installed skill scripts or modules before reimplementing logic from scratch.",
                "If expected output files are listed, you must create them and do a focused local sanity check before exiting successfully.",
                "Artifact tracking, contribution scoring, cross-stage packaging, and session summaries are handled by the orchestrator, not by you.",
                "Do not create audit reports, closeout notes, or artifact inventories unless this stage explicitly asks for them as outputs.",
                "When you modify code, run syntax/import validation before broader behavior tests.",
                "",
                *runtime_context_lines,
                "",
                f"Task objective: {clip_text(objective, 320)}",
                f"Current stage: `{stage.stage_id}` | {clip_text(stage.title, 120)}",
                f"Stage goal: {clip_text(stage.description, 220)}",
                f"Required skills: {', '.join(stage.required_skills[:3]) if stage.required_skills else 'none explicitly requested'}",
                f"Expected outputs: {', '.join(expected_outputs[:4]) if expected_outputs else '[none]'}",
                f"Success criteria: {' | '.join(clip_text(item, 100) for item in stage.success_criteria[:3]) if stage.success_criteria else '[none]'}",
                f"Payload file: `{stage_dir / 'forwarded_payload.json'}`",
                "Read the payload file only if you need exact structured fields or repair metadata.",
                "If `delivery_bundle` exists in the payload, treat it as part of the required deliverable contract.",
                "If `feedback_context` exists in the payload, treat it as the authoritative repair brief for this round.",
                "If `worker_context.recent_defects` exists in the payload, avoid repeating those exact mistakes.",
                "Do not reread or replay the whole session unless the payload is insufficient for execution.",
                "",
                "Dependency handoffs:",
                *(dependency_lines or ["- none"]),
                *contract_lines,
                *stage_execution_lines,
                *validation_lines,
                "",
                "Loaded skill context:",
                self._build_skill_context(),
                "",
                "At the end, print only a short completion line with the files you changed or created.",
            ]
        return "\n".join(prompt)

    def _build_codex_thread_prompt(
        self,
        *,
        objective: str,
        stage: PlanStage,
        session_context: dict[str, Any],
        dependency_handoffs: list[dict[str, Any]],
        stage_dir: Path,
    ) -> str:
        base_prompt = self._build_forwarded_cli_prompt(
            objective=objective,
            stage=stage,
            session_context=session_context,
            dependency_handoffs=dependency_handoffs,
            stage_dir=stage_dir,
        )
        expected_outputs = resolve_stage_expected_outputs(stage, workspace=self.task_workspace)
        result_contract = [
            "",
            "Final response contract:",
            "Return only one JSON object. No markdown fences, no prose before or after.",
            '{',
            '  "success": true,',
            '  "summary": "one short sentence",',
            '  "artifacts": ["/absolute/path/if/any"],',
            '  "commands": ["important shell command or tool action"],',
            '  "evolution_candidates": [{"skill_name": "stage_skill", "bundle_root": "/abs/path", "changed_files": ["/abs/file"], "why_reusable": "short reason", "compatibility_notes": "", "expected_outputs": ["/abs/output"]}],',
            '  "error": ""',
            '}',
            "- `success` must be true only when the stage is complete.",
            "- `artifacts` must contain absolute paths only.",
            "- `commands` should be short and reflect the main actions you actually used.",
            "- `evolution_candidates` must only describe the current stage bundle or be an empty list.",
        ]
        if expected_outputs:
            result_contract.append(
                f"- The stage is not complete unless these outputs exist: {', '.join(expected_outputs[:4])}"
            )
        memory_lines = [
            "",
            "Context management policy:",
            "- This Codex thread is the session-scoped short-memory workspace for the current OpenCrowd session.",
            "- OpenCrowd orchestrator state and durable long-term memory remain authoritative outside this thread.",
            "- Keep local continuity useful for the next stage, but do not rewrite full long-term history into your answer.",
        ]
        if self.codex_session_key:
            memory_lines.append(f"- Bound OpenCrowd session key: `{self.codex_session_key}`")
        worker_mapping = self.codex_worker_mapping_state()
        worker_lines = [
            "",
            "Worker/subagent mapping:",
            "- OpenCrowd orchestrator maps to the session root thread.",
            f"- This stage is executing under worker ref `{worker_mapping.get('agent_ref', '') or self.worker_id}`.",
            f"- Target Codex subagent role: `{worker_mapping.get('agent_role', '') or 'worker'}`.",
            f"- Current dispatch mode: `{worker_mapping.get('execution_mode', '') or 'inline'}` within parent thread `{worker_mapping.get('parent_thread_id', '') or self.codex_thread_id or '[pending]'}`.",
            "- Preserve continuity for this worker ref so later scheduler upgrades can hand it off to a native subagent cleanly.",
        ]
        return "\n".join([base_prompt, *memory_lines, *worker_lines, *result_contract])

    def _ensure_codex_thread(self, *, cwd: Path) -> Any:
        if self._codex_runtime is not None and self._codex_thread is not None:
            return self._codex_thread
        components = load_openai_codex_sdk_components()
        Codex = components["Codex"]
        AppServerConfig = components["AppServerConfig"]
        thread_cls = components.get("Thread")
        config = AppServerConfig(
            config_overrides=(
                'web_search="live"',
                "features.collab=true",
                "sandbox_workspace_write.network_access=true",
            ),
        )
        codex = Codex(config=config)
        client = self._codex_client(codex)
        self._sync_codex_native_skill_root(cwd)
        thread = None
        thread_id = str(self.codex_thread_id or "").strip()
        if thread_id:
            try:
                if client is not None and thread_cls is not None:
                    resumed = client.thread_resume(
                        thread_id,
                        {
                            "threadId": thread_id,
                            "model": self.codex_thread_model,
                            "cwd": str(cwd),
                            "config": {"model_reasoning_effort": "medium"},
                            "persistExtendedHistory": True,
                        },
                    )
                    thread = thread_cls(client, resumed.thread.id)
                else:
                    thread = codex.thread_resume(
                        thread_id,
                        model=self.codex_thread_model,
                        cwd=str(cwd),
                        config={"model_reasoning_effort": "medium"},
                    )
                self._codex_resume_count += 1
                append_log(
                    self.log_path,
                    f"CODEX_THREAD_RESUME worker={self.worker_id} thread_id={thread_id} cwd={cwd}",
                )
            except Exception as exc:
                append_log(
                    self.log_path,
                    f"CODEX_THREAD_RESUME_FAIL worker={self.worker_id} thread_id={thread_id} err={type(exc).__name__}:{exc}",
                )
                thread = None
        if thread is None:
            if client is not None and thread_cls is not None:
                started = client.thread_start(
                    {
                        "model": self.codex_thread_model,
                        "cwd": str(cwd),
                        "config": {"model_reasoning_effort": "medium"},
                        "persistExtendedHistory": True,
                    }
                )
                thread = thread_cls(client, started.thread.id)
            else:
                thread = codex.thread_start(
                    model=self.codex_thread_model,
                    cwd=str(cwd),
                    config={"model_reasoning_effort": "medium"},
                )
            self._codex_start_count += 1
            if self.codex_session_key:
                try:
                    thread.set_name(self.codex_session_key[:120])
                except Exception:
                    pass
        self._codex_runtime = codex
        self._codex_thread = thread
        self.codex_thread_id = str(getattr(thread, "id", "") or "").strip()
        self._codex_thread_cwd = str(cwd)
        if not self._codex_parent_thread_id:
            self._codex_parent_thread_id = self.codex_thread_id
        if self._codex_subagent_status == "unmapped":
            self._codex_subagent_status = "mapped"
        self._refresh_codex_skills_registry(cwd, force_reload=True)
        self._refresh_codex_thread_snapshot(include_turns=False)
        self._update_codex_thread_metadata(cwd)
        append_log(
            self.log_path,
            " ".join(
                [
                    f"CODEX_THREAD_INIT worker={self.worker_id}",
                    f"model={self.codex_thread_model}",
                    f"cwd={cwd}",
                    f"thread_id={self.codex_thread_id}",
                    f"visible_skills={','.join(self._codex_visible_skill_names[:6]) or 'none'}",
                ]
            ),
        )
        return thread

    async def compact_codex_thread(self) -> bool:
        if self._codex_thread is None:
            return False
        self._codex_last_compact_requested_at = now_iso()
        try:
            await asyncio.to_thread(self._codex_thread.compact)
        except Exception as exc:
            append_log(
                self.log_path,
                f"CODEX_THREAD_COMPACT_FAIL worker={self.worker_id} thread_id={self.codex_thread_id} err={type(exc).__name__}:{exc}",
            )
            return False
        self._codex_compact_count += 1
        self._codex_last_compacted_at = now_iso()
        append_log(
            self.log_path,
            f"CODEX_THREAD_COMPACT worker={self.worker_id} thread_id={self.codex_thread_id}",
        )
        return True

    @staticmethod
    def _coerce_usage_dict(raw_usage: Any) -> dict[str, int]:
        if raw_usage is None:
            return {}
        if hasattr(raw_usage, "model_dump"):
            dumped = raw_usage.model_dump(mode="json")
            if isinstance(dumped, dict):
                return {
                    str(key): int(value or 0)
                    for key, value in dumped.items()
                    if isinstance(key, str) and isinstance(value, (int, float))
                }
        if isinstance(raw_usage, dict):
            return {
                str(key): int(value or 0)
                for key, value in raw_usage.items()
                if isinstance(key, str) and isinstance(value, (int, float))
            }
        return {}

    @staticmethod
    def _codex_item_types(items: list[Any]) -> list[str]:
        out: list[str] = []
        for item in items:
            obj = item.root if hasattr(item, "root") else item
            item_type = getattr(obj, "type", type(obj).__name__)
            text = str(item_type or "").strip()
            if text:
                out.append(text)
        return out

    async def _execute_stage_via_codex_thread(
        self,
        *,
        task_id: str,
        objective: str,
        stage: PlanStage,
        dependency_handoffs: list[dict[str, Any]],
        session_context: dict[str, Any],
    ) -> StageOutcome:
        stage_dir = self.workspace / "runs" / task_id / stage.stage_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        expected_outputs = resolve_stage_expected_outputs(stage, workspace=self.task_workspace)
        bundle_enabled = bool((session_context or {}).get("delivery_bundle_enabled", True))
        delivery_bundle = build_stage_delivery_bundle(stage, stage_dir, expected_outputs) if bundle_enabled else {}
        execution_contract = build_execution_contract(
            objective=objective,
            expected_outputs=expected_outputs,
            delivery_bundle=delivery_bundle,
            validation_context=session_context.get("validation_context") if isinstance(session_context, dict) else {},
        )
        inherited_bundle_exports = list(self.inherited_bundle_exports[:8])
        capability_spec = session_context.get("capability_spec") if isinstance(session_context.get("capability_spec"), dict) else {}
        execution_envelope = build_stage_execution_envelope(
            objective=objective,
            stage=stage,
            expected_outputs=expected_outputs,
            resolved_skills=[*self.requested_skills, *self.inherited_skill_names],
            inherited_bundle_exports=inherited_bundle_exports,
            dependency_handoffs=dependency_handoffs,
            delivery_bundle=delivery_bundle,
            execution_contract=execution_contract,
            capability_spec=capability_spec,
            worker_mapping=self.codex_worker_mapping_state(),
        )
        prompt_file = stage_dir / "codex_thread_prompt.md"
        payload_file = stage_dir / "codex_thread_payload.json"
        response_file = stage_dir / "codex_thread_response.txt"
        parsed_file = stage_dir / "codex_thread_result.json"
        worker_prompt = self._build_codex_thread_prompt(
            objective=objective,
            stage=stage,
            session_context=session_context,
            dependency_handoffs=dependency_handoffs,
            stage_dir=stage_dir,
        )
        payload_file.write_text(
            json.dumps(
                self._build_worker_payload(
                    objective=objective,
                    stage=stage,
                    session_context=session_context,
                    dependency_handoffs=dependency_handoffs,
                    expected_outputs=expected_outputs,
                    stage_dir=stage_dir,
                    delivery_bundle=delivery_bundle,
                    execution_contract=execution_contract,
                    execution_envelope=execution_envelope,
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        default_cwd = self._infer_stage_default_cwd(stage, expected_outputs)
        thread = self._ensure_codex_thread(cwd=default_cwd)
        sdk_components = load_openai_codex_sdk_components()
        text_input_cls = sdk_components.get("TextInput")
        skill_inputs = self._build_codex_skill_inputs(default_cwd)
        worker_mapping = self.codex_worker_mapping_state()
        user_prompt = self._build_codex_spawn_agent_prompt(
            worker_prompt=worker_prompt,
            worker_mapping=worker_mapping,
            skill_inputs=skill_inputs,
            execution_envelope=execution_envelope,
        )
        prompt_file.write_text(user_prompt, encoding="utf-8")
        run_input: Any = user_prompt
        if text_input_cls is not None:
            run_input = [text_input_cls(text=user_prompt), *skill_inputs]
        append_log(self.log_path, f"CODEX_THREAD_RUN stage={stage.stage_id}")
        started = time.perf_counter()
        result = await asyncio.to_thread(thread.run, run_input)
        duration_sec = round(time.perf_counter() - started, 3)
        self._refresh_codex_thread_snapshot(include_turns=True)
        final_response = str(result.final_response or "").strip()
        response_file.write_text(final_response, encoding="utf-8")
        parsed = parse_json_obj(final_response) or {}
        parsed_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
        usage = self._coerce_usage_dict(getattr(result, "usage", None))
        result_items = list(getattr(result, "items", []) or [])
        self._update_codex_subagent_mapping_from_items(result_items)
        item_types = self._codex_item_types(result_items)
        raw_candidates = parsed.get("evolution_candidates") if isinstance(parsed.get("evolution_candidates"), list) else []
        normalized_candidates = [
            candidate
            for candidate in (
                normalize_evolution_candidate(
                    item,
                    delivery_bundle=delivery_bundle,
                    stage=stage,
                    task_id=task_id,
                )
                for item in raw_candidates
            )
            if candidate is not None
        ]
        if delivery_bundle and not normalized_candidates:
            fallback_candidate = fallback_evolution_candidate(
                delivery_bundle=delivery_bundle,
                stage=stage,
                task_id=task_id,
            )
            if fallback_candidate is not None:
                normalized_candidates = [fallback_candidate]

        artifacts: list[str] = []
        for raw in [
            *(parsed.get("artifacts") or [] if isinstance(parsed.get("artifacts"), list) else []),
            *expected_outputs,
            *extract_root_paths(final_response),
        ]:
            path = Path(str(raw))
            if not path.is_absolute():
                path = (default_cwd / path).resolve()
            if path.exists():
                value = str(path)
                if value not in artifacts:
                    artifacts.append(value)

        parsed_commands = parsed.get("commands") if isinstance(parsed.get("commands"), list) else []
        commands = [str(item).strip() for item in parsed_commands if str(item).strip()]
        if not commands:
            commands = ["codex_thread.run"]

        outputs_ready = all(Path(path).exists() for path in expected_outputs) if expected_outputs else True
        parsed_success = bool(parsed.get("success")) if isinstance(parsed, dict) and parsed else False
        success = outputs_ready and (parsed_success or not expected_outputs)
        summary = str(parsed.get("summary", "")).strip() if isinstance(parsed, dict) else ""
        if not summary:
            summary = self._clip_text(final_response, 220) or f"completed {stage.stage_id} via codex_thread"
        error = str(parsed.get("error", "")).strip() if isinstance(parsed, dict) else ""
        if not success and not error:
            error = f"missing_outputs: {expected_outputs}" if expected_outputs and not outputs_ready else "codex_thread_stage_incomplete"

        trace_steps = [
            {
                "kind": "codex_thread",
                "detail": clip_text(f"model={self.codex_thread_model} thread={getattr(thread, 'id', '')}", 200),
                "status": "ok" if success else "incomplete",
            }
        ]
        if self._codex_subagent_thread_id:
            trace_steps.append(
                {
                    "kind": "collab",
                    "detail": clip_text(
                        f"spawn_agent child={self._codex_subagent_thread_id} status={self._codex_subagent_status or 'unknown'} role={self._codex_agent_role or 'worker'}",
                        220,
                    ),
                    "status": self._codex_subagent_status or "completed",
                }
            )
        if self._codex_visible_skill_names:
            trace_steps.append(
                {
                    "kind": "skills",
                    "detail": clip_text(", ".join(self._codex_visible_skill_names[:6]), 220),
                }
            )
        if item_types:
            trace_steps.append({"kind": "items", "detail": ", ".join(item_types[:8])})
        if summary:
            trace_steps.append({"kind": "summary", "detail": clip_text(summary, 220)})
        handoff = self._build_forwarded_cli_handoff(
            stage=stage,
            success=success,
            summary=summary,
            artifacts=artifacts,
            expected_outputs=expected_outputs,
            stdout_excerpt=[clip_text(summary, 220), clip_text(final_response, 220)],
            error=error,
            rc=0 if success else 1,
            command="codex_thread.run",
            trace_steps=trace_steps,
            validation_status=None,
            usage=usage,
            usage_source="provider" if usage else "none",
        )
        handoff["execution_envelope"] = execution_envelope
        handoff["evolution_candidates"] = normalized_candidates[:4]
        return StageOutcome(
            stage_id=stage.stage_id,
            worker_id=self.worker_id,
            success=success,
            summary=summary,
            artifacts=artifacts,
            commands=commands,
            duration_sec=duration_sec,
            error=error,
            handoff=handoff,
            usage=usage,
        )

    async def _execute_stage_via_local_pi(
        self,
        *,
        task_id: str,
        objective: str,
        stage: PlanStage,
        dependency_handoffs: list[dict[str, Any]],
        session_context: dict[str, Any],
        worker_max_turns: int,
        command_timeout_sec: int,
    ) -> StageOutcome:
        stage_dir = self.workspace / "runs" / task_id / stage.stage_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        expected_outputs = resolve_stage_expected_outputs(stage, workspace=self.task_workspace)
        bundle_enabled = bool((session_context or {}).get("delivery_bundle_enabled", True))
        delivery_bundle = build_stage_delivery_bundle(stage, stage_dir, expected_outputs) if bundle_enabled else {}
        execution_contract = build_execution_contract(
            objective=objective,
            expected_outputs=expected_outputs,
            delivery_bundle=delivery_bundle,
            validation_context=session_context.get("validation_context") if isinstance(session_context, dict) else {},
        )

        prompt_file = stage_dir / "forwarded_prompt.md"
        payload_file = stage_dir / "forwarded_payload.json"
        user_prompt = self._build_forwarded_cli_prompt(
            objective=objective,
            stage=stage,
            session_context=session_context,
            dependency_handoffs=dependency_handoffs,
            stage_dir=stage_dir,
        )
        prompt_file.write_text(user_prompt, encoding="utf-8")
        payload_file.write_text(
            json.dumps(
                self._build_worker_payload(
                    objective=objective,
                    stage=stage,
                    session_context=session_context,
                    dependency_handoffs=dependency_handoffs,
                    expected_outputs=expected_outputs,
                    stage_dir=stage_dir,
                    delivery_bundle=delivery_bundle,
                    execution_contract=execution_contract,
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        skills_prompt, _ = build_local_pi_skill_snapshot(
            workspace_skill_paths=self.skill_paths,
            extra_skill_roots=[],
        )
        default_cwd = self._infer_stage_default_cwd(stage, expected_outputs)
        extra_allowed_roots = self._collect_stage_environment_roots(
            stage=stage,
            expected_outputs=expected_outputs,
            dependency_handoffs=dependency_handoffs,
        )
        execution_unit = LocalPiExecutionUnit(
            provider=self.provider,
            model=self.model,
            system_prompt=build_local_pi_system_prompt(
                workspace_dir=self.workspace,
                tool_names=[],
                tool_summaries={},
                skills_prompt=skills_prompt,
                runtime_info={
                    "agent_id": self.worker_id,
                    "model": self.model,
                    "default_model": self.model,
                    "shell": os.getenv("SHELL", "bash"),
                    "thinking": "off",
                },
                worker_protocol_text=self.worker_protocol_text,
                worker_skill_context=self._build_skill_context(),
            ),
            workspace=self.workspace,
            default_cwd=default_cwd,
            expected_outputs=expected_outputs,
            delivery_contract=delivery_bundle,
            max_turns=worker_max_turns,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            llm_timeout_sec=self.llm_timeout_sec,
            command_timeout_sec=command_timeout_sec,
            worker_id=self.worker_id,
            extra_allowed_roots=extra_allowed_roots,
        )
        execution_unit.system_prompt = build_local_pi_system_prompt(
            workspace_dir=self.workspace,
            tool_names=execution_unit.tool_names(),
            tool_summaries=execution_unit.tool_summaries(),
            skills_prompt=skills_prompt,
            runtime_info={
                "agent_id": self.worker_id,
                "model": self.model,
                "default_model": self.model,
                "shell": os.getenv("SHELL", "bash"),
                "thinking": "off",
            },
            worker_protocol_text=self.worker_protocol_text,
            worker_skill_context=self._build_skill_context(),
        )

        started = time.perf_counter()
        result = await execution_unit.run(
            user_prompt=user_prompt,
            is_validation_stage=OrchestratorEngine._is_validation_stage(stage),
        )
        duration_sec = round(time.perf_counter() - started, 3)
        artifacts = []
        for raw in [
            *expected_outputs,
            *result.artifacts,
            *collect_delivery_bundle_artifacts(delivery_bundle),
            *extract_root_paths(result.raw_output),
        ]:
            path = Path(str(raw))
            if not path.is_absolute():
                path = (default_cwd / path).resolve()
            if path.exists():
                value = str(path)
                if value not in artifacts:
                    artifacts.append(value)
        stdout_excerpt = summarize_trace_steps(result.trace_steps, limit=3, text_limit=180)
        if result.raw_output:
            final_excerpt = clip_text(result.raw_output, 220)
            if final_excerpt and final_excerpt not in stdout_excerpt:
                stdout_excerpt.append(final_excerpt)
        summary = result.summary
        error = result.error
        success = bool(result.success)
        handoff = self._build_forwarded_cli_handoff(
            stage=stage,
            success=success,
            summary=summary,
            artifacts=artifacts,
            expected_outputs=expected_outputs,
            stdout_excerpt=stdout_excerpt,
            error=error,
            rc=0 if success else 1,
            command="local_pi_agent_loop",
            trace_steps=result.trace_steps,
            validation_status=result.validation_status if OrchestratorEngine._is_validation_stage(stage) else None,
            usage=result.usage,
            usage_source=result.usage_source,
        )
        return StageOutcome(
            stage_id=stage.stage_id,
            worker_id=self.worker_id,
            success=success,
            summary=summary,
            artifacts=artifacts,
            commands=["local_pi_agent_loop"],
            duration_sec=duration_sec,
            error=error,
            handoff=handoff,
            usage=result.usage,
        )

    def _build_forwarded_cli_handoff(
        self,
        *,
        stage: PlanStage,
        success: bool,
        summary: str,
        artifacts: list[str],
        expected_outputs: list[str],
        stdout_excerpt: list[str],
        error: str,
        rc: int,
        command: str,
        trace_steps: list[dict[str, Any]] | None = None,
        validation_status: str | None = None,
        usage: dict[str, int] | None = None,
        usage_source: str = "",
    ) -> dict[str, Any]:
        outputs_ready = all(Path(p).exists() for p in expected_outputs) if expected_outputs else success
        status = str(validation_status or "").strip().lower()
        if status not in {"passed", "failed", "soft_fail", "missing", "not_required"}:
            status = "passed" if success and outputs_ready else "missing" if expected_outputs else "not_required"
        normalized_trace = list(trace_steps or [])[:8]
        return {
            "protocol_version": "orchestrator.stage.v2",
            "stage_id": stage.stage_id,
            "stage_mode": "artifact" if expected_outputs else "read_only",
            "status": "completed" if success else "failed",
            "summary": summary,
            "artifacts": artifacts,
            "expected_outputs": expected_outputs,
            "outputs_ready": outputs_ready,
            "validation": status,
            "next_inputs": artifacts or expected_outputs,
            "confirmed_facts": stdout_excerpt[:4],
            "usage": usage or {},
            "usage_source": usage_source or "",
            "trace_steps": normalized_trace,
            "last_observation": {
                "turn": 1,
                "kind": "forwarded_cli",
                "status": "ok" if rc == 0 else f"rc={rc}",
                "command_preview": command[:180],
                "evidence": stdout_excerpt[:3],
                "artifacts": artifacts,
                "expected_outputs_ready": outputs_ready,
                "implication": "artifact_written_or_touched" if success else "command_failed_adjust_next_step",
            },
            "error": error,
        }

    async def _execute_stage_via_forwarded_cli(
        self,
        *,
        task_id: str,
        objective: str,
        stage: PlanStage,
        dependency_handoffs: list[dict[str, Any]],
        session_context: dict[str, Any],
        command_timeout_sec: int,
    ) -> StageOutcome:
        stage_dir = self.workspace / "runs" / task_id / stage.stage_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        is_validation_stage = OrchestratorEngine._is_validation_stage(stage)
        expected_outputs = resolve_stage_expected_outputs(stage, workspace=self.task_workspace)
        bundle_enabled = bool((session_context or {}).get("delivery_bundle_enabled", True))
        delivery_bundle = build_stage_delivery_bundle(stage, stage_dir, expected_outputs) if bundle_enabled else {}
        execution_contract = build_execution_contract(
            objective=objective,
            expected_outputs=expected_outputs,
            delivery_bundle=delivery_bundle,
            validation_context=session_context.get("validation_context") if isinstance(session_context, dict) else {},
        )
        if not self.forwarded_command_template:
            error = f"worker_backend={self.execution_backend} requires worker_forward_command_template"
            handoff = self._build_forwarded_cli_handoff(
                stage=stage,
                success=False,
                summary="",
                artifacts=[],
                expected_outputs=expected_outputs,
                stdout_excerpt=[error],
                error=error,
                rc=1,
                command="",
                trace_steps=[{"kind": "setup", "detail": error, "status": "failed"}],
                usage={},
                usage_source="none",
            )
            return StageOutcome(
                stage_id=stage.stage_id,
                worker_id=self.worker_id,
                success=False,
                summary="",
                artifacts=[],
                commands=[],
                duration_sec=0.0,
                error=error,
                handoff=handoff,
                usage={},
            )

        prompt_file = stage_dir / "forwarded_prompt.md"
        payload_file = stage_dir / "forwarded_payload.json"
        prompt_text = self._build_forwarded_cli_prompt(
            objective=objective,
            stage=stage,
            session_context=session_context,
            dependency_handoffs=dependency_handoffs,
            stage_dir=stage_dir,
        )
        prompt_usage = {
            "prompt_tokens": estimate_tokens(prompt_text),
            "completion_tokens": 0,
            "total_tokens": estimate_tokens(prompt_text),
        }
        prompt_file.write_text(prompt_text, encoding="utf-8")
        payload_file.write_text(
            json.dumps(
                self._build_worker_payload(
                    objective=objective,
                    stage=stage,
                    session_context=session_context,
                    dependency_handoffs=dependency_handoffs,
                    expected_outputs=expected_outputs,
                    stage_dir=stage_dir,
                    delivery_bundle=delivery_bundle,
                    execution_contract=execution_contract,
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        primary_output = expected_outputs[0] if expected_outputs else ""
        project_root = self.prompt_library.prompt_dir.parents[1]
        worker_state_dir = self.workspace / ".openclaw_state"
        worker_agent_id = f"opencrowd-{sanitize_runtime_component(self.worker_id, fallback='worker')}"
        worker_session_id = f"opencrowd_{sanitize_runtime_component(self.worker_id, fallback='worker')}"
        template_ctx = {
            "worker_id": self.worker_id,
            "worker_workspace": str(self.workspace),
            "worker_workspace_q": shlex.quote(str(self.workspace)),
            "worker_state_dir": str(worker_state_dir),
            "worker_state_dir_q": shlex.quote(str(worker_state_dir)),
            "worker_agent_id": worker_agent_id,
            "worker_agent_id_q": shlex.quote(worker_agent_id),
            "worker_session_id": worker_session_id,
            "worker_session_id_q": shlex.quote(worker_session_id),
            "skills_dir": str(self.workspace / "skills"),
            "skills_dir_q": shlex.quote(str(self.workspace / "skills")),
            "stage_dir": str(stage_dir),
            "stage_dir_q": shlex.quote(str(stage_dir)),
            "prompt_file": str(prompt_file),
            "prompt_file_q": shlex.quote(str(prompt_file)),
            "payload_file": str(payload_file),
            "payload_file_q": shlex.quote(str(payload_file)),
            "model": self.model,
            "model_q": shlex.quote(self.model),
            "evolver_model": self.evolver_model,
            "evolver_model_q": shlex.quote(self.evolver_model),
            "subagent_model": self.evolver_model,
            "subagent_model_q": shlex.quote(self.evolver_model),
            "communication_mode": self.communication_mode,
            "task_id": task_id,
            "stage_id": stage.stage_id,
            "project_root": str(project_root),
            "project_root_q": shlex.quote(str(project_root)),
            "primary_output": primary_output,
            "primary_output_q": shlex.quote(primary_output) if primary_output else "",
        }
        try:
            command = self.forwarded_command_template.format_map(template_ctx)
        except KeyError as exc:
            error = f"worker_forward_command_template has unknown placeholder: {exc}"
            handoff = self._build_forwarded_cli_handoff(
                stage=stage,
                success=False,
                summary="",
                artifacts=[],
                expected_outputs=expected_outputs,
                stdout_excerpt=[error],
                error=error,
                rc=1,
                command=self.forwarded_command_template,
                trace_steps=[{"kind": "setup", "detail": error, "status": "failed"}],
                usage=prompt_usage,
                usage_source="estimated_forwarded_cli",
            )
            return StageOutcome(
                stage_id=stage.stage_id,
                worker_id=self.worker_id,
                success=False,
                summary="",
                artifacts=[],
                commands=[self.forwarded_command_template],
                duration_sec=0.0,
                error=error,
                handoff=handoff,
                usage=prompt_usage,
            )

        append_log(self.log_path, f"FORWARDED_CLI stage={stage.stage_id} cmd={command}")
        started = time.perf_counter()
        rc, out = await run_shell(command, cwd=self.workspace, timeout_sec=command_timeout_sec)
        duration_sec = round(time.perf_counter() - started, 3)
        append_log(self.log_path, f"FORWARDED_CLI_RESULT stage={stage.stage_id} rc={rc}")
        if out:
            append_log(self.log_path, f"FORWARDED_CLI_OUTPUT {out[:1000]}")

        artifacts: list[str] = []
        for raw in [*expected_outputs, *collect_delivery_bundle_artifacts(delivery_bundle), *extract_root_paths(out)]:
            pp = Path(str(raw))
            if not pp.is_absolute():
                pp = (self.workspace / pp).resolve()
            if pp.exists():
                text = str(pp)
                if text not in artifacts:
                    artifacts.append(text)
        bundle_ready = all(Path(path).exists() for path in (delivery_bundle.get("required_paths") or [])) if delivery_bundle else True
        outputs_ready = all(Path(p).exists() for p in expected_outputs) if expected_outputs else rc == 0
        bundle_required = self.communication_mode == "native_multi_agent"
        deliverable_ready = outputs_ready and (bundle_ready or not bundle_required)
        success = rc == 0 and (deliverable_ready if expected_outputs else True)
        stdout_excerpt = [" ".join(line.split())[:220] for line in out.splitlines() if line.strip()][:4]
        stage_usage = {
            "prompt_tokens": prompt_usage["prompt_tokens"],
            "completion_tokens": estimate_tokens(out),
            "total_tokens": prompt_usage["prompt_tokens"] + estimate_tokens(out),
        }
        trace_steps = extract_trace_steps(out)
        trace_steps.insert(
            0,
            {
                "kind": "command",
                "detail": clip_text(command, 200),
                "status": "ok" if rc == 0 else f"rc={rc}",
            },
        )
        validation_status = ""
        if success:
            error = ""
        elif rc != 0 and looks_like_runtime_fault(out):
            error = f"runtime_fault: {self._clip_text(out, 240) or f'forwarded_cli_failed rc={rc}'}"
        elif rc != 0:
            error = f"forwarded_cli_failed rc={rc}"
        elif bundle_required and not bundle_ready:
            error = f"delivery_bundle_missing: {delivery_bundle.get('required_paths', [])}"
        else:
            error = f"missing_outputs: {expected_outputs}"
        summary = ""
        if success:
            clean_excerpt = [
                line for line in stdout_excerpt
                if line.strip().lower() != "stderr:"
                if "modulenotfounderror" not in line.lower()
                and "no module named" not in line.lower()
                and not looks_like_error_text(line)
            ]
            summary = (
                clean_excerpt[-1]
                if clean_excerpt
                else (stdout_excerpt[-1] if stdout_excerpt else f"completed {stage.stage_id} via {self.execution_backend}")
            )
        if is_validation_stage:
            validation_context = session_context.get("validation_context") if isinstance(session_context, dict) else {}
            verifier_command = str((validation_context or {}).get("command", "")).strip()
            if verifier_command:
                verifier_cwd = Path(str((validation_context or {}).get("cwd", "/root") or "/root"))
                verifier_timeout = min(command_timeout_sec, max(15, int((validation_context or {}).get("max_runtime_sec", 120) or 120)))
                verifier_rc, verifier_out = await run_shell(verifier_command, cwd=verifier_cwd, timeout_sec=verifier_timeout)
                verifier_lines = [" ".join(line.split())[:220] for line in verifier_out.splitlines() if line.strip()][:4]
                stdout_excerpt.extend(verifier_lines[:2])
                trace_steps.extend(
                    [{"kind": "validator", "detail": detail} for detail in verifier_lines[:3]]
                )
                append_log(
                    self.log_path,
                    f"VALIDATOR_SCRIPT stage={stage.stage_id} rc={verifier_rc} source={str((validation_context or {}).get('source', ''))}",
                )
                if verifier_rc == 0:
                    validation_status = "passed"
                    summary = self._clip_text(
                        " ".join(part for part in [summary, "authoritative verifier passed"] if part),
                        220,
                    )
                else:
                    success = False
                    validation_status = "failed"
                    error = f"validator_script_failed rc={verifier_rc}: {self._clip_text(verifier_out, 220)}"
                    summary = self._clip_text(
                        " ".join(part for part in [summary, "authoritative verifier failed"] if part),
                        220,
                    )
            else:
                signal = parse_validation_signal(out)
                if signal["result"] == "failed":
                    success = False
                    validation_status = "failed"
                    error = self._clip_text(signal["notes"] or signal["summary"] or "validator reported concrete failure", 220)
                    summary = self._clip_text(signal["summary"] or summary, 220)
                elif signal["result"] == "soft_fail":
                    validation_status = "soft_fail"
                    summary = self._clip_text(signal["summary"] or summary or "validator found limited follow-up concerns", 220)
                elif signal["result"] == "passed":
                    validation_status = "passed"
                    summary = self._clip_text(signal["summary"] or summary, 220)
                elif looks_like_incomplete_progress(summary):
                    validation_status = "soft_fail"
                    summary = self._clip_text(
                        "validator could not complete authoritative verification; preserve for orchestrator review",
                        220,
                    )
        handoff = self._build_forwarded_cli_handoff(
            stage=stage,
            success=success,
            summary=summary,
            artifacts=artifacts,
            expected_outputs=expected_outputs,
            stdout_excerpt=stdout_excerpt,
            error=error,
            rc=rc,
            command=command,
            trace_steps=trace_steps,
            validation_status=validation_status if is_validation_stage else None,
            usage=stage_usage,
            usage_source="estimated_forwarded_cli",
        )
        return StageOutcome(
            stage_id=stage.stage_id,
            worker_id=self.worker_id,
            success=success,
            summary=summary,
            artifacts=artifacts,
            commands=[command],
            duration_sec=duration_sec,
            error=error,
            handoff=handoff,
            usage=stage_usage,
        )

    async def execute_stage(
        self,
        task_id: str,
        objective: str,
        stage: PlanStage,
        upstream_outputs: dict[str, StageOutcome],
        session_context: dict[str, Any],
        worker_max_turns: int,
        command_timeout_sec: int,
        task_stats: dict[str, int],
    ) -> StageOutcome:
        stage_dir = self.workspace / "runs" / task_id / stage.stage_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        expected_outputs = resolve_stage_expected_outputs(stage, workspace=self.task_workspace)
        bundle_enabled = bool((session_context or {}).get("delivery_bundle_enabled", True))
        delivery_bundle = build_stage_delivery_bundle(stage, stage_dir, expected_outputs) if bundle_enabled else {}
        dependency_handoffs = self._build_dependency_handoffs(
            task_id=task_id,
            upstream_outputs=upstream_outputs,
            depends_on=stage.depends_on,
        )
        if self.execution_backend == "eva":
            outcome = await self._execute_stage_via_local_pi(
                task_id=task_id,
                objective=objective,
                stage=stage,
                dependency_handoffs=dependency_handoffs,
                session_context=session_context,
                worker_max_turns=worker_max_turns,
                command_timeout_sec=command_timeout_sec,
            )
            return self._finalize_delivery_bundle(task_id=task_id, stage=stage, outcome=outcome, delivery_bundle=delivery_bundle)
        if self.execution_backend == "codex_thread":
            outcome = await self._execute_stage_via_codex_thread(
                task_id=task_id,
                objective=objective,
                stage=stage,
                dependency_handoffs=dependency_handoffs,
                session_context=session_context,
            )
            return self._finalize_delivery_bundle(task_id=task_id, stage=stage, outcome=outcome, delivery_bundle=delivery_bundle)
        if self.execution_backend in {"forwarded_cli", "pi_agent_cli"}:
            outcome = await self._execute_stage_via_forwarded_cli(
                task_id=task_id,
                objective=objective,
                stage=stage,
                dependency_handoffs=dependency_handoffs,
                session_context=session_context,
                command_timeout_sec=command_timeout_sec,
            )
            return self._finalize_delivery_bundle(task_id=task_id, stage=stage, outcome=outcome, delivery_bundle=delivery_bundle)
        system_prompt = self.prompt_library.render(
            "worker_system.md",
            worker_id=self.worker_id,
            assigned_skills=", ".join(self.skills) if self.skills else "generalist",
            worker_protocol=self.worker_protocol_text,
            skill_context=self._build_skill_context(),
            toolset_context=self._build_toolset_context(),
        )
        execution_unit = SingleRunExecutionUnit(
            worker_id=self.worker_id,
            provider=self.provider,
            model=self.model,
            system_prompt=system_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            llm_timeout_sec=self.llm_timeout_sec,
            log_fn=lambda text: append_log(self.log_path, text),
        )
        result = await execution_unit.run(
            objective=objective,
            stage={
                **asdict(stage),
                "delivery_contract": delivery_bundle,
            },
            session_context=session_context,
            dependency_handoffs=dependency_handoffs,
            broadcasts=self.broadcasts,
            worker_max_turns=worker_max_turns,
            command_timeout_sec=command_timeout_sec,
            task_stats=task_stats,
        )
        outcome = StageOutcome(
            stage_id=stage.stage_id,
            worker_id=self.worker_id,
            success=result.success,
            summary=result.summary,
            artifacts=result.artifacts,
            commands=result.commands,
            duration_sec=result.duration_sec,
            error=result.error,
            handoff=result.handoff,
        )
        return self._finalize_delivery_bundle(task_id=task_id, stage=stage, outcome=outcome, delivery_bundle=delivery_bundle)


class OrchestratorEngine:
    def __init__(
        self,
        provider: CustomProvider,
        model: str,
        runtime_dir: Path,
        skillbase_dir: Path,
        prompt_dir: Path,
        task_skill_roots: list[Path] | None = None,
        max_parallel_bots: int = 4,
        planner_max_tokens: int = 1200,
        planner_temperature: float = 0.15,
        worker_model: str | None = None,
        worker_max_tokens: int = 900,
        worker_temperature: float | None = 0.2,
        worker_max_turns: int = 4,
        validation_worker_max_turns: int = 3,
        command_timeout_sec: int = 240,
        validation_command_timeout_sec: int = 120,
        validation_script_timeout_sec: int = 150,
        llm_timeout_sec: int = 120,
        heartbeat_interval_sec: int = 12,
        skill_name_prompt_limit: int = 120,
        session_history_window: int = 20,
        session_recent_turns_keep: int = 4,
        session_task_brief_limit: int = 6,
        session_active_fact_limit: int = 8,
        session_compact_max_tokens: int = 800,
        session_compact_temperature: float = 0.1,
        planner_timeout_sec: int = 45,
        planner_repair_timeout_sec: int = 18,
        planner_memory_chars: int = 1800,
        planner_guidance_max_chars: int = 12000,
        planner_reasoning_effort: str = "medium",
        planner_repair_reasoning_effort: str = "low",
        loop_rewrite_max_tokens: int = 500,
        loop_rewrite_temperature: float = 0.1,
        exploratory_loop_max_rounds: int = 3,
        post_validation_max_rounds: int = 2,
        simple_task_char_limit: int = 180,
        simple_task_keywords: list[str] | None = None,
        planner_reference_skills: list[str] | None = None,
        worker_default_skills: list[str] | None = None,
        task_skill_candidate_limit: int = 24,
        task_skill_proposal_limit: int = 8,
        task_skill_stage_cap: int = 1,
        task_skill_timeout_sec: int = 45,
        task_skill_repair_timeout_sec: int = 20,
        task_skill_max_tokens: int = 900,
        task_skill_temperature: float = 0.0,
        skill_match_limit: int = 6,
        allow_multiple_skill_matches: bool = True,
        task_required_skills_only_when_present: bool = False,
        worker_backend: str = "single_run",
        worker_communication_mode: str = "",
        worker_forward_command_template: str = "",
        worker_evolver_model: str = "",
        worker_codex_thread_model: str = "gpt-5.4",
        worker_codex_compact_after_stage: bool = True,
        task_workspace: Path | None = None,
        enable_task_environment_discovery: bool = False,
        enable_specialized_routes: bool = False,
    ) -> None:
        self.provider = provider
        self.model = model
        self.runtime_dir = runtime_dir
        self.skillbase_dir = skillbase_dir
        self.prompt_dir = prompt_dir
        self.task_skill_roots = [Path(root) for root in (task_skill_roots or [])]

        self.max_parallel_bots = max_parallel_bots
        self.planner_max_tokens = planner_max_tokens
        self.planner_temperature = planner_temperature
        self.worker_max_tokens = worker_max_tokens
        self.worker_temperature = (
            float(worker_temperature)
            if worker_temperature is not None
            else None
        )
        self.worker_max_turns = worker_max_turns
        self.validation_worker_max_turns = max(1, int(validation_worker_max_turns))
        self.command_timeout_sec = command_timeout_sec
        self.validation_command_timeout_sec = max(15, int(validation_command_timeout_sec))
        self.validation_script_timeout_sec = max(15, int(validation_script_timeout_sec))
        self.llm_timeout_sec = llm_timeout_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.skill_name_prompt_limit = skill_name_prompt_limit
        self.session_history_window = session_history_window
        self.session_recent_turns_keep = session_recent_turns_keep
        self.session_task_brief_limit = session_task_brief_limit
        self.session_active_fact_limit = session_active_fact_limit
        self.session_compact_max_tokens = session_compact_max_tokens
        self.session_compact_temperature = session_compact_temperature
        self.planner_timeout_sec = planner_timeout_sec
        self.planner_repair_timeout_sec = planner_repair_timeout_sec
        self.planner_memory_chars = planner_memory_chars
        self.planner_guidance_max_chars = planner_guidance_max_chars
        self.planner_reasoning_effort = planner_reasoning_effort
        self.planner_repair_reasoning_effort = planner_repair_reasoning_effort
        self.worker_model = str(worker_model or model).strip() or model
        self.loop_rewrite_max_tokens = loop_rewrite_max_tokens
        self.loop_rewrite_temperature = loop_rewrite_temperature
        self.exploratory_loop_max_rounds = exploratory_loop_max_rounds
        self.post_validation_max_rounds = max(1, int(post_validation_max_rounds))
        self.simple_task_char_limit = simple_task_char_limit
        self.planner_reference_skills = planner_reference_skills or []
        self.worker_default_skills = worker_default_skills or []
        self.task_skill_candidate_limit = max(4, int(task_skill_candidate_limit))
        self.task_skill_proposal_limit = max(1, int(task_skill_proposal_limit))
        self.task_skill_stage_cap = max(1, int(task_skill_stage_cap))
        self.task_skill_timeout_sec = max(5, int(task_skill_timeout_sec))
        self.task_skill_repair_timeout_sec = max(5, int(task_skill_repair_timeout_sec))
        self.task_skill_max_tokens = max(200, int(task_skill_max_tokens))
        self.task_skill_temperature = float(task_skill_temperature)
        self.skill_match_limit = max(1, int(skill_match_limit))
        self.allow_multiple_skill_matches = bool(allow_multiple_skill_matches)
        self.task_required_skills_only_when_present = bool(task_required_skills_only_when_present)
        self.worker_backend = normalize_worker_backend_name(worker_backend)
        self.worker_communication_mode = normalize_worker_communication_mode(
            worker_communication_mode,
            backend=self.worker_backend,
        )
        self.worker_forward_command_template = str(worker_forward_command_template or "")
        self.worker_evolver_model = str(worker_evolver_model or self.worker_model).strip() or self.worker_model
        self.worker_codex_thread_model = str(worker_codex_thread_model or "gpt-5.4").strip() or "gpt-5.4"
        self.worker_codex_compact_after_stage = bool(worker_codex_compact_after_stage)
        self.task_workspace = Path(task_workspace).expanduser().resolve() if task_workspace is not None else None
        self.enable_task_environment_discovery = bool(enable_task_environment_discovery)
        self.enable_specialized_routes = enable_specialized_routes
        self.simple_task_keywords = simple_task_keywords or [
            "并行", "workflow", "编排", "pipeline", "benchmark", "对比", "multi", "多智能体", "多阶段", "拆解"
        ]

        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.runtime_dir / "logs"
        self.tasks_dir = self.runtime_dir / "tasks"
        self.state_dir = self.runtime_dir / "state"
        self.progress_dir = self.state_dir / "progress"
        self.session_state_dir = self.state_dir / "sessions"
        self.session_workspaces_dir = self.runtime_dir / "session_workspaces"
        self.workers_dir = self.runtime_dir / "workers"
        for d in (self.logs_dir, self.tasks_dir, self.state_dir, self.progress_dir, self.session_state_dir, self.session_workspaces_dir, self.workers_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.system_log = self.logs_dir / "orchestrator.log"
        skill_roots = [root for root in self.task_skill_roots if root.exists()]
        skill_roots.append(skillbase_dir)
        self.skill_catalog = SkillCatalog(skill_roots)
        self.prompts = PromptLibrary(prompt_dir)
        self.sessions = SessionManager(self.runtime_dir)
        self.memory = MemoryStore(self.runtime_dir)

        self.worker_instances: dict[str, WorkerAgent] = {}
        self.session_workers: dict[str, dict[str, WorkerAgent]] = {}
        self.stage_broadcasts: list[dict[str, Any]] = []
        self.worker_counter = 0
        self.task_counter = 0
        self.started_at = now_iso()
        self._heartbeat_task: asyncio.Task | None = None
        self._running = False
        self._task_lock = asyncio.Lock()
        self._task_actor_metrics: dict[str, dict[str, dict[str, Any]]] = {}
        self._current_task_id: str = ""
        self._current_task_workspace: Path | None = None

    def _task_progress_paths(self, task_id: str) -> tuple[Path, Path]:
        safe_id = safe_filename(task_id)
        return self.progress_dir / f"{safe_id}.json", self.progress_dir / f"{safe_id}.jsonl"

    def _session_task_workspace(self, session_key: str) -> Path:
        if self.task_workspace is not None:
            self.task_workspace.mkdir(parents=True, exist_ok=True)
            return self.task_workspace
        safe_session = safe_filename(session_key) or f"session_{uuid.uuid4().hex[:8]}"
        workspace = self.session_workspaces_dir / safe_session
        workspace.mkdir(parents=True, exist_ok=True)
        return workspace.resolve()

    def _task_output_workspace(self, text: str, *, referenced_paths: list[str] | None = None) -> Path:
        return infer_output_workspace(
            text,
            workspace=self._current_task_workspace,
            referenced_paths=referenced_paths,
        )

    def _emit_task_progress(self, task_id: str, payload: dict[str, Any]) -> None:
        progress_path, events_path = self._task_progress_paths(task_id)
        base = {
            "task_id": task_id,
            "timestamp": now_iso(),
            "active_workers": len(self.worker_instances),
            "worker_ids": [worker.worker_id for worker in self.worker_instances.values()][:12],
        }
        data = {**base, **(payload or {})}
        progress_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        with events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(data, ensure_ascii=False) + "\n")

    def _current_metrics_bucket(self) -> dict[str, dict[str, Any]] | None:
        task_id = str(self._current_task_id or "").strip()
        if not task_id:
            return None
        return self._task_actor_metrics.setdefault(task_id, {})

    def _record_actor_metric(
        self,
        actor_id: str,
        *,
        actor_type: str,
        usage: dict[str, int] | None = None,
        usage_source: str = "",
        artifacts: list[str] | None = None,
        stage_id: str = "",
        worker_id: str = "",
        duration_sec: float = 0.0,
        summary: str = "",
    ) -> None:
        bucket = self._current_metrics_bucket()
        if bucket is None:
            return
        key = str(actor_id or "").strip() or actor_type
        record = bucket.setdefault(
            key,
            {
                "actor_id": key,
                "actor_type": actor_type,
                "worker_id": worker_id or key,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "usage_source": usage_source or "",
                "artifacts": [],
                "stage_ids": [],
                "duration_sec": 0.0,
                "summary": "",
            },
        )
        record["actor_type"] = actor_type
        if worker_id:
            record["worker_id"] = worker_id
        if usage_source:
            record["usage_source"] = usage_source
        usage = usage or {}
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            record["usage"][field] = int(record["usage"].get(field, 0) or 0) + int(usage.get(field, 0) or 0)
        for artifact in artifacts or []:
            text = str(artifact or "").strip()
            if text and text not in record["artifacts"]:
                record["artifacts"].append(text)
        if stage_id and stage_id not in record["stage_ids"]:
            record["stage_ids"].append(stage_id)
        record["duration_sec"] = round(float(record.get("duration_sec", 0.0) or 0.0) + float(duration_sec or 0.0), 3)
        if summary:
            record["summary"] = self._clip_text(summary, 220)

    def _summarize_agent_contributions(self, stage_outcomes: list[StageOutcome]) -> list[dict[str, Any]]:
        bucket = self._current_metrics_bucket() or {}
        for outcome in stage_outcomes:
            self._record_actor_metric(
                outcome.worker_id,
                actor_type="worker",
                usage=outcome.usage,
                usage_source=str((outcome.handoff or {}).get("usage_source", "")),
                artifacts=outcome.artifacts,
                stage_id=outcome.stage_id,
                worker_id=outcome.worker_id,
                duration_sec=outcome.duration_sec,
                summary=outcome.summary or outcome.error,
            )
        records = list(bucket.values())
        total_tokens = sum(int(item.get("usage", {}).get("total_tokens", 0) or 0) for item in records) or 1
        total_artifacts = sum(len(item.get("artifacts", []) or []) for item in records) or 1
        contributions: list[dict[str, Any]] = []
        for item in records:
            usage = item.get("usage", {}) or {}
            artifact_count = len(item.get("artifacts", []) or [])
            token_share = round((int(usage.get("total_tokens", 0) or 0) / total_tokens), 4)
            artifact_share = round((artifact_count / total_artifacts), 4)
            contribution_share = round((token_share + artifact_share) / 2, 4)
            contributions.append(
                {
                    "actor_id": item.get("actor_id", ""),
                    "actor_type": item.get("actor_type", ""),
                    "worker_id": item.get("worker_id", ""),
                    "stage_ids": list(item.get("stage_ids", [])[:12]),
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                        "total_tokens": int(usage.get("total_tokens", 0) or 0),
                    },
                    "usage_source": item.get("usage_source", ""),
                    "artifact_count": artifact_count,
                    "artifacts": list(item.get("artifacts", [])[:6]),
                    "duration_sec": round(float(item.get("duration_sec", 0.0) or 0.0), 3),
                    "token_share": token_share,
                    "artifact_share": artifact_share,
                    "contribution_share": contribution_share,
                    "summary": item.get("summary", ""),
                }
            )
        contributions.sort(key=lambda item: (-item["contribution_share"], -item["usage"]["total_tokens"], -item["artifact_count"], item["actor_id"]))
        return contributions

    @staticmethod
    def _has_authoritative_validation_script(validation_context: dict[str, Any] | None) -> bool:
        if not isinstance(validation_context, dict):
            return False
        return str(validation_context.get("mode", "")).strip().lower() == "script" and bool(
            str(validation_context.get("command", "")).strip()
        )

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        append_log(self.system_log, "SYSTEM_START")
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except BaseException:
                pass
        for worker in list(self.worker_instances.values()):
            worker.close()
        append_log(self.system_log, "SYSTEM_STOP")

    async def _heartbeat_loop(self) -> None:
        while self._running:
            state = {
                "timestamp": now_iso(),
                "started_at": self.started_at,
                "active_workers": len(self.worker_instances),
                "worker_ids": [w.worker_id for w in self.worker_instances.values()],
                "task_counter": self.task_counter,
            }
            (self.state_dir / "heartbeat.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            await asyncio.sleep(self.heartbeat_interval_sec)

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "started_at": self.started_at,
            "runtime_dir": str(self.runtime_dir),
            "active_workers": len(self.worker_instances),
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "skills": w.skills,
                    "workspace": str(w.workspace),
                }
                for w in self.worker_instances.values()
            ],
            "task_counter": self.task_counter,
        }

    def get_memory_text(self) -> str:
        return self.memory.read_long_term()

    def _load_reference_skill_bundle(self, skill_names: list[str], max_chars: int = 10000) -> str:
        blocks: list[str] = []
        remaining = max_chars
        for name in skill_names:
            text = self.skill_catalog.load_text(name)
            if not text:
                continue
            clipped = text[:remaining]
            if not clipped:
                break
            blocks.append(f"[Skill:{normalize_skill_name(name)}]\n{clipped}")
            remaining -= len(clipped)
            if remaining <= 0:
                break
        return "\n\n".join(blocks)

    def _clip_text(self, value: Any, limit: int = 240) -> str:
        return " ".join(str(value or "").split())[:limit]

    def _compact_dag_blueprint_for_planner(
        self,
        dag_blueprint: DagBlueprint,
        *,
        repair_mode: bool = False,
    ) -> dict[str, Any]:
        stage_limit = 6 if repair_mode else 8
        compact_stages: list[dict[str, Any]] = []
        for stage in dag_blueprint.stages[:stage_limit]:
            compact_stages.append(
                {
                    "stage_id": self._clip_text(stage.stage_id, 80),
                    "title": self._clip_text(stage.title, 120),
                    "stage_kind": self._clip_text(stage.stage_kind, 40),
                    "depends_on": self._normalize_string_list(stage.depends_on, 6, item_limit=80),
                    "artifact_targets": [
                        self._clip_text(path, 120)
                        for path in stage.artifact_targets[:4]
                        if str(path).strip()
                    ],
                    "preferred_skill_group_id": self._clip_text(stage.preferred_skill_group_id, 80),
                    "required_skills": self._normalize_string_list(stage.required_skills, 4, item_limit=80),
                    "success_focus": self._normalize_string_list(stage.success_focus, 3, item_limit=100),
                }
            )
        compact = {
            "strategy": self._clip_text(dag_blueprint.strategy, 80),
            "rationale": self._clip_text(dag_blueprint.rationale, 160 if repair_mode else 220),
            "stages": compact_stages,
        }
        return {key: value for key, value in compact.items() if value not in ("", [], {}, None)}

    def _human_react_payload(
        self,
        session_key: str,
        user_task: str,
        exc: PlannerHumanReactRequired,
    ) -> dict[str, Any]:
        payload = dict(exc.details or {})
        payload["message"] = str(exc.message or exc)
        payload["session_key"] = session_key
        payload["user_task_excerpt"] = payload.get("user_task_excerpt") or self._clip_text(user_task, 260)
        return payload

    def _human_react_message(self, payload: dict[str, Any]) -> str:
        attempts = payload.get("attempts", [])
        reasons = []
        for attempt in attempts[:3]:
            if not isinstance(attempt, dict):
                continue
            reason = self._clip_text(attempt.get("reason") or attempt.get("message"), 140)
            if reason:
                reasons.append(reason)
        if reasons:
            return (
                "Planning is blocked and needs human clarification before continuing. "
                + "Observed issues: "
                + "; ".join(reasons)
            )[:420]
        return "Planning is blocked and needs human clarification before continuing."

    def _looks_like_schema_placeholder_stage(self, stage: PlanStage) -> bool:
        placeholder_hits = 0
        for value in [stage.stage_id, stage.title, stage.description, stage.skill_query]:
            if looks_like_schema_placeholder(value):
                placeholder_hits += 1
        placeholder_hits += sum(1 for value in stage.required_skills if looks_like_schema_placeholder(value))
        placeholder_hits += sum(1 for value in stage.success_criteria if looks_like_schema_placeholder(value))
        placeholder_hits += sum(1 for value in stage.artifact_targets if looks_like_schema_placeholder(value))
        return placeholder_hits >= 3

    def _normalize_string_list(self, values: Any, limit: int, item_limit: int = 180) -> list[str]:
        if not isinstance(values, list):
            return []
        items: list[str] = []
        for raw in values:
            text = self._clip_text(raw, item_limit)
            if text and text not in items:
                items.append(text)
            if len(items) >= limit:
                break
        return items

    def _task_brief_from_result(self, result: TaskResult) -> dict[str, Any]:
        hints = [o.error for o in result.stage_outcomes if o.error][:2]
        artifacts: list[str] = []
        for out in result.stage_outcomes:
            for artifact in out.artifacts:
                if artifact not in artifacts:
                    artifacts.append(artifact)
        summary = self._clip_text(result.final_answer or "; ".join(o.summary for o in result.stage_outcomes if o.summary), 260)
        return {
            "task_id": result.task_id,
            "user_task": self._clip_text(result.user_task, 220),
            "success": bool(result.success),
            "summary": summary,
            "artifacts": artifacts[:6],
            "follow_up_hints": [self._clip_text(h, 180) for h in hints if self._clip_text(h, 180)],
        }

    def _normalize_task_brief(self, raw: Any, fallback: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return fallback
        brief = {
            "task_id": self._clip_text(raw.get("task_id") or fallback.get("task_id"), 80),
            "user_task": self._clip_text(raw.get("user_task") or fallback.get("user_task"), 220),
            "success": bool(raw.get("success", fallback.get("success", False))),
            "summary": self._clip_text(raw.get("summary") or fallback.get("summary"), 260),
            "artifacts": self._normalize_string_list(raw.get("artifacts"), limit=6, item_limit=220) or fallback.get("artifacts", []),
            "follow_up_hints": self._normalize_string_list(raw.get("follow_up_hints"), limit=4, item_limit=180),
        }
        return brief

    def _normalize_bundle_export(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        skill_name = normalize_skill_name(str(raw.get("skill_name", "")).strip())
        bundle_root = self._clip_text(raw.get("bundle_root", ""), 320)
        manifest_path = self._clip_text(raw.get("manifest_path", ""), 320)
        skill_md_path = self._clip_text(raw.get("skill_md_path", ""), 320)
        readme_path = self._clip_text(raw.get("readme_path", ""), 320)
        scripts_dir = self._clip_text(raw.get("scripts_dir", ""), 320)
        if not skill_name or not bundle_root:
            return None
        validation = raw.get("validation") if isinstance(raw.get("validation"), dict) else {}
        return {
            "schema_version": "skill_bundle.export.v1",
            "export_id": self._clip_text(raw.get("export_id", ""), 160),
            "task_id": self._clip_text(raw.get("task_id", ""), 80),
            "source_stage_id": self._clip_text(raw.get("source_stage_id", ""), 80),
            "source_stage_title": self._clip_text(raw.get("source_stage_title", ""), 120),
            "skill_name": skill_name,
            "bundle_root": bundle_root,
            "manifest_path": manifest_path,
            "skill_md_path": skill_md_path,
            "readme_path": readme_path,
            "scripts_dir": scripts_dir,
            "script_paths": self._normalize_string_list(raw.get("script_paths"), 8, item_limit=320),
            "expected_outputs": self._normalize_string_list(raw.get("expected_outputs"), 8, item_limit=220),
            "example_command_hint": self._clip_text(raw.get("example_command_hint", ""), 220),
            "inheritance_policy": raw.get("inheritance_policy", {}) if isinstance(raw.get("inheritance_policy"), dict) else {},
            "validation": {
                "valid": bool(validation.get("valid", False)),
                "errors": self._normalize_string_list(validation.get("errors"), 6, item_limit=180),
            },
        }

    def _collect_result_bundle_exports(self, result: TaskResult) -> list[dict[str, Any]]:
        exports: list[dict[str, Any]] = []
        for outcome in result.stage_outcomes:
            for item in ((outcome.handoff or {}).get("bundle_exports") or []):
                normalized = self._normalize_bundle_export(item)
                if normalized and normalized not in exports:
                    exports.append(normalized)
        return exports[:12]

    def _default_session_state(self, session_key: str) -> dict[str, Any]:
        return {
            "schema_version": "session.context.v4",
            "session_key": session_key,
            "updated_at": now_iso(),
            "current_focus": "",
            "active_facts": [],
            "open_loops": [],
            "recent_task_briefs": [],
            "worker_registry": [],
            "subagent_registry": [],
            "bundle_registry": [],
            "temp_skill_base": [],
            "last_task_skill_proposal": {},
            "last_followup_context": {},
            "codex_context": {
                "session_thread_id": "",
                "short_memory_mode": "codex_thread_compact",
                "use_codex_short_memory": True,
                "orchestrator_binding_mode": "session_thread_root",
                "worker_binding_mode": "subagent_reference",
                "thread_model": self.worker_codex_thread_model,
                "thread_cwd": "",
                "thread_status": "not_started",
                "resume_count": 0,
                "start_count": 0,
                "compact_count": 0,
                "last_compacted_at": "",
                "last_compact_requested_at": "",
                "last_read_at": "",
                "last_turn_count": 0,
                "last_item_count": 0,
                "native_skill_mode": "codex_repo_agents_skills",
                "native_skill_root": "",
                "visible_skill_names": [],
                "extended_history_enabled": True,
                "updated_at": now_iso(),
            },
            "unload_policy": {
                "keep_last_messages": self.session_recent_turns_keep,
            },
            "unload_stats": {
                "trim_events": 0,
                "archived_message_count": 0,
            },
        }

    def _normalize_session_state(self, session_key: str, raw: Any) -> dict[str, Any]:
        base = self._default_session_state(session_key)
        if not isinstance(raw, dict):
            return base
        base["updated_at"] = str(raw.get("updated_at") or base["updated_at"])
        base["current_focus"] = self._clip_text(raw.get("current_focus"), 240)
        base["active_facts"] = self._normalize_string_list(raw.get("active_facts"), self.session_active_fact_limit)
        base["open_loops"] = self._normalize_string_list(raw.get("open_loops"), self.session_active_fact_limit)
        base["recent_task_briefs"] = [
            self._normalize_task_brief(item, fallback={})
            for item in raw.get("recent_task_briefs", [])
            if isinstance(item, dict)
        ][:self.session_task_brief_limit]
        worker_entries = raw.get("worker_registry", [])
        if not isinstance(worker_entries, list):
            worker_entries = []
        base["worker_registry"] = [
            asdict(self._normalize_session_worker_record(item))
            for item in worker_entries
            if isinstance(item, dict)
        ][:12]
        subagent_entries = raw.get("subagent_registry", [])
        if not isinstance(subagent_entries, list):
            subagent_entries = []
        base["subagent_registry"] = [
            self._normalize_subagent_record(item)
            for item in subagent_entries
            if isinstance(item, dict)
        ][:24]
        bundle_entries = raw.get("bundle_registry", [])
        if not isinstance(bundle_entries, list):
            bundle_entries = []
        base["bundle_registry"] = [
            item
            for item in (self._normalize_bundle_export(entry) for entry in bundle_entries)
            if item is not None
        ][:12]
        temp_entries = raw.get("temp_skill_base", [])
        if not isinstance(temp_entries, list):
            temp_entries = []
        base["temp_skill_base"] = [
            self._normalize_temp_skill_entry(item)
            for item in temp_entries
            if isinstance(item, dict)
        ][:6]
        raw_proposal = raw.get("last_task_skill_proposal")
        base["last_task_skill_proposal"] = raw_proposal if isinstance(raw_proposal, dict) else {}
        raw_followup = raw.get("last_followup_context")
        base["last_followup_context"] = raw_followup if isinstance(raw_followup, dict) else {}
        raw_codex_context = raw.get("codex_context") if isinstance(raw.get("codex_context"), dict) else {}
        default_codex_context = dict(base["codex_context"])
        default_codex_context["session_thread_id"] = self._clip_text(raw_codex_context.get("session_thread_id", ""), 80)
        default_codex_context["short_memory_mode"] = self._clip_text(
            raw_codex_context.get("short_memory_mode", default_codex_context["short_memory_mode"]),
            80,
        ) or "codex_thread_compact"
        default_codex_context["use_codex_short_memory"] = bool(
            raw_codex_context.get("use_codex_short_memory", default_codex_context["use_codex_short_memory"])
        )
        default_codex_context["orchestrator_binding_mode"] = self._clip_text(
            raw_codex_context.get(
                "orchestrator_binding_mode",
                default_codex_context.get("orchestrator_binding_mode", ""),
            ),
            80,
        ) or "session_thread_root"
        default_codex_context["worker_binding_mode"] = self._clip_text(
            raw_codex_context.get("worker_binding_mode", default_codex_context.get("worker_binding_mode", "")),
            80,
        ) or "subagent_reference"
        default_codex_context["thread_model"] = self._clip_text(
            raw_codex_context.get("thread_model", self.worker_codex_thread_model),
            120,
        ) or self.worker_codex_thread_model
        default_codex_context["thread_cwd"] = self._clip_text(raw_codex_context.get("thread_cwd", ""), 260)
        default_codex_context["thread_status"] = self._clip_text(raw_codex_context.get("thread_status", ""), 40) or "not_started"
        default_codex_context["resume_count"] = max(0, int(raw_codex_context.get("resume_count", 0) or 0))
        default_codex_context["start_count"] = max(0, int(raw_codex_context.get("start_count", 0) or 0))
        default_codex_context["compact_count"] = max(0, int(raw_codex_context.get("compact_count", 0) or 0))
        default_codex_context["last_compacted_at"] = self._clip_text(raw_codex_context.get("last_compacted_at", ""), 40)
        default_codex_context["last_compact_requested_at"] = self._clip_text(
            raw_codex_context.get("last_compact_requested_at", ""),
            40,
        )
        default_codex_context["last_read_at"] = self._clip_text(raw_codex_context.get("last_read_at", ""), 40)
        default_codex_context["last_turn_count"] = max(0, int(raw_codex_context.get("last_turn_count", 0) or 0))
        default_codex_context["last_item_count"] = max(0, int(raw_codex_context.get("last_item_count", 0) or 0))
        default_codex_context["native_skill_mode"] = self._clip_text(
            raw_codex_context.get("native_skill_mode", default_codex_context.get("native_skill_mode", "")),
            80,
        ) or "codex_repo_agents_skills"
        default_codex_context["native_skill_root"] = self._clip_text(raw_codex_context.get("native_skill_root", ""), 260)
        default_codex_context["visible_skill_names"] = self._normalize_string_list(
            raw_codex_context.get("visible_skill_names"),
            8,
            item_limit=80,
        )
        default_codex_context["extended_history_enabled"] = bool(
            raw_codex_context.get("extended_history_enabled", default_codex_context.get("extended_history_enabled", True))
        )
        default_codex_context["updated_at"] = self._clip_text(raw_codex_context.get("updated_at", ""), 40) or now_iso()
        base["codex_context"] = default_codex_context
        keep_last = raw.get("keep_last_messages")
        if not isinstance(keep_last, int):
            keep_last = ((raw.get("unload_policy") or {}) if isinstance(raw.get("unload_policy"), dict) else {}).get("keep_last_messages")
        if not isinstance(keep_last, int):
            keep_last = self.session_recent_turns_keep
        keep_last = max(2, min(keep_last, max(self.session_history_window, self.session_recent_turns_keep)))
        base["unload_policy"] = {"keep_last_messages": keep_last}
        unload_stats = raw.get("unload_stats") if isinstance(raw.get("unload_stats"), dict) else {}
        base["unload_stats"] = {
            "trim_events": int(unload_stats.get("trim_events", 0) or 0),
            "archived_message_count": int(unload_stats.get("archived_message_count", 0) or 0),
        }
        base["recent_task_briefs"] = [
            brief for brief in base["recent_task_briefs"]
            if brief.get("task_id") or brief.get("summary")
        ]
        return base

    def _normalize_session_worker_record(self, raw: dict[str, Any]) -> SessionWorkerRecord:
        try:
            reuse_count = int(raw.get("reuse_count", 0) or 0)
        except Exception:
            reuse_count = 0
        return SessionWorkerRecord(
            worker_key=self._clip_text(raw.get("worker_key", ""), 120),
            worker_id=self._clip_text(raw.get("worker_id", ""), 40),
            workspace=self._clip_text(raw.get("workspace", ""), 260),
            skills=self._normalize_string_list(raw.get("skills"), 6),
            created_at=self._clip_text(raw.get("created_at", ""), 40),
            last_used_at=self._clip_text(raw.get("last_used_at", ""), 40),
            last_task_id=self._clip_text(raw.get("last_task_id", ""), 64),
            last_stage_id=self._clip_text(raw.get("last_stage_id", ""), 64),
            last_summary=self._clip_text(raw.get("last_summary", ""), 220),
            reuse_count=max(0, reuse_count),
            stage_history=self._normalize_string_list(raw.get("stage_history"), 8, item_limit=220),
            recent_defects=self._normalize_string_list(raw.get("recent_defects"), 6, item_limit=220),
            codex_execution_mode=self._clip_text(raw.get("codex_execution_mode", ""), 40),
            codex_parent_thread_id=self._clip_text(raw.get("codex_parent_thread_id", ""), 80),
            codex_agent_ref=self._clip_text(raw.get("codex_agent_ref", ""), 120),
            codex_agent_role=self._clip_text(raw.get("codex_agent_role", ""), 80),
            codex_agent_nickname=self._clip_text(raw.get("codex_agent_nickname", ""), 80),
            codex_subagent_thread_id=self._clip_text(raw.get("codex_subagent_thread_id", ""), 80),
            codex_subagent_status=self._clip_text(raw.get("codex_subagent_status", ""), 40),
        )

    def _normalize_subagent_record(self, raw: dict[str, Any]) -> dict[str, Any]:
        capability = raw.get("capability_spec") if isinstance(raw.get("capability_spec"), dict) else {}
        return {
            "agent_ref": self._clip_text(raw.get("agent_ref", ""), 120),
            "worker_id": self._clip_text(raw.get("worker_id", ""), 40),
            "worker_key": self._clip_text(raw.get("worker_key", ""), 120),
            "stage_id": self._clip_text(raw.get("stage_id", ""), 80),
            "parent_thread_id": self._clip_text(raw.get("parent_thread_id", ""), 80),
            "subagent_thread_id": self._clip_text(raw.get("subagent_thread_id", ""), 80),
            "agent_role": self._clip_text(raw.get("agent_role", ""), 80),
            "agent_nickname": self._clip_text(raw.get("agent_nickname", ""), 80),
            "status": self._clip_text(raw.get("status", ""), 40) or "planned",
            "resume_allowed": bool(raw.get("resume_allowed", False)),
            "spawned_at": self._clip_text(raw.get("spawned_at", ""), 40),
            "last_used_at": self._clip_text(raw.get("last_used_at", ""), 40),
            "capability_spec": {
                "allowed_skills": self._normalize_string_list(capability.get("allowed_skills"), 8, item_limit=80),
                "inherited_bundle_exports": [
                    {
                        "export_id": self._clip_text(item.get("export_id", ""), 120),
                        "skill_name": self._clip_text(item.get("skill_name", ""), 80),
                    }
                    for item in (capability.get("inherited_bundle_exports") or [])[:4]
                    if isinstance(item, dict)
                ],
                "context_window_mode": self._clip_text(capability.get("context_window_mode", ""), 40) or "stage_focused",
                "resume_policy": self._clip_text(capability.get("resume_policy", ""), 40) or "close_on_stage_complete",
                "tool_policy": self._clip_text(capability.get("tool_policy", ""), 80) or "default",
                "file_scope": self._normalize_string_list(capability.get("file_scope"), 8, item_limit=260),
            },
        }

    def _normalize_temp_skill_entry(self, raw: dict[str, Any]) -> dict[str, Any]:
        plan = raw.get("plan") if isinstance(raw.get("plan"), dict) else {}
        stages = plan.get("stages") if isinstance(plan.get("stages"), list) else []
        normalized_stages: list[dict[str, Any]] = []
        for item in stages[:8]:
            if not isinstance(item, dict):
                continue
            normalized_stages.append(
                {
                    "stage_id": self._clip_text(item.get("stage_id", ""), 80),
                    "title": self._clip_text(item.get("title", ""), 120),
                    "description": self._clip_text(item.get("description", ""), 220),
                    "skill_group_id": self._clip_text(item.get("skill_group_id", ""), 80),
                    "required_skills": self._normalize_string_list(item.get("required_skills"), 4, item_limit=80),
                    "depends_on": self._normalize_string_list(item.get("depends_on"), 6, item_limit=80),
                    "success_criteria": self._normalize_string_list(item.get("success_criteria"), 4, item_limit=140),
                    "skill_query": self._clip_text(item.get("skill_query", ""), 220),
                    "artifact_targets": self._normalize_string_list(item.get("artifact_targets"), 4, item_limit=180),
                }
            )
        mutation = raw.get("mutation_context") if isinstance(raw.get("mutation_context"), dict) else {}
        graph_ref = raw.get("graph_ref") if isinstance(raw.get("graph_ref"), dict) else {}
        return {
            "cache_id": self._clip_text(raw.get("cache_id", ""), 64),
            "source_task_id": self._clip_text(raw.get("source_task_id", ""), 64),
            "objective": self._clip_text(raw.get("objective", ""), 220),
            "summary": self._clip_text(raw.get("summary", ""), 260),
            "skills": self._normalize_string_list(raw.get("skills"), 8, item_limit=80),
            "artifacts": self._normalize_string_list(raw.get("artifacts"), 8, item_limit=220),
            "worker_ids": self._normalize_string_list(raw.get("worker_ids"), 6, item_limit=40),
            "activation_terms": self._normalize_string_list(raw.get("activation_terms"), 12, item_limit=40),
            "plan": {
                "objective": self._clip_text(plan.get("objective", ""), 220),
                "planner_notes": self._clip_text(plan.get("planner_notes", ""), 260),
                "stages": normalized_stages,
            },
            "task_skill_proposal": raw.get("task_skill_proposal", {}) if isinstance(raw.get("task_skill_proposal"), dict) else {},
            "graph_ref": {
                "task_id": self._clip_text(graph_ref.get("task_id", ""), 64),
                "task_result_path": self._clip_text(graph_ref.get("task_result_path", ""), 260),
                "logical_stage_ids": self._normalize_string_list(graph_ref.get("logical_stage_ids"), 12, item_limit=80),
            },
            "mutation_context": {
                "freeze_completed_nodes": bool(mutation.get("freeze_completed_nodes")),
                "allow_add_nodes": bool(mutation.get("allow_add_nodes", True)),
                "allow_delete_nodes": bool(mutation.get("allow_delete_nodes", True)),
                "allow_merge_nodes": bool(mutation.get("allow_merge_nodes", True)),
                "frozen_stage_ids": self._normalize_string_list(mutation.get("frozen_stage_ids"), 12, item_limit=80),
                "mutable_stage_ids": self._normalize_string_list(mutation.get("mutable_stage_ids"), 12, item_limit=80),
                "frozen_artifacts": self._normalize_string_list(mutation.get("frozen_artifacts"), 8, item_limit=180),
            },
        }

    def _build_temp_skill_entry(self, result: TaskResult) -> dict[str, Any] | None:
        if result is None or not getattr(result, "plan", None) or not result.plan.stages:
            return None
        artifact_paths = [
            normalize_expected_output_path(str(path).strip())
            for outcome in result.stage_outcomes
            for path in outcome.artifacts
            if str(path).strip() and str(self.workers_dir) not in str(path)
        ]
        artifact_paths = list(dict.fromkeys(path for path in artifact_paths if path))[:8]
        if not artifact_paths and not any(out.success for out in result.stage_outcomes):
            return None
        worker_ids = list(
            dict.fromkeys(
                out.worker_id
                for out in result.stage_outcomes
                if str(out.worker_id or "").strip() and out.worker_id not in {"orchestrator_preflight", "validator_orchestrator"}
            )
        )[:6]
        skill_names = list(
            dict.fromkeys(
                normalize_skill_name(skill)
                for stage in result.plan.stages
                for skill in stage.required_skills
                if normalize_skill_name(skill)
            )
        )[:8]
        stage_outcome_map = {out.stage_id: out for out in result.stage_outcomes}
        frozen_ids = [
            logical_stage_id(stage.stage_id)
            for stage in result.plan.stages
            if stage_outcome_map.get(stage.stage_id) is not None and stage_outcome_map[stage.stage_id].success
        ]
        frozen_ids = list(dict.fromkeys(item for item in frozen_ids if item))[:12]
        mutable_ids = [
            logical_stage_id(stage.stage_id)
            for stage in result.plan.stages
            if logical_stage_id(stage.stage_id) not in frozen_ids
        ]
        stage_dicts = [asdict(stage) for stage in result.plan.stages[:8]]
        terms = [
            *re.findall(r"[a-z0-9_]{3,}", str(result.user_task or "").lower()),
            *re.findall(r"[a-z0-9_]{3,}", str(result.objective or "").lower()),
            *[Path(path).stem.lower() for path in artifact_paths],
            *skill_names,
        ]
        activation_terms = list(dict.fromkeys(term for term in terms if term and term not in {"json", "root", "app", "file"}))[:12]
        return self._normalize_temp_skill_entry(
            {
                "cache_id": f"temp_skill:{result.task_id}",
                "source_task_id": result.task_id,
                "objective": result.objective,
                "summary": self._clip_text(result.final_answer or result.user_task, 220),
                "skills": skill_names,
                "artifacts": artifact_paths,
                "worker_ids": worker_ids,
                "activation_terms": activation_terms,
                "plan": {
                    "objective": result.plan.objective,
                    "planner_notes": result.plan.planner_notes,
                    "stages": stage_dicts,
                },
                "task_skill_proposal": task_skill_proposal_record(result.plan.task_skill_proposal) if result.plan.task_skill_proposal else {},
                "graph_ref": {
                    "task_id": result.task_id,
                    "task_result_path": str((self.tasks_dir / f"{result.task_id}.json").resolve()),
                    "logical_stage_ids": [logical_stage_id(stage.stage_id) for stage in result.plan.stages if logical_stage_id(stage.stage_id)],
                },
                "mutation_context": {
                    "freeze_completed_nodes": bool(frozen_ids),
                    "allow_add_nodes": True,
                    "allow_delete_nodes": True,
                    "allow_merge_nodes": True,
                    "frozen_stage_ids": frozen_ids,
                    "mutable_stage_ids": mutable_ids,
                    "frozen_artifacts": artifact_paths[:8],
                },
            }
        )

    def _temp_skill_entries(self, session_key: str) -> list[dict[str, Any]]:
        state = self._load_session_state(session_key)
        entries = state.get("temp_skill_base", [])
        return [item for item in entries if isinstance(item, dict)][:6]

    def _match_temp_skill_cache(self, session_key: str, user_task: str) -> dict[str, Any] | None:
        entries = self._temp_skill_entries(session_key)
        if not entries:
            return None
        low = " ".join(str(user_task or "").lower().split())
        task_terms = set(re.findall(r"[a-z0-9_]{3,}", low))
        if not task_terms:
            return None
        best: dict[str, Any] | None = None
        best_score = 0.0
        for entry in entries:
            terms = {
                str(term).lower()
                for term in entry.get("activation_terms", [])
                if str(term).strip()
            }
            terms.update(
                Path(str(path)).stem.lower()
                for path in entry.get("artifacts", [])
                if str(path).strip()
            )
            terms.update(
                normalize_skill_name(skill)
                for skill in entry.get("skills", [])
                if normalize_skill_name(skill)
            )
            overlap = sorted(task_terms & {term for term in terms if term})
            score = float(len(overlap))
            if any(path.lower() in low for path in entry.get("artifacts", []) if str(path).strip()):
                score += 2.5
            if "same session" in low or "same artifact" in low or "keep " in low:
                score += 1.0
            if score > best_score:
                best_score = score
                best = {
                    "entry": entry,
                    "score": round(score, 3),
                    "matched_terms": overlap[:8],
                }
        if best is None or best_score < 2.0:
            return None
        return best

    def _temp_skill_plan_from_entry(self, entry: dict[str, Any]) -> TaskPlan | None:
        plan = entry.get("plan") if isinstance(entry.get("plan"), dict) else {}
        stages_raw = plan.get("stages") if isinstance(plan.get("stages"), list) else []
        if not stages_raw:
            graph_ref = entry.get("graph_ref") if isinstance(entry.get("graph_ref"), dict) else {}
            task_result_path = Path(str(graph_ref.get("task_result_path", "")).strip())
            if task_result_path.exists():
                try:
                    payload = json.loads(task_result_path.read_text(encoding="utf-8"))
                    plan = payload.get("plan", {}) if isinstance(payload.get("plan"), dict) else plan
                    stages_raw = plan.get("stages") if isinstance(plan.get("stages"), list) else []
                except Exception:
                    stages_raw = []
        stages: list[PlanStage] = []
        for item in stages_raw[:8]:
            if not isinstance(item, dict):
                continue
            stages.append(
                PlanStage(
                    stage_id=str(item.get("stage_id", "")).strip(),
                    title=str(item.get("title", "")).strip(),
                    description=str(item.get("description", "")).strip(),
                    skill_group_id=str(item.get("skill_group_id", "")).strip(),
                    required_skills=[str(skill).strip() for skill in item.get("required_skills", []) if str(skill).strip()],
                    depends_on=[str(dep).strip() for dep in item.get("depends_on", []) if str(dep).strip()],
                    success_criteria=[str(rule).strip() for rule in item.get("success_criteria", []) if str(rule).strip()],
                    skill_query=str(item.get("skill_query", "")).strip(),
                    artifact_targets=[str(path).strip() for path in item.get("artifact_targets", []) if str(path).strip()],
                )
            )
        if not stages:
            return None
        proposal = None
        raw_proposal = entry.get("task_skill_proposal")
        if isinstance(raw_proposal, dict):
            proposal_dict = extract_task_skill_proposal_dict(raw_proposal)
            if proposal_dict:
                candidate_names = list(
                    dict.fromkeys(
                        [
                            *proposal_dict.get("allowed_skills", []),
                            *self.skill_catalog.list_names(limit=self.task_skill_candidate_limit),
                        ]
                    )
                )[: self.task_skill_candidate_limit]
                proposal = self._normalize_task_skill_proposal(proposal_dict, candidate_names=candidate_names, diagnostics={})
        return TaskPlan(
            objective=str(plan.get("objective", "")).strip(),
            planner_notes=str(plan.get("planner_notes", "")).strip() or "temp_skill_cache",
            stages=stages,
            task_skill_proposal=proposal,
        )

    def _worker_registry_key(self, stage: PlanStage, resolved_skills: list[str]) -> str:
        group_id = normalize_skill_name(getattr(stage, "skill_group_id", ""))
        skill_key = "+".join(sorted({normalize_skill_name(s) for s in resolved_skills if normalize_skill_name(s)}))
        suffix = ":validator" if self._is_validation_stage(stage) else ""
        if group_id and skill_key:
            return f"group:{group_id}:{skill_key}{suffix}"
        if skill_key:
            return f"skills:{skill_key}{suffix}"
        return f"stage:{normalize_skill_name(stage.stage_id) or 'direct'}{suffix}"

    def _session_worker_registry(self, session_key: str) -> dict[str, WorkerAgent]:
        return self.session_workers.setdefault(session_key, {})

    def _upsert_session_worker_record(
        self,
        session_key: str,
        worker_key: str,
        worker: WorkerAgent,
        *,
        task_id: str = "",
        stage_id: str = "",
        summary: str = "",
        defect: str = "",
    ) -> None:
        session = self.sessions.get_or_create(session_key)
        state = self._load_session_state(session_key, session)
        records = [
            self._normalize_session_worker_record(item)
            for item in state.get("worker_registry", [])
            if isinstance(item, dict)
        ]
        existing = next((record for record in records if record.worker_key == worker_key or record.worker_id == worker.worker_id), None)
        now = now_iso()
        if existing is None:
            existing = SessionWorkerRecord(
                worker_key=worker_key,
                worker_id=worker.worker_id,
                workspace=str(worker.workspace),
                skills=list(worker.skills),
                created_at=now,
                last_used_at=now,
            )
            records.insert(0, existing)
        existing.worker_key = worker_key
        existing.worker_id = worker.worker_id
        existing.workspace = str(worker.workspace)
        existing.skills = list(worker.skills)[:6]
        codex_mapping = worker.codex_worker_mapping_state()
        existing.codex_execution_mode = self._clip_text(codex_mapping.get("execution_mode", ""), 40)
        existing.codex_parent_thread_id = self._clip_text(codex_mapping.get("parent_thread_id", ""), 80)
        existing.codex_agent_ref = self._clip_text(codex_mapping.get("agent_ref", ""), 120)
        existing.codex_agent_role = self._clip_text(codex_mapping.get("agent_role", ""), 80)
        existing.codex_agent_nickname = self._clip_text(codex_mapping.get("agent_nickname", ""), 80)
        existing.codex_subagent_thread_id = self._clip_text(codex_mapping.get("subagent_thread_id", ""), 80)
        existing.codex_subagent_status = self._clip_text(codex_mapping.get("subagent_status", ""), 40)
        existing.last_used_at = now
        if task_id:
            existing.last_task_id = task_id
        if stage_id:
            existing.last_stage_id = stage_id
        if summary:
            clipped_summary = self._clip_text(summary, 220)
            existing.last_summary = clipped_summary
            existing.stage_history = [clipped_summary, *[item for item in existing.stage_history if item != clipped_summary]][:8]
        existing.reuse_count = max(0, existing.reuse_count) + 1
        if defect:
            clipped_defect = self._clip_text(defect, 220)
            existing.recent_defects = [clipped_defect, *[item for item in existing.recent_defects if item != clipped_defect]][:6]
        unique: list[SessionWorkerRecord] = []
        seen: set[str] = set()
        for record in records:
            dedupe_key = record.worker_key or record.worker_id
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            unique.append(record)
        state["worker_registry"] = [asdict(record) for record in unique[:12]]
        state["updated_at"] = now
        session.metadata["orchestrator_session_state"] = state
        self.sessions.save(session)
        self._session_state_path(session_key).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def _session_skill_hints(self, session_key: str) -> list[str]:
        state = self._load_session_state(session_key)
        hints: list[str] = []
        for item in state.get("worker_registry", []):
            if not isinstance(item, dict):
                continue
            record = self._normalize_session_worker_record(item)
            for skill in record.skills:
                normalized = normalize_skill_name(skill)
                if normalized and normalized not in hints:
                    hints.append(normalized)
        return hints[: min(self.task_skill_candidate_limit, 8)]

    def _compile_subagent_capability_spec(
        self,
        *,
        stage: PlanStage,
        resolved_skills: list[str],
        worker: WorkerAgent,
        inherited_bundle_exports: list[dict[str, Any]] | None,
        expected_outputs: list[str],
    ) -> dict[str, Any]:
        file_scope: list[str] = []
        for raw in [*expected_outputs[:4], *(item.get("bundle_root", "") for item in (inherited_bundle_exports or [])[:2] if isinstance(item, dict))]:
            text = str(raw or "").strip()
            if text and text not in file_scope:
                file_scope.append(text)
        resume_policy = "resume_same_agent_ref" if not self._is_validation_stage(stage) else "close_on_stage_complete"
        return {
            "allowed_skills": [normalize_skill_name(skill) for skill in resolved_skills if normalize_skill_name(skill)][:6],
            "inherited_bundle_exports": [
                {
                    "export_id": str(item.get("export_id", "")).strip(),
                    "skill_name": normalize_skill_name(item.get("skill_name", "")),
                    "bundle_root": self._clip_text(item.get("bundle_root", ""), 260),
                }
                for item in (inherited_bundle_exports or [])[:4]
                if isinstance(item, dict)
            ],
            "context_window_mode": "stage_focused",
            "resume_policy": resume_policy,
            "tool_policy": "codex_default",
            "file_scope": file_scope[:8],
            "worker_skills": list(worker.skills[:6]),
        }

    def _subagent_registry(self, session_key: str) -> list[dict[str, Any]]:
        state = self._load_session_state(session_key)
        entries = state.get("subagent_registry", [])
        return [self._normalize_subagent_record(item) for item in entries if isinstance(item, dict)][:24]

    def _upsert_subagent_record(
        self,
        session_key: str,
        *,
        worker_key: str,
        stage: PlanStage,
        worker: WorkerAgent,
        capability_spec: dict[str, Any],
    ) -> None:
        if not session_key:
            return
        session = self.sessions.get_or_create(session_key)
        state = self._load_session_state(session_key, session)
        records = self._subagent_registry(session_key)
        mapping = worker.codex_worker_mapping_state()
        agent_ref = str(mapping.get("agent_ref", "") or "").strip()
        existing = next(
            (
                item
                for item in records
                if item.get("agent_ref") == agent_ref or (
                    item.get("worker_id") == worker.worker_id and item.get("stage_id") == stage.stage_id
                )
            ),
            None,
        )
        now = now_iso()
        payload = self._normalize_subagent_record(
            {
                "agent_ref": agent_ref,
                "worker_id": worker.worker_id,
                "worker_key": worker_key,
                "stage_id": stage.stage_id,
                "parent_thread_id": mapping.get("parent_thread_id", ""),
                "subagent_thread_id": mapping.get("subagent_thread_id", ""),
                "agent_role": mapping.get("agent_role", ""),
                "agent_nickname": mapping.get("agent_nickname", ""),
                "status": mapping.get("subagent_status", "") or "planned",
                "resume_allowed": str(capability_spec.get("resume_policy", "")).strip() == "resume_same_agent_ref",
                "spawned_at": existing.get("spawned_at", "") if existing else now,
                "last_used_at": now,
                "capability_spec": capability_spec,
            }
        )
        if existing is None:
            records.insert(0, payload)
        else:
            records = [payload if item is existing else item for item in records]
        deduped: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in records:
            ref = str(item.get("agent_ref", "") or item.get("subagent_thread_id", "") or item.get("worker_id", "")).strip()
            if not ref or ref in seen:
                continue
            seen.add(ref)
            deduped.append(item)
        state["subagent_registry"] = deduped[:24]
        state["updated_at"] = now
        session.metadata["orchestrator_session_state"] = state
        self.sessions.save(session)
        self._session_state_path(session_key).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def _session_task_skill_proposal(self, session_key: str) -> TaskSkillProposal | None:
        state = self._load_session_state(session_key)
        raw = state.get("last_task_skill_proposal")
        if not isinstance(raw, dict):
            return None
        proposal_dict = extract_task_skill_proposal_dict(raw)
        if not proposal_dict:
            return None
        stored_names: list[str] = []
        for skill in proposal_dict.get("allowed_skills", []):
            normalized = normalize_skill_name(skill)
            if normalized and normalized not in stored_names:
                stored_names.append(normalized)
        for item in proposal_dict.get("skill_groups", []):
            if not isinstance(item, dict):
                continue
            for skill in item.get("skills", []):
                normalized = normalize_skill_name(skill)
                if normalized and normalized not in stored_names:
                    stored_names.append(normalized)
        candidate_names = list(
            dict.fromkeys(
                [
                    *stored_names,
                    *self.skill_catalog.list_names(limit=self.task_skill_candidate_limit),
                ]
            )
        )[: self.task_skill_candidate_limit]
        proposal = self._normalize_task_skill_proposal(proposal_dict, candidate_names=candidate_names, diagnostics={})
        if not proposal.allowed_skills and not proposal.skill_groups:
            return None
        proposal.source = "session_history"
        return proposal

    def _classify_feedback_turn_mode(self, session_key: str, user_task: str) -> dict[str, Any]:
        low = " ".join(str(user_task or "").lower().split())
        planning_markers = (
            "wrong output path",
            "wrong file",
            "missing output",
            "unexpected artifact",
            "replan",
            "plan itself was wrong",
            "planner",
            "wrong stage split",
            "wrong workflow",
        )
        execution_markers = (
            "external verifier",
            "verification",
            "verifier",
            "failed test",
            "validation",
            "placeholder",
            "pivot",
            "special character",
            "repair",
            "fix",
        )
        planning_hits = [marker for marker in planning_markers if marker in low]
        execution_hits = [marker for marker in execution_markers if marker in low]
        mode = "execution_repair"
        if planning_hits and not execution_hits:
            mode = "replan_new_session"
        state = self._load_session_state(session_key)
        return {
            "mode": mode,
            "reasons": (planning_hits or execution_hits)[:6],
            "previous_task_skill_proposal": state.get("last_task_skill_proposal", {}),
            "temp_skill_base": state.get("temp_skill_base", [])[:2],
            "previous_worker_briefs": [
                {
                    "worker_id": item.get("worker_id", ""),
                    "worker_key": item.get("worker_key", ""),
                    "skills": item.get("skills", [])[:4],
                    "last_stage_id": item.get("last_stage_id", ""),
                    "recent_defects": item.get("recent_defects", [])[:3],
                }
                for item in state.get("worker_registry", [])[:4]
                if isinstance(item, dict)
            ],
            "recent_task_briefs": state.get("recent_task_briefs", [])[:2],
            "verifier_feedback_excerpt": self._clip_text(user_task, 1200),
        }

    def _build_worker_session_context(self, session_key: str, worker_key: str, worker: WorkerAgent) -> dict[str, Any]:
        state = self._load_session_state(session_key)
        record = next(
            (
                self._normalize_session_worker_record(item)
                for item in state.get("worker_registry", [])
                if isinstance(item, dict)
                and (item.get("worker_key") == worker_key or item.get("worker_id") == worker.worker_id)
            ),
            None,
        )
        if record is None:
            codex_mapping = worker.codex_worker_mapping_state()
            return {
                "worker_id": worker.worker_id,
                "worker_key": worker_key,
                "skills": list(worker.skills),
                "inherited_skills": list(worker.inherited_skill_names[:4]),
                "stage_history": [],
                "recent_defects": [],
                "codex_mapping": codex_mapping,
                "capability_spec": {},
            }
        current_mapping = worker.codex_worker_mapping_state()
        subagent_record = next(
            (
                item
                for item in self._subagent_registry(session_key)
                if item.get("agent_ref") == (current_mapping.get("agent_ref") or record.codex_agent_ref)
            ),
            None,
        )
        return {
            "worker_id": record.worker_id,
            "worker_key": record.worker_key,
            "skills": record.skills,
            "inherited_skills": list(worker.inherited_skill_names[:4]),
            "workspace": record.workspace,
            "reuse_count": record.reuse_count,
            "last_task_id": record.last_task_id,
            "last_stage_id": record.last_stage_id,
            "stage_history": record.stage_history[:6],
            "recent_defects": record.recent_defects[:5],
            "codex_mapping": {
                "execution_mode": current_mapping.get("execution_mode") or record.codex_execution_mode,
                "parent_thread_id": current_mapping.get("parent_thread_id") or record.codex_parent_thread_id,
                "agent_ref": current_mapping.get("agent_ref") or record.codex_agent_ref,
                "agent_role": current_mapping.get("agent_role") or record.codex_agent_role,
                "agent_nickname": current_mapping.get("agent_nickname") or record.codex_agent_nickname,
                "subagent_thread_id": current_mapping.get("subagent_thread_id") or record.codex_subagent_thread_id,
                "subagent_status": current_mapping.get("subagent_status") or record.codex_subagent_status,
            },
            "capability_spec": (subagent_record or {}).get("capability_spec", {}) if isinstance(subagent_record, dict) else {},
        }

    def _looks_like_feedback_repair_turn(self, session_key: str, user_task: str) -> bool:
        low = " ".join(str(user_task or "").lower().split())
        if not low:
            return False
        feedback_markers = (
            "previous output",
            "did not pass external verification",
            "did not pass verification",
            "external verifier",
            "external verification",
            "verifier failures",
            "verifier failed",
            "update the existing",
            "fix the existing",
            "repair the existing",
            "failed skillsbench/",
        )
        if not any(marker in low for marker in feedback_markers):
            return False
        state = self._load_session_state(session_key)
        return bool(state.get("recent_task_briefs") or state.get("worker_registry"))

    def _session_state_path(self, session_key: str) -> Path:
        return self.session_state_dir / f"{safe_filename(session_key)}.json"

    def _load_session_state(self, session_key: str, session: Any | None = None) -> dict[str, Any]:
        s = session or self.sessions.get_or_create(session_key)
        meta_state = s.metadata.get("orchestrator_session_state")
        if isinstance(meta_state, dict):
            return self._normalize_session_state(session_key, meta_state)
        path = self._session_state_path(session_key)
        if path.exists():
            try:
                return self._normalize_session_state(session_key, json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                pass
        return self._default_session_state(session_key)

    def _sync_session_codex_context(self, session_key: str, worker: WorkerAgent) -> None:
        if not session_key or worker.execution_backend != "codex_thread":
            return
        session = self.sessions.get_or_create(session_key)
        state = self._load_session_state(session_key, session)
        state["codex_context"] = worker.codex_short_memory_state()
        state["updated_at"] = now_iso()
        session.metadata["orchestrator_session_state"] = state
        self.sessions.save(session)
        self._session_state_path(session_key).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def _build_session_context_payload(self, session_key: str) -> dict[str, Any]:
        session = self.sessions.get_or_create(session_key)
        state = self._load_session_state(session_key, session)
        history = session.get_history(max_messages=self.session_history_window)
        recent_turns = []
        for msg in history[-self.session_recent_turns_keep:]:
            recent_turns.append(
                {
                    "role": str(msg.get("role", "?")),
                    "content": self._clip_text(msg.get("content", ""), 260),
                }
            )
        snapshot = {
            "current_focus": state.get("current_focus", ""),
            "active_facts": state.get("active_facts", [])[: self.session_active_fact_limit],
            "open_loops": state.get("open_loops", [])[: self.session_active_fact_limit],
            "recent_task_briefs": state.get("recent_task_briefs", [])[: min(3, self.session_task_brief_limit)],
            "last_task_skill_proposal": state.get("last_task_skill_proposal", {}),
            "last_followup_context": state.get("last_followup_context", {}),
            "temp_skill_base": [
                {
                    "cache_id": item.get("cache_id", ""),
                    "source_task_id": item.get("source_task_id", ""),
                    "skills": item.get("skills", [])[:4],
                    "artifacts": item.get("artifacts", [])[:3],
                    "graph_ref": item.get("graph_ref", {}),
                    "plan_stage_ids": [
                        str(stage.get("stage_id", "")).strip()
                        for stage in ((item.get("plan") or {}).get("stages") or [])[:4]
                        if isinstance(stage, dict)
                    ],
                }
                for item in state.get("temp_skill_base", [])[:3]
                if isinstance(item, dict)
            ],
            "worker_briefs": [
                {
                    "worker_id": record.get("worker_id", ""),
                    "worker_key": record.get("worker_key", ""),
                    "skills": record.get("skills", [])[:4],
                    "last_stage_id": record.get("last_stage_id", ""),
                    "recent_defects": record.get("recent_defects", [])[:2],
                    "codex_mapping": {
                        "execution_mode": record.get("codex_execution_mode", ""),
                        "agent_ref": record.get("codex_agent_ref", ""),
                        "agent_role": record.get("codex_agent_role", ""),
                        "subagent_status": record.get("codex_subagent_status", ""),
                    },
                }
                for record in state.get("worker_registry", [])[:4]
                if isinstance(record, dict)
            ],
            "subagent_briefs": [
                {
                    "agent_ref": item.get("agent_ref", ""),
                    "stage_id": item.get("stage_id", ""),
                    "status": item.get("status", ""),
                    "subagent_thread_id": item.get("subagent_thread_id", ""),
                    "allowed_skills": ((item.get("capability_spec") or {}).get("allowed_skills") or [])[:4],
                    "resume_policy": ((item.get("capability_spec") or {}).get("resume_policy") or ""),
                }
                for item in state.get("subagent_registry", [])[:4]
                if isinstance(item, dict)
            ],
            "unload_policy": state.get("unload_policy", {}),
        }
        return {
            "session_key": session_key,
            "snapshot": snapshot,
            "recent_turns": recent_turns,
            "evolution_context": self._build_evolution_context(session_key),
        }

    def _build_plan_outline(self, plan: TaskPlan, *, limit: int = 8) -> list[dict[str, Any]]:
        outline: list[dict[str, Any]] = []
        for stage in plan.stages[: max(1, limit)]:
            outline.append(
                {
                    "stage_id": stage.stage_id,
                    "title": self._clip_text(stage.title, 80),
                    "skill_group_id": stage.skill_group_id,
                    "required_skills": list(stage.required_skills[:3]),
                    "depends_on": list(stage.depends_on[:4]),
                    "artifact_targets": list(stage.artifact_targets[:3]),
                    "success_criteria": [self._clip_text(item, 120) for item in stage.success_criteria[:3]],
                }
            )
        return outline

    def _build_completed_stage_briefs(
        self,
        outcomes: dict[str, StageOutcome],
        *,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        briefs: list[dict[str, Any]] = []
        for outcome in list(outcomes.values())[-max(1, limit):]:
            trace_excerpt = summarize_trace_steps((outcome.handoff or {}).get("trace_steps", []), limit=2, text_limit=90)
            briefs.append(
                {
                    "stage_id": outcome.stage_id,
                    "worker_id": outcome.worker_id,
                    "success": outcome.success,
                    "summary": self._clip_text(outcome.summary or outcome.error, 160),
                    "artifacts": list(outcome.artifacts[:3]),
                    "trace_excerpt": trace_excerpt,
                }
            )
        return briefs

    def _build_recent_session_broadcasts(
        self,
        *,
        session_key: str,
        task_id: str,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for payload in reversed(self.stage_broadcasts):
            if session_key and str(payload.get("session_key", "") or "") != session_key:
                continue
            if str(payload.get("task_id", "") or "") == task_id:
                continue
            items.append(
                {
                    "task_id": str(payload.get("task_id", "")),
                    "stage_id": str(payload.get("stage_id", "")),
                    "worker_id": str(payload.get("worker_id", "")),
                    "success": bool(payload.get("success", False)),
                    "summary": self._clip_text(payload.get("summary", "") or payload.get("error", ""), 140),
                    "artifacts": list((payload.get("artifacts") or [])[:2]),
                    "trace_excerpt": summarize_trace_steps(
                        ((payload.get("handoff") or {}).get("trace_steps") or []),
                        limit=2,
                        text_limit=90,
                    ),
                }
            )
            if len(items) >= max(1, limit):
                break
        items.reverse()
        return items

    def _build_global_context_payload(
        self,
        *,
        session_key: str,
        task_id: str,
        plan: TaskPlan,
        outcomes: dict[str, StageOutcome],
        current_stage: PlanStage,
    ) -> dict[str, Any]:
        return {
            "task_contract": {
                "objective": self._clip_text(plan.objective, 320),
                "planner_notes": self._clip_text(plan.planner_notes, 220),
                "task_skill_proposal": as_runtime_task_skill_context(plan.task_skill_proposal),
            },
            "task_outline": self._build_plan_outline(plan),
            "completed_stage_briefs": self._build_completed_stage_briefs(outcomes),
            "recent_session_broadcasts": self._build_recent_session_broadcasts(
                session_key=session_key,
                task_id=task_id,
            ),
            "current_stage_position": {
                "stage_id": current_stage.stage_id,
                "depends_on": list(current_stage.depends_on[:4]),
            },
        }

    def _discover_validation_context(self) -> dict[str, Any]:
        manifest_candidates = [Path("/root/task_validation/manifest.json")]
        if self.enable_task_environment_discovery:
            manifest_candidates.insert(0, Path("/app/environment/validation/manifest.json"))
        for candidate in manifest_candidates:
            if not candidate.exists():
                continue
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            command = str(data.get("command", "")).strip()
            if not command:
                continue
            return {
                "mode": "script",
                "command": command,
                "cwd": str(data.get("cwd", "/root")).strip() or "/root",
                "source": str(data.get("source", candidate)).strip() or str(candidate),
                "max_runtime_sec": max(15, int(data.get("max_runtime_sec", 120) or 120)),
            }

        test_candidates = [Path("/root/task_validation/test_outputs.py")]
        if self.enable_task_environment_discovery:
            test_candidates.insert(0, Path("/app/environment/validation/test_outputs.py"))
        for candidate in test_candidates:
            if candidate.exists():
                return {
                    "mode": "script",
                    "command": f"python3 -m pytest -q {shlex.quote(str(candidate))}",
                    "cwd": "/root",
                    "source": str(candidate),
                    "max_runtime_sec": 120,
                }
        return {
            "mode": "lightweight",
            "command": "",
            "cwd": "/root",
            "source": "",
            "max_runtime_sec": 45,
        }

    @staticmethod
    def _is_local_preflight_stage(stage: PlanStage) -> bool:
        if OrchestratorEngine._is_validation_stage(stage):
            return False
        if any(str(path or "").strip() for path in stage.artifact_targets):
            return False
        stage_id = str(stage.stage_id or "").strip().lower()
        title = str(stage.title or "").strip().lower()
        return stage_id.startswith("prepare_") or stage_id == "prepare_inputs" or title.startswith("prepare")

    async def _execute_local_preflight_stage(
        self,
        *,
        task_id: str,
        objective: str,
        stage: PlanStage,
    ) -> StageOutcome:
        contract_source = "\n".join(
            part
            for part in [
                objective,
                stage.title,
                stage.description,
                "\n".join(stage.success_criteria or []),
                " ".join(stage.artifact_targets or []),
            ]
            if str(part or "").strip()
        )
        contract = build_task_contract(contract_source)
        explicit_outputs = resolve_stage_expected_outputs(stage, workspace=self._current_task_workspace)
        contract_workspace = self._task_output_workspace(
            contract_source,
            referenced_paths=[
                *(contract.get("referenced_paths") or []),
                *(contract.get("explicit_outputs") or []),
            ],
        )
        input_candidates = [
            normalize_expected_output_path(str(path).strip(), workspace=contract_workspace)
            for path in (contract.get("input_candidates") or [])
            if str(path).strip()
        ]
        trace_steps: list[dict[str, Any]] = [
            {
                "kind": "contract",
                "detail": (
                    f"inputs={len(input_candidates)} outputs={len(explicit_outputs)} "
                    f"parallel={bool(contract.get('has_multiple_inputs'))}"
                ),
                "status": "ok",
            }
        ]
        if input_candidates:
            trace_steps.append(
                {
                    "kind": "inputs",
                    "detail": ", ".join(clip_text(path, 80) for path in input_candidates[:4]),
                    "status": "discovered",
                }
            )
        if explicit_outputs:
            trace_steps.append(
                {
                    "kind": "outputs",
                    "detail": ", ".join(clip_text(path, 80) for path in explicit_outputs[:4]),
                    "status": "expected",
                }
            )
        confirmed_inputs: list[str] = []
        missing_inputs: list[str] = []
        for path in input_candidates[:8]:
            exists = Path(path).exists()
            if exists:
                confirmed_inputs.append(path)
            else:
                missing_inputs.append(path)
            trace_steps.append(
                {
                    "kind": "input_check",
                    "path": path,
                    "detail": f"{path} {'exists' if exists else 'missing'}",
                    "status": "ok" if exists else "missing",
                }
            )
        validation_context = self._discover_validation_context()
        if self._has_authoritative_validation_script(validation_context):
            trace_steps.append(
                {
                    "kind": "validator",
                    "detail": clip_text(
                        f"authoritative script available: {validation_context.get('source', '')}",
                        180,
                    ),
                    "status": "ready",
                }
            )
        summary_parts = [f"confirmed {len(confirmed_inputs)} inputs"]
        if explicit_outputs:
            summary_parts.append(f"expected {len(explicit_outputs)} outputs")
        if self._has_authoritative_validation_script(validation_context):
            summary_parts.append("validator ready")
        success = not missing_inputs
        if missing_inputs:
            summary_parts.append(f"missing {len(missing_inputs)} inputs")
        summary = ", ".join(summary_parts)
        error = "" if success else f"missing_inputs: {missing_inputs}"
        handoff = {
            "protocol_version": "orchestrator.stage.v2",
            "stage_id": stage.stage_id,
            "stage_mode": "read_only",
            "status": "completed" if success else "failed",
            "summary": summary,
            "artifacts": confirmed_inputs[:8],
            "expected_outputs": explicit_outputs[:4],
            "outputs_ready": success,
            "validation": "not_required",
            "next_inputs": confirmed_inputs[:8] or explicit_outputs[:4],
            "confirmed_facts": [
                clip_text(f"input_exists={path}", 180) for path in confirmed_inputs[:4]
            ],
            "trace_steps": trace_steps[:8],
            "last_observation": {
                "turn": 1,
                "kind": "local_preflight",
                "status": "ok" if success else "missing_inputs",
                "evidence": summarize_trace_steps(trace_steps, limit=3, text_limit=120),
                "artifacts": confirmed_inputs[:8],
                "expected_outputs_ready": success,
                "implication": "inputs_confirmed" if success else "inputs_missing",
            },
            "error": error,
        }
        append_log(
            self.system_log,
            f"LOCAL_PREFLIGHT task={task_id} stage={stage.stage_id} success={success} "
            f"inputs={len(confirmed_inputs)} missing={len(missing_inputs)}",
        )
        return StageOutcome(
            stage_id=stage.stage_id,
            worker_id="orchestrator_preflight",
            success=success,
            summary=summary,
            artifacts=confirmed_inputs[:8],
            commands=["orchestrator.local_preflight"],
            duration_sec=0.0,
            error=error,
            handoff=handoff,
        )

    async def _execute_authoritative_validation_stage(
        self,
        *,
        task_id: str,
        stage: PlanStage,
        validation_context: dict[str, Any],
    ) -> StageOutcome:
        expected_outputs = resolve_stage_expected_outputs(stage, workspace=self._current_task_workspace)
        verifier_command = str((validation_context or {}).get("command", "")).strip()
        verifier_cwd = Path(str((validation_context or {}).get("cwd", "/root") or "/root"))
        verifier_timeout = min(
            self.command_timeout_sec,
            self.validation_script_timeout_sec,
            max(15, int((validation_context or {}).get("max_runtime_sec", 120) or 120)),
        )
        started = time.perf_counter()
        verifier_rc, verifier_out = await run_shell(verifier_command, cwd=verifier_cwd, timeout_sec=verifier_timeout)
        duration_sec = round(time.perf_counter() - started, 3)
        artifacts = [path for path in expected_outputs if Path(path).exists()]
        validation_status = "passed" if verifier_rc == 0 else "failed"
        success = verifier_rc == 0
        trace_steps = [
            {
                "kind": "validator_command",
                "detail": clip_text(verifier_command, 200),
                "status": "ok" if verifier_rc == 0 else f"rc={verifier_rc}",
            },
            *[
                {"kind": "validator_output", "detail": detail}
                for detail in [" ".join(line.split())[:220] for line in verifier_out.splitlines() if line.strip()][:4]
            ],
        ]
        summary = (
            "authoritative validator script passed"
            if success
            else self._clip_text(verifier_out or "authoritative validator script failed", 220)
        )
        error = "" if success else self._clip_text(verifier_out or f"validator_script_failed rc={verifier_rc}", 220)
        handoff = {
            "protocol_version": "orchestrator.stage.v2",
            "stage_id": stage.stage_id,
            "stage_mode": "artifact" if expected_outputs else "read_only",
            "status": "completed" if success else "failed",
            "summary": summary,
            "artifacts": artifacts,
            "expected_outputs": expected_outputs,
            "outputs_ready": all(Path(path).exists() for path in expected_outputs) if expected_outputs else success,
            "validation": validation_status,
            "next_inputs": artifacts or expected_outputs,
            "confirmed_facts": [f"validator_source={str((validation_context or {}).get('source', ''))}"],
            "trace_steps": trace_steps[:8],
            "last_observation": {
                "turn": 1,
                "kind": "authoritative_validator",
                "status": "ok" if verifier_rc == 0 else f"rc={verifier_rc}",
                "command_preview": verifier_command[:180],
                "evidence": [self._clip_text(verifier_out, 220)],
                "artifacts": artifacts,
                "expected_outputs_ready": all(Path(path).exists() for path in expected_outputs) if expected_outputs else success,
                "implication": "validator_script_passed" if success else "validator_script_failed",
            },
            "error": error,
        }
        append_log(
            self.system_log,
            f"VALIDATOR_SCRIPT stage={stage.stage_id} rc={verifier_rc} source={str((validation_context or {}).get('source', ''))}",
        )
        return StageOutcome(
            stage_id=stage.stage_id,
            worker_id="validator_orchestrator",
            success=success,
            summary=summary,
            artifacts=artifacts,
            commands=[verifier_command],
            duration_sec=duration_sec,
            error=error,
            handoff=handoff,
        )

    def _build_module_session_context(
        self,
        session_key: str,
        *,
        recent_turn_limit: int,
        recent_turn_char_limit: int = 180,
        recent_task_brief_limit: int = 2,
        active_fact_limit: int = 4,
        open_loop_limit: int = 4,
    ) -> dict[str, Any]:
        session = self.sessions.get_or_create(session_key)
        state = self._load_session_state(session_key, session)
        history = session.get_history(max_messages=max(recent_turn_limit, 2))
        recent_turns = [
            {
                "role": str(msg.get("role", "?")),
                "content": self._clip_text(msg.get("content", ""), recent_turn_char_limit),
            }
            for msg in history[-max(1, recent_turn_limit):]
        ]
        snapshot = {
            "current_focus": self._clip_text(state.get("current_focus", ""), 180),
            "active_facts": state.get("active_facts", [])[:active_fact_limit],
            "open_loops": state.get("open_loops", [])[:open_loop_limit],
            "recent_task_briefs": state.get("recent_task_briefs", [])[:recent_task_brief_limit],
            "last_task_skill_proposal": state.get("last_task_skill_proposal", {}),
            "temp_skill_base": [
                {
                    "cache_id": item.get("cache_id", ""),
                    "skills": item.get("skills", [])[:3],
                    "artifacts": item.get("artifacts", [])[:2],
                    "graph_ref": item.get("graph_ref", {}),
                }
                for item in state.get("temp_skill_base", [])[:2]
                if isinstance(item, dict)
            ],
            "worker_briefs": [
                {
                    "worker_id": record.get("worker_id", ""),
                    "worker_key": record.get("worker_key", ""),
                    "skills": record.get("skills", [])[:3],
                    "recent_defects": record.get("recent_defects", [])[:1],
                    "codex_agent_ref": record.get("codex_agent_ref", ""),
                    "codex_agent_role": record.get("codex_agent_role", ""),
                }
                for record in state.get("worker_registry", [])[:3]
                if isinstance(record, dict)
            ],
            "unload_policy": state.get("unload_policy", {}),
        }
        return {
            "session_key": session_key,
            "snapshot": snapshot,
            "recent_turns": recent_turns,
        }

    def _build_evolution_context(
        self,
        session_key: str,
        *,
        worker: WorkerAgent | None = None,
        limit: int = 3,
    ) -> dict[str, Any]:
        bundle_capsules: list[dict[str, Any]] = []
        for raw in self._session_bundle_registry(session_key)[: max(1, limit)]:
            normalized = self._normalize_bundle_export(raw)
            if normalized is None:
                continue
            bundle_capsules.append(
                {
                    "skill_name": normalized.get("skill_name", ""),
                    "source_stage_id": normalized.get("source_stage_id", ""),
                    "scripts": [
                        Path(str(path)).name
                        for path in (normalized.get("script_paths") or [])[:2]
                        if str(path).strip()
                    ],
                    "expected_outputs": [
                        Path(str(path)).name
                        for path in (normalized.get("expected_outputs") or [])[:2]
                        if str(path).strip()
                    ],
                    "example_command_hint": self._clip_text(normalized.get("example_command_hint", ""), 160),
                }
            )
        installed = list((worker.inherited_skill_names if worker is not None else [])[:4])
        if not bundle_capsules and not installed:
            return {}
        return {
            "mode": "inherit_and_evolve",
            "installed_inherited_skills": installed,
            "available_bundle_skills": bundle_capsules,
            "policy": {
                "reuse_first": True,
                "publish_improvements": True,
            },
        }

    def _save_session_message(self, session_key: str, role: str, content: str) -> None:
        s = self.sessions.get_or_create(session_key)
        s.add_message(role=role, content=content)
        self.sessions.save(s)

    async def _update_memory(
        self,
        session_key: str,
        user_task: str,
        final_answer: str,
        task_id: str,
        success: bool,
    ) -> None:
        summary = (
            f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}] "
            f"task_id={task_id} success={success} task={user_task[:200]}"
        )
        self.memory.append_history(summary)

        existing = self.memory.read_long_term().strip()
        new_line = (
            f"- {datetime.now().strftime('%Y-%m-%d %H:%M')} | "
            f"{task_id} | success={success} | {final_answer[:180]}"
        )
        lines = [ln for ln in existing.splitlines() if ln.strip()] if existing else []
        lines.append(new_line)
        lines = lines[-60:]
        self.memory.write_long_term("\n".join(lines) + "\n")
        try:
            session = self.sessions.get_or_create(session_key)
            consolidated = await self.memory.consolidate(
                session,
                self.provider,
                self.model,
                archive_all=False,
                memory_window=max(8, self.session_history_window),
            )
            if consolidated:
                self.sessions.save(session)
        except Exception as exc:
            append_log(self.system_log, f"MEMORY_CONSOLIDATE_FAIL session={session_key} task={task_id} err={type(exc).__name__}:{exc}")

    async def _repair_session_compaction_json(
        self,
        raw_text: str,
        reasoning_text: str,
        result: TaskResult,
        task_stats: dict[str, int],
    ) -> dict[str, Any] | None:
        prompt = {
            "raw_output": raw_text,
            "reasoning_context": reasoning_text,
            "latest_task_result": {
                "task_id": result.task_id,
                "user_task": result.user_task,
                "success": result.success,
                "final_answer": result.final_answer,
                "routing_mode": result.routing_mode,
            },
            "required_schema": {
                "current_focus": "string",
                "active_facts": ["string"],
                "open_loops": ["string"],
                "task_brief": {
                    "task_id": "string",
                    "user_task": "string",
                    "success": "boolean",
                    "summary": "string",
                    "artifacts": ["string"],
                    "follow_up_hints": ["string"],
                },
                "keep_last_messages": "integer 4-8",
            },
            "rules": ["Return strict JSON only", "Drop speculative claims", "Keep facts concise"],
        }
        messages = [
            {"role": "system", "content": "Repair the session compaction output into strict JSON."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ]
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=500,
                    temperature=0.0,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=self.planner_repair_timeout_sec,
            )
            repaired_content, repaired_reasoning = response_text_parts(resp)
            return parse_json_obj(repaired_content) or parse_json_obj(repaired_reasoning)
        except asyncio.TimeoutError:
            task_stats["session_compact_timeouts"] += 1
            return None
        except Exception:
            return None

    def _fallback_session_compaction(self, previous_state: dict[str, Any], result: TaskResult) -> dict[str, Any]:
        task_brief = self._task_brief_from_result(result)
        active_facts = []
        if result.plan.objective:
            active_facts.append(self._clip_text(f"Current objective: {result.plan.objective}", 180))
        if task_brief["summary"]:
            active_facts.append(self._clip_text(f"Latest outcome: {task_brief['summary']}", 180))
        for artifact in task_brief["artifacts"][:3]:
            active_facts.append(self._clip_text(f"Artifact: {artifact}", 180))
        if not active_facts:
            active_facts = previous_state.get("active_facts", [])[: self.session_active_fact_limit]
        open_loops = previous_state.get("open_loops", [])[: self.session_active_fact_limit]
        if not result.success:
            open_loops = [
                *[self._clip_text(f"Resolve failed task {result.task_id}: {out.error}", 180) for out in result.stage_outcomes if out.error][:2],
                *open_loops,
            ][: self.session_active_fact_limit]
        return {
            "current_focus": self._clip_text(result.user_task or previous_state.get("current_focus", ""), 220),
            "active_facts": active_facts[: self.session_active_fact_limit],
            "open_loops": open_loops[: self.session_active_fact_limit],
            "task_brief": task_brief,
            "keep_last_messages": self.session_recent_turns_keep,
        }

    def _merge_session_state(
        self,
        session_key: str,
        previous_state: dict[str, Any],
        compact_update: dict[str, Any],
        result: TaskResult,
    ) -> dict[str, Any]:
        fallback_brief = self._task_brief_from_result(result)
        task_brief = self._normalize_task_brief(compact_update.get("task_brief"), fallback_brief)
        existing_briefs = [
            brief for brief in previous_state.get("recent_task_briefs", [])
            if brief.get("task_id") != task_brief.get("task_id")
        ]
        keep_last = compact_update.get("keep_last_messages")
        if not isinstance(keep_last, int):
            keep_last = previous_state.get("unload_policy", {}).get("keep_last_messages", self.session_recent_turns_keep)
        keep_last = max(2, min(keep_last, max(self.session_history_window, self.session_recent_turns_keep)))
        last_task_skill_proposal = (
            task_skill_proposal_record(
                result.plan.task_skill_proposal,
                feedback_context=(getattr(result, "routing_decision", {}) or {}).get("feedback_context", {}),
            )
            if result.plan.task_skill_proposal is not None
            else previous_state.get("last_task_skill_proposal", {})
        )
        routing_decision = getattr(result, "routing_decision", {}) or {}
        last_followup_context = routing_decision.get("feedback_context", {})
        if not isinstance(last_followup_context, dict) or not last_followup_context:
            last_followup_context = previous_state.get("last_followup_context", {})
        temp_entry = self._build_temp_skill_entry(result)
        bundle_exports = self._collect_result_bundle_exports(result)
        existing_bundle_registry = [
            item
            for item in previous_state.get("bundle_registry", [])
            if isinstance(item, dict)
            and str(item.get("export_id", "")).strip()
            not in {str(bundle.get("export_id", "")).strip() for bundle in bundle_exports}
        ]
        existing_temp = [
            item for item in previous_state.get("temp_skill_base", [])
            if isinstance(item, dict)
            and str(item.get("cache_id", "")).strip() != str((temp_entry or {}).get("cache_id", "")).strip()
        ]
        temp_skill_base = [temp_entry, *existing_temp][:6] if temp_entry is not None else existing_temp[:6]
        return {
            "schema_version": "session.context.v4",
            "session_key": session_key,
            "updated_at": now_iso(),
            "current_focus": self._clip_text(compact_update.get("current_focus") or result.user_task, 240),
            "active_facts": self._normalize_string_list(
                compact_update.get("active_facts") or previous_state.get("active_facts"),
                self.session_active_fact_limit,
            ),
            "open_loops": self._normalize_string_list(
                compact_update.get("open_loops") or previous_state.get("open_loops"),
                self.session_active_fact_limit,
            ),
            "recent_task_briefs": [task_brief, *existing_briefs][: self.session_task_brief_limit],
            "worker_registry": previous_state.get("worker_registry", [])[:12],
            "bundle_registry": [*bundle_exports, *existing_bundle_registry][:12],
            "temp_skill_base": temp_skill_base,
            "last_task_skill_proposal": last_task_skill_proposal if isinstance(last_task_skill_proposal, dict) else {},
            "last_followup_context": last_followup_context if isinstance(last_followup_context, dict) else {},
            "codex_context": previous_state.get("codex_context", self._default_session_state(session_key).get("codex_context", {})),
            "unload_policy": {
                "keep_last_messages": keep_last,
            },
            "unload_stats": {
                "trim_events": int(previous_state.get("unload_stats", {}).get("trim_events", 0) or 0),
                "archived_message_count": int(previous_state.get("unload_stats", {}).get("archived_message_count", 0) or 0),
            },
        }

    def _trim_session_messages(self, session: Any, keep_last_messages: int) -> dict[str, int]:
        before = len(session.messages)
        keep = max(2, min(keep_last_messages, max(self.session_history_window, self.session_recent_turns_keep)))
        if before <= keep:
            return {"before": before, "after": before, "archived": 0}
        trimmed = session.messages[-keep:]
        if trimmed and trimmed[0].get("role") != "user":
            for idx, msg in enumerate(trimmed):
                if msg.get("role") == "user":
                    trimmed = trimmed[idx:]
                    break
        session.messages = trimmed
        session.last_consolidated = 0
        session.updated_at = datetime.now()
        after = len(session.messages)
        return {"before": before, "after": after, "archived": max(before - after, 0)}

    async def _compact_session_context(
        self,
        session_key: str,
        result: TaskResult,
        task_stats: dict[str, int],
    ) -> dict[str, Any]:
        session = self.sessions.get_or_create(session_key)
        previous_state = self._load_session_state(session_key, session)
        payload = {
            "session_context": self._build_session_context_payload(session_key),
            "latest_task_result": {
                "task_id": result.task_id,
                "objective": result.objective,
                "user_task": result.user_task,
                "success": result.success,
                "final_answer": result.final_answer,
                "routing_mode": result.routing_mode,
                "plan": {
                    "planner_notes": result.plan.planner_notes,
                    "task_skill_proposal": task_skill_proposal_record(result.plan.task_skill_proposal) if result.plan.task_skill_proposal else {},
                    "stages": [asdict(stage) for stage in result.plan.stages],
                },
                "stage_outcomes": [asdict(outcome) for outcome in result.stage_outcomes],
            },
            "required_output_schema": {
                "current_focus": "string",
                "active_facts": ["string"],
                "open_loops": ["string"],
                "task_brief": {
                    "task_id": "string",
                    "user_task": "string",
                    "success": "boolean",
                    "summary": "string",
                    "artifacts": ["string"],
                    "follow_up_hints": ["string"],
                },
                "keep_last_messages": "integer 4-8",
            },
            "rules": [
                "Keep only durable context needed for future turns",
                "Compress completed work into one task_brief",
                "Drop stale or duplicated facts",
                "Only keep open loops that are still actionable",
                "keep_last_messages should usually stay between 4 and 8",
            ],
        }
        messages = [
            {
                "role": "system",
                "content": self.prompts.render("session_compact_system.md"),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        parsed: dict[str, Any] | None = None
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.session_compact_max_tokens,
                    temperature=self.session_compact_temperature,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=self.planner_repair_timeout_sec,
            )
            usage, usage_source = response_usage(resp, messages=messages)
            self._record_actor_metric(
                "session_compactor",
                actor_type="orchestrator_session_compactor",
                usage=usage,
                usage_source=usage_source,
                summary=f"session={session_key}",
            )
            raw, reasoning_text = response_text_parts(resp)
            append_log(self.system_log, f"SESSION_COMPACT_RAW session={session_key} task={result.task_id} raw={raw[:800]}")
            parsed = parse_json_obj(raw)
            if not parsed and reasoning_text:
                parsed = parse_json_obj(reasoning_text)
            if not parsed:
                task_stats["session_compact_parse_failures"] += 1
                task_stats["session_compact_repairs"] += 1
                parsed = await self._repair_session_compaction_json(raw, reasoning_text, result, task_stats)
                if parsed:
                    task_stats["session_compact_repair_success"] += 1
        except asyncio.TimeoutError:
            task_stats["session_compact_timeouts"] += 1
        except Exception as e:
            append_log(self.system_log, f"SESSION_COMPACT_FAIL session={session_key} task={result.task_id} err={e}")

        compact_update = parsed if parsed else self._fallback_session_compaction(previous_state, result)
        next_state = self._merge_session_state(session_key, previous_state, compact_update, result)
        trim_stats = self._trim_session_messages(
            session,
            int(next_state.get("unload_policy", {}).get("keep_last_messages", self.session_recent_turns_keep)),
        )
        if trim_stats["archived"] > 0:
            task_stats["session_trim_events"] += 1
        next_state["unload_stats"] = {
            "trim_events": int(previous_state.get("unload_stats", {}).get("trim_events", 0) or 0) + (1 if trim_stats["archived"] > 0 else 0),
            "archived_message_count": int(previous_state.get("unload_stats", {}).get("archived_message_count", 0) or 0) + trim_stats["archived"],
        }
        session.metadata["orchestrator_session_state"] = next_state
        self.sessions.save(session)
        state_path = self._session_state_path(session_key)
        state_path.write_text(json.dumps(next_state, ensure_ascii=False, indent=2), encoding="utf-8")
        append_log(
            self.system_log,
            f"SESSION_COMPACT session={session_key} task={result.task_id} keep={next_state['unload_policy']['keep_last_messages']} "
            f"archived={trim_stats['archived']} active_facts={len(next_state['active_facts'])} briefs={len(next_state['recent_task_briefs'])}",
        )
        return next_state

    def _make_task_id(self) -> str:
        self.task_counter += 1
        return f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.task_counter:03d}_{uuid.uuid4().hex[:6]}"

    def _new_task_stats(self) -> dict[str, int]:
        return {
            "planner_parse_failures": 0,
            "planner_repair_attempts": 0,
            "planner_repair_success": 0,
            "planner_reasoning_json_fallbacks": 0,
            "planner_llm_timeouts": 0,
            "worker_parse_failures": 0,
            "worker_repair_attempts": 0,
            "worker_repair_success": 0,
            "worker_reasoning_json_fallbacks": 0,
            "worker_llm_timeouts": 0,
            "worker_command_extract_fallbacks": 0,
            "worker_raw_text_fallbacks": 0,
            "synth_llm_timeouts": 0,
            "session_compact_parse_failures": 0,
            "session_compact_repairs": 0,
            "session_compact_repair_success": 0,
            "session_compact_timeouts": 0,
            "session_trim_events": 0,
            "task_skill_parse_failures": 0,
            "task_skill_repair_attempts": 0,
            "task_skill_repair_success": 0,
            "task_skill_timeouts": 0,
            "simple_route_hits": 0,
            "pipeline_route_hits": 0,
            "exploratory_loop_hits": 0,
            "specialized_route_hits": 0,
            "followup_execution_repairs": 0,
            "followup_planning_restarts": 0,
            "loop_rewrite_parse_failures": 0,
            "loop_rewrite_attempts": 0,
            "loop_rewrite_success": 0,
            "loop_rewrite_timeouts": 0,
        }

    def _is_simple_task(self, user_task: str) -> tuple[bool, str]:
        text = user_task.strip()
        if not text:
            return True, "empty_input"
        if len(text) > self.simple_task_char_limit:
            return False, "too_long"
        low = text.lower()
        if any(k.lower() in low for k in self.simple_task_keywords):
            return False, "complex_keyword_hit"
        if text.count("\n") > 1:
            return False, "multi_line_complexity"
        if sum(text.count(sep) for sep in ["然后", "并且", "以及", " and ", ";"]) >= 2:
            return False, "multi_step_connectors"
        return True, "short_single_intent"

    def _simple_plan(
        self,
        user_task: str,
        reason: str,
        *,
        task_skill_proposal: TaskSkillProposal | None = None,
    ) -> TaskPlan:
        artifact_targets = [
            normalize_expected_output_path(
                path,
                workspace=self._task_output_workspace(
                    user_task,
                    referenced_paths=infer_expected_outputs(user_task),
                ),
            )
            for path in infer_expected_outputs(user_task)
            if str(path).strip()
        ]
        required_skills: list[str] = []
        skill_group_id = ""
        if task_skill_proposal is not None:
            if task_skill_proposal.skill_groups:
                primary_group = task_skill_proposal.skill_groups[0]
                skill_group_id = primary_group.group_id
                cap = max(1, int(task_skill_proposal.stage_skill_cap or 1))
                required_skills = list(primary_group.skills[:cap])
            elif task_skill_proposal.allowed_skills:
                cap = max(1, int(task_skill_proposal.stage_skill_cap or 1))
                required_skills = list(task_skill_proposal.allowed_skills[:cap])
        primary_output = artifact_targets[0] if artifact_targets else ""
        execute_stage_id = "produce_artifact" if artifact_targets else "execute_task"
        validator_criteria = [
            "Act as an independent validator. Re-check the final artifact yourself instead of trusting producer summaries.",
            "Fail the stage if constraints remain unmet, placeholders remain, or structural requirements are missing.",
        ]
        if primary_output:
            validator_criteria.append(f"{primary_output} exists and satisfies the task requirements")
        return TaskPlan(
            objective=user_task,
            planner_notes=f"archetype=simple_task; standardized_flow:{reason}",
            task_skill_proposal=task_skill_proposal,
            stages=[
                PlanStage(
                    stage_id="prepare_inputs",
                    title="Prepare Inputs And Constraints",
                    description="Inspect the real task inputs and enumerate the concrete structural constraints that the final artifact must satisfy before production starts.",
                    required_skills=required_skills,
                    depends_on=[],
                    success_criteria=[
                        "Critical inputs are confirmed to exist or are explicitly reported missing",
                        "The structural constraints implied by the task and loaded skills are identified",
                    ],
                    skill_query="inspect task inputs and structural constraints before execution",
                    artifact_targets=[],
                    skill_group_id=skill_group_id,
                ),
                PlanStage(
                    stage_id=execute_stage_id,
                    title="Produce Required Output",
                    description=user_task,
                    required_skills=required_skills,
                    depends_on=["prepare_inputs"],
                    success_criteria=[
                        "The primary task output is produced",
                        "The output reflects all concrete task constraints, not just file existence",
                    ],
                    skill_query="execute the task and produce the required artifact with all structural constraints preserved",
                    artifact_targets=artifact_targets,
                    skill_group_id=skill_group_id,
                ),
                PlanStage(
                    stage_id="validate_outputs",
                    title="Validate Outputs Independently",
                    description="Act as an independent validator for the produced output. Verify the artifact against the original task requirements and the loaded skill constraints. Do not trust upstream summaries without re-checking the artifact directly.",
                    required_skills=required_skills,
                    depends_on=[execute_stage_id],
                    success_criteria=validator_criteria,
                    skill_query="independent artifact validation against original task requirements",
                    artifact_targets=artifact_targets,
                    skill_group_id=skill_group_id,
                ),
            ],
        )

    def _default_planning_policy(self, task_type: str, user_task: str = "") -> dict[str, Any]:
        explicit_outputs = infer_expected_outputs(user_task)
        if task_type == "simple_task":
            return {
                "planner_scope": "fixed_dag",
                "stage_count_hint": 3,
                "validation_mode": "standard" if explicit_outputs else "minimal",
            }
        if task_type == "exploratory_loop":
            return {
                "planner_scope": "current_round_only",
                "stage_count_hint": 3,
                "validation_mode": "standard",
            }
        return {
            "planner_scope": "fixed_dag",
            "stage_count_hint": 5 if explicit_outputs else 4,
            "validation_mode": "strict" if explicit_outputs else "standard",
        }

    def _fallback_task_archetype(self, user_task: str) -> TaskArchetypeDecision:
        low = user_task.lower()
        uncertainty_markers = [
            "不确定", "未知", "模糊", "缺失", "不清楚", "先看看实际", "看看实际",
            "uncertain", "unknown", "unclear", "missing information", "open-ended",
            "depending on what you find", "based on what you find",
        ]
        discovery_markers = ["探索", "explore", "research", "investigate", "inspect", "先看", "先看看", "scan"]
        adaptive_markers = ["再决定", "再判断", "根据你发现", "重写任务", "收窄", "next task", "then decide"]
        if any(marker in low for marker in uncertainty_markers) or (
            any(marker in low for marker in discovery_markers)
            and any(marker in low for marker in adaptive_markers)
        ):
            policy = self._default_planning_policy("exploratory_loop", user_task)
            return TaskArchetypeDecision(
                task_type="exploratory_loop",
                routing_mode="planner_loop",
                confidence="low",
                rationale="heuristic_material_uncertainty",
                orchestration_pattern="multi-round explore -> rewrite next task -> execute -> validate",
                planner_scope=policy["planner_scope"],
                stage_count_hint=policy["stage_count_hint"],
                validation_mode=policy["validation_mode"],
                source="heuristic",
            )
        root_paths = extract_root_paths(user_task)
        expected_outputs = infer_expected_outputs(user_task)
        workflow_markers = [
            "写入", "保存到", "生成", "整理成", "汇总", "输出到", "构建", "assemble",
            "write", "save", "generate", "build", "report", "markdown", "matrix", "validate",
        ]
        connector_count = sum(user_task.count(sep) for sep in ["然后", "再", "并", "以及", " and ", ","])
        if expected_outputs and (len(root_paths) >= 2 or any(marker in low for marker in workflow_markers) or connector_count >= 2):
            policy = self._default_planning_policy("pipeline_workflow", user_task)
            return TaskArchetypeDecision(
                task_type="pipeline_workflow",
                routing_mode="planner_dag",
                confidence="low",
                rationale="heuristic_explicit_artifact_workflow",
                orchestration_pattern="single orchestration pass with fixed DAG and explicit artifact validation",
                planner_scope=policy["planner_scope"],
                stage_count_hint=policy["stage_count_hint"],
                validation_mode=policy["validation_mode"],
                source="heuristic",
            )
        simple, reason = self._is_simple_task(user_task)
        if simple:
            policy = self._default_planning_policy("simple_task", user_task)
            return TaskArchetypeDecision(
                task_type="simple_task",
                routing_mode="planner_dag",
                confidence="low",
                rationale=f"heuristic_simple:{reason}",
                orchestration_pattern="standardized DAG with prepare -> produce -> validate",
                planner_scope=policy["planner_scope"],
                stage_count_hint=policy["stage_count_hint"],
                validation_mode=policy["validation_mode"],
                source="heuristic",
            )
        policy = self._default_planning_policy("pipeline_workflow", user_task)
        return TaskArchetypeDecision(
            task_type="pipeline_workflow",
            routing_mode="planner_dag",
            confidence="low",
            rationale="heuristic_default_pipeline",
            orchestration_pattern="single orchestration pass with fixed DAG and explicit artifact validation",
            planner_scope=policy["planner_scope"],
            stage_count_hint=policy["stage_count_hint"],
            validation_mode=policy["validation_mode"],
            source="heuristic",
        )

    async def _classify_task_archetype(
        self,
        session_key: str,
        user_task: str,
        task_stats: dict[str, int],
    ) -> TaskArchetypeDecision:
        task_contract = build_task_contract(user_task)
        route_hint = route_hint_from_contract(task_contract, user_task)
        if route_hint.get("task_type") and route_hint.get("confidence") == "high":
            task_type = str(route_hint.get("task_type", "")).strip()
            decision = TaskArchetypeDecision(
                task_type=task_type,
                routing_mode=str(route_hint.get("routing_mode", "planner_dag")).strip() or "planner_dag",
                confidence=str(route_hint.get("confidence", "high")).strip() or "high",
                rationale=str(route_hint.get("rationale", "deterministic task contract hint")).strip() or "deterministic task contract hint",
                orchestration_pattern="code_first_route_hint",
                planner_scope=self._default_planning_policy(task_type, user_task).get("planner_scope", "fixed_dag"),
                stage_count_hint=int(self._default_planning_policy(task_type, user_task).get("stage_count_hint", 3) or 3),
                validation_mode=str(self._default_planning_policy(task_type, user_task).get("validation_mode", "standard")),
                source="code",
            )
            append_log(
                self.system_log,
                " ".join(
                    [
                        f"ORCHESTRATOR_DECISION session={session_key}",
                        f"task_type={decision.task_type}",
                        f"routing_mode={decision.routing_mode}",
                        f"source={decision.source}",
                        f"rationale={decision.rationale}",
                    ]
                ),
            )
            return decision
        decision = self._fallback_task_archetype(user_task)
        append_log(
            self.system_log,
            " ".join(
                [
                    f"ORCHESTRATOR_DECISION session={session_key}",
                    f"task_type={decision.task_type}",
                    f"routing_mode={decision.routing_mode}",
                    f"source={decision.source}",
                    f"rationale={decision.rationale}",
                ]
            ),
        )
        return decision

    def _seed_task_skill_candidates(self, user_task: str) -> tuple[list[str], dict[str, Any]]:
        runtime_hints = self._discover_task_runtime_hints()
        required_hint_skills = self._canonicalize_skill_names(list(runtime_hints.get("required_skills") or []))
        raw_task_local_available = [
            normalize_skill_name(name)
            for name in self.skill_catalog.list_names_by_scope("task")
            if normalize_skill_name(name)
        ]
        task_local_available = (
            [skill for skill in raw_task_local_available if skill in required_hint_skills]
            if required_hint_skills
            else raw_task_local_available
        )
        if required_hint_skills:
            candidate_names: list[str] = []
            for name in [*required_hint_skills, *task_local_available]:
                normalized = normalize_skill_name(name)
                resolved = self.skill_catalog.resolve(normalized)
                normalized = resolved[0] if resolved else normalized
                if normalized and normalized not in candidate_names:
                    candidate_names.append(normalized)
            diagnostics = {
                "primary_strategy": "task_runtime_required_skills",
                "fallback_used": False,
                "task2vec_top3": [],
                "inbase_matches": [],
                "task_local_hits": task_local_available[:6],
                "task_local_available": task_local_available[:8],
                "required_skill_hints": required_hint_skills[:8],
                "heuristic_expansions": [],
                "task2vec_strategy": "skipped_for_required_skills",
                "vector_available": False,
                "task_runtime_hints": {
                    "difficulty": runtime_hints.get("difficulty", ""),
                    "category": runtime_hints.get("category", ""),
                    "tags": list((runtime_hints.get("tags") or [])[:6]),
                },
            }
            return candidate_names[: self.task_skill_candidate_limit], diagnostics
        query_text = " ".join(user_task.split())[:600]
        task2vec_matches, task2vec_diagnostics = self.skill_catalog.task2vec_match(
            user_task,
            query_text=query_text,
            limit=min(3, self.task_skill_candidate_limit),
        )
        lexical_matches: list[str] = []
        if not task2vec_matches:
            lexical_matches = self.skill_catalog.find_skills_inbase(
                user_task,
                query_text=query_text,
                limit=min(6, self.task_skill_candidate_limit),
            )
        low = user_task.lower()
        task_tokens = self.skill_catalog._tokenize(user_task)
        task_local_matches: list[str] = []
        for name in task_local_available:
            card = self.skill_catalog.describe_skill(name)
            card_tokens = self.skill_catalog._tokenize(
                " ".join(
                    [
                        name.replace("_", " "),
                        str(card.get("description", "")),
                        " ".join(card.get("aliases", [])),
                    ]
                )
            )
            if task_tokens & card_tokens:
                task_local_matches.append(name)
        heuristic_expansions: list[str] = []
        if any(marker in low for marker in ["travel itinerary", "itinerary", "accommodation", "restaurant", "attraction", "driving", "pet-friendly", "cities in "]):
            heuristic_expansions.extend(
                [
                    "search_cities",
                    "search_accommodations",
                    "search_restaurants",
                    "search_attractions",
                    "search_driving_distance",
                ]
            )
        if any(marker in low for marker in ["react", "next.js", "nextjs", "layout shift", "visual instability", "cls", "browser", "slow", "performance"]):
            heuristic_expansions.extend(
                [
                    "browser_testing",
                    "react_best_practices",
                    "web_interface_guidelines",
                ]
            )
        if required_hint_skills:
            ordered_candidates = [
                *required_hint_skills,
                *task_local_available,
                *task_local_matches,
                *heuristic_expansions,
            ]
        else:
            ordered_candidates = [
                *task_local_available,
                *task_local_matches,
                *heuristic_expansions,
                *task2vec_matches,
                *lexical_matches,
            ]
        candidate_names: list[str] = []
        for name in ordered_candidates:
            normalized = normalize_skill_name(name)
            resolved = self.skill_catalog.resolve(normalized)
            normalized = resolved[0] if resolved else normalized
            if normalized and normalized not in candidate_names:
                candidate_names.append(normalized)
        diagnostics = {
            "primary_strategy": "task2vec",
            "fallback_used": not bool(task2vec_matches),
            "task2vec_top3": task2vec_matches[:3],
            "inbase_matches": lexical_matches[:6],
            "task_local_hits": task_local_matches[:6],
            "task_local_available": task_local_available[:8],
            "required_skill_hints": required_hint_skills[:8],
            "heuristic_expansions": heuristic_expansions[:6],
            "task2vec_strategy": task2vec_diagnostics.get("task2vec_strategy", "disabled"),
            "vector_available": task2vec_diagnostics.get("vector_available", False),
            "task_runtime_hints": {
                "difficulty": runtime_hints.get("difficulty", ""),
                "category": runtime_hints.get("category", ""),
                "tags": list((runtime_hints.get("tags") or [])[:6]),
            },
        }
        return candidate_names[: self.task_skill_candidate_limit], diagnostics

    def _fallback_task_skill_proposal(
        self,
        user_task: str,
        candidate_names: list[str],
        diagnostics: dict[str, Any],
    ) -> TaskSkillProposal:
        low = user_task.lower()
        preferred: list[str] = []
        if any(marker in low for marker in ["travel itinerary", "itinerary", "accommodation", "restaurant", "attraction", "driving", "pet-friendly", "cities in "]):
            preferred.extend(
                [
                    "search_cities",
                    "search_accommodations",
                    "search_restaurants",
                    "search_attractions",
                    "search_driving_distance",
                ]
            )
        if any(marker in low for marker in ["react", "next.js", "nextjs", "layout shift", "visual instability", "cls", "browser", "slow", "performance"]):
            preferred.extend(
                [
                    "browser_testing",
                    "react_best_practices",
                    "web_interface_guidelines",
                ]
            )
        required_hint_skills = self._canonicalize_skill_names(list(diagnostics.get("required_skill_hints") or []))
        task_local_available = [
            normalize_skill_name(skill)
            for skill in (diagnostics.get("task_local_available") or [])
            if normalize_skill_name(skill)
        ]
        preferred = [skill for skill in preferred if skill in candidate_names]
        if required_hint_skills:
            allowed = [skill for skill in required_hint_skills if skill in candidate_names or skill in task_local_available]
        elif task_local_available and len(task_local_available) <= 8:
            allowed = list(dict.fromkeys(task_local_available))[: self.task_skill_proposal_limit]
        elif preferred:
            allowed = list(dict.fromkeys(preferred))[: self.task_skill_proposal_limit]
        else:
            allowed = candidate_names[: min(self.task_skill_proposal_limit, 4)]
        groups = [
            SkillGroupProposal(
                group_id=f"group_{idx}",
                title=name.replace("_", " "),
                skills=[name],
                rationale="fallback_single_skill_group",
            )
            for idx, name in enumerate(allowed, start=1)
        ]
        rationale = "fallback_task_skill_proposal"
        if required_hint_skills:
            rationale = "fallback_required_skill_hints"
        elif task_local_available:
            rationale = "fallback_task_local_scope"
        if not allowed:
            rationale = "fallback_no_candidate_skills"
        return TaskSkillProposal(
            allowed_skills=allowed,
            skill_groups=groups,
            stage_skill_cap=self.task_skill_stage_cap,
            rationale=rationale,
            source="fallback",
            diagnostics=diagnostics,
        )

    def _direct_task_required_skill_proposal(self, diagnostics: dict[str, Any]) -> TaskSkillProposal | None:
        required_hint_skills = self._canonicalize_skill_names(list(diagnostics.get("required_skill_hints") or []))
        if not required_hint_skills:
            return None
        groups = [
            SkillGroupProposal(
                group_id=f"group_{idx}",
                title=name.replace("_", " "),
                skills=[name],
                rationale="task_runtime_required_skill",
            )
            for idx, name in enumerate(required_hint_skills, start=1)
        ]
        return TaskSkillProposal(
            allowed_skills=required_hint_skills[: self.task_skill_proposal_limit],
            skill_groups=groups,
            stage_skill_cap=self.task_skill_stage_cap,
            rationale="task_runtime_required_skills",
            source="task_runtime_required_skills",
            diagnostics=diagnostics,
        )

    def _discover_task_runtime_hints(self) -> dict[str, Any]:
        candidates: list[Path] = []
        seen: set[Path] = set()

        def _push(path: Path) -> None:
            normalized = path.resolve(strict=False)
            if normalized in seen:
                return
            seen.add(normalized)
            candidates.append(path)

        for root in self.task_skill_roots:
            root_path = Path(root)
            _push(root_path.parent / "task_manifest.json")
        if self.enable_task_environment_discovery and any(Path(root) == Path("/app/environment/skills") for root in self.task_skill_roots):
            _push(Path("/app/environment/task_manifest.json"))
        _push(Path("/root/task_manifest.json"))
        for path in candidates:
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            return {
                "task_id": str(data.get("task_id", "")).strip(),
                "difficulty": str(data.get("difficulty", "")).strip(),
                "category": str(data.get("category", "")).strip(),
                "tags": [str(item).strip() for item in (data.get("tags") or []) if str(item).strip()],
                "required_skills": [str(item).strip() for item in (data.get("required_skills") or []) if str(item).strip()],
                "distractor_skills": [str(item).strip() for item in (data.get("distractor_skills") or []) if str(item).strip()],
            }
        return {
            "task_id": "",
            "difficulty": "",
            "category": "",
            "tags": [],
            "required_skills": [],
            "distractor_skills": [],
        }

    def _canonicalize_skill_names(self, skills: list[Any]) -> list[str]:
        canonical: list[str] = []
        for raw in skills or []:
            normalized = normalize_skill_name(str(raw))
            if not normalized:
                continue
            resolved = self.skill_catalog.resolve(normalized)
            value = resolved[0] if resolved else normalized
            if value not in canonical:
                canonical.append(value)
        return canonical

    def _normalize_task_skill_proposal(
        self,
        parsed: dict[str, Any] | None,
        *,
        candidate_names: list[str],
        diagnostics: dict[str, Any],
    ) -> TaskSkillProposal:
        candidate_set = {normalize_skill_name(name) for name in candidate_names if normalize_skill_name(name)}

        def _normalize_candidates(values: Any) -> list[str]:
            result: list[str] = []
            if not isinstance(values, list):
                return result
            for raw in values:
                normalized = normalize_skill_name(str(raw))
                if not normalized:
                    continue
                resolved = self.skill_catalog.resolve(normalized)
                canonical = resolved[0] if resolved else normalized
                if candidate_set and canonical not in candidate_set:
                    continue
                if canonical not in result:
                    result.append(canonical)
            return result

        if not parsed:
            return self._fallback_task_skill_proposal("", candidate_names, diagnostics)

        allowed_skills = _normalize_candidates(parsed.get("allowed_skills", []))
        if not allowed_skills:
            return self._fallback_task_skill_proposal("", candidate_names, diagnostics)
        required_hint_skills = self._canonicalize_skill_names(list(diagnostics.get("required_skill_hints") or []))
        for skill in required_hint_skills:
            if skill in candidate_set and skill not in allowed_skills:
                allowed_skills.append(skill)

        group_list: list[SkillGroupProposal] = []
        seen_groups: set[str] = set()
        skill_to_group: dict[str, str] = {}
        raw_groups = parsed.get("skill_groups", [])
        if isinstance(raw_groups, list):
            for idx, item in enumerate(raw_groups, start=1):
                if not isinstance(item, dict):
                    continue
                group_skills = [skill for skill in _normalize_candidates(item.get("skills", [])) if skill in allowed_skills]
                if not group_skills:
                    continue
                group_id = normalize_skill_name(str(item.get("group_id", "")).strip()) or f"group_{idx}"
                if group_id in seen_groups:
                    group_id = f"{group_id}_{idx}"
                seen_groups.add(group_id)
                unique_group_skills: list[str] = []
                for skill in group_skills:
                    if skill in skill_to_group:
                        continue
                    skill_to_group[skill] = group_id
                    unique_group_skills.append(skill)
                if not unique_group_skills:
                    continue
                group_list.append(
                    SkillGroupProposal(
                        group_id=group_id,
                        title=str(item.get("title", "")).strip() or group_id.replace("_", " "),
                        skills=unique_group_skills,
                        rationale=" ".join(str(item.get("rationale", "")).split())[:240],
                    )
                )

        for skill in allowed_skills:
            if skill in skill_to_group:
                continue
            group_id = f"group_{len(group_list) + 1}"
            group_list.append(
                SkillGroupProposal(
                    group_id=group_id,
                    title=skill.replace("_", " "),
                    skills=[skill],
                    rationale="auto_single_skill_group",
                )
            )
            skill_to_group[skill] = group_id

        try:
            parsed_cap = int(parsed.get("stage_skill_cap", self.task_skill_stage_cap) or self.task_skill_stage_cap)
        except Exception:
            parsed_cap = self.task_skill_stage_cap
        stage_skill_cap = max(1, min(parsed_cap, self.task_skill_stage_cap))

        return TaskSkillProposal(
            allowed_skills=allowed_skills[: self.task_skill_proposal_limit],
            skill_groups=group_list,
            stage_skill_cap=stage_skill_cap,
            rationale=" ".join(str(parsed.get("rationale", "")).split())[:240] or "task_skill_proposal",
            source="model",
            diagnostics=diagnostics,
        )

    def _build_task_skill_proposal_payload(
        self,
        session_key: str,
        user_task: str,
        *,
        task_archetype: str,
        candidate_names: list[str],
        diagnostics: dict[str, Any],
        feedback_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        candidate_cards = [self.skill_catalog.describe_skill(name) for name in candidate_names[:8]]
        task_contract = build_task_contract(user_task)
        session_state = self._load_session_state(session_key)
        previous_record = session_state.get("last_task_skill_proposal", {})
        payload = task_skill_proposal_request(
            session_context=self._build_module_session_context(
                session_key,
                recent_turn_limit=1,
                recent_task_brief_limit=1,
                active_fact_limit=3,
                open_loop_limit=2,
            ),
            user_task=user_task,
            task_contract=task_contract,
            task_archetype=self._archetype_reference(task_archetype),
            candidate_skills=candidate_cards,
            diagnostics=diagnostics,
            feedback_context=feedback_context,
            previous_record=previous_record if isinstance(previous_record, dict) else {},
            max_stage_skill_cap=self.task_skill_stage_cap,
            task_skill_proposal_limit=self.task_skill_proposal_limit,
        )
        payload["rules"] = [
            "Return strict JSON only",
            "Choose the minimum set of materially useful skills for the whole task",
            "Filter out skills that are generic, weakly related, or only vaguely adjacent",
            "Treat candidate_pool.selection_strategy.task2vec_top3 as the primary semantic shortlist",
            "Only use candidate_pool.selection_strategy.inbase_matches when task2vec_top3 is empty or clearly insufficient",
            "If task_context.task_runtime_hints.required_skills is present, preserve that required set unless a listed skill is clearly unavailable",
            "If task_context.feedback_context.mode is execution_repair, preserve candidate_pool.previous_scope unless the verifier feedback clearly proves a different domain is required",
            "A stage or subagent must draw stage-specific skills from one skill_group only",
            "Do not put functionally unrelated skills in the same skill_group",
            "Prefer one-skill groups unless two skills are tightly coupled in the same workflow",
            "Every allowed_skills entry must appear in exactly one skill_group",
            "Only use skill names from candidate_pool.candidate_skills",
            "Do not exceed selection_policy.max_stage_skill_cap",
        ]
        return payload

    def _build_task_skill_proposal_messages(
        self,
        session_key: str,
        user_task: str,
        *,
        task_archetype: str,
        candidate_names: list[str],
        diagnostics: dict[str, Any],
        feedback_context: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        payload = self._build_task_skill_proposal_payload(
            session_key,
            user_task,
            task_archetype=task_archetype,
            candidate_names=candidate_names,
            diagnostics=diagnostics,
            feedback_context=feedback_context,
        )
        system_prompt = self.prompts.render("task_skill_proposal_system.md")
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def _should_escalate_task_skill_gap_to_human(
        self,
        *,
        diagnostics: dict[str, Any],
        proposal: TaskSkillProposal,
        task_archetype: str,
        feedback_context: dict[str, Any] | None = None,
    ) -> bool:
        if isinstance(feedback_context, dict) and str(feedback_context.get("mode", "")).strip().lower() == "execution_repair":
            return False
        runtime_hints = diagnostics.get("task_runtime_hints") or {}
        difficulty = str(runtime_hints.get("difficulty", "")).strip().lower()
        required_hints = self._canonicalize_skill_names(list(diagnostics.get("required_skill_hints") or []))
        task_local_available = [
            normalize_skill_name(skill)
            for skill in (diagnostics.get("task_local_available") or [])
            if normalize_skill_name(skill)
        ]
        if required_hints:
            return False
        if task_archetype != "pipeline_workflow":
            return False
        if difficulty != "hard":
            return False
        if len(task_local_available) > 1:
            return False
        if len(proposal.allowed_skills) > 1:
            return False
        return True

    def _raise_task_skill_gap_human_react(
        self,
        *,
        session_key: str,
        user_task: str,
        diagnostics: dict[str, Any],
        proposal: TaskSkillProposal,
    ) -> None:
        runtime_hints = diagnostics.get("task_runtime_hints") or {}
        details = {
            "reason": "task_skill_gap_hard_case",
            "placeholder_action": "skill_creator_review_placeholder",
            "skill_creator_placeholder": True,
            "difficulty": str(runtime_hints.get("difficulty", "")).strip(),
            "category": str(runtime_hints.get("category", "")).strip(),
            "allowed_skills": list(proposal.allowed_skills[:6]),
            "task_local_available": list((diagnostics.get("task_local_available") or [])[:6]),
            "required_skill_hints": list((diagnostics.get("required_skill_hints") or [])[:6]),
            "attempts": [
                {
                    "reason": "hard task lacks a mature multi-skill proposal; human review should decide whether to dispatch a new skill creator workflow",
                }
            ],
            "recommended_prompt": "No mature skill bundle is available for this hard task. Decide whether to dispatch skill_creator for a new domain skill package.",
            "session_key": session_key,
            "user_task_excerpt": self._clip_text(user_task, 260),
        }
        raise PlannerHumanReactRequired(
            "Task skill coverage is insufficient for a hard task and needs human review before dispatch.",
            details=details,
        )

    async def _repair_task_skill_proposal_json(
        self,
        raw_text: str,
        reasoning_text: str,
        candidate_names: list[str],
        task_stats: dict[str, int],
    ) -> dict[str, Any] | None:
        prompt = {
            "raw_output": raw_text,
            "reasoning_context": reasoning_text,
            "allowed_skill_names": candidate_names,
            "required_schema": {
                "rationale": "string",
                "allowed_skills": ["skill_name"],
                "skill_groups": [{"group_id": "string", "title": "string", "skills": ["skill_name"], "rationale": "string"}],
                "stage_skill_cap": "integer",
            },
            "rules": ["Return strict JSON only", "Use only allowed_skill_names", "Drop unsupported fields"],
        }
        messages = [
            {"role": "system", "content": "Repair the task skill proposal into strict JSON."},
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
                timeout=self.task_skill_repair_timeout_sec,
            )
            repaired_content, repaired_reasoning = response_text_parts(resp)
            return parse_json_obj(repaired_content) or parse_json_obj(repaired_reasoning)
        except asyncio.TimeoutError:
            task_stats["task_skill_timeouts"] += 1
            return None
        except Exception:
            return None

    async def _propose_task_skills(
        self,
        session_key: str,
        user_task: str,
        task_stats: dict[str, int],
        *,
        task_archetype: str,
        feedback_context: dict[str, Any] | None = None,
    ) -> TaskSkillProposal:
        candidate_names, diagnostics = self._seed_task_skill_candidates(user_task)
        prior_proposal = self._session_task_skill_proposal(session_key)
        if prior_proposal is not None:
            candidate_names = list(
                dict.fromkeys([*prior_proposal.allowed_skills, *candidate_names])
            )[: self.task_skill_candidate_limit]
            diagnostics = dict(diagnostics)
            diagnostics["previous_scope"] = compact_task_skill_proposal(prior_proposal)
        session_hints = self._session_skill_hints(session_key)
        if session_hints:
            candidate_names = list(dict.fromkeys([*session_hints, *candidate_names]))[: self.task_skill_candidate_limit]
            diagnostics = dict(diagnostics)
            diagnostics["session_skill_hints"] = session_hints
        if self.task_required_skills_only_when_present:
            direct_proposal = self._direct_task_required_skill_proposal(diagnostics)
            if direct_proposal is not None:
                direct_proposal.diagnostics = compact_selection_strategy(diagnostics)
                append_log(
                    self.system_log,
                    " ".join(
                        [
                            f"TASK_SKILL_PROPOSAL session={session_key}",
                            f"allowed={direct_proposal.allowed_skills}",
                            "source=task_runtime_required_skills",
                        ]
                    ),
                )
                return direct_proposal
        if not candidate_names:
            return self._fallback_task_skill_proposal(user_task, [], diagnostics)
        messages = self._build_task_skill_proposal_messages(
            session_key,
            user_task,
            task_archetype=task_archetype,
            candidate_names=candidate_names,
            diagnostics=diagnostics,
            feedback_context=feedback_context,
        )
        append_log(
            self.system_log,
            f"TASK_SKILL_PROMPT session={session_key} archetype={task_archetype} candidates={candidate_names} "
            f"chars={sum(len(msg.get('content', '')) for msg in messages)} timeout={self.task_skill_timeout_sec}",
        )
        parsed: dict[str, Any] | None = None
        raw = ""
        reasoning_text = ""
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.task_skill_max_tokens,
                    temperature=self.task_skill_temperature,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=self.task_skill_timeout_sec,
            )
            usage, usage_source = response_usage(resp, messages=messages)
            self._record_actor_metric(
                "task_skill_proposal",
                actor_type="orchestrator_task_skill",
                usage=usage,
                usage_source=usage_source,
                summary=f"candidate_count={len(candidate_names)}",
            )
            raw, reasoning_text = response_text_parts(resp)
            parsed = parse_json_obj(raw) or parse_json_obj(reasoning_text)
        except asyncio.TimeoutError:
            task_stats["task_skill_timeouts"] += 1
        except Exception as e:
            append_log(self.system_log, f"TASK_SKILL_FAIL err={e}")
        if not parsed:
            task_stats["task_skill_parse_failures"] += 1
            task_stats["task_skill_repair_attempts"] += 1
            parsed = await self._repair_task_skill_proposal_json(raw, reasoning_text, candidate_names, task_stats)
            if parsed:
                task_stats["task_skill_repair_success"] += 1
        proposal = self._normalize_task_skill_proposal(parsed, candidate_names=candidate_names, diagnostics=diagnostics)
        if self._should_escalate_task_skill_gap_to_human(
            diagnostics=diagnostics,
            proposal=proposal,
            task_archetype=task_archetype,
            feedback_context=feedback_context,
        ):
            self._raise_task_skill_gap_human_react(
                session_key=session_key,
                user_task=user_task,
                diagnostics=diagnostics,
                proposal=proposal,
            )
        append_log(
            self.system_log,
            " ".join(
                [
                    f"TASK_SKILL_PROPOSAL session={session_key}",
                    f"allowed={proposal.allowed_skills}",
                    f"groups={[{'group_id': g.group_id, 'skills': g.skills} for g in proposal.skill_groups]}",
                    f"stage_skill_cap={proposal.stage_skill_cap}",
                    f"source={proposal.source}",
                ]
            ),
        )
        proposal.diagnostics = compact_selection_strategy(diagnostics)
        return proposal

    def _build_dag_blueprint(
        self,
        user_task: str,
        *,
        task_archetype: str,
        planning_policy: dict[str, Any] | None = None,
        task_skill_proposal: TaskSkillProposal | None = None,
        feedback_context: dict[str, Any] | None = None,
    ) -> DagBlueprint:
        return build_dag_blueprint(
            task_contract=build_task_contract(user_task),
            task_archetype=task_archetype,
            planning_policy=planning_policy,
            task_skill_proposal=task_skill_proposal,
            feedback_context=feedback_context,
        )

    def _default_stage_description_from_blueprint(self, stage: Any) -> str:
        defaults = {
            "prepare": "Inspect the explicit inputs and constraints needed for the downstream artifact stage.",
            "group_prepare": "Extract or normalize the branch-specific inputs needed for this skill group.",
            "group_execute": "Execute the concrete branch work for this skill group and produce a reusable handoff.",
            "produce": "Create or update the requested output artifacts.",
            "assembly": "Merge upstream branch outputs into the requested final artifacts.",
            "analysis": "Inspect the concrete failure evidence and reduce the repair scope to actionable defects.",
            "repair": "Repair the existing outputs in the smallest scope that resolves the blamed defects.",
            "validation": "Verify the outputs are basically usable and satisfy the requested structure and key constraints.",
        }
        return defaults.get(getattr(stage, "stage_kind", ""), "Execute this stage and produce the required deliverables.")

    def _default_stage_criteria_from_blueprint(self, stage: Any) -> list[str]:
        criteria = [str(item).strip() for item in getattr(stage, "success_focus", []) if str(item).strip()]
        if criteria:
            return criteria[:4]
        if getattr(stage, "artifact_targets", []):
            return ["declared artifact targets are produced or updated as required"]
        if getattr(stage, "stage_kind", "") == "validation":
            return ["validation findings clearly separate usable output from blocking defects"]
        return ["stage goal is completed with a reusable handoff"]

    def _apply_dag_blueprint(
        self,
        stages: list[PlanStage],
        dag_blueprint: DagBlueprint | None,
    ) -> list[PlanStage]:
        if dag_blueprint is None or not dag_blueprint.stages:
            return stages
        blueprint_ids = {item.stage_id for item in dag_blueprint.stages}
        authoritative_strategies = {
            "repair_workflow",
            "parallel_group_pipeline",
            "serial_skill_chain_pipeline",
        }
        if stages and dag_blueprint.strategy not in authoritative_strategies and not any(stage.stage_id in blueprint_ids for stage in stages):
            return stages
        source_by_id = {stage.stage_id: stage for stage in stages}
        applied: list[PlanStage] = []
        for item in dag_blueprint.stages:
            source = source_by_id.get(item.stage_id)
            stage = PlanStage(
                stage_id=item.stage_id,
                title=(source.title if source else "") or item.title,
                description=(source.description if source else "") or self._default_stage_description_from_blueprint(item),
                skill_group_id=(source.skill_group_id if source else "") or item.preferred_skill_group_id,
                required_skills=(list(source.required_skills) if source and source.required_skills else list(getattr(item, "required_skills", []))),
                depends_on=list(item.depends_on),
                success_criteria=(list(source.success_criteria) if source and source.success_criteria else self._default_stage_criteria_from_blueprint(item)),
                skill_query=(source.skill_query if source else "") or " ".join(
                    part
                    for part in [
                        item.title,
                        item.stage_kind.replace("_", " "),
                        item.preferred_skill_group_id.replace("_", " "),
                    ]
                    if part
                )[:240],
                artifact_targets=list(item.artifact_targets),
            )
            applied.append(stage)
        return applied

    async def _repair_planner_json(self, raw_text: str, reasoning_text: str, task_stats: dict[str, int]) -> dict[str, Any] | None:
        prompt = {
            "raw_output": raw_text,
            "reasoning_context": reasoning_text,
            "required_schema": {
                "objective": "string",
                "planner_notes": "string",
                "stages": [
                    {
                        "stage_id": "string",
                        "title": "string",
                        "description": "string",
                        "required_skills": ["string"],
                        "skill_query": "string",
                        "artifact_targets": ["string"],
                        "depends_on": ["string"],
                        "success_criteria": ["string"],
                    }
                ],
            },
            "rules": ["Return strict JSON only", "If unknown fields, drop them"],
        }
        messages = [
            {"role": "system", "content": "Repair the planner output into strict JSON schema."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ]
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=650,
                    temperature=0.0,
                    reasoning_effort=self.planner_repair_reasoning_effort,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=self.planner_repair_timeout_sec,
            )
            repaired_content, repaired_reasoning = response_text_parts(resp)
            return parse_json_obj(repaired_content) or parse_json_obj(repaired_reasoning)
        except asyncio.TimeoutError:
            task_stats["planner_llm_timeouts"] += 1
            return None
        except Exception:
            return None

    def _archetype_reference(self, task_type: str) -> dict[str, Any]:
        if task_type == "simple_task":
            return {
                "task_type": "simple_task",
                "reference_pattern": "single worker, one direct stage, minimal commands, at most 0-2 meaningful skills",
                "planning_rules": [
                    "Prefer a single direct stage",
                    "Do not decompose unless correctness needs it",
                ],
            }
        if task_type == "exploratory_loop":
            return {
                "task_type": "exploratory_loop",
                "reference_pattern": "one short round that reduces uncertainty and produces a narrower next step",
                "planning_rules": [
                    "Plan only the current round, not the whole unknown project",
                    "Prefer 1-4 stages",
                    "End the round with validation or evidence that can support task rewriting",
                ],
            }
        return {
            "task_type": "pipeline_workflow",
            "reference_pattern": "single orchestration pass with fixed DAG: prepare inputs -> transform -> assemble -> validate",
            "planning_rules": [
                "Prefer 2-6 stages",
                "Make dependencies explicit and stable",
                "Include artifact validation when outputs are fragile",
            ],
        }

    @staticmethod
    def _is_validation_stage(stage: PlanStage) -> bool:
        text = " ".join([stage.stage_id, stage.title]).lower()
        markers = ("validate", "validation", "verify", "check", "lint", "assert", "schema", "校验", "验证", "检查")
        return any(marker in text for marker in markers)

    @staticmethod
    def _is_vague_progress_stage(stage: PlanStage) -> bool:
        if stage.artifact_targets:
            return False
        text = " ".join([stage.title, stage.description]).lower()
        vague_markers = (
            "search files",
            "inspect environment",
            "understand task",
            "gather more context",
            "analyze and continue",
            "prepare for next steps",
        )
        return any(marker in text for marker in vague_markers)

    @staticmethod
    def _repair_artifact_target(target: str, explicit_outputs: list[str]) -> str:
        return repair_expected_output_candidate(str(target or "").strip(), explicit_outputs)

    def _task_skill_group_maps(
        self,
        proposal: TaskSkillProposal | None,
    ) -> tuple[dict[str, SkillGroupProposal], dict[str, str]]:
        if proposal is None:
            return {}, {}
        groups = {
            group.group_id: group
            for group in proposal.skill_groups
            if group.group_id and group.skills
        }
        skill_to_group: dict[str, str] = {}
        for group_id, group in groups.items():
            for skill in group.skills:
                normalized = normalize_skill_name(skill)
                if normalized and normalized not in skill_to_group:
                    skill_to_group[normalized] = group_id
        return groups, skill_to_group

    def _score_skill_group_for_stage(self, stage: PlanStage, group: SkillGroupProposal) -> float:
        stage_text = " ".join(
            [
                stage.title,
                stage.description,
                stage.skill_query,
                " ".join(stage.success_criteria),
                " ".join(stage.artifact_targets),
            ]
        )
        stage_low = stage_text.lower()
        stage_tokens = self.skill_catalog._tokenize(stage_text)
        score = 0.0
        group_text_parts = [group.title, group.rationale]
        for skill in group.skills:
            card = self.skill_catalog.describe_skill(skill)
            group_text_parts.extend(
                [
                    skill.replace("_", " "),
                    str(card.get("description", "")),
                    " ".join(card.get("aliases", [])[:3]),
                ]
            )
            skill_text = skill.replace("_", " ")
            if skill_text and skill_text in stage_low:
                score += 4.0
        group_text = " ".join(part for part in group_text_parts if part).strip()
        group_tokens = self.skill_catalog._tokenize(group_text)
        overlap = len(stage_tokens & group_tokens)
        if overlap:
            score += overlap * 1.5
        return score

    def _select_stage_skill_group(
        self,
        stage: PlanStage,
        proposal: TaskSkillProposal | None,
        explicit_skills: list[str],
    ) -> str:
        groups, skill_to_group = self._task_skill_group_maps(proposal)
        if not groups:
            return ""
        requested_group = normalize_skill_name(stage.skill_group_id)
        if requested_group in groups:
            return requested_group
        group_votes: dict[str, int] = {}
        for skill in explicit_skills:
            group_id = skill_to_group.get(normalize_skill_name(skill))
            if group_id:
                group_votes[group_id] = group_votes.get(group_id, 0) + 1
        if group_votes:
            return sorted(group_votes.items(), key=lambda item: (-item[1], item[0]))[0][0]
        ranked = sorted(
            ((group_id, self._score_skill_group_for_stage(stage, group)) for group_id, group in groups.items()),
            key=lambda item: (-item[1], item[0]),
        )
        if ranked and ranked[0][1] >= 3.0:
            return ranked[0][0]
        return ""

    def _normalize_plan(
        self,
        *,
        user_task: str,
        objective: str,
        planner_notes: str,
        stages: list[PlanStage],
        task_archetype: str,
        planning_policy: dict[str, Any] | None = None,
        task_skill_proposal: TaskSkillProposal | None = None,
        dag_blueprint: DagBlueprint | None = None,
    ) -> TaskPlan:
        policy = planning_policy or self._default_planning_policy(task_archetype, user_task)
        task_contract = build_task_contract(user_task)
        stages = self._apply_dag_blueprint(stages, dag_blueprint)
        stage_limit = max(1, min(int(policy.get("stage_count_hint", 4) or 4), 6))
        validation_mode = str(policy.get("validation_mode", "standard") or "standard").lower()
        read_only_feedback = bool(task_contract.get("read_only_feedback"))
        explicit_outputs = (
            []
            if read_only_feedback
            else list(
                dict.fromkeys(
                    normalize_expected_output_path(
                        path,
                        workspace=self._task_output_workspace(
                            user_task,
                            referenced_paths=[
                                *(task_contract.get("explicit_outputs") or []),
                                *(task_contract.get("referenced_paths") or []),
                            ],
                        ),
                    )
                    for path in (task_contract.get("explicit_outputs", []) or [])[:6]
                    if str(path).strip()
                )
            )
        )
        proposal_allowed = {
            normalize_skill_name(skill)
            for skill in (task_skill_proposal.allowed_skills if task_skill_proposal else [])
            if normalize_skill_name(skill)
        }
        proposal_groups, _ = self._task_skill_group_maps(task_skill_proposal)
        stage_skill_cap = (
            max(1, int(task_skill_proposal.stage_skill_cap or 1))
            if task_skill_proposal is not None
            else (1 if not self.allow_multiple_skill_matches else self.skill_match_limit)
        )

        filtered: list[PlanStage] = []
        for stage in stages:
            if len(filtered) >= stage_limit:
                break
            stage.skill_group_id = normalize_skill_name(stage.skill_group_id)
            stage.required_skills = [normalize_skill_name(str(s)) for s in stage.required_skills if normalize_skill_name(str(s))]
            stage.skill_query = " ".join(stage.skill_query.split())[:240]
            if not stage.skill_query:
                stage.skill_query = " ".join(
                    part
                    for part in [
                        stage.title,
                        stage.description,
                        " ".join(stage.artifact_targets[:3]),
                    ]
                    if part
                )[:240]
            if task_skill_proposal is not None:
                stage.skill_group_id = self._select_stage_skill_group(stage, task_skill_proposal, stage.required_skills)
                if stage.skill_group_id and stage.skill_group_id in proposal_groups:
                    preferred_stage_skills = {
                        normalize_skill_name(skill)
                        for skill in proposal_groups[stage.skill_group_id].skills
                        if normalize_skill_name(skill)
                    }
                else:
                    preferred_stage_skills = proposal_allowed
                if preferred_stage_skills:
                    preferred_required = [skill for skill in stage.required_skills if skill in preferred_stage_skills]
                    stage.required_skills = (preferred_required or stage.required_skills)[:stage_skill_cap]
                else:
                    stage.required_skills = stage.required_skills[:stage_skill_cap]
                if stage.skill_group_id and stage.skill_group_id not in proposal_groups:
                    stage.skill_group_id = ""
            else:
                stage.required_skills = stage.required_skills[:stage_skill_cap]
            repaired_targets: list[str] = []
            inferred_targets = []
            if not read_only_feedback and not stage.artifact_targets:
                inferred_targets = infer_expected_outputs(stage.description) + infer_expected_outputs(" ".join(stage.success_criteria))
            for raw_target in [*stage.artifact_targets, *inferred_targets]:
                repaired = self._repair_artifact_target(raw_target, explicit_outputs)
                if repaired and repaired not in repaired_targets:
                    repaired_targets.append(repaired)
            stage.artifact_targets = [] if read_only_feedback else repaired_targets[:6]
            if self._is_vague_progress_stage(stage) and len(stages) > 1:
                continue
            filtered.append(stage)

        if not filtered:
            raise PlannerHumanReactRequired(
                "Planner could not produce any executable stages after normalization.",
                details={
                    "reason": "no_executable_stages_after_normalization",
                    "task_archetype": task_archetype,
                    "user_task_excerpt": self._clip_text(user_task, 240),
                },
            )

        if explicit_outputs and not any(
            any(target in explicit_outputs for target in stage.artifact_targets)
            for stage in filtered
        ):
            filtered[-1].artifact_targets = list(dict.fromkeys([*filtered[-1].artifact_targets, *explicit_outputs]))[:6]

        if task_archetype != "simple_task" and validation_mode != "none" and explicit_outputs:
            has_validation_stage = any(self._is_validation_stage(stage) for stage in filtered)
            if not has_validation_stage:
                if len(filtered) < stage_limit:
                    depends_on = [filtered[-1].stage_id] if filtered else []
                    filtered.append(
                        PlanStage(
                            stage_id="validate_outputs",
                            title="Validate Outputs",
                            description="Verify the generated outputs exist and satisfy the requested structure, format, and constraints.",
                            required_skills=[],
                            depends_on=depends_on,
                            success_criteria=[
                                "expected output files exist",
                                "generated outputs satisfy the requested format and constraints",
                            ],
                            skill_query="artifact validation output format constraint checking",
                            artifact_targets=explicit_outputs,
                        )
                    )
                else:
                    final_stage = filtered[-1]
                    final_stage.description = (
                        final_stage.description.rstrip(". ")
                        + " Then validate the generated outputs against the requested format and constraints."
                    )
                    for criterion in [
                        "expected output files exist",
                        "generated outputs satisfy the requested format and constraints",
                    ]:
                        if criterion not in final_stage.success_criteria:
                            final_stage.success_criteria.append(criterion)
                    final_stage.artifact_targets = list(dict.fromkeys([*final_stage.artifact_targets, *explicit_outputs]))[:6]

        valid_ids = {stage.stage_id for stage in filtered}
        for stage in filtered:
            stage.depends_on = [dep for dep in stage.depends_on if dep in valid_ids and dep != stage.stage_id]

        archetype_note = f"archetype={task_archetype}"
        scope_value = str(policy.get("planner_scope", "") or "").strip()
        scope_note = f"planner_scope={scope_value}" if scope_value else ""
        validation_note = f"validation_mode={validation_mode}"
        merged_notes = "; ".join(
            part for part in [archetype_note, scope_note, validation_note, planner_notes] if part
        )
        return TaskPlan(
            objective=objective,
            stages=filtered,
            planner_notes=merged_notes,
            task_skill_proposal=task_skill_proposal,
        )

    def _fallback_plan_for_archetype(
        self,
        user_task: str,
        task_archetype: str,
        task_skill_proposal: TaskSkillProposal | None = None,
    ) -> TaskPlan:
        if task_archetype == "simple_task":
            plan = self._simple_plan(user_task, "fallback_simple_plan")
            plan.task_skill_proposal = task_skill_proposal
            return plan

        output_paths = infer_expected_outputs(user_task)
        output_hint = ", ".join(output_paths[:2]) if output_paths else "required output"
        if task_archetype == "pipeline_workflow":
            return TaskPlan(
                objective=user_task,
                planner_notes="archetype=pipeline_workflow; fallback_plan",
                task_skill_proposal=task_skill_proposal,
                stages=[
                    PlanStage(
                        stage_id="prepare_inputs",
                        title="Prepare Inputs",
                        description="Inspect the explicitly referenced inputs and confirm the required output target and constraints.",
                        required_skills=[],
                        depends_on=[],
                        success_criteria=["inputs and output target are confirmed"],
                        skill_query="inspect inputs output format constraints and downstream requirements",
                        artifact_targets=output_paths,
                    ),
                    PlanStage(
                        stage_id="produce_artifact",
                        title="Produce Artifact",
                        description=f"Transform the confirmed inputs into {output_hint}.",
                        required_skills=[],
                        depends_on=["prepare_inputs"],
                        success_criteria=[f"{output_hint} is created or updated"],
                        skill_query="create the required output artifact from prepared inputs",
                        artifact_targets=output_paths,
                    ),
                    PlanStage(
                        stage_id="validate_artifact",
                        title="Validate Artifact",
                        description=f"Verify that {output_hint} exists and matches the requested format and constraints.",
                        required_skills=[],
                        depends_on=["produce_artifact"],
                        success_criteria=[f"{output_hint} passes targeted validation"],
                        skill_query="validate generated artifact against requested format and constraints",
                        artifact_targets=output_paths,
                    ),
                ],
            )

        return TaskPlan(
            objective=user_task,
            planner_notes="archetype=exploratory_loop; fallback_plan",
            task_skill_proposal=task_skill_proposal,
            stages=[
                PlanStage(
                    stage_id="reduce_uncertainty",
                    title="Reduce Uncertainty",
                    description="Inspect the minimum real context needed to identify the next trustworthy task rewrite.",
                    required_skills=[],
                    depends_on=[],
                    success_criteria=["real evidence is gathered to narrow the next step"],
                    skill_query="inspect real context to reduce uncertainty and rewrite the next task",
                )
            ],
        )

    def _build_planner_payload(
        self,
        session_key: str,
        user_task: str,
        *,
        task_archetype: str = "pipeline_workflow",
        planning_policy: dict[str, Any] | None = None,
        task_skill_proposal: TaskSkillProposal | None = None,
        dag_blueprint: DagBlueprint | None = None,
        base_plan: TaskPlan | None = None,
        loop_context: list[dict[str, Any]] | None = None,
        feedback_context: dict[str, Any] | None = None,
        variant: str = "full",
    ) -> dict[str, Any]:
        policy = planning_policy or self._default_planning_policy(task_archetype, user_task)
        task_contract = build_task_contract(user_task)
        skeleton_hint = build_skeleton_hint(task_contract, task_archetype)
        repair_mode = bool(
            isinstance(feedback_context, dict)
            and str(feedback_context.get("mode", "")).strip().lower() == "execution_repair"
        )
        dag_blueprint = dag_blueprint or self._build_dag_blueprint(
            user_task,
            task_archetype=task_archetype,
            planning_policy=policy,
            task_skill_proposal=task_skill_proposal,
            feedback_context=feedback_context,
        )
        if variant in {"minimal", "bare"}:
            session_context = {"session_key": session_key, "snapshot": {}, "recent_turns": []}
            memory_context = ""
            available_skill_names: list[str] = []
        elif repair_mode and variant == "full":
            session_context = self._build_module_session_context(
                session_key,
                recent_turn_limit=2,
                recent_task_brief_limit=1,
                active_fact_limit=3,
                open_loop_limit=3,
            )
            memory_context = self.get_memory_text()[-min(450, self.planner_memory_chars):]
            available_skill_names = list(task_skill_proposal.allowed_skills[:6]) if task_skill_proposal else []
        elif variant == "trimmed":
            session_context = self._build_module_session_context(
                session_key,
                recent_turn_limit=2,
                recent_task_brief_limit=1,
                active_fact_limit=3,
                open_loop_limit=3,
            )
            memory_context = self.get_memory_text()[-min(600, self.planner_memory_chars):]
            available_skill_names = list(task_skill_proposal.allowed_skills[:8]) if task_skill_proposal else []
        else:
            session_context = self._build_session_context_payload(session_key)
            memory_context = self.get_memory_text()[-self.planner_memory_chars:]
            available_skill_names = list(task_skill_proposal.allowed_skills[:12]) if task_skill_proposal else self.skill_catalog.list_names(limit=min(16, self.skill_name_prompt_limit))
        if task_skill_proposal is not None and task_skill_proposal.allowed_skills:
            if repair_mode:
                cap = max(1, len(available_skill_names) or 6)
                available_skill_names = list(task_skill_proposal.allowed_skills[:cap])
            else:
                available_skill_names = [
                    skill for skill in task_skill_proposal.allowed_skills
                    if skill in set(available_skill_names) or variant == "full"
                ] or list(task_skill_proposal.allowed_skills)

        diff_mode = bool(
            isinstance(feedback_context, dict)
            and isinstance(feedback_context.get("mutation_context"), dict)
            and feedback_context["mutation_context"].get("freeze_completed_nodes")
            and base_plan is not None
            and base_plan.stages
        )

        required_output_schema: dict[str, Any]
        planner_rules = [
            "Return strict JSON only",
            "Let task_archetype drive the depth of decomposition",
            "Treat dag_blueprint as the authoritative stage topology and dependency structure",
            "Use the exact stage_id and depends_on layout from dag_blueprint unless the task semantics force a small correction",
            "Use planner output to fill semantic gaps, not to invent a new DAG from scratch",
            "Treat dag_blueprint.required_skills as the authoritative default when a stage maps to a skill group",
            "Skill names should come from available_skill_names whenever possible",
            "Treat task_skill_proposal as a strong prior for repair scope and stage grouping, but allow explicit deviations when the verifier feedback proves a different skill is needed",
            "If feedback_context.mutation_context.freeze_completed_nodes is true, do not recreate frozen_stage_ids; only add, merge, delete, or revise the mutable delta nodes",
            "Every stage should use at most one task_skill_proposal skill_group when stage-specific skills are needed",
            "Use skill_group_id to declare which skill group the stage belongs to; leave it empty if no stage skill is needed",
            "Set skill_query for every stage as a short English retrieval query, even when required_skills is empty",
            "Use artifact_targets from dag_blueprint as the default contract",
            "Do not include markdown fences",
        ]
        if repair_mode:
            planner_rules.extend(
                [
                    "For execution_repair, focus on feedback_context.repair_targets and the failed artifact path first; do not add broad discovery work unless failed_stage_contracts shows missing critical evidence",
                    "If feedback_context.bundle_feedback reports missing bundle files, repair the artifact stage so it produces both the expected outputs and the minimal bundle contract",
                    "Ignore unrelated session history. Use only the compact repair brief, failed stage contracts, current_graph, and dag_blueprint when deciding the delta",
                ]
            )
        if diff_mode:
            logical_base_plan = logicalize_plan(base_plan)
            mutation_context = (feedback_context or {}).get("mutation_context", {}) if isinstance(feedback_context, dict) else {}
            frozen_stage_ids = {
                logical_stage_id(item)
                for item in (mutation_context.get("frozen_stage_ids", []) or [])
                if logical_stage_id(item)
            }
            mutable_stage_ids = {
                logical_stage_id(item)
                for item in (mutation_context.get("mutable_stage_ids", []) or [])
                if logical_stage_id(item)
            }
            mutable_stages = [
                PlanStage(
                    stage_id=stage.stage_id,
                    title=stage.title,
                    description=stage.description,
                    skill_group_id=stage.skill_group_id,
                    required_skills=list(stage.required_skills),
                    depends_on=[dep for dep in stage.depends_on if dep in mutable_stage_ids],
                    success_criteria=list(stage.success_criteria),
                    skill_query=stage.skill_query,
                    artifact_targets=list(stage.artifact_targets),
                )
                for stage in logical_base_plan.stages
                if stage.stage_id not in frozen_stage_ids
            ]
            current_graph = TaskPlan(
                objective=logical_base_plan.objective,
                planner_notes=logical_base_plan.planner_notes,
                stages=mutable_stages,
                task_skill_proposal=logical_base_plan.task_skill_proposal,
            )
            frozen_background = {
                "frozen_stage_ids": list(frozen_stage_ids)[:12],
                "anchor_stage_ids": list(frozen_stage_ids)[:12],
                "frozen_artifacts": [str(path).strip() for path in (mutation_context.get("frozen_artifacts") or []) if str(path).strip()][:8],
                "frozen_stage_notes": [
                    {
                        "stage_id": str(item.get("stage_id", "")).strip(),
                        "title": str(item.get("title", "")).strip(),
                        "summary": str(item.get("summary", "")).strip()[:180],
                        "artifacts": [str(path).strip() for path in (item.get("artifacts") or []) if str(path).strip()][:3],
                    }
                    for item in (mutation_context.get("frozen_stage_notes") or [])[:8]
                    if isinstance(item, dict)
                ],
            }
            required_output_schema = {
                "plan_mode": "dag_diff",
                "objective": "task objective",
                "planner_notes": "short notes",
                "operations": [
                    {
                        "op": "add | drop | merge | freeze",
                        "stage_id": "existing_stage_id",
                        "stage_ids": ["existing_stage_id"],
                        "after_stage_id": "existing_stage_id",
                        "stage": {
                            "stage_id": "snake_case_id",
                            "title": "stage title",
                            "description": "what to do",
                            "skill_group_id": "one skill group id or empty string",
                            "required_skills": ["skill_name"],
                            "skill_query": "short english retrieval query for matching stage-specific skills",
                            "artifact_targets": ["path_or_named_output"],
                            "depends_on": ["stage_id"],
                            "success_criteria": ["check"],
                        },
                    }
                ],
            }
            planner_rules = [
                "Return plan_mode=dag_diff for follow-up planning",
                "Do not return a full replacement graph when current_graph is present",
                "Treat frozen_background as completed context only; do not recreate or execute frozen stages again",
                *planner_rules,
            ]
        else:
            current_graph = None
            frozen_background = {}
            required_output_schema = {
                "objective": "task objective",
                "planner_notes": "short notes",
                "stages": [
                    {
                        "stage_id": "snake_case_id",
                        "title": "stage title",
                        "description": "what to do",
                        "skill_group_id": "one skill group id or empty string",
                        "required_skills": ["skill_name"],
                        "skill_query": "short english retrieval query for matching stage-specific skills",
                        "artifact_targets": ["path_or_named_output"],
                        "depends_on": ["stage_id"],
                        "success_criteria": ["check"]
                    }
                ]
            }

        return {
            "session_context": session_context,
            "memory_context": memory_context,
            "user_task": user_task,
            "task_contract": task_contract,
            "task_archetype": self._archetype_reference(task_archetype),
            "planning_policy": {
                "planner_scope": str(policy.get("planner_scope", "")),
                "stage_count_hint": int(policy.get("stage_count_hint", 0) or 0),
                "validation_mode": str(policy.get("validation_mode", "")),
            },
            "task_skill_proposal": (
                compact_task_skill_proposal(task_skill_proposal)
                if task_skill_proposal is not None
                else {
                    "allowed_skills": [],
                    "skill_groups": [],
                    "stage_skill_cap": 1,
                    "rationale": "no_task_skill_proposal",
                }
            ),
            "feedback_context": self._compact_planner_feedback_context(feedback_context),
            "loop_context": self._compact_planner_loop_context(loop_context),
            "skeleton_hint": skeleton_hint,
            "dag_blueprint": self._compact_dag_blueprint_for_planner(
                dag_blueprint,
                repair_mode=repair_mode,
            ),
            "planning_mode": "dag_diff" if diff_mode else "full_graph",
            "current_graph": (
                {
                    "objective": current_graph.objective,
                    "planner_notes": current_graph.planner_notes,
                    "stages": [asdict(stage) for stage in current_graph.stages],
                }
                if current_graph is not None
                else {}
            ),
            "frozen_background": frozen_background,
            "available_skill_names": available_skill_names,
            "required_output_schema": required_output_schema,
            "rules": planner_rules,
        }

    def _build_planner_messages(
        self,
        session_key: str,
        user_task: str,
        *,
        task_archetype: str = "pipeline_workflow",
        planning_policy: dict[str, Any] | None = None,
        task_skill_proposal: TaskSkillProposal | None = None,
        dag_blueprint: DagBlueprint | None = None,
        base_plan: TaskPlan | None = None,
        loop_context: list[dict[str, Any]] | None = None,
        feedback_context: dict[str, Any] | None = None,
        variant: str = "full",
    ) -> list[dict[str, str]]:
        planner_guidance = ""
        repair_mode = bool(
            isinstance(feedback_context, dict)
            and str(feedback_context.get("mode", "")).strip().lower() == "execution_repair"
        )
        if variant not in {"minimal", "bare"}:
            max_chars = self.planner_guidance_max_chars if variant == "full" else min(3000, self.planner_guidance_max_chars)
            if repair_mode:
                max_chars = min(max_chars, 2200 if variant == "full" else 1200)
            planner_guidance = self._load_reference_skill_bundle(self.planner_reference_skills, max_chars=max_chars)
        payload = self._build_planner_payload(
            session_key,
            user_task,
            task_archetype=task_archetype,
            planning_policy=planning_policy,
            task_skill_proposal=task_skill_proposal,
            dag_blueprint=dag_blueprint,
            base_plan=base_plan,
            loop_context=loop_context,
            feedback_context=feedback_context,
            variant=variant,
        )
        system_prompt = self.prompts.render(
            "planner_system.md",
            planner_guidance=planner_guidance or "[No extra planner skill loaded]",
        )
        if variant == "bare":
            system_prompt = (
                "Return a strict JSON plan with objective, planner_notes, and executable stages. "
                "Use dag_blueprint as the structural prior and only fill stage semantics. "
                "For exploratory_loop, keep only the current round."
            )
        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    async def run_module_probe(
        self,
        *,
        module_name: str,
        session_key: str,
        user_task: str,
        task_archetype: str = "pipeline_workflow",
        planning_policy: dict[str, Any] | None = None,
        feedback_context: dict[str, Any] | None = None,
        variant: str = "full",
    ) -> dict[str, Any]:
        if module_name == "task_skill_proposal":
            candidate_names, diagnostics = self._seed_task_skill_candidates(user_task)
            messages = self._build_task_skill_proposal_messages(
                session_key,
                user_task,
                task_archetype=task_archetype,
                candidate_names=candidate_names,
                diagnostics=diagnostics,
                feedback_context=feedback_context,
            )
            max_tokens = self.task_skill_max_tokens
            temperature = self.task_skill_temperature
            timeout_sec = self.task_skill_timeout_sec
            reasoning_effort = "low"
        elif module_name == "planner":
            dag_blueprint = self._build_dag_blueprint(
                user_task,
                task_archetype=task_archetype,
                planning_policy=planning_policy,
                feedback_context=feedback_context,
            )
            messages = self._build_planner_messages(
                session_key,
                user_task,
                task_archetype=task_archetype,
                planning_policy=planning_policy,
                dag_blueprint=dag_blueprint,
                feedback_context=feedback_context,
                variant=variant,
            )
            max_tokens = self.planner_max_tokens
            temperature = self.planner_temperature
            timeout_sec = self.planner_timeout_sec
            reasoning_effort = self.planner_reasoning_effort
        else:
            raise ValueError(f"unknown module_name: {module_name}")

        prompt_chars = sum(len(msg.get("content", "")) for msg in messages)
        started = time.perf_counter()
        raw = ""
        reasoning = ""
        parsed: dict[str, Any] | None = None
        finish_reason = ""
        status = "ok"
        error = ""
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=timeout_sec,
            )
            raw, reasoning = response_text_parts(resp)
            finish_reason = str(getattr(resp, "finish_reason", "") or "")
            parsed = parse_json_obj(raw) or parse_json_obj(reasoning)
        except asyncio.TimeoutError:
            status = "timeout"
            error = f"{module_name}_timeout"
        except Exception as e:
            status = "error"
            error = str(e)

        return {
            "module_name": module_name,
            "variant": variant,
            "task_archetype": task_archetype,
            "status": status,
            "error": error,
            "prompt_chars": prompt_chars,
            "message_count": len(messages),
            "elapsed_sec": round(time.perf_counter() - started, 3),
            "timeout_sec": timeout_sec,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
            "parsed": bool(parsed),
            "finish_reason": finish_reason,
            "raw_excerpt": raw[:600],
            "reasoning_excerpt": reasoning[:600],
            "parsed_obj": parsed or {},
        }

    async def _plan_task(
        self,
        session_key: str,
        user_task: str,
        task_stats: dict[str, int],
        *,
        task_archetype: str = "pipeline_workflow",
        planning_policy: dict[str, Any] | None = None,
        task_skill_proposal: TaskSkillProposal | None = None,
        base_plan: TaskPlan | None = None,
        loop_context: list[dict[str, Any]] | None = None,
        feedback_context: dict[str, Any] | None = None,
    ) -> TaskPlan:
        planning_policy = planning_policy or self._default_planning_policy(task_archetype, user_task)
        diff_mode = bool(
            base_plan is not None
            and isinstance(feedback_context, dict)
            and isinstance(feedback_context.get("mutation_context"), dict)
            and feedback_context["mutation_context"].get("freeze_completed_nodes")
        )
        dag_blueprint = self._build_dag_blueprint(
            user_task,
            task_archetype=task_archetype,
            planning_policy=planning_policy,
            task_skill_proposal=task_skill_proposal,
            feedback_context=feedback_context,
        )
        failures: list[dict[str, Any]] = []
        for variant in ("full", "trimmed", "bare"):
            messages = self._build_planner_messages(
                session_key,
                user_task,
                task_archetype=task_archetype,
                planning_policy=planning_policy,
                task_skill_proposal=task_skill_proposal,
                dag_blueprint=dag_blueprint,
                base_plan=base_plan,
                loop_context=loop_context,
                feedback_context=feedback_context,
                variant=variant,
            )
            append_log(
                self.system_log,
                f"PLANNER_PROMPT session={session_key} archetype={task_archetype} variant={variant} "
                f"chars={sum(len(msg.get('content', '')) for msg in messages)} timeout={self.planner_timeout_sec} temp={self.planner_temperature}",
            )

            try:
                resp = await asyncio.wait_for(
                    self.provider.chat(
                        model=self.model,
                        messages=messages,
                        max_tokens=self.planner_max_tokens,
                        temperature=self.planner_temperature,
                        reasoning_effort=self.planner_reasoning_effort,
                        tools=None,
                        response_format={"type": "json_object"},
                    ),
                    timeout=self.planner_timeout_sec,
                )
            except asyncio.TimeoutError:
                task_stats["planner_llm_timeouts"] += 1
                resp = None

            raw = ""
            reasoning_text = ""
            if resp is not None:
                usage, usage_source = response_usage(resp, messages=messages)
                self._record_actor_metric(
                    "planner",
                    actor_type="orchestrator_planner",
                    usage=usage,
                    usage_source=usage_source,
                    summary=f"variant={variant}; mode={'dag_diff' if diff_mode else 'full_graph'}",
                )
                raw, reasoning_text = response_text_parts(resp)
            if reasoning_text:
                append_log(self.system_log, f"PLAN_REASONING variant={variant} {reasoning_text[:800]}")
            append_log(self.system_log, f"PLAN_RAW variant={variant} {raw[:1200]}")

            parsed = parse_json_obj(raw)
            if not parsed and reasoning_text:
                parsed = parse_json_obj(reasoning_text)
                if parsed:
                    task_stats["planner_reasoning_json_fallbacks"] += 1
            if not parsed:
                task_stats["planner_parse_failures"] += 1
                task_stats["planner_repair_attempts"] += 1
                parsed = await self._repair_planner_json(raw, reasoning_text, task_stats)
                if parsed:
                    task_stats["planner_repair_success"] += 1

            if diff_mode:
                if not parsed or str(parsed.get("plan_mode", "")).strip().lower() != "dag_diff" or not isinstance(parsed.get("operations"), list):
                    failures.append(
                        {
                            "variant": variant,
                            "reason": "planner_followup_must_return_dag_diff",
                            "raw_excerpt": self._clip_text(raw, 400),
                            "reasoning_excerpt": self._clip_text(reasoning_text, 400),
                        }
                    )
                    continue
                try:
                    applied_plan = apply_dag_diff(
                        base_plan=logicalize_plan(base_plan),
                        operations=parsed.get("operations", []),
                        frozen_stage_ids=((feedback_context or {}).get("mutation_context", {}) or {}).get("frozen_stage_ids", []),
                    )
                    frozen_stage_ids = {
                        logical_stage_id(item)
                        for item in (((feedback_context or {}).get("mutation_context", {}) or {}).get("frozen_stage_ids", []) or [])
                        if logical_stage_id(item)
                    }
                    executable_stages = [
                        PlanStage(
                            stage_id=stage.stage_id,
                            title=stage.title,
                            description=stage.description,
                            skill_group_id=stage.skill_group_id,
                            required_skills=list(stage.required_skills),
                            depends_on=[dep for dep in stage.depends_on if dep not in frozen_stage_ids],
                            success_criteria=list(stage.success_criteria),
                            skill_query=stage.skill_query,
                            artifact_targets=list(stage.artifact_targets),
                        )
                        for stage in applied_plan.stages
                        if stage.stage_id not in frozen_stage_ids
                    ]
                    objective = str(parsed.get("objective", "")).strip() or user_task
                    planner_notes = str(parsed.get("planner_notes", "")).strip() or "dag_diff_applied"
                    return self._normalize_plan(
                        user_task=user_task,
                        objective=objective,
                        planner_notes=planner_notes,
                        stages=executable_stages,
                        task_archetype=task_archetype,
                        planning_policy=planning_policy,
                        task_skill_proposal=task_skill_proposal,
                        dag_blueprint=dag_blueprint,
                    )
                except Exception as exc:
                    failures.append(
                        {
                            "variant": variant,
                            "reason": "planner_dag_diff_invalid",
                            "error": self._clip_text(exc, 220),
                            "raw_excerpt": self._clip_text(raw, 400),
                        }
                    )
                    continue

            if not parsed or not isinstance(parsed.get("stages"), list):
                if (
                    base_plan is not None
                    and str(parsed.get("plan_mode", "")).strip().lower() == "dag_diff"
                    and isinstance(parsed.get("operations"), list)
                ):
                    try:
                        applied_plan = apply_dag_diff(
                            base_plan=logicalize_plan(base_plan),
                            operations=parsed.get("operations", []),
                            frozen_stage_ids=((feedback_context or {}).get("mutation_context", {}) or {}).get("frozen_stage_ids", []),
                        )
                        frozen_stage_ids = {
                            logical_stage_id(item)
                            for item in (((feedback_context or {}).get("mutation_context", {}) or {}).get("frozen_stage_ids", []) or [])
                            if logical_stage_id(item)
                        }
                        executable_stages = [
                            PlanStage(
                                stage_id=stage.stage_id,
                                title=stage.title,
                                description=stage.description,
                                skill_group_id=stage.skill_group_id,
                                required_skills=list(stage.required_skills),
                                depends_on=[dep for dep in stage.depends_on if dep not in frozen_stage_ids],
                                success_criteria=list(stage.success_criteria),
                                skill_query=stage.skill_query,
                                artifact_targets=list(stage.artifact_targets),
                            )
                            for stage in applied_plan.stages
                            if stage.stage_id not in frozen_stage_ids
                        ]
                        objective = str(parsed.get("objective", "")).strip() or user_task
                        planner_notes = str(parsed.get("planner_notes", "")).strip() or "dag_diff_applied"
                        return self._normalize_plan(
                            user_task=user_task,
                            objective=objective,
                            planner_notes=planner_notes,
                            stages=executable_stages,
                            task_archetype=task_archetype,
                            planning_policy=planning_policy,
                            task_skill_proposal=task_skill_proposal,
                            dag_blueprint=dag_blueprint,
                        )
                    except Exception as exc:
                        failures.append(
                            {
                                "variant": variant,
                                "reason": "planner_dag_diff_invalid",
                                "error": self._clip_text(exc, 220),
                                "raw_excerpt": self._clip_text(raw, 400),
                            }
                        )
                        continue
                failures.append(
                    {
                        "variant": variant,
                        "reason": "planner_output_not_parseable",
                        "raw_excerpt": self._clip_text(raw, 400),
                        "reasoning_excerpt": self._clip_text(reasoning_text, 400),
                    }
                )
                continue

            objective = str(parsed.get("objective", "")).strip() or user_task
            planner_notes = str(parsed.get("planner_notes", "")).strip()

            stages: list[PlanStage] = []
            seen: set[str] = set()
            for idx, item in enumerate(parsed.get("stages", []), start=1):
                if not isinstance(item, dict):
                    continue
                sid = normalize_skill_name(str(item.get("stage_id", "")).strip()) or f"stage_{idx}"
                if sid in seen:
                    sid = f"{sid}_{idx}"
                seen.add(sid)

                raw_skills = item.get("required_skills", [])
                skill_list = [str(s) for s in raw_skills if str(s).strip()] if isinstance(raw_skills, list) else []
                dep_list = [normalize_skill_name(str(d)) for d in item.get("depends_on", []) if str(d).strip()] if isinstance(item.get("depends_on", []), list) else []
                criteria = [str(c) for c in item.get("success_criteria", []) if str(c).strip()] if isinstance(item.get("success_criteria", []), list) else []
                skill_query = " ".join(str(item.get("skill_query", "")).split())[:240]
                artifact_targets = [
                    str(path).strip()
                    for path in item.get("artifact_targets", [])
                    if str(path).strip()
                ][:6] if isinstance(item.get("artifact_targets", []), list) else []

                stage = PlanStage(
                    stage_id=sid,
                    title=str(item.get("title", sid)).strip() or sid,
                    description=str(item.get("description", "")).strip() or str(item.get("title", sid)),
                    skill_group_id=str(item.get("skill_group_id", "")).strip(),
                    required_skills=skill_list,
                    depends_on=dep_list,
                    success_criteria=criteria,
                    skill_query=skill_query,
                    artifact_targets=artifact_targets,
                )
                if self._looks_like_schema_placeholder_stage(stage):
                    failures.append(
                        {
                            "variant": variant,
                            "reason": "planner_schema_placeholder_stage",
                            "stage_id": stage.stage_id,
                            "title": self._clip_text(stage.title, 80),
                        }
                    )
                    continue
                stages.append(stage)

            if not stages:
                failures.append(
                    {
                        "variant": variant,
                        "reason": "planner_returned_no_stages",
                        "raw_excerpt": self._clip_text(raw, 400),
                    }
                )
                continue

            try:
                return self._normalize_plan(
                    user_task=user_task,
                    objective=objective,
                    planner_notes=planner_notes,
                    stages=stages,
                    task_archetype=task_archetype,
                    planning_policy=planning_policy,
                    task_skill_proposal=task_skill_proposal,
                    dag_blueprint=dag_blueprint,
                )
            except PlannerHumanReactRequired as exc:
                failure_detail = {"variant": variant, **exc.details}
                failures.append(failure_detail)
                append_log(
                    self.system_log,
                    f"PLANNER_NORMALIZE_FAIL session={session_key} variant={variant} detail={json.dumps(failure_detail, ensure_ascii=False)}",
                )

        if not diff_mode and dag_blueprint is not None and dag_blueprint.stages:
            append_log(
                self.system_log,
                f"PLANNER_FALLBACK session={session_key} reason=dag_blueprint_deterministic_fallback "
                f"failures={json.dumps(failures[:3], ensure_ascii=False)}",
            )
            return self._normalize_plan(
                user_task=user_task,
                objective=user_task,
                planner_notes="planner_fallback=dag_blueprint_deterministic",
                stages=[],
                task_archetype=task_archetype,
                planning_policy=planning_policy,
                task_skill_proposal=task_skill_proposal,
                dag_blueprint=dag_blueprint,
            )

        raise PlannerHumanReactRequired(
            "Planner could not produce a reliable executable plan after three attempts. Human review is required before continuing.",
            details={
                "module": "planner",
                "task_archetype": task_archetype,
                "attempts": failures[:3],
                "user_task_excerpt": self._clip_text(user_task, 260),
            },
        )

    def _resolve_stage_skills(
        self,
        *,
        objective: str,
        stage: PlanStage,
        task_skill_proposal: TaskSkillProposal | None = None,
    ) -> list[str]:
        groups, skill_to_group = self._task_skill_group_maps(task_skill_proposal)
        stage_group_id = normalize_skill_name(getattr(stage, "skill_group_id", ""))
        allowed_skills: list[str] = []
        if task_skill_proposal is not None:
            if stage_group_id and stage_group_id in groups:
                allowed_skills = [normalize_skill_name(skill) for skill in groups[stage_group_id].skills if normalize_skill_name(skill)]
            else:
                allowed_skills = [normalize_skill_name(skill) for skill in task_skill_proposal.allowed_skills if normalize_skill_name(skill)]
        allowed_set = set(allowed_skills)
        explicit = [normalize_skill_name(s) for s in stage.required_skills if normalize_skill_name(s)]
        stage_query = " ".join(stage.skill_query.split())[:240]
        if not stage_query:
            stage_query = " ".join(
                part
                for part in [
                    stage.title,
                    stage.description,
                    " ".join(stage.artifact_targets[:3]),
                ]
                if part
            )[:240]
        match_text = "\n".join(
            [
                objective,
                stage.title,
                stage.description,
                *stage.success_criteria,
                *stage.artifact_targets,
            ]
        )
        inferred = []
        match_diagnostics: dict[str, Any] = {}
        if not explicit:
            if self.task_required_skills_only_when_present and task_skill_proposal is not None and allowed_skills:
                inferred = list(allowed_skills[: max(1, int(task_skill_proposal.stage_skill_cap or 1))])
                match_diagnostics = {"strategy": "task_runtime_required_skills"}
            else:
                if task_skill_proposal is not None:
                    effective_limit = min(self.skill_match_limit, max(1, int(task_skill_proposal.stage_skill_cap or 1)))
                else:
                    effective_limit = self.skill_match_limit if self.allow_multiple_skill_matches else 1
                inferred, match_diagnostics = self.skill_catalog.match_skills(
                    match_text,
                    query_text=stage_query,
                    limit=effective_limit,
                    allowed_skills=allowed_skills or None,
                )
        merged = sorted(
            {
                normalize_skill_name(s)
                for s in [*self.worker_default_skills, *explicit, *inferred]
                if normalize_skill_name(s)
            }
        )
        if task_skill_proposal is not None:
            stage_skill_cap = max(1, int(task_skill_proposal.stage_skill_cap or 1))
            stage_specific = [
                skill for skill in merged
                if skill not in {normalize_skill_name(default) for default in self.worker_default_skills if normalize_skill_name(default)}
            ]
            if stage_group_id and stage_group_id in groups:
                stage_specific = [skill for skill in stage_specific if skill_to_group.get(skill) == stage_group_id]
            elif allowed_set:
                stage_specific = [skill for skill in stage_specific if skill in allowed_set]
            stage_specific = stage_specific[:stage_skill_cap]
            merged = sorted(
                {
                    *[normalize_skill_name(default) for default in self.worker_default_skills if normalize_skill_name(default)],
                    *stage_specific,
                }
            )
        if inferred:
            append_log(
                self.system_log,
                " ".join(
                    [
                        f"SKILL_MATCH stage={stage.stage_id}",
                        f"group={stage_group_id!r}",
                        f"query={stage_query!r}",
                        f"explicit={explicit}",
                        f"inferred={inferred}",
                        f"merged={merged}",
                        f"strategy={match_diagnostics.get('semantic_strategy', 'lexical_only')}",
                        f"vector_available={match_diagnostics.get('vector_available', False)}",
                        f"task_hits={match_diagnostics.get('task_hits', [])}",
                        f"lexical={match_diagnostics.get('lexical_candidates', [])[:6]}",
                        f"semantic={match_diagnostics.get('semantic_candidates', [])[:6]}",
                    ]
                ),
            )
        return merged

    def _session_bundle_registry(self, session_key: str) -> list[dict[str, Any]]:
        state = self._load_session_state(session_key)
        items = state.get("bundle_registry", [])
        return [item for item in items if isinstance(item, dict)][:12]

    def _collect_inherited_bundle_exports(
        self,
        *,
        stage: PlanStage,
        upstream_outputs: dict[str, StageOutcome],
        session_key: str = "",
    ) -> list[dict[str, Any]]:
        exports: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for dep_stage_id in stage.depends_on:
            outcome = upstream_outputs.get(dep_stage_id)
            if outcome is None:
                continue
            for raw in ((outcome.handoff or {}).get("bundle_exports") or []):
                normalized = self._normalize_bundle_export(raw)
                export_id = str((normalized or {}).get("export_id", "")).strip()
                if normalized is None or export_id in seen_ids:
                    continue
                exports.append(normalized)
                seen_ids.add(export_id)
        if session_key:
            for raw in self._session_bundle_registry(session_key):
                normalized = self._normalize_bundle_export(raw)
                export_id = str((normalized or {}).get("export_id", "")).strip()
                if normalized is None or export_id in seen_ids:
                    continue
                exports.append(normalized)
                seen_ids.add(export_id)
        return exports[:8]

    def _create_worker_for_stage(
        self,
        task_id: str,
        stage_id: str,
        resolved_skills: list[str],
        *,
        session_key: str = "",
        stage: PlanStage | None = None,
        inherited_bundle_exports: list[dict[str, Any]] | None = None,
    ) -> WorkerAgent:
        effective_skills = sorted({normalize_skill_name(s) for s in resolved_skills if normalize_skill_name(s)})
        worker_key = ""
        if session_key and stage is not None:
            worker_key = self._worker_registry_key(stage, effective_skills)
            registry = self._session_worker_registry(session_key)
            existing = registry.get(worker_key)
            if existing is not None:
                existing.task_workspace = self._current_task_workspace
                existing.sync_inherited_bundle_exports(inherited_bundle_exports)
                self._upsert_session_worker_record(
                    session_key,
                    worker_key,
                    existing,
                    task_id=task_id,
                    stage_id=stage_id,
                    summary=f"Reused for {task_id}:{stage_id}",
                )
                append_log(
                    self.system_log,
                    f"WORKER_REUSE id={existing.worker_id} task={task_id} stage={stage_id} workspace={existing.workspace} skills={existing.skills}",
                )
                return existing
        self.worker_counter += 1
        worker_id = f"bot_{self.worker_counter:02d}"
        stage_component = sanitize_runtime_component(stage_id, fallback="stage")
        if session_key and stage is not None:
            session_component = sanitize_runtime_component(session_key, fallback="session")
            worker_component = sanitize_runtime_component(worker_key, fallback=stage_id)
            workspace = self.workers_dir / "sessions" / session_component / f"{worker_component}_{worker_id}"
        else:
            workspace = self.workers_dir / task_id / f"{stage_component}_{worker_id}"
        worker_protocol_text = self._load_reference_skill_bundle(self.worker_default_skills, max_chars=10000)
        worker = WorkerAgent(
            worker_id=worker_id,
            provider=self.provider,
            model=self.worker_model,
            workspace=workspace,
            skill_catalog=self.skill_catalog,
            requested_skills=effective_skills,
            default_skills=self.worker_default_skills,
            max_tokens=self.worker_max_tokens,
            temperature=self.worker_temperature,
            llm_timeout_sec=self.llm_timeout_sec,
            prompt_library=self.prompts,
            worker_protocol_text=worker_protocol_text or "[No shared worker protocol loaded]",
            inherited_bundle_exports=inherited_bundle_exports,
            execution_backend=self.worker_backend,
            communication_mode=self.worker_communication_mode,
            evolver_model=self.worker_evolver_model,
            codex_thread_model=self.worker_codex_thread_model,
            codex_session_key=session_key,
            codex_thread_id=(
                str(self._load_session_state(session_key).get("codex_context", {}).get("session_thread_id", "") or "").strip()
                if session_key
                else ""
            ),
            task_workspace=self._current_task_workspace,
            forwarded_command_template=self.worker_forward_command_template,
        )
        self.worker_instances[worker_id] = worker
        if session_key and stage is not None:
            self._session_worker_registry(session_key)[worker_key] = worker
            self._upsert_session_worker_record(
                session_key,
                worker_key,
                worker,
                task_id=task_id,
                stage_id=stage_id,
                summary=f"Created for {task_id}:{stage_id}",
            )
        append_log(
            self.system_log,
            f"WORKER_CREATE id={worker_id} task={task_id} stage={stage_id} workspace={workspace} skills={effective_skills}",
        )
        return worker

    def _broadcast(self, payload: dict[str, Any]) -> None:
        self.stage_broadcasts.append(payload)
        self.stage_broadcasts = self.stage_broadcasts[-80:]

    def _build_stage_broadcast(self, task_id: str, stage_id: str, out: StageOutcome, *, session_key: str = "") -> dict[str, Any]:
        return {
            "protocol_version": str(out.handoff.get("protocol_version", "orchestrator.stage.v2")) if out.handoff else "orchestrator.stage.v2",
            "session_key": session_key,
            "task_id": task_id,
            "stage_id": stage_id,
            "worker_id": out.worker_id,
            "success": out.success,
            "summary": out.summary,
            "artifacts": out.artifacts,
            "error": out.error,
            "handoff": out.handoff or {},
        }

    def _pick_validation_blame_targets(
        self,
        *,
        validation_stage: PlanStage,
        validation_outcome: StageOutcome,
        stage_lookup: dict[str, PlanStage],
        outcomes: dict[str, StageOutcome],
    ) -> list[str]:
        if looks_like_runtime_fault(validation_outcome.error):
            return []
        direct_deps = [dep for dep in validation_stage.depends_on if dep in stage_lookup]
        if not direct_deps:
            return []
        expected = {
            str(path).strip()
            for path in (validation_outcome.handoff or {}).get("expected_outputs", [])
            if str(path).strip()
        }
        if not expected:
            expected = {str(path).strip() for path in validation_stage.artifact_targets if str(path).strip()}
        scored: list[tuple[str, int]] = []
        for dep in direct_deps:
            out = outcomes.get(dep)
            artifacts = {str(path).strip() for path in (out.artifacts if out else []) if str(path).strip()}
            overlap = len(expected & artifacts)
            scored.append((dep, overlap))
        max_overlap = max((score for _, score in scored), default=0)
        if max_overlap > 0:
            return [dep for dep, score in scored if score == max_overlap]
        return direct_deps[-1:]

    def _build_remediation_stage(
        self,
        *,
        original: PlanStage,
        retry_stage_id: str,
        retry_title: str,
        depends_on: list[str],
        feedback: str,
    ) -> PlanStage:
        criteria = list(original.success_criteria)
        criteria.append("Address validator feedback before marking the stage complete")
        description = "\n\n".join(
            part
            for part in [
                original.description,
                "Validator feedback:",
                feedback,
            ]
            if part
        )
        return PlanStage(
            stage_id=retry_stage_id,
            title=retry_title,
            description=description,
            skill_group_id=original.skill_group_id,
            required_skills=list(original.required_skills),
            depends_on=depends_on,
            success_criteria=criteria,
            skill_query=" ".join(part for part in [original.skill_query, "fix validation failure"] if part).strip()[:240],
            artifact_targets=list(original.artifact_targets),
        )

    async def _run_plan(
        self,
        task_id: str,
        plan: TaskPlan,
        task_stats: dict[str, int],
        session_context: dict[str, Any],
    ) -> list[StageOutcome]:
        pending = {s.stage_id: s for s in plan.stages}
        stage_lookup = {s.stage_id: s for s in plan.stages}
        outcomes: dict[str, StageOutcome] = {}
        remediation_contexts: dict[str, dict[str, Any]] = {}
        validation_retry_counts: dict[str, int] = {}
        sem = asyncio.Semaphore(self.max_parallel_bots)
        session_key = str(session_context.get("session_key", "") or "")

        async def run_one(stage: PlanStage) -> StageOutcome:
            resolved_skills = self._resolve_stage_skills(
                objective=plan.objective,
                stage=stage,
                task_skill_proposal=plan.task_skill_proposal,
            )
            stage_session_context = dict(session_context)
            loop_context = stage_session_context.get("loop_context") if isinstance(stage_session_context.get("loop_context"), dict) else {}
            session_snapshot = stage_session_context.get("snapshot") if isinstance(stage_session_context.get("snapshot"), dict) else {}
            if stage.stage_id in remediation_contexts:
                stage_session_context["remediation_feedback"] = remediation_contexts[stage.stage_id]
            stage_session_context["delivery_bundle_enabled"] = should_emit_delivery_bundle(stage, plan.stages)
            if session_key:
                stage_session_context["global_context"] = self._build_global_context_payload(
                    session_key=session_key,
                    task_id=task_id,
                    plan=plan,
                    outcomes=outcomes,
                    current_stage=stage,
                )
            validation_context: dict[str, Any] = {}
            if self._is_validation_stage(stage):
                validation_context = self._discover_validation_context()
                stage_session_context["validation_context"] = validation_context
            if self._is_validation_stage(stage) and self._has_authoritative_validation_script(validation_context):
                async with sem:
                    outcome = await self._execute_authoritative_validation_stage(
                        task_id=task_id,
                        stage=stage,
                        validation_context=validation_context,
                    )
                return outcome
            if self._is_local_preflight_stage(stage):
                return await self._execute_local_preflight_stage(
                    task_id=task_id,
                    objective=plan.objective,
                    stage=stage,
                )
            inherited_bundle_exports = self._collect_inherited_bundle_exports(
                stage=stage,
                upstream_outputs=outcomes,
                session_key=session_key,
            )
            worker = self._create_worker_for_stage(
                task_id,
                stage.stage_id,
                resolved_skills,
                session_key=session_key,
                stage=stage,
                inherited_bundle_exports=inherited_bundle_exports,
            )
            worker_key = self._worker_registry_key(stage, resolved_skills)
            if worker.execution_backend == "codex_thread":
                session_thread_id = ""
                if session_key:
                    session_thread_id = str(
                        self._load_session_state(session_key).get("codex_context", {}).get("session_thread_id", "") or ""
                    ).strip()
                worker.configure_codex_worker_mapping(
                    worker_key=worker_key,
                    stage=stage,
                    resolved_skills=resolved_skills,
                    session_thread_id=session_thread_id,
                )
            capability_spec = self._compile_subagent_capability_spec(
                stage=stage,
                resolved_skills=resolved_skills,
                worker=worker,
                inherited_bundle_exports=inherited_bundle_exports,
                expected_outputs=resolve_stage_expected_outputs(stage, workspace=self._current_task_workspace),
            )
            if session_key and worker.execution_backend == "codex_thread":
                self._upsert_subagent_record(
                    session_key,
                    worker_key=worker_key,
                    stage=stage,
                    worker=worker,
                    capability_spec=capability_spec,
                )
            if session_key:
                stage_session_context["worker_context"] = self._build_worker_session_context(session_key, worker_key, worker)
                stage_session_context["capability_spec"] = capability_spec
            self._emit_task_progress(
                task_id,
                {
                    "phase": "stage_running",
                    "session_key": session_key,
                    "round_index": int(loop_context.get("round_index", 0) or 0),
                    "round_framework": str(loop_context.get("round_framework", "") or ""),
                    "current_stage": {
                        "stage_id": stage.stage_id,
                        "title": stage.title,
                        "skill_group_id": stage.skill_group_id,
                        "required_skills": list(resolved_skills[:4]),
                    },
                    "context_metrics": {
                        "recent_turns": len(stage_session_context.get("recent_turns", []) or []),
                        "active_facts": len(session_snapshot.get("active_facts", []) or []),
                        "open_loops": len(session_snapshot.get("open_loops", []) or []),
                        "worker_briefs": len(session_snapshot.get("worker_briefs", []) or []),
                        "context_chars": len(json.dumps(WorkerAgent._compact_forwarded_session_context(worker, stage_session_context), ensure_ascii=False)),
                    },
                },
            )
            stage_turn_budget = self.validation_worker_max_turns if self._is_validation_stage(stage) else self.worker_max_turns
            stage_timeout_sec = (
                self.validation_command_timeout_sec
                if self._is_validation_stage(stage)
                else self.command_timeout_sec
            )
            async with sem:
                outcome = await worker.execute_stage(
                    task_id=task_id,
                    objective=plan.objective,
                    stage=stage,
                    upstream_outputs=outcomes,
                    session_context=stage_session_context,
                    worker_max_turns=stage_turn_budget,
                    command_timeout_sec=stage_timeout_sec,
                    task_stats=task_stats,
                )
            if session_key and worker.execution_backend == "codex_thread":
                self._sync_session_codex_context(session_key, worker)
                if outcome.success and self.worker_codex_compact_after_stage:
                    await worker.compact_codex_thread()
                    self._sync_session_codex_context(session_key, worker)
            if session_key:
                defect_text = outcome.error or ""
                summary_text = " ".join(part for part in [stage.stage_id, outcome.summary or outcome.error] if part)
                self._upsert_session_worker_record(
                    session_key,
                    worker_key,
                    worker,
                    task_id=task_id,
                    stage_id=stage.stage_id,
                    summary=summary_text,
                        defect=defect_text,
                    )
            self._emit_task_progress(
                task_id,
                {
                    "phase": "stage_completed",
                    "session_key": session_key,
                    "round_index": int(loop_context.get("round_index", 0) or 0),
                    "current_stage": {
                        "stage_id": stage.stage_id,
                        "title": stage.title,
                    },
                    "stage_result": {
                        "success": outcome.success,
                        "worker_id": outcome.worker_id,
                        "artifacts": list(outcome.artifacts[:4]),
                        "usage": dict(outcome.usage or {}),
                        "summary": self._clip_text(outcome.summary or outcome.error, 180),
                    },
                    "completed_stage_count": len(outcomes) + 1,
                },
            )
            return outcome

        while pending:
            ready = [
                s for s in pending.values()
                if all(dep in outcomes and outcomes[dep].success for dep in s.depends_on)
            ]
            
            if not ready:
                # CRITICAL FIX: Attempt deadlock recovery via automatic repair stage creation
                failed_stages = {
                    sid: out for sid, out in outcomes.items() 
                    if not out.success and sid in stage_lookup
                }
                
                # Check if we have repair rounds remaining
                current_round = loop_context.get("round_index", 0)
                max_repair_rounds = self.config.get("execution", {}).get("max_repair_rounds", 2)
                
                if failed_stages and current_round < max_repair_rounds:
                    append_log(self.system_log, 
                        f"PLAN_DEADLOCK_DETECTED task={task_id} "
                        f"failed_stages={list(failed_stages.keys())} "
                        f"current_round={current_round}/{max_repair_rounds} "
                        f"triggering_automatic_repair"
                    )
                    
                    # Create repair stages for each failed dependency
                    new_stages_created = []
                    for failed_stage_id, failed_outcome in failed_stages.items():
                        try:
                            original_stage = stage_lookup[failed_stage_id]
                            
                            # Generate repair stage ID
                            repair_stage_id = f"r{current_round + 1}_repair_{failed_stage_id}"
                            
                            # Create repair stage with context from failure
                            repair_stage = Stage(
                                stage_id=repair_stage_id,
                                title=f"[Round {current_round + 1}] Repair {original_stage.title}",
                                description=(
                                    f"The previous stage '{failed_stage_id}' failed with error: {failed_outcome.error[:200]}.\n"
                                    f"Original objective: {original_stage.description[:300]}\n\n"
                                    f"Please analyze the failure and create/fix the required outputs."
                                ),
                                depends_on=[],  # Repair stages don't depend on anything (they're independent)
                                skill_names=original_stage.skill_names,
                                expected_outputs=original_stage.expected_outputs,
                                delivery_contract=original_stage.delivery_contract,
                            )
                            
                            pending[repair_stage_id] = repair_stage
                            stage_lookup[repair_stage_id] = repair_stage
                            new_stages_created.append(repair_stage_id)
                            
                            append_log(self.system_log,
                                f"AUTOMATIC_REPAIR_STAGE created={repair_stage_id} "
                                f"for_failed_stage={failed_stage_id} "
                                f"error={failed_outcome.error[:100]}"
                            )
                            
                        except Exception as e:
                            append_log(self.system_log,
                                f"AUTOMATIC_REPAIR_FAILED stage={failed_stage_id} error={str(e)}"
                            )
                    
                    if new_stages_created:
                        # Increment round counter
                        loop_context["round_index"] = current_round + 1
                        
                        append_log(self.system_log,
                            f"REPAIR_ROUND_STARTED task={task_id} "
                            f"round={current_round + 1} "
                            f"new_stages={new_stages_created}"
                        )
                        
                        continue  # Continue loop to execute newly created repair stages
                
                # If no repair possible or max rounds reached, exit with deadlock
                append_log(self.system_log, f"PLAN_DEADLOCK task={task_id} pending={list(pending.keys())}")
                break

            result_list = await asyncio.gather(*(run_one(stage) for stage in ready))
            for stage, out in zip(ready, result_list):
                outcomes[stage.stage_id] = out
                pending.pop(stage.stage_id, None)
                broadcast = self._build_stage_broadcast(task_id, stage.stage_id, out, session_key=session_key)
                self._broadcast(broadcast)
                append_log(self.system_log, "STAGE_RESULT " + json.dumps(broadcast, ensure_ascii=False))
                if stage.stage_id in remediation_contexts and out.success:
                    remediation_contexts.pop(stage.stage_id, None)
                if not out.success and self._is_validation_stage(stage):
                    validation_root_id = stage.stage_id.split("__retry", 1)[0]
                    retry_count = validation_retry_counts.get(validation_root_id, 0)
                    if retry_count >= 1:
                        continue
                    blame_stage_ids = self._pick_validation_blame_targets(
                        validation_stage=stage,
                        validation_outcome=out,
                        stage_lookup=stage_lookup,
                        outcomes=outcomes,
                    )
                    if not blame_stage_ids:
                        continue
                    validation_retry_counts[validation_root_id] = retry_count + 1
                    append_log(
                        self.system_log,
                        f"VALIDATION_ACCOUNTABILITY task={task_id} validator={stage.stage_id} "
                        f"validator_worker={out.worker_id} blame={[(sid, outcomes.get(sid).worker_id if outcomes.get(sid) else '') for sid in blame_stage_ids]} "
                        f"error={out.error[:180]}",
                    )
                    retry_dependency_ids: list[str] = []
                    feedback_text = " ".join(
                        part
                        for part in [
                            f"Validation stage `{stage.stage_id}` failed.",
                            out.error,
                            out.summary,
                        ]
                        if part
                    )[:600]
                    for blame_stage_id in blame_stage_ids:
                        original_stage = stage_lookup.get(blame_stage_id)
                        if original_stage is None:
                            continue
                        if session_key:
                            blamed_outcome = outcomes.get(blame_stage_id)
                            if blamed_outcome is not None:
                                blamed_worker = self.worker_instances.get(blamed_outcome.worker_id)
                                if blamed_worker is not None:
                                    blamed_key = self._worker_registry_key(
                                        original_stage,
                                        self._resolve_stage_skills(
                                            objective=plan.objective,
                                            stage=original_stage,
                                            task_skill_proposal=plan.task_skill_proposal,
                                        ),
                                    )
                                    self._upsert_session_worker_record(
                                        session_key,
                                        blamed_key,
                                        blamed_worker,
                                        task_id=task_id,
                                        stage_id=blame_stage_id,
                                        defect=f"Validation blamed {blame_stage_id}: {feedback_text}",
                                    )
                        retry_stage_id = f"{blame_stage_id}__redo{retry_count + 1}"
                        retry_stage = self._build_remediation_stage(
                            original=original_stage,
                            retry_stage_id=retry_stage_id,
                            retry_title=f"[Redo {retry_count + 1}] {original_stage.title}",
                            depends_on=list(original_stage.depends_on),
                            feedback=feedback_text,
                        )
                        retry_dependency_ids.append(retry_stage_id)
                        pending[retry_stage.stage_id] = retry_stage
                        stage_lookup[retry_stage.stage_id] = retry_stage
                        remediation_contexts[retry_stage.stage_id] = {
                            "source_validator_stage": stage.stage_id,
                            "blamed_stage_id": blame_stage_id,
                            "blamed_worker_id": outcomes.get(blame_stage_id).worker_id if outcomes.get(blame_stage_id) else "",
                            "feedback": feedback_text,
                        }
                        plan.stages.append(retry_stage)
                    retry_validator_stage_id = f"{stage.stage_id}__retry{retry_count + 1}"
                    retry_validator_deps = [
                        dep for dep in stage.depends_on
                        if dep not in blame_stage_ids
                    ] + retry_dependency_ids
                    retry_validator = self._build_remediation_stage(
                        original=stage,
                        retry_stage_id=retry_validator_stage_id,
                        retry_title=f"[Retry {retry_count + 1}] {stage.title}",
                        depends_on=retry_validator_deps,
                        feedback=f"Re-run validation after redo stages {retry_dependency_ids}. Original validator failure: {feedback_text}",
                    )
                    pending[retry_validator.stage_id] = retry_validator
                    stage_lookup[retry_validator.stage_id] = retry_validator
                    remediation_contexts[retry_validator.stage_id] = {
                        "source_validator_stage": stage.stage_id,
                        "retry_of": stage.stage_id,
                        "feedback": feedback_text,
                    }
                    plan.stages.append(retry_validator)

        ordered = [outcomes[s.stage_id] for s in plan.stages if s.stage_id in outcomes]
        return ordered

    async def _synthesize_answer(
        self,
        user_task: str,
        plan: TaskPlan,
        stage_outcomes: list[StageOutcome],
        task_stats: dict[str, int],
    ) -> str:
        payload = {
            "user_task": user_task,
            "plan": {
                "objective": plan.objective,
                "planner_notes": plan.planner_notes,
                "task_skill_proposal": task_skill_proposal_record(plan.task_skill_proposal) if plan.task_skill_proposal else {},
                "stages": [asdict(s) for s in plan.stages],
            },
            "stage_outcomes": [asdict(o) for o in stage_outcomes],
            "rules": [
                "Summarize what was completed",
                "State failed stages clearly",
                "List key artifacts paths if any",
            ],
        }
        messages = [
            {
                "role": "system",
                "content": self.prompts.render("synth_system.md"),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=700,
                    temperature=0.2,
                    tools=None,
                ),
                timeout=self.llm_timeout_sec,
            )
            usage, usage_source = response_usage(resp, messages=messages)
            self._record_actor_metric(
                "synthesizer",
                actor_type="orchestrator_synth",
                usage=usage,
                usage_source=usage_source,
                summary="final_answer_synthesis",
            )
            answer = (resp.content or "").strip() or (resp.reasoning_content or "").strip()
            if answer and "<minimax:tool_call>" not in answer.lower() and not looks_like_error_text(answer):
                return answer
        except asyncio.TimeoutError:
            task_stats["synth_llm_timeouts"] += 1
        except Exception as e:
            append_log(self.system_log, f"SYNTH_FAIL err={e}")

        ok = [o.stage_id for o in stage_outcomes if o.success]
        fail = [o.stage_id for o in stage_outcomes if not o.success]
        return (
            f"任务已执行。成功阶段: {ok if ok else '无'}；"
            f"失败阶段: {fail if fail else '无'}。"
        )

    async def _run_specialized_plan(
        self,
        task_id: str,
        session_key: str,
        user_task: str,
        task_stats: dict[str, int],
    ) -> tuple[TaskPlan, list[StageOutcome], str]:
        spec = detect_specialized_task(user_task)
        if spec is None:
            raise ValueError("specialized route requested without a matching spec")

        plan = TaskPlan(
            objective=spec.objective,
            planner_notes=f"specialized_route:{spec.kind}",
            stages=[
                PlanStage(
                    stage_id=spec.stage_id,
                    title=spec.title,
                    description=spec.description,
                    required_skills=[],
                    depends_on=[],
                    success_criteria=spec.success_criteria,
                )
            ],
        )
        task_stats["specialized_route_hits"] += 1
        routing_mode = f"specialized:{spec.kind}"

        t0 = time.perf_counter()
        result = execute_specialized_task(spec)
        outcome = StageOutcome(
            stage_id=spec.stage_id,
            worker_id="specialized_executor",
            success=result.success,
            summary=result.summary,
            artifacts=result.artifacts,
            commands=result.commands,
            duration_sec=round(time.perf_counter() - t0, 3),
            error=result.error,
            handoff={
                "protocol_version": "orchestrator.stage.v2",
                "stage_id": spec.stage_id,
                "stage_mode": "artifact" if result.artifacts else "read_only",
                "status": "completed" if result.success else "failed",
                "summary": result.summary,
                "artifacts": result.artifacts,
                "expected_outputs": result.artifacts,
                "outputs_ready": bool(result.artifacts) or result.success,
                "validation": "unknown",
                "next_inputs": result.artifacts,
                "confirmed_facts": [],
                "last_observation": {},
                "error": result.error,
            },
        )

        broadcast = self._build_stage_broadcast(task_id, spec.stage_id, outcome, session_key=session_key)
        self._broadcast(broadcast)
        append_log(self.system_log, "STAGE_RESULT " + json.dumps(broadcast, ensure_ascii=False))
        return plan, [outcome], routing_mode

    def _prefix_plan_for_round(self, plan: TaskPlan, round_idx: int) -> TaskPlan:
        prefix = f"r{round_idx}_"
        id_map = {stage.stage_id: f"{prefix}{stage.stage_id}" for stage in plan.stages}
        stages = [
            PlanStage(
                stage_id=id_map[stage.stage_id],
                title=f"[Round {round_idx}] {stage.title}",
                description=stage.description,
                skill_group_id=stage.skill_group_id,
                required_skills=list(stage.required_skills),
                depends_on=[id_map[dep] for dep in stage.depends_on if dep in id_map],
                success_criteria=list(stage.success_criteria),
                skill_query=stage.skill_query,
                artifact_targets=list(stage.artifact_targets),
            )
            for stage in plan.stages
        ]
        notes = "; ".join(part for part in [f"round={round_idx}", plan.planner_notes] if part)
        return TaskPlan(
            objective=plan.objective,
            stages=stages,
            planner_notes=notes,
            task_skill_proposal=plan.task_skill_proposal,
        )

    def _assess_round_progress(self, plan: TaskPlan, outcomes: list[StageOutcome]) -> dict[str, Any]:
        outcome_by_stage = {out.stage_id: out for out in outcomes}
        superseded_validation_stages = {
            stage_id.rsplit("__retry", 1)[0]
            for stage_id, out in outcome_by_stage.items()
            if "__retry" in stage_id and out.success
        }
        missing_stage_ids = [stage.stage_id for stage in plan.stages if stage.stage_id not in outcome_by_stage]
        failed_stages: list[str] = []
        validation_failures: list[str] = []
        soft_validation_notes: list[str] = []
        missing_outputs: list[str] = []
        unexpected_artifacts: list[str] = []

        for stage in plan.stages:
            out = outcome_by_stage.get(stage.stage_id)
            if out is None:
                continue
            if stage.stage_id in superseded_validation_stages:
                continue
            if not out.success:
                failed_stages.append(stage.stage_id)
            handoff = out.handoff or {}
            if handoff and str(handoff.get("validation", "")).strip().lower() not in {
                "",
                "passed",
                "unknown",
                "not_required",
                "ready",
            }:
                validation_state = str(handoff.get("validation", "")).strip().lower()
                if validation_state == "soft_fail":
                    soft_validation_notes.append(stage.stage_id)
                else:
                    validation_failures.append(stage.stage_id)
            expected_outputs = resolve_stage_expected_outputs(stage, workspace=self._current_task_workspace)
            produced = {
                normalize_expected_output_path(str(path).strip())
                for path in out.artifacts
                if str(path).strip()
            }
            for expected in expected_outputs:
                if expected and expected not in produced:
                    missing_outputs.append(expected)
            if handoff.get("outputs_ready") is False:
                missing_outputs.extend(
                    [
                        normalize_expected_output_path(str(path).strip())
                        for path in handoff.get("expected_outputs", [])
                        if str(path).strip()
                    ]
                )
            for artifact in produced:
                if not artifact or str(self.workers_dir) in artifact:
                    continue
                if artifact not in expected_outputs:
                    unexpected_artifacts.append(artifact)

        missing_outputs = list(dict.fromkeys(missing_outputs))
        unexpected_artifacts = list(dict.fromkeys(unexpected_artifacts))
        made_progress = any(out.success or out.artifacts for out in outcomes)
        requires_followup = bool(missing_stage_ids or failed_stages or validation_failures or missing_outputs)
        return {
            "round_success": not requires_followup and len(outcomes) == len(plan.stages),
            "made_progress": made_progress,
            "missing_stage_ids": missing_stage_ids,
            "failed_stages": failed_stages,
            "validation_failures": validation_failures,
            "soft_validation_notes": soft_validation_notes,
            "missing_outputs": missing_outputs,
            "unexpected_artifacts": unexpected_artifacts[:12],
        }

    def _build_round_mutation_context(
        self,
        plan: TaskPlan,
        outcomes: list[StageOutcome],
        round_assessment: dict[str, Any],
    ) -> dict[str, Any]:
        def _logical_stage_id(value: str) -> str:
            text = str(value or "").strip()
            return re.sub(r"^r\d+_", "", text)

        outcome_by_stage = {out.stage_id: out for out in outcomes}
        frozen_stage_ids: list[str] = []
        mutable_stage_ids: list[str] = []
        frozen_artifacts: list[str] = []
        frozen_stage_notes: list[dict[str, Any]] = []
        for stage in plan.stages:
            outcome = outcome_by_stage.get(stage.stage_id)
            if outcome is None:
                logical_id = _logical_stage_id(stage.stage_id)
                if logical_id and logical_id not in mutable_stage_ids:
                    mutable_stage_ids.append(logical_id)
                continue
            has_validation_failure = stage.stage_id in set(round_assessment.get("validation_failures", []))
            if outcome.success and not has_validation_failure:
                logical_id = _logical_stage_id(stage.stage_id)
                if logical_id and logical_id not in frozen_stage_ids:
                    frozen_stage_ids.append(logical_id)
                frozen_artifacts.extend(
                    normalize_expected_output_path(str(path).strip())
                    for path in outcome.artifacts
                    if str(path).strip() and str(self.workers_dir) not in str(path)
                )
                frozen_stage_notes.append(
                    {
                        "stage_id": logical_id,
                        "title": stage.title,
                        "summary": self._clip_text(outcome.summary or "", 180),
                        "artifacts": [
                            Path(str(path)).name
                            for path in outcome.artifacts[:3]
                            if str(path).strip() and str(self.workers_dir) not in str(path)
                        ],
                    }
                )
            else:
                logical_id = _logical_stage_id(stage.stage_id)
                if logical_id and logical_id not in mutable_stage_ids:
                    mutable_stage_ids.append(logical_id)
        return {
            "freeze_completed_nodes": True,
            "allow_add_nodes": True,
            "allow_delete_nodes": True,
            "allow_merge_nodes": True,
            "frozen_stage_ids": frozen_stage_ids[:12],
            "mutable_stage_ids": mutable_stage_ids[:12],
            "frozen_artifacts": list(dict.fromkeys(frozen_artifacts))[:12],
            "frozen_stage_notes": frozen_stage_notes[:8],
        }

    def _derive_repair_targets(
        self,
        *,
        latest_plan: TaskPlan,
        latest_outcomes: list[StageOutcome],
        round_assessment: dict[str, Any],
    ) -> list[str]:
        plan_by_stage = {stage.stage_id: stage for stage in latest_plan.stages}
        plan_outputs = list(
            dict.fromkeys(
                path
                for stage in latest_plan.stages
                for path in resolve_stage_expected_outputs(stage, workspace=self._current_task_workspace)
                if str(path).strip()
            )
        )
        repair_targets: list[str] = []
        for path in round_assessment.get("missing_outputs", []) or []:
            normalized = normalize_expected_output_path(str(path).strip())
            repaired = repair_expected_output_candidate(normalized, plan_outputs)
            if repaired and repaired not in repair_targets:
                repair_targets.append(repaired)
        for outcome in latest_outcomes:
            handoff = outcome.handoff if isinstance(outcome.handoff, dict) else {}
            candidate_stage = plan_by_stage.get(outcome.stage_id)
            explicit_stage_outputs = (
                resolve_stage_expected_outputs(candidate_stage, workspace=self._current_task_workspace)
                if candidate_stage is not None
                else []
            )
            for path in handoff.get("expected_outputs", []) or []:
                normalized = normalize_expected_output_path(str(path).strip())
                repaired = repair_expected_output_candidate(normalized, explicit_stage_outputs)
                if repaired and repaired not in repair_targets:
                    repair_targets.append(repaired)
        return repair_targets[:6]

    def _build_stage_failure_contracts(
        self,
        *,
        latest_plan: TaskPlan,
        latest_outcomes: list[StageOutcome],
        round_assessment: dict[str, Any],
    ) -> list[dict[str, Any]]:
        plan_by_stage = {stage.stage_id: stage for stage in latest_plan.stages}
        validation_failures = set(round_assessment.get("validation_failures", []))
        contracts: list[dict[str, Any]] = []
        for outcome in latest_outcomes:
            handoff = outcome.handoff if isinstance(outcome.handoff, dict) else {}
            delivery_validation = handoff.get("delivery_bundle_validation") if isinstance(handoff.get("delivery_bundle_validation"), dict) else {}
            validation_state = str(handoff.get("validation", "")).strip().lower()
            bundle_valid = bool(delivery_validation.get("valid", not (delivery_validation.get("errors") or [])))
            if (
                outcome.success
                and outcome.stage_id not in validation_failures
                and bool(handoff.get("outputs_ready", outcome.success))
                and validation_state in {"", "passed", "unknown", "not_required", "ready", "soft_fail"}
                and (not delivery_validation or bundle_valid)
            ):
                continue
            stage = plan_by_stage.get(outcome.stage_id)
            expected_outputs = [
                Path(str(path)).name
                for path in ((handoff.get("expected_outputs") or [])[:3])
                if str(path).strip()
            ]
            observed_artifacts = [
                Path(str(path)).name
                for path in (outcome.artifacts[:3] if outcome.artifacts else [])
                if str(path).strip() and str(self.workers_dir) not in str(path)
            ]
            bundle_errors = [
                self._clip_text(item, 140)
                for item in (delivery_validation.get("errors") or [])[:3]
            ]
            contracts.append(
                {
                    "stage_id": self._clip_text(outcome.stage_id, 80),
                    "title": self._clip_text((stage.title if stage else ""), 120),
                    "error": self._clip_text(outcome.error or outcome.summary, 180),
                    "expected_outputs": expected_outputs,
                    "observed_artifacts": observed_artifacts,
                    "outputs_ready": bool(handoff.get("outputs_ready", False)),
                    "validation": self._clip_text(validation_state, 40),
                    "bundle_valid": bundle_valid,
                    "bundle_errors": bundle_errors,
                }
            )
            if len(contracts) >= 4:
                break
        return contracts

    def _build_bundle_feedback(self, outcomes: list[StageOutcome]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for outcome in outcomes:
            handoff = outcome.handoff if isinstance(outcome.handoff, dict) else {}
            delivery_validation = handoff.get("delivery_bundle_validation") if isinstance(handoff.get("delivery_bundle_validation"), dict) else {}
            bundle_exports = handoff.get("bundle_exports") if isinstance(handoff.get("bundle_exports"), list) else []
            if not delivery_validation and not bundle_exports:
                continue
            items.append(
                {
                    "stage_id": self._clip_text(outcome.stage_id, 80),
                    "bundle_valid": bool(delivery_validation.get("valid", False)),
                    "bundle_errors": [
                        self._clip_text(item, 140)
                        for item in (delivery_validation.get("errors") or [])[:4]
                    ],
                    "exported_skills": [
                        normalize_skill_name(item.get("skill_name", ""))
                        for item in bundle_exports[:3]
                        if isinstance(item, dict) and normalize_skill_name(item.get("skill_name", ""))
                    ],
                    "expected_outputs": [
                        Path(str(path)).name
                        for path in ((handoff.get("expected_outputs") or [])[:3])
                        if str(path).strip()
                    ],
                }
            )
            if len(items) >= 4:
                break
        return items

    def _build_followup_feedback_context(
        self,
        *,
        latest_plan: TaskPlan,
        latest_outcomes: list[StageOutcome],
        round_assessment: dict[str, Any],
        failure_mode: dict[str, Any],
        rewrite: dict[str, Any],
        round_framework: str,
    ) -> dict[str, Any]:
        followup_mode = failure_mode["mode"] if failure_mode["mode"] in {"execution_repair", "replan_new_session", "blocked"} else "continue"
        failed_stage_contracts = self._build_stage_failure_contracts(
            latest_plan=latest_plan,
            latest_outcomes=latest_outcomes,
            round_assessment=round_assessment,
        )
        bundle_feedback = self._build_bundle_feedback(latest_outcomes)
        repair_targets = self._derive_repair_targets(
            latest_plan=latest_plan,
            latest_outcomes=latest_outcomes,
            round_assessment=round_assessment,
        )
        return {
            "mode": followup_mode,
            "reasons": failure_mode.get("reasons", [])[:6],
            "planning_signals": failure_mode.get("planning_signals", [])[:4],
            "execution_signals": failure_mode.get("execution_signals", [])[:4],
            "carry_forward_facts": rewrite.get("carry_forward_facts", [])[:6],
            "open_questions": rewrite.get("open_questions", [])[:4],
            "previous_task_skill_proposal": task_skill_proposal_record(latest_plan.task_skill_proposal) if latest_plan.task_skill_proposal else {},
            "failed_stage_contracts": failed_stage_contracts,
            "bundle_feedback": bundle_feedback,
            "repair_targets": repair_targets,
            "repair_priority": (
                "repair_failed_artifact_and_bundle_first"
                if failed_stage_contracts or bundle_feedback
                else ""
            ),
            "mutation_context": self._build_round_mutation_context(latest_plan, latest_outcomes, round_assessment),
            "round_framework": round_framework,
        }

    def _compact_planner_feedback_context(self, feedback_context: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(feedback_context, dict) or not feedback_context:
            return {}
        previous_scope = feedback_context.get("previous_task_skill_proposal") if isinstance(feedback_context.get("previous_task_skill_proposal"), dict) else {}
        mutation = feedback_context.get("mutation_context") if isinstance(feedback_context.get("mutation_context"), dict) else {}
        repair_candidate_outputs = list(
            dict.fromkeys(
                normalize_expected_output_path(str(path).strip())
                for item in [
                    *(feedback_context.get("failed_stage_contracts") or []),
                    *(feedback_context.get("bundle_feedback") or []),
                ]
                if isinstance(item, dict)
                for path in (item.get("expected_outputs") or [])[:4]
                if str(path).strip()
            )
        )
        compact: dict[str, Any] = {
            "mode": self._clip_text(feedback_context.get("mode", ""), 40),
            "reasons": self._normalize_string_list(feedback_context.get("reasons"), 4, item_limit=140),
            "execution_signals": self._normalize_string_list(feedback_context.get("execution_signals"), 3, item_limit=120),
            "planning_signals": self._normalize_string_list(feedback_context.get("planning_signals"), 2, item_limit=120),
            "carry_forward_facts": self._normalize_string_list(feedback_context.get("carry_forward_facts"), 4, item_limit=140),
            "open_questions": self._normalize_string_list(feedback_context.get("open_questions"), 3, item_limit=120),
            "repair_priority": self._clip_text(feedback_context.get("repair_priority", ""), 120),
            "repair_targets": list(
                dict.fromkeys(
                    repair_expected_output_candidate(
                        normalize_expected_output_path(str(path).strip()),
                        repair_candidate_outputs,
                    )
                    or ""
                    for path in (feedback_context.get("repair_targets") or [])[:4]
                    if str(path).strip()
                )
            ),
            "previous_task_skill_proposal": {
                "allowed_skills": self._normalize_string_list(previous_scope.get("allowed_skills"), 4, item_limit=80),
                "group_ids": self._normalize_string_list(previous_scope.get("group_ids"), 4, item_limit=80),
            },
            "failed_stage_contracts": [
                {
                    "stage_id": self._clip_text(item.get("stage_id", ""), 80),
                    "title": self._clip_text(item.get("title", ""), 120),
                    "error": self._clip_text(item.get("error", ""), 160),
                    "expected_outputs": [Path(str(path)).name for path in (item.get("expected_outputs") or [])[:3]],
                    "observed_artifacts": [Path(str(path)).name for path in (item.get("observed_artifacts") or [])[:3]],
                    "outputs_ready": bool(item.get("outputs_ready", False)),
                    "validation": self._clip_text(item.get("validation", ""), 40),
                    "bundle_valid": bool(item.get("bundle_valid", False)),
                    "bundle_errors": self._normalize_string_list(item.get("bundle_errors"), 3, item_limit=140),
                }
                for item in (feedback_context.get("failed_stage_contracts") or [])[:4]
                if isinstance(item, dict)
            ],
            "bundle_feedback": [
                {
                    "stage_id": self._clip_text(item.get("stage_id", ""), 80),
                    "bundle_valid": bool(item.get("bundle_valid", False)),
                    "bundle_errors": self._normalize_string_list(item.get("bundle_errors"), 4, item_limit=140),
                    "exported_skills": self._normalize_string_list(item.get("exported_skills"), 3, item_limit=80),
                    "expected_outputs": [Path(str(path)).name for path in (item.get("expected_outputs") or [])[:3]],
                }
                for item in (feedback_context.get("bundle_feedback") or [])[:4]
                if isinstance(item, dict)
            ],
            "mutation_context": {
                "freeze_completed_nodes": bool(mutation.get("freeze_completed_nodes")),
                "allow_add_nodes": bool(mutation.get("allow_add_nodes", True)),
                "allow_delete_nodes": bool(mutation.get("allow_delete_nodes", True)),
                "allow_merge_nodes": bool(mutation.get("allow_merge_nodes", True)),
                "frozen_stage_ids": self._normalize_string_list(mutation.get("frozen_stage_ids"), 8, item_limit=80),
                "mutable_stage_ids": self._normalize_string_list(mutation.get("mutable_stage_ids"), 8, item_limit=80),
                "frozen_artifacts": [Path(str(path)).name for path in (mutation.get("frozen_artifacts") or [])[:4] if str(path).strip()],
                "frozen_stage_notes": [
                    {
                        "stage_id": self._clip_text(item.get("stage_id", ""), 80),
                        "summary": self._clip_text(item.get("summary", ""), 140),
                        "artifacts": [Path(str(path)).name for path in (item.get("artifacts") or [])[:2]],
                    }
                    for item in (mutation.get("frozen_stage_notes") or [])[:4]
                    if isinstance(item, dict)
                ],
            },
            "round_framework": self._clip_text(feedback_context.get("round_framework", ""), 60),
        }
        compact["repair_targets"] = [path for path in compact["repair_targets"] if path]
        return {key: value for key, value in compact.items() if value not in ("", [], {}, None)}

    def _compact_planner_loop_context(self, loop_context: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if not isinstance(loop_context, list):
            return []
        compact: list[dict[str, Any]] = []
        for item in loop_context[-2:]:
            if not isinstance(item, dict):
                continue
            plan = item.get("plan") if isinstance(item.get("plan"), dict) else {}
            outcomes = item.get("outcomes") if isinstance(item.get("outcomes"), list) else []
            compact.append(
                {
                    "round": int(item.get("round", 0) or 0),
                    "task": self._clip_text(item.get("task", ""), 180),
                    "plan_stage_ids": [
                        self._clip_text(stage.get("stage_id", ""), 80)
                        for stage in (plan.get("stages") or [])[:5]
                        if isinstance(stage, dict)
                    ],
                    "failed_stage_ids": [
                        self._clip_text(outcome.get("stage_id", ""), 80)
                        for outcome in outcomes[:6]
                        if isinstance(outcome, dict) and not bool(outcome.get("success", False))
                    ][:3],
                }
            )
        return compact

    @staticmethod
    def _looks_like_same_artifact_family(expected_output: str, actual_artifact: str) -> bool:
        expected_name = Path(str(expected_output or "")).name.rstrip(".").lower()
        actual_name = Path(str(actual_artifact or "")).name.rstrip(".").lower()
        if not expected_name or not actual_name:
            return False
        expected_stem = Path(expected_name).stem.lower()
        actual_stem = Path(actual_name).stem.lower()
        return (
            expected_name == actual_name
            or expected_name.startswith(actual_stem)
            or actual_name.startswith(expected_stem)
            or expected_stem == actual_stem
        )

    def _classify_followup_failure_mode(
        self,
        plan: TaskPlan,
        outcomes: list[StageOutcome],
        round_assessment: dict[str, Any],
    ) -> dict[str, Any]:
        if round_assessment.get("round_success"):
            return {
                "mode": "complete",
                "reasons": [],
                "planning_signals": [],
                "execution_signals": [],
            }

        planning_signals: list[str] = []
        execution_signals: list[str] = []
        runtime_signals: list[str] = []
        artifact_contract_drifts: list[str] = []

        if round_assessment.get("missing_stage_ids"):
            planning_signals.append("plan left unresolved stages")

        for expected in round_assessment.get("missing_outputs", []):
            for actual in round_assessment.get("unexpected_artifacts", []):
                if self._looks_like_same_artifact_family(expected, actual):
                    artifact_contract_drifts.append(f"{expected} != {actual}")

        if artifact_contract_drifts:
            planning_signals.append("artifact contract drift: " + "; ".join(artifact_contract_drifts[:3]))
        elif round_assessment.get("unexpected_artifacts") and round_assessment.get("missing_outputs"):
            planning_signals.append("unexpected artifacts replaced required outputs")

        if round_assessment.get("failed_stages"):
            execution_signals.append("failed stages: " + ", ".join(round_assessment["failed_stages"][:4]))
        if round_assessment.get("validation_failures"):
            execution_signals.append("validation failures: " + ", ".join(round_assessment["validation_failures"][:4]))
        runtime_fault_stages = [
            out.stage_id
            for out in outcomes
            if not out.success and looks_like_runtime_fault(out.error)
        ]
        if runtime_fault_stages:
            runtime_signals.append("runtime faults: " + ", ".join(runtime_fault_stages[:4]))

        if runtime_signals and not planning_signals:
            mode = "blocked"
        elif planning_signals and (not execution_signals or artifact_contract_drifts):
            mode = "replan_new_session"
        elif execution_signals:
            mode = "execution_repair"
        else:
            mode = "blocked"

        reasons = [*planning_signals, *execution_signals, *runtime_signals][:6]
        return {
            "mode": mode,
            "reasons": reasons,
            "planning_signals": planning_signals,
            "execution_signals": execution_signals,
            "runtime_signals": runtime_signals,
        }

    def _spawn_followup_restart_session(
        self,
        *,
        base_session_key: str,
        original_task: str,
        current_task: str,
        round_assessment: dict[str, Any],
        failure_mode: dict[str, Any],
    ) -> tuple[str, str]:
        restart_key = f"{base_session_key}::restart::{uuid.uuid4().hex[:6]}"
        previous_state = self._load_session_state(base_session_key)
        summary = "Planning restart due to: " + "; ".join(failure_mode.get("reasons", [])[:3])
        next_state = self._default_session_state(restart_key)
        next_state["current_focus"] = self._clip_text("Restart after planning failure", 120)
        next_state["active_facts"] = self._normalize_string_list(
            [
                summary,
                f"Original task: {self._clip_text(original_task, 180)}",
                f"Last attempted task: {self._clip_text(current_task, 180)}",
                *previous_state.get("active_facts", [])[:3],
            ],
            self.session_active_fact_limit,
        )
        next_state["open_loops"] = self._normalize_string_list(
            [
                *[
                    f"Avoid repeat: {reason}"
                    for reason in failure_mode.get("reasons", [])[:3]
                ],
                *[
                    f"Missing output: {path}"
                    for path in round_assessment.get("missing_outputs", [])[:2]
                ],
            ],
            self.session_active_fact_limit,
        )
        next_state["recent_task_briefs"] = previous_state.get("recent_task_briefs", [])[:2]
        next_state["worker_registry"] = []
        next_state["bundle_registry"] = previous_state.get("bundle_registry", [])[:12]

        session = self.sessions.get_or_create(restart_key)
        session.metadata["orchestrator_session_state"] = next_state
        session.add_message(
            role="assistant",
            content=(
                summary
                + "\nAvoid repeating the earlier plan mistakes. Re-plan from the original task, but keep these failure reasons in mind."
            ),
        )
        self.sessions.save(session)
        self._session_state_path(restart_key).write_text(json.dumps(next_state, ensure_ascii=False, indent=2), encoding="utf-8")
        return restart_key, summary

    async def _run_followup_rounds(
        self,
        *,
        task_id: str,
        session_key: str,
        original_task: str,
        base_plan: TaskPlan,
        base_outcomes: list[StageOutcome],
        task_stats: dict[str, int],
    ) -> tuple[TaskPlan, list[StageOutcome], dict[str, Any]]:
        aggregate_plan = TaskPlan(
            objective=base_plan.objective,
            stages=list(base_plan.stages),
            planner_notes=base_plan.planner_notes,
            task_skill_proposal=base_plan.task_skill_proposal,
        )
        aggregate_outcomes = list(base_outcomes)
        latest_plan = base_plan
        latest_outcomes = base_outcomes
        current_task = original_task
        current_session_key = session_key
        restart_sessions: list[dict[str, Any]] = []
        rounds = [
            {
                "round": 1,
                "task": current_task,
                "plan": {
                    "objective": base_plan.objective,
                    "planner_notes": base_plan.planner_notes,
                    "stages": [asdict(stage) for stage in base_plan.stages],
                },
                "outcomes": [asdict(outcome) for outcome in base_outcomes],
            }
        ]
        last_rewrite = {
            "status": "complete" if self._assess_round_progress(base_plan, base_outcomes)["round_success"] else "blocked",
            "completion_summary": "",
            "next_task": "",
            "carry_forward_facts": [],
            "open_questions": [],
        }
        self._emit_task_progress(
            task_id,
            {
                "phase": "followup_start",
                "session_key": session_key,
                "followup_round": 1,
                "followup_mode": "initial_assessment",
            },
        )

        for round_idx in range(2, self.post_validation_max_rounds + 1):
            latest_assessment = self._assess_round_progress(latest_plan, latest_outcomes)
            failure_mode = self._classify_followup_failure_mode(latest_plan, latest_outcomes, latest_assessment)
            self._emit_task_progress(
                task_id,
                {
                    "phase": "followup_rewrite",
                    "session_key": current_session_key,
                    "followup_round": round_idx - 1,
                    "followup_mode": failure_mode["mode"],
                    "assessment": {
                        "missing_stage_ids": latest_assessment.get("missing_stage_ids", [])[:6],
                        "failed_stages": latest_assessment.get("failed_stages", [])[:6],
                        "validation_failures": latest_assessment.get("validation_failures", [])[:6],
                        "missing_outputs": latest_assessment.get("missing_outputs", [])[:6],
                    },
                },
            )
            if failure_mode["mode"] == "replan_new_session":
                task_stats["followup_planning_restarts"] += 1
                restart_session_key, restart_summary = self._spawn_followup_restart_session(
                    base_session_key=current_session_key,
                    original_task=original_task,
                    current_task=current_task,
                    round_assessment=latest_assessment,
                    failure_mode=failure_mode,
                )
                restart_sessions.append(
                    {
                        "round": round_idx - 1,
                        "from_session_key": current_session_key,
                        "restart_session_key": restart_session_key,
                        "summary": restart_summary,
                        "reasons": failure_mode.get("reasons", []),
                    }
                )
                rewrite = {
                    "status": "continue",
                    "completion_summary": restart_summary,
                    "next_task": original_task,
                    "carry_forward_facts": failure_mode.get("reasons", []),
                    "open_questions": latest_assessment.get("missing_outputs", [])[:4],
                    "followup_mode": "replan_new_session",
                    "restart_session_key": restart_session_key,
                }
            else:
                if failure_mode["mode"] == "execution_repair":
                    task_stats["followup_execution_repairs"] += 1
                rewrite = await self._rewrite_loop_task(
                    current_session_key,
                    original_task,
                    current_task,
                    rounds,
                    latest_plan,
                    latest_outcomes,
                    task_stats,
                )
                rewrite["followup_mode"] = failure_mode["mode"]
            last_rewrite = rewrite
            append_log(
                self.system_log,
                f"FOLLOWUP_REWRITE task={task_id} round={round_idx - 1} status={rewrite['status']} next_task={rewrite['next_task'][:180]}",
            )
            if rewrite["status"] == "complete":
                break
            if rewrite["status"] != "continue" or not rewrite["next_task"]:
                break

            current_task = rewrite["next_task"]
            if rewrite.get("restart_session_key"):
                current_session_key = str(rewrite.get("restart_session_key") or current_session_key)
            followup_mode = str(rewrite.get("followup_mode", "")).strip().lower()
            feedback_context = self._build_followup_feedback_context(
                latest_plan=latest_plan,
                latest_outcomes=latest_outcomes,
                round_assessment=latest_assessment,
                failure_mode=failure_mode,
                rewrite=rewrite,
                round_framework="dag_followup",
            )
            if followup_mode in {"execution_repair", "replan_new_session"}:
                archetype = TaskArchetypeDecision(
                    task_type="pipeline_workflow",
                    routing_mode="planner_dag",
                    confidence="high",
                    rationale=f"followup_{followup_mode}",
                    orchestration_pattern="repair_workflow" if followup_mode == "execution_repair" else "restart_replan_workflow",
                    planner_scope="fixed_dag",
                    stage_count_hint=3,
                    validation_mode="strict",
                    source="code",
                )
            else:
                archetype = await self._classify_task_archetype(current_session_key, current_task, task_stats)
            if archetype.task_type == "simple_task":
                next_skill_proposal = (
                    latest_plan.task_skill_proposal
                    if followup_mode == "execution_repair" and latest_plan.task_skill_proposal is not None
                    else await self._propose_task_skills(
                        current_session_key,
                        current_task,
                        task_stats,
                        task_archetype="simple_task",
                        feedback_context=feedback_context,
                    )
                )
                next_plan = self._simple_plan(
                    current_task,
                    f"followup:{rewrite['completion_summary'] or 'rewrite'}",
                    task_skill_proposal=next_skill_proposal,
                )
            else:
                next_task_type = "pipeline_workflow" if archetype.task_type == "pipeline_workflow" else "exploratory_loop"
                next_skill_proposal = (
                    latest_plan.task_skill_proposal
                    if followup_mode == "execution_repair" and latest_plan.task_skill_proposal is not None
                    else await self._propose_task_skills(
                        current_session_key,
                        current_task,
                        task_stats,
                        task_archetype=next_task_type,
                        feedback_context=feedback_context,
                    )
                )
                try:
                    next_plan = await self._plan_task(
                        current_session_key,
                        current_task,
                        task_stats,
                        task_archetype=next_task_type,
                        planning_policy={
                            "planner_scope": archetype.planner_scope,
                            "stage_count_hint": archetype.stage_count_hint,
                            "validation_mode": archetype.validation_mode,
                        },
                        task_skill_proposal=next_skill_proposal,
                        base_plan=latest_plan,
                        loop_context=rounds,
                        feedback_context=feedback_context,
                    )
                except PlannerHumanReactRequired as exc:
                    human_react_payload = self._human_react_payload(current_session_key, current_task, exc)
                    return aggregate_plan, aggregate_outcomes, {
                        "rounds": rounds,
                        "final_status": "blocked",
                        "last_rewrite": {
                            **rewrite,
                            "status": "blocked",
                            "human_react_required": human_react_payload,
                        },
                        "restart_sessions": restart_sessions,
                        "human_react_required": human_react_payload,
                    }
            prefixed_plan = self._prefix_plan_for_round(next_plan, round_idx)
            session_context = self._build_session_context_payload(current_session_key)
            session_context["loop_context"] = {
                "round_index": round_idx,
                "max_rounds": self.post_validation_max_rounds,
                "original_task": original_task,
                "current_task": current_task,
                "prior_rounds": rounds[-2:],
                "active_session_key": current_session_key,
            }
            session_context["feedback_context"] = feedback_context
            next_outcomes = await self._run_plan(
                task_id,
                prefixed_plan,
                task_stats,
                session_context=session_context,
            )
            aggregate_plan.stages.extend(prefixed_plan.stages)
            aggregate_outcomes.extend(next_outcomes)
            latest_plan = prefixed_plan
            latest_outcomes = next_outcomes
            rounds.append(
                {
                    "round": round_idx,
                    "task": current_task,
                    "plan": {
                        "objective": prefixed_plan.objective,
                        "planner_notes": prefixed_plan.planner_notes,
                        "stages": [asdict(stage) for stage in prefixed_plan.stages],
                    },
                    "outcomes": [asdict(outcome) for outcome in next_outcomes],
                }
            )

        final_assessment = self._assess_round_progress(latest_plan, latest_outcomes)
        final_status = last_rewrite.get("status", "")
        if final_assessment["round_success"]:
            final_status = "complete"
        elif not final_status or final_status == "blocked":
            final_status = "blocked"
        aggregate_plan.planner_notes = "; ".join(
            part
            for part in [
                aggregate_plan.planner_notes,
                f"post_validation_rounds={len(rounds)}",
                f"post_validation_status={final_status}",
            ]
            if part
        )
        return aggregate_plan, aggregate_outcomes, {
            "rounds": rounds,
            "final_status": final_status,
            "latest_round_assessment": final_assessment,
            "last_rewrite": last_rewrite,
            "restart_sessions": restart_sessions,
            "final_session_key": current_session_key,
        }

    async def _repair_loop_rewrite_json(self, raw_text: str, reasoning_text: str, task_stats: dict[str, int]) -> dict[str, Any] | None:
        prompt = {
            "raw_output": raw_text,
            "reasoning_context": reasoning_text,
            "required_schema": {
                "status": "complete | continue | blocked",
                "completion_summary": "string",
                "next_task": "string",
                "carry_forward_facts": ["string"],
                "open_questions": ["string"],
            },
            "rules": ["Return strict JSON only", "Drop unsupported fields"],
        }
        messages = [
            {"role": "system", "content": "Repair the loop rewrite output into strict JSON."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ]
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=300,
                    temperature=0.0,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=self.llm_timeout_sec,
            )
            repaired_content, repaired_reasoning = response_text_parts(resp)
            return parse_json_obj(repaired_content) or parse_json_obj(repaired_reasoning)
        except asyncio.TimeoutError:
            task_stats["loop_rewrite_timeouts"] += 1
            return None
        except Exception:
            return None

    async def _rewrite_loop_task(
        self,
        session_key: str,
        original_task: str,
        current_task: str,
        rounds: list[dict[str, Any]],
        latest_plan: TaskPlan,
        latest_outcomes: list[StageOutcome],
        task_stats: dict[str, int],
    ) -> dict[str, Any]:
        round_assessment = self._assess_round_progress(latest_plan, latest_outcomes)
        payload = {
            "session_context": self._build_session_context_payload(session_key),
            "original_task": original_task,
            "current_task": current_task,
            "prior_rounds": rounds[-2:],
            "round_assessment": round_assessment,
            "latest_round": {
                "plan": {
                    "objective": latest_plan.objective,
                    "planner_notes": latest_plan.planner_notes,
                    "stages": [asdict(stage) for stage in latest_plan.stages],
                },
                "stage_outcomes": [asdict(outcome) for outcome in latest_outcomes],
            },
            "required_output_schema": {
                "status": "complete | continue | blocked",
                "completion_summary": "string",
                "next_task": "string",
                "carry_forward_facts": ["string"],
                "open_questions": ["string"],
            },
            "rules": [
                "If the original task is satisfied, return status=complete",
                "If progress was made but work remains, return status=continue with a narrower next_task",
                "If new artifacts, failed validations, or missing outputs materially change the remaining work, reflect that in next_task",
                "Use actual outcomes and artifacts, not speculation",
                "Return strict JSON only",
            ],
        }
        messages = [
            {"role": "system", "content": self.prompts.render("loop_rewrite_system.md")},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        raw = ""
        reasoning_text = ""
        parsed: dict[str, Any] | None = None
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.loop_rewrite_max_tokens,
                    temperature=self.loop_rewrite_temperature,
                    tools=None,
                    response_format={"type": "json_object"},
                ),
                timeout=self.llm_timeout_sec,
            )
            usage, usage_source = response_usage(resp, messages=messages)
            self._record_actor_metric(
                "loop_rewriter",
                actor_type="orchestrator_followup",
                usage=usage,
                usage_source=usage_source,
                summary=f"session={session_key}",
            )
            raw, reasoning_text = response_text_parts(resp)
            parsed = parse_json_obj(raw)
            if not parsed and reasoning_text:
                parsed = parse_json_obj(reasoning_text)
        except asyncio.TimeoutError:
            task_stats["loop_rewrite_timeouts"] += 1
        except Exception as e:
            append_log(self.system_log, f"LOOP_REWRITE_FAIL err={e}")

        if not parsed:
            task_stats["loop_rewrite_parse_failures"] += 1
            task_stats["loop_rewrite_attempts"] += 1
            parsed = await self._repair_loop_rewrite_json(raw, reasoning_text, task_stats)
            if parsed:
                task_stats["loop_rewrite_success"] += 1

        if not parsed:
            success = round_assessment["round_success"]
            return {
                "status": "complete" if success else ("continue" if round_assessment["made_progress"] else "blocked"),
                "completion_summary": "fallback loop assessment",
                "next_task": current_task if not success and round_assessment["made_progress"] else "",
                "carry_forward_facts": [],
                "open_questions": round_assessment["missing_outputs"][:4],
            }
        status = str(parsed.get("status", "")).strip().lower()
        if status not in {"complete", "continue", "blocked"}:
            status = "blocked"
        return {
            "status": status,
            "completion_summary": self._clip_text(parsed.get("completion_summary"), 260),
            "next_task": self._clip_text(parsed.get("next_task"), 300),
            "carry_forward_facts": self._normalize_string_list(parsed.get("carry_forward_facts"), 6),
            "open_questions": self._normalize_string_list(parsed.get("open_questions"), 4),
        }

    async def _run_exploratory_loop(
        self,
        task_id: str,
        session_key: str,
        user_task: str,
        task_stats: dict[str, int],
    ) -> tuple[TaskPlan, list[StageOutcome], str]:
        task_stats["exploratory_loop_hits"] += 1
        aggregate_plan = TaskPlan(objective=user_task, stages=[], planner_notes="archetype=exploratory_loop")
        aggregate_outcomes: list[StageOutcome] = []
        rounds: list[dict[str, Any]] = []
        current_task = user_task
        routing_mode = "planner_loop"
        current_task_type = "exploratory_loop"
        feedback_context: dict[str, Any] | None = None
        base_plan_for_diff: TaskPlan | None = None
        self._emit_task_progress(
            task_id,
            {
                "phase": "exploratory_start",
                "session_key": session_key,
                "round_index": 0,
                "round_framework": "exploratory_loop",
            },
        )

        for round_idx in range(1, self.exploratory_loop_max_rounds + 1):
            self._emit_task_progress(
                task_id,
                {
                    "phase": "exploratory_round_planning",
                    "session_key": session_key,
                    "round_index": round_idx,
                    "round_framework": "exploratory_loop" if current_task_type == "exploratory_loop" else "dag_followup",
                    "current_task_excerpt": self._clip_text(current_task, 220),
                },
            )
            round_skill_proposal = await self._propose_task_skills(
                session_key,
                current_task,
                task_stats,
                task_archetype=current_task_type,
                feedback_context=feedback_context,
            )
            try:
                round_plan = await self._plan_task(
                    session_key,
                    current_task,
                    task_stats,
                    task_archetype=current_task_type,
                    planning_policy=self._default_planning_policy(current_task_type, current_task),
                    task_skill_proposal=round_skill_proposal,
                    base_plan=base_plan_for_diff,
                    loop_context=rounds,
                    feedback_context=feedback_context,
                )
            except PlannerHumanReactRequired as exc:
                aggregate_plan.planner_notes = "archetype=exploratory_loop; status=human_react_required"
                aggregate_plan.task_skill_proposal = round_skill_proposal
                blocked_stage = StageOutcome(
                    stage_id=f"r{round_idx}_planning_blocked",
                    worker_id="orchestrator",
                    success=False,
                    summary="planner blocked and needs human clarification",
                    artifacts=[],
                    commands=[],
                    duration_sec=0.0,
                    error=self._human_react_message(self._human_react_payload(session_key, current_task, exc)),
                    handoff={"human_react_required": self._human_react_payload(session_key, current_task, exc)},
                )
                aggregate_outcomes.append(blocked_stage)
                return aggregate_plan, aggregate_outcomes, routing_mode
            prefixed_plan = self._prefix_plan_for_round(round_plan, round_idx)
            session_context = self._build_session_context_payload(session_key)
            session_context["loop_context"] = {
                "round_index": round_idx,
                "max_rounds": self.exploratory_loop_max_rounds,
                "original_task": user_task,
                "current_task": current_task,
                "prior_rounds": rounds[-2:],
                "round_framework": "exploratory_loop" if current_task_type == "exploratory_loop" else "dag_followup",
            }
            if feedback_context:
                session_context["feedback_context"] = feedback_context
            round_outcomes = await self._run_plan(
                task_id,
                prefixed_plan,
                task_stats,
                session_context=session_context,
            )
            aggregate_plan.stages.extend(prefixed_plan.stages)
            aggregate_outcomes.extend(round_outcomes)
            round_summary = {
                "round": round_idx,
                "task": current_task,
                "plan": {
                    "objective": prefixed_plan.objective,
                    "planner_notes": prefixed_plan.planner_notes,
                    "stages": [asdict(stage) for stage in prefixed_plan.stages],
                },
                "outcomes": [asdict(outcome) for outcome in round_outcomes],
            }
            rounds.append(round_summary)
            append_log(
                self.system_log,
                f"LOOP_ROUND task={task_id} round={round_idx} stages={len(round_outcomes)} current_task={current_task[:180]}",
            )
            round_assessment = self._assess_round_progress(prefixed_plan, round_outcomes)
            failure_mode = self._classify_followup_failure_mode(prefixed_plan, round_outcomes, round_assessment)
            rewrite = await self._rewrite_loop_task(
                session_key,
                user_task,
                current_task,
                rounds,
                prefixed_plan,
                round_outcomes,
                task_stats,
            )
            if rewrite["status"] == "complete":
                aggregate_plan.planner_notes = (
                    f"archetype=exploratory_loop; rounds={round_idx}; status=complete; "
                    f"last_summary={rewrite['completion_summary']}"
                )
                return aggregate_plan, aggregate_outcomes, routing_mode
            if rewrite["status"] != "continue" or not rewrite["next_task"]:
                aggregate_plan.planner_notes = (
                    f"archetype=exploratory_loop; rounds={round_idx}; status={rewrite['status']}; "
                    f"last_summary={rewrite['completion_summary']}"
                )
                return aggregate_plan, aggregate_outcomes, routing_mode
            current_task = rewrite["next_task"]
            feedback_context = self._build_followup_feedback_context(
                latest_plan=prefixed_plan,
                latest_outcomes=round_outcomes,
                round_assessment=round_assessment,
                failure_mode=failure_mode,
                rewrite=rewrite,
                round_framework="dag_followup",
            )
            self._emit_task_progress(
                task_id,
                {
                    "phase": "exploratory_round_rewrite",
                    "session_key": session_key,
                    "round_index": round_idx,
                    "round_framework": "dag_followup",
                    "rewrite": {
                        "status": rewrite.get("status", ""),
                        "next_task": self._clip_text(rewrite.get("next_task", ""), 180),
                    },
                    "mutation_context": feedback_context.get("mutation_context", {}),
                },
            )
            current_task_type = "pipeline_workflow"
            base_plan_for_diff = prefixed_plan
            routing_mode = "planner_dag"

        aggregate_plan.planner_notes = (
            f"archetype=exploratory_loop; rounds={self.exploratory_loop_max_rounds}; status=max_rounds_reached"
        )
        return aggregate_plan, aggregate_outcomes, routing_mode

    async def plan_task_preview(self, session_key: str, user_task: str) -> PlanningPreview:
        task_stats = self._new_task_stats()
        routing_decision: dict[str, Any]
        routing_mode = "blocked:preview"
        feedback_repair_turn = self._looks_like_feedback_repair_turn(session_key, user_task)
        feedback_context = self._classify_feedback_turn_mode(session_key, user_task) if feedback_repair_turn else None
        temp_cache_hit = None if feedback_repair_turn else self._match_temp_skill_cache(session_key, user_task)
        temp_base_plan = None
        if temp_cache_hit is not None:
            temp_base_plan = self._temp_skill_plan_from_entry(temp_cache_hit["entry"])
            if temp_base_plan is not None:
                feedback_context = {
                    "mode": "temp_skill_reuse",
                    "reasons": ["temp_skill_cache_hit"],
                    "previous_task_skill_proposal": temp_cache_hit["entry"].get("task_skill_proposal", {}),
                    "mutation_context": temp_cache_hit["entry"].get("mutation_context", {}),
                    "temp_skill_hit": {
                        "cache_id": temp_cache_hit["entry"].get("cache_id", ""),
                        "source_task_id": temp_cache_hit["entry"].get("source_task_id", ""),
                        "score": temp_cache_hit.get("score", 0.0),
                        "matched_terms": temp_cache_hit.get("matched_terms", []),
                        "artifacts": temp_cache_hit["entry"].get("artifacts", [])[:4],
                        "skills": temp_cache_hit["entry"].get("skills", [])[:4],
                    },
                }
        spec = detect_specialized_task(user_task) if self.enable_specialized_routes else None
        if spec is not None:
            routing_mode = f"specialized:{spec.kind}"
            routing_decision = {
                "task_type": "specialized",
                "routing_mode": routing_mode,
                "confidence": "high",
                "rationale": f"specialized_route:{spec.kind}",
                "orchestration_pattern": "deterministic specialized executor",
                "source": "code",
            }
            plan = TaskPlan(
                objective=spec.objective,
                planner_notes=f"specialized_route:{spec.kind}",
                stages=[
                    PlanStage(
                        stage_id=spec.stage_id,
                        title=spec.title,
                        description=spec.description,
                        required_skills=[],
                        depends_on=[],
                        success_criteria=spec.success_criteria,
                    )
                ],
            )
            task_stats["specialized_route_hits"] += 1
        else:
            try:
                if temp_base_plan is not None:
                    archetype = TaskArchetypeDecision(
                        task_type="pipeline_workflow",
                        routing_mode="planner_dag",
                        confidence="high",
                        rationale="temp_skill_cache_reuse",
                        orchestration_pattern="graph_cache_reuse",
                        planner_scope="fixed_dag",
                        stage_count_hint=max(3, min(6, len(temp_base_plan.stages) + 1)),
                        validation_mode="strict",
                        source="code",
                    )
                elif feedback_repair_turn:
                    archetype = TaskArchetypeDecision(
                        task_type="pipeline_workflow",
                        routing_mode="planner_dag",
                        confidence="high",
                        rationale="session_feedback_repair",
                        orchestration_pattern="repair_workflow",
                        planner_scope="fixed_dag",
                        stage_count_hint=3,
                        validation_mode="strict",
                        source="code",
                    )
                else:
                    archetype = await self._classify_task_archetype(session_key, user_task, task_stats)
                routing_decision = asdict(archetype)
                routing_decision["feedback_repair_turn"] = feedback_repair_turn
                if feedback_context:
                    routing_decision["feedback_context"] = feedback_context
                if temp_cache_hit is not None:
                    routing_decision["temp_skill_hit"] = feedback_context.get("temp_skill_hit", {})
                if archetype.task_type == "simple_task":
                    task_stats["simple_route_hits"] += 1
                    routing_mode = f"{archetype.routing_mode}:{archetype.confidence}"
                    skill_proposal = self._session_task_skill_proposal(session_key) if feedback_repair_turn else None
                    if skill_proposal is None:
                        skill_proposal = await self._propose_task_skills(
                            session_key,
                            user_task,
                            task_stats,
                            task_archetype="simple_task",
                            feedback_context=feedback_context,
                        )
                    routing_decision["task_skill_proposal"] = compact_task_skill_proposal(skill_proposal)
                    plan = self._simple_plan(user_task, archetype.rationale, task_skill_proposal=skill_proposal)
                elif archetype.task_type == "exploratory_loop":
                    task_stats["exploratory_loop_hits"] += 1
                    routing_mode = f"{archetype.routing_mode}:{archetype.confidence}"
                    skill_proposal = await self._propose_task_skills(
                        session_key,
                        user_task,
                        task_stats,
                        task_archetype="exploratory_loop",
                        feedback_context=feedback_context,
                    )
                    routing_decision["task_skill_proposal"] = compact_task_skill_proposal(skill_proposal)
                    plan = await self._plan_task(
                        session_key,
                        user_task,
                        task_stats,
                        task_archetype="exploratory_loop",
                        planning_policy={
                            "planner_scope": archetype.planner_scope,
                            "stage_count_hint": archetype.stage_count_hint,
                            "validation_mode": archetype.validation_mode,
                        },
                        task_skill_proposal=skill_proposal,
                        feedback_context=feedback_context,
                    )
                else:
                    task_stats["pipeline_route_hits"] += 1
                    routing_mode = f"{archetype.routing_mode}:{archetype.confidence}"
                    skill_proposal = (
                        temp_base_plan.task_skill_proposal
                        if temp_base_plan is not None and temp_base_plan.task_skill_proposal is not None
                        else (self._session_task_skill_proposal(session_key) if feedback_repair_turn else None)
                    )
                    if skill_proposal is None:
                        skill_proposal = await self._propose_task_skills(
                            session_key,
                            user_task,
                            task_stats,
                            task_archetype="pipeline_workflow",
                            feedback_context=feedback_context,
                        )
                    routing_decision["task_skill_proposal"] = compact_task_skill_proposal(skill_proposal)
                    plan = await self._plan_task(
                        session_key,
                        user_task,
                        task_stats,
                        task_archetype="pipeline_workflow",
                        planning_policy={
                            "planner_scope": archetype.planner_scope,
                            "stage_count_hint": archetype.stage_count_hint,
                            "validation_mode": archetype.validation_mode,
                        },
                        task_skill_proposal=skill_proposal,
                        base_plan=temp_base_plan,
                        feedback_context=feedback_context,
                    )
            except PlannerHumanReactRequired as exc:
                payload = self._human_react_payload(session_key, user_task, exc)
                routing_mode = "human_react_required:blocked"
                routing_decision = {
                    "task_type": "blocked",
                    "routing_mode": routing_mode,
                    "confidence": "high",
                    "rationale": "planner_human_react_required",
                    "orchestration_pattern": "human_feedback_required",
                    "source": "code",
                    "feedback_repair_turn": feedback_repair_turn,
                    "human_react_required": payload,
                }
                if feedback_context:
                    routing_decision["feedback_context"] = feedback_context
                plan = TaskPlan(
                    objective=user_task,
                    stages=[],
                    planner_notes="human_react_required",
                )

        return PlanningPreview(
            session_key=session_key,
            user_task=user_task,
            routing_mode=routing_mode,
            routing_decision=routing_decision,
            plan=plan,
            robustness_stats=task_stats,
        )

    async def run_task(self, session_key: str, user_task: str) -> TaskResult:
        async with self._task_lock:
            task_id = self._make_task_id()
            self._current_task_id = task_id
            self._current_task_workspace = self._session_task_workspace(session_key)
            self._task_actor_metrics[task_id] = {}
            task_stats = self._new_task_stats()
            started = now_iso()
            append_log(self.system_log, f"TASK_START id={task_id} session={session_key} task={user_task}")
            self._emit_task_progress(
                task_id,
                {
                    "phase": "task_started",
                    "session_key": session_key,
                    "task_workspace": str(self._current_task_workspace),
                    "user_task_excerpt": self._clip_text(user_task, 220),
                },
            )

            active_session_key = session_key
            self._save_session_message(active_session_key, "user", user_task)
            routing_decision: dict[str, Any]
            completion_status = "blocked"
            feedback_repair_turn = self._looks_like_feedback_repair_turn(session_key, user_task)
            feedback_context = self._classify_feedback_turn_mode(session_key, user_task) if feedback_repair_turn else None
            temp_cache_hit = None if feedback_repair_turn else self._match_temp_skill_cache(active_session_key, user_task)
            temp_base_plan = None
            if temp_cache_hit is not None:
                temp_base_plan = self._temp_skill_plan_from_entry(temp_cache_hit["entry"])
                if temp_base_plan is not None:
                    feedback_context = {
                        "mode": "temp_skill_reuse",
                        "reasons": ["temp_skill_cache_hit"],
                        "previous_task_skill_proposal": temp_cache_hit["entry"].get("task_skill_proposal", {}),
                        "mutation_context": temp_cache_hit["entry"].get("mutation_context", {}),
                        "temp_skill_hit": {
                            "cache_id": temp_cache_hit["entry"].get("cache_id", ""),
                            "source_task_id": temp_cache_hit["entry"].get("source_task_id", ""),
                            "score": temp_cache_hit.get("score", 0.0),
                            "matched_terms": temp_cache_hit.get("matched_terms", []),
                            "artifacts": temp_cache_hit["entry"].get("artifacts", [])[:4],
                            "skills": temp_cache_hit["entry"].get("skills", [])[:4],
                        },
                    }
            if feedback_context and feedback_context.get("mode") == "replan_new_session":
                prior_state = self._load_session_state(session_key)
                recent_briefs = prior_state.get("recent_task_briefs", [])
                original_task = ""
                if recent_briefs and isinstance(recent_briefs[0], dict):
                    original_task = str(recent_briefs[0].get("user_task", "")).strip()
                original_task = original_task or str(prior_state.get("current_focus", "")).strip() or user_task
                active_session_key, restart_summary = self._spawn_followup_restart_session(
                    base_session_key=session_key,
                    original_task=original_task,
                    current_task=user_task,
                    round_assessment={"missing_outputs": [], "unexpected_artifacts": []},
                    failure_mode={
                        "reasons": feedback_context.get("reasons", []) or ["external feedback indicates planning mistakes"],
                    },
                )
                feedback_context = dict(feedback_context)
                feedback_context["restart_session_key"] = active_session_key
                feedback_context["restart_summary"] = restart_summary
            spec = detect_specialized_task(user_task) if self.enable_specialized_routes else None
            if spec is not None:
                routing_decision = {
                    "task_type": "specialized",
                    "routing_mode": f"specialized:{spec.kind}",
                    "confidence": "high",
                    "rationale": f"specialized_route:{spec.kind}",
                    "orchestration_pattern": "deterministic specialized executor",
                    "source": "code",
                }
                plan, outcomes, routing_mode = await self._run_specialized_plan(
                    task_id=task_id,
                    session_key=session_key,
                    user_task=user_task,
                    task_stats=task_stats,
                )
                completion_status = "complete" if outcomes and all(out.success for out in outcomes) else "blocked"
            else:
                try:
                    if temp_base_plan is not None:
                        archetype = TaskArchetypeDecision(
                            task_type="pipeline_workflow",
                            routing_mode="planner_dag",
                            confidence="high",
                            rationale="temp_skill_cache_reuse",
                            orchestration_pattern="graph_cache_reuse",
                            planner_scope="fixed_dag",
                            stage_count_hint=max(3, min(6, len(temp_base_plan.stages) + 1)),
                            validation_mode="strict",
                            source="code",
                        )
                    elif feedback_repair_turn:
                        archetype = TaskArchetypeDecision(
                            task_type="pipeline_workflow",
                            routing_mode="planner_dag",
                            confidence="high",
                            rationale="session_feedback_repair",
                            orchestration_pattern="repair_workflow",
                            planner_scope="fixed_dag",
                            stage_count_hint=3,
                            validation_mode="strict",
                            source="code",
                        )
                    else:
                        archetype = await self._classify_task_archetype(active_session_key, user_task, task_stats)
                    routing_decision = asdict(archetype)
                    self._emit_task_progress(
                        task_id,
                        {
                            "phase": "routing_complete",
                            "session_key": active_session_key,
                            "routing_mode": archetype.routing_mode,
                            "task_type": archetype.task_type,
                            "confidence": archetype.confidence,
                        },
                    )
                    routing_decision["feedback_repair_turn"] = feedback_repair_turn
                    if feedback_context:
                        routing_decision["feedback_context"] = feedback_context
                    if temp_cache_hit is not None:
                        routing_decision["temp_skill_hit"] = feedback_context.get("temp_skill_hit", {})
                    if archetype.task_type == "simple_task":
                        task_stats["simple_route_hits"] += 1
                        routing_mode = f"{archetype.routing_mode}:{archetype.confidence}"
                        skill_proposal = self._session_task_skill_proposal(active_session_key) if feedback_repair_turn else None
                        if skill_proposal is None:
                            skill_proposal = await self._propose_task_skills(
                                active_session_key,
                                user_task,
                                task_stats,
                                task_archetype="simple_task",
                                feedback_context=feedback_context,
                            )
                        routing_decision["task_skill_proposal"] = compact_task_skill_proposal(skill_proposal)
                        plan = self._simple_plan(user_task, archetype.rationale, task_skill_proposal=skill_proposal)
                        run_session_context = self._build_session_context_payload(active_session_key)
                        if feedback_context:
                            run_session_context["feedback_context"] = feedback_context
                        outcomes = await self._run_plan(
                            task_id,
                            plan,
                            task_stats,
                            session_context=run_session_context,
                        )
                        plan, outcomes, followup_meta = await self._run_followup_rounds(
                            task_id=task_id,
                            session_key=active_session_key,
                            original_task=user_task,
                            base_plan=plan,
                            base_outcomes=outcomes,
                            task_stats=task_stats,
                        )
                        routing_decision["followup_loop"] = followup_meta
                        completion_status = str(followup_meta.get("final_status", "blocked"))
                    elif archetype.task_type == "exploratory_loop":
                        plan, outcomes, base_route = await self._run_exploratory_loop(
                            task_id=task_id,
                            session_key=active_session_key,
                            user_task=user_task,
                            task_stats=task_stats,
                        )
                        routing_mode = f"{base_route}:{archetype.confidence}"
                        completion_status = "complete" if "status=complete" in plan.planner_notes else "blocked"
                    else:
                        task_stats["pipeline_route_hits"] += 1
                        routing_mode = f"{archetype.routing_mode}:{archetype.confidence}"
                        skill_proposal = (
                            temp_base_plan.task_skill_proposal
                            if temp_base_plan is not None and temp_base_plan.task_skill_proposal is not None
                            else (self._session_task_skill_proposal(active_session_key) if feedback_repair_turn else None)
                        )
                        if skill_proposal is None:
                            skill_proposal = await self._propose_task_skills(
                                active_session_key,
                                user_task,
                                task_stats,
                                task_archetype="pipeline_workflow",
                                feedback_context=feedback_context,
                            )
                        routing_decision["task_skill_proposal"] = compact_task_skill_proposal(skill_proposal)
                        plan = await self._plan_task(
                            active_session_key,
                            user_task,
                            task_stats,
                            task_archetype="pipeline_workflow",
                            planning_policy={
                                "planner_scope": archetype.planner_scope,
                                "stage_count_hint": archetype.stage_count_hint,
                                "validation_mode": archetype.validation_mode,
                            },
                            task_skill_proposal=skill_proposal,
                            base_plan=temp_base_plan,
                            feedback_context=feedback_context,
                        )
                        run_session_context = self._build_session_context_payload(active_session_key)
                        if feedback_context:
                            run_session_context["feedback_context"] = feedback_context
                        outcomes = await self._run_plan(
                            task_id,
                            plan,
                            task_stats,
                            session_context=run_session_context,
                        )
                        plan, outcomes, followup_meta = await self._run_followup_rounds(
                            task_id=task_id,
                            session_key=active_session_key,
                            original_task=user_task,
                            base_plan=plan,
                            base_outcomes=outcomes,
                            task_stats=task_stats,
                        )
                        routing_decision["followup_loop"] = followup_meta
                        completion_status = str(followup_meta.get("final_status", "blocked"))
                except PlannerHumanReactRequired as exc:
                    payload = self._human_react_payload(active_session_key, user_task, exc)
                    routing_mode = "human_react_required:blocked"
                    routing_decision = {
                        "task_type": "blocked",
                        "routing_mode": routing_mode,
                        "confidence": "high",
                        "rationale": "planner_human_react_required",
                        "orchestration_pattern": "human_feedback_required",
                        "source": "code",
                        "feedback_repair_turn": feedback_repair_turn,
                        "human_react_required": payload,
                    }
                    if feedback_context:
                        routing_decision["feedback_context"] = feedback_context
                    plan = TaskPlan(
                        objective=user_task,
                        stages=[],
                        planner_notes="human_react_required",
                    )
                    outcomes = []
                    completion_status = "blocked"

            try:
                success = completion_status == "complete"
                if not success and routing_mode.startswith("planner_loop") and "status=complete" in plan.planner_notes:
                    success = True
                if routing_decision.get("human_react_required"):
                    final_answer = self._human_react_message(routing_decision["human_react_required"])
                else:
                    final_answer = await self._synthesize_answer(user_task, plan, outcomes, task_stats)
                self._save_session_message(active_session_key, "assistant", final_answer)
                agent_contributions = self._summarize_agent_contributions(outcomes)
                result = TaskResult(
                    task_id=task_id,
                    session_key=active_session_key,
                    objective=plan.objective,
                    user_task=user_task,
                    success=success,
                    final_answer=final_answer,
                    plan=plan,
                    stage_outcomes=outcomes,
                    routing_mode=routing_mode,
                    routing_decision=routing_decision,
                    robustness_stats=task_stats,
                    started_at=started,
                    ended_at=now_iso(),
                    agent_contributions=agent_contributions,
                )
                result.session_snapshot = await self._compact_session_context(active_session_key, result, task_stats)
                await self._update_memory(active_session_key, user_task, final_answer, task_id, success)
                self._emit_task_progress(
                    task_id,
                    {
                        "phase": "task_finished",
                        "session_key": active_session_key,
                        "routing_mode": routing_mode,
                        "success": success,
                        "final_answer_excerpt": self._clip_text(final_answer, 220),
                        "top_contributors": result.agent_contributions[:4],
                        "session_snapshot_metrics": {
                            "active_facts": len(result.session_snapshot.get("active_facts", []) or []),
                            "open_loops": len(result.session_snapshot.get("open_loops", []) or []),
                            "recent_task_briefs": len(result.session_snapshot.get("recent_task_briefs", []) or []),
                            "worker_registry": len(result.session_snapshot.get("worker_registry", []) or []),
                        },
                    },
                )

                result.ended_at = now_iso()

                out_path = self.tasks_dir / f"{task_id}.json"
                out_path.write_text(
                    json.dumps(
                        {
                            "task_id": result.task_id,
                            "session_key": result.session_key,
                            "objective": result.objective,
                            "user_task": result.user_task,
                            "success": result.success,
                            "final_answer": result.final_answer,
                            "started_at": result.started_at,
                            "ended_at": result.ended_at,
                            "routing_mode": result.routing_mode,
                            "routing_decision": result.routing_decision,
                            "robustness_stats": result.robustness_stats,
                            "agent_contributions": result.agent_contributions,
                            "session_snapshot": result.session_snapshot,
                            "plan": {
                                "objective": result.plan.objective,
                                "planner_notes": result.plan.planner_notes,
                                "task_skill_proposal": task_skill_proposal_record(result.plan.task_skill_proposal) if result.plan.task_skill_proposal else {},
                                "stages": [asdict(s) for s in result.plan.stages],
                            },
                            "stage_outcomes": [asdict(o) for o in result.stage_outcomes],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                append_log(
                    self.system_log,
                    f"TASK_END id={task_id} success={success} routing={routing_mode} "
                    f"stats={json.dumps(task_stats, ensure_ascii=False)} result={out_path}",
                )
                return result
            finally:
                self._current_task_id = ""
                self._current_task_workspace = None


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml mapping at: {path}")
    return data


def resolve_config_path(base_dir: Path, raw_value: Any, default: str = "") -> Path:
    text = os.path.expandvars(str(raw_value if raw_value is not None else default)).strip()
    if not text:
        text = default.strip()
    path = Path(text).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def load_llm_config_with_env_fallback(path: Path) -> dict[str, Any]:
    if path.exists():
        return load_yaml(path)

    api_key = str(os.getenv("OPENCROWD_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = str(
        os.getenv("OPENCROWD_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or "https://api.openai.com/v1"
    ).strip()
    model = str(os.getenv("OPENCROWD_MODEL") or os.getenv("OPENAI_MODEL") or "").strip()
    worker_model = str(os.getenv("OPENCROWD_WORKER_MODEL") or "").strip()

    if not api_key or not model:
        raise FileNotFoundError(
            f"LLM config file not found: {path}. "
            "Provide OPENCROWD_CONFIG or create the file, or set OPENCROWD_API_KEY and OPENCROWD_MODEL."
        )

    data: dict[str, Any] = {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
    }
    if worker_model:
        data["model_worker"] = worker_model
    return data


def optional_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"", "none", "null"}:
        return default
    return float(value)


def list_llm_model_candidates(llm_cfg: dict[str, Any]) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    for key, value in llm_cfg.items():
        if key == "model" or key.startswith("model_"):
            model_name = str(value or "").strip()
            if model_name:
                candidates.append((key, model_name))
    return candidates


def resolve_llm_runtime_config(
    llm_cfg: dict[str, Any],
    *,
    model_key: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    for key in ("api_key", "base_url"):
        if not str(llm_cfg.get(key, "")).strip():
            raise ValueError(f"Missing LLM config key: {key}")

    candidates = list_llm_model_candidates(llm_cfg)
    if not candidates:
        raise ValueError("Missing LLM config key: model")

    selected_key = model_key or "model"
    if model_name:
        selected_model = model_name.strip()
    else:
        selected_model = str(llm_cfg.get(selected_key, "")).strip()
        if not selected_model:
            available = ", ".join(key for key, _ in candidates)
            raise ValueError(f"Missing LLM model key: {selected_key}. Available: {available}")

    return {
        "api_key": str(llm_cfg["api_key"]).strip(),
        "base_url": str(llm_cfg["base_url"]).strip(),
        "model": selected_model,
        "model_key": selected_key,
        "available_models": [{"key": key, "model": name} for key, name in candidates],
    }


def load_engine_from_config(
    config_path: Path,
    *,
    model_key: str | None = None,
    model_name: str | None = None,
    task_workspace: Path | None = None,
) -> OrchestratorEngine:
    cfg = load_yaml(config_path)
    llm_cfg_path = resolve_config_path(config_path.parent, cfg.get("llm_config_path", "~/.opencrowd/llm_config.yaml"), "~/.opencrowd/llm_config.yaml")
    llm_cfg = load_llm_config_with_env_fallback(llm_cfg_path)
    resolved_llm_cfg = resolve_llm_runtime_config(llm_cfg, model_key=model_key, model_name=model_name)
    worker_model_key = str(cfg.get("worker_model_key", "") or "").strip() or None
    worker_model_name = str(cfg.get("worker_model_name", "") or "").strip() or None
    worker_evolver_model_key = str(cfg.get("worker_evolver_model_key", "") or "").strip() or None
    worker_evolver_model_name = str(cfg.get("worker_evolver_model_name", "") or "").strip() or None
    legacy_worker_subagent_model_key = str(cfg.get("worker_subagent_model_key", "") or "").strip() or None
    legacy_worker_subagent_model_name = str(cfg.get("worker_subagent_model_name", "") or "").strip() or None
    worker_evolver_model_key = worker_evolver_model_key or legacy_worker_subagent_model_key
    worker_evolver_model_name = worker_evolver_model_name or legacy_worker_subagent_model_name
    resolved_worker_llm_cfg = (
        resolve_llm_runtime_config(llm_cfg, model_key=worker_model_key, model_name=worker_model_name)
        if worker_model_key or worker_model_name
        else resolved_llm_cfg
    )
    resolved_evolver_llm_cfg = (
        resolve_llm_runtime_config(llm_cfg, model_key=worker_evolver_model_key, model_name=worker_evolver_model_name)
        if worker_evolver_model_key or worker_evolver_model_name
        else resolved_worker_llm_cfg
    )

    runtime_dir = resolve_config_path(config_path.parent, cfg.get("runtime_dir", "~/.opencrowd/runtime"), "~/.opencrowd/runtime")
    skillbase_dir = resolve_config_path(config_path.parent, cfg.get("skillbase_dir", "~/.opencrowd/skills"), "~/.opencrowd/skills")
    prompt_dir = resolve_config_path(config_path.parent, cfg.get("prompt_dir", "prompts"), "prompts")

    provider = CustomProvider(
        api_key=resolved_llm_cfg["api_key"],
        api_base=resolved_llm_cfg["base_url"],
        default_model=resolved_llm_cfg["model"],
    )

    engine = OrchestratorEngine(
        provider=provider,
        model=resolved_llm_cfg["model"],
        worker_model=resolved_worker_llm_cfg["model"],
        runtime_dir=runtime_dir,
        skillbase_dir=skillbase_dir,
        prompt_dir=prompt_dir,
        task_skill_roots=[
            resolve_config_path(config_path.parent, path, "")
            for path in cfg.get("task_skill_roots", [])
        ] or None,
        max_parallel_bots=int(cfg.get("max_parallel_bots", 4)),
        planner_max_tokens=int(cfg.get("planner_max_tokens", 1200)),
        planner_temperature=float(cfg.get("planner_temperature", 0.15)),
        worker_max_tokens=int(cfg.get("worker_max_tokens", 900)),
        worker_temperature=optional_float(cfg.get("worker_temperature", 0.2), default=None),
        worker_max_turns=int(cfg.get("worker_max_turns", 4)),
        validation_worker_max_turns=int(cfg.get("validation_worker_max_turns", 3)),
        command_timeout_sec=int(cfg.get("command_timeout_sec", 240)),
        validation_command_timeout_sec=int(cfg.get("validation_command_timeout_sec", 120)),
        validation_script_timeout_sec=int(cfg.get("validation_script_timeout_sec", 150)),
        llm_timeout_sec=int(cfg.get("llm_timeout_sec", 120)),
        heartbeat_interval_sec=int(cfg.get("heartbeat_interval_sec", 12)),
        skill_name_prompt_limit=int(cfg.get("skill_name_prompt_limit", 120)),
        session_history_window=int(cfg.get("session_history_window", 20)),
        session_recent_turns_keep=int(cfg.get("session_recent_turns_keep", 6)),
        session_task_brief_limit=int(cfg.get("session_task_brief_limit", 6)),
        session_active_fact_limit=int(cfg.get("session_active_fact_limit", 8)),
        session_compact_max_tokens=int(cfg.get("session_compact_max_tokens", 800)),
        session_compact_temperature=float(cfg.get("session_compact_temperature", 0.1)),
        planner_timeout_sec=int(cfg.get("planner_timeout_sec", 45)),
        planner_repair_timeout_sec=int(cfg.get("planner_repair_timeout_sec", 18)),
        planner_memory_chars=int(cfg.get("planner_memory_chars", 1800)),
        planner_guidance_max_chars=int(cfg.get("planner_guidance_max_chars", 12000)),
        planner_reasoning_effort=str(cfg.get("planner_reasoning_effort", "medium")),
        planner_repair_reasoning_effort=str(cfg.get("planner_repair_reasoning_effort", "low")),
        loop_rewrite_max_tokens=int(cfg.get("loop_rewrite_max_tokens", 500)),
        loop_rewrite_temperature=float(cfg.get("loop_rewrite_temperature", 0.1)),
        exploratory_loop_max_rounds=int(cfg.get("exploratory_loop_max_rounds", 3)),
        post_validation_max_rounds=int(cfg.get("post_validation_max_rounds", 2)),
        simple_task_char_limit=int(cfg.get("simple_task_char_limit", 180)),
        simple_task_keywords=list(cfg.get("simple_task_keywords", [])) or None,
        planner_reference_skills=list(cfg.get("planner_reference_skills", [])),
        worker_default_skills=list(cfg.get("worker_default_skills", [])),
        task_skill_candidate_limit=int(cfg.get("task_skill_candidate_limit", 24)),
        task_skill_proposal_limit=int(cfg.get("task_skill_proposal_limit", 8)),
        task_skill_stage_cap=int(cfg.get("task_skill_stage_cap", 1)),
        task_skill_timeout_sec=int(cfg.get("task_skill_timeout_sec", 45)),
        task_skill_repair_timeout_sec=int(cfg.get("task_skill_repair_timeout_sec", 20)),
        task_skill_max_tokens=int(cfg.get("task_skill_max_tokens", 900)),
        task_skill_temperature=float(cfg.get("task_skill_temperature", 0.0)),
        skill_match_limit=int(cfg.get("skill_match_limit", 6)),
        allow_multiple_skill_matches=bool(cfg.get("allow_multiple_skill_matches", True)),
        task_required_skills_only_when_present=bool(cfg.get("task_required_skills_only_when_present", False)),
        worker_backend=str(cfg.get("worker_backend", "single_run")),
        worker_communication_mode=str(cfg.get("worker_communication_mode", "")),
        worker_forward_command_template=str(cfg.get("worker_forward_command_template", "")),
        worker_evolver_model=resolved_evolver_llm_cfg["model"],
        worker_codex_thread_model=str(cfg.get("worker_codex_thread_model", "gpt-5.4")),
        worker_codex_compact_after_stage=bool(cfg.get("worker_codex_compact_after_stage", True)),
        task_workspace=task_workspace,
        enable_task_environment_discovery=bool(cfg.get("enable_task_environment_discovery", False)),
        enable_specialized_routes=bool(cfg.get("enable_specialized_routes", False)),
    )
    engine.selected_model_key = resolved_llm_cfg["model_key"]
    engine.available_models = resolved_llm_cfg["available_models"]
    engine.worker_selected_model_key = resolved_worker_llm_cfg["model_key"]
    engine.worker_evolver_selected_model_key = resolved_evolver_llm_cfg["model_key"]
    engine.worker_available_models = resolved_worker_llm_cfg["available_models"]
    return engine
