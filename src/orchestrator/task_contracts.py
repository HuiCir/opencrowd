from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from execution_unit import infer_expected_outputs


PATH_PATTERN = re.compile(r"(?:/root|/app|/tmp)/[^\s`'\"()\[\],:;]+")
QUOTED_TOKEN_PATTERN = re.compile(r"[`'\"]([^`'\"]+)[`'\"]")
RELATIVE_FILE_PATTERN = re.compile(r"^(?!/)(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,12}$")
BARE_FILE_PATTERN = re.compile(r"(?<![/@A-Za-z0-9_-])([A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,12})(?![@A-Za-z0-9_-])")


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _clean_path_token(value: str) -> str:
    return str(value or "").strip().strip(",.;:)]}，。；：")


def _looks_like_output(path: str) -> bool:
    lowered = path.lower()
    output_markers = (
        "output",
        "result",
        "report",
        "filled",
        "solution",
        "final",
        "export",
        "dialogue",
        "analysis",
        "hierarchy",
        "mapping",
    )
    return any(marker in Path(lowered).name for marker in output_markers)


def _is_read_only_feedback_turn(text: str) -> bool:
    lowered = " ".join(str(text or "").lower().split())
    if not lowered:
        return False
    verifier_ok = (
        "external verifier feedback" in lowered
        and "passed=" in lowered
        and "failed=0" in lowered
        and "errors=0" in lowered
    )
    keep_existing = any(
        marker in lowered
        for marker in (
            "do not rewrite",
            "do not modify",
            "keep the artifact unchanged",
            "keep the file unchanged",
            "without rerunning broad repairs",
            "without modifying the artifact",
        )
    )
    report_intent = any(
        marker in lowered
        for marker in (
            "summarize",
            "report",
            "explain",
            "state should be preserved",
            "worker history",
            "minimum context",
            "session can be safely closed",
            "contributed most",
            "readiness summary",
        )
    )
    return verifier_ok and keep_existing and report_intent


def _paths_marked_as_outputs(text: str, referenced_paths: list[str]) -> list[str]:
    lowered = text.lower()
    output_verbs = ("save", "write", "create", "generate", "export", "output", "produce", "结果", "生成", "保存", "写入")
    marked: list[str] = []
    for path in referenced_paths:
        idx = lowered.find(path.lower())
        before_window = lowered[max(0, idx - 24): idx] if idx >= 0 else ""
        preserve_window = lowered[max(0, idx - 40): min(len(lowered), idx + len(path) + 24)] if idx >= 0 else ""
        if any(marker in preserve_window for marker in ("keep ", "unchanged", "frozen", "preserve", "leave ", "retain ")):
            continue
        if _looks_like_output(path) or any(verb in before_window for verb in output_verbs):
            marked.append(path)
    return _dedupe(marked)


def _paths_marked_as_preserved(text: str, referenced_paths: list[str]) -> list[str]:
    lowered = text.lower()
    preserve_markers = ("keep ", "keep both", "unchanged", "frozen", "preserve", "leave ", "retain ")
    marked: list[str] = []
    for path in referenced_paths:
        idx = lowered.find(path.lower())
        if idx < 0:
            continue
        window = lowered[max(0, idx - 48): min(len(lowered), idx + len(path) + 32)]
        if any(marker in window for marker in preserve_markers):
            marked.append(path)
    return _dedupe(marked)


def _extract_referenced_paths(text: str) -> list[str]:
    absolute_paths = [_clean_path_token(path) for path in PATH_PATTERN.findall(text)]
    absolute_suffixes = {Path(path).name for path in absolute_paths}
    relative_paths: list[str] = []
    for token in QUOTED_TOKEN_PATTERN.findall(text):
        value = _clean_path_token(token)
        if not value:
            continue
        if value.startswith(("/root/", "/app/", "/tmp/")):
            relative_paths.append(value)
            continue
        if RELATIVE_FILE_PATTERN.match(value):
            relative_paths.append(value)
    for token in BARE_FILE_PATTERN.findall(text):
        value = _clean_path_token(token)
        if not value or value.startswith(("/root/", "/app/", "/tmp/")):
            continue
        if "{{" in value or "}}" in value:
            continue
        if "/" in value:
            continue
        if value in absolute_suffixes:
            continue
        if RELATIVE_FILE_PATTERN.match(value):
            relative_paths.append(value)
    return _dedupe([*absolute_paths, *relative_paths])


def build_task_contract(user_task: str) -> dict[str, Any]:
    text = str(user_task or "")
    read_only_feedback = _is_read_only_feedback_turn(text)
    referenced_paths = _extract_referenced_paths(text)
    preserved_paths = _paths_marked_as_preserved(text, referenced_paths)
    inferred_outputs = [] if read_only_feedback else _dedupe(infer_expected_outputs(text))
    marked_outputs = [] if read_only_feedback else _dedupe(_paths_marked_as_outputs(text, referenced_paths))
    explicit_outputs = [] if read_only_feedback else [path for path in (marked_outputs or inferred_outputs) if path not in preserved_paths]
    input_candidates = [path for path in referenced_paths if path not in explicit_outputs]
    if explicit_outputs:
        input_candidates = [path for path in input_candidates if path not in explicit_outputs]
    else:
        input_candidates = [path for path in input_candidates if not _looks_like_output(path)]
    input_candidates = _dedupe([*preserved_paths, *input_candidates])
    return {
        "explicit_outputs": explicit_outputs[:6],
        "input_candidates": input_candidates[:8],
        "referenced_paths": referenced_paths[:12],
        "preserved_paths": preserved_paths[:8],
        "input_count": len(input_candidates[:8]),
        "output_count": len(explicit_outputs[:6]),
        "has_explicit_outputs": bool(explicit_outputs),
        "has_multiple_inputs": len(input_candidates) > 1,
        "mentions_parallelism": bool(re.search(r"并行|parallel|workflow|pipeline|多阶段|multi[- ]stage", text, re.IGNORECASE)),
        "mentions_repair": bool(re.search(r"修复|repair|fix|feedback|verifier|验证失败", text, re.IGNORECASE)),
        "read_only_feedback": read_only_feedback,
    }


def route_hint_from_contract(contract: dict[str, Any], user_task: str) -> dict[str, Any]:
    text = " ".join(str(user_task or "").lower().split())
    if contract.get("read_only_feedback"):
        return {
            "task_type": "simple_task",
            "routing_mode": "planner_dag",
            "confidence": "high",
            "rationale": "read-only human feedback turn detected deterministically",
        }
    if contract.get("mentions_parallelism"):
        return {
            "task_type": "pipeline_workflow",
            "routing_mode": "planner_dag",
            "confidence": "high",
            "rationale": "explicit workflow or parallel structure was detected deterministically",
        }
    if contract.get("has_explicit_outputs") and contract.get("output_count", 0) >= 1:
        if contract.get("input_count", 0) <= 1:
            return {
                "task_type": "simple_task",
                "routing_mode": "planner_dag",
                "confidence": "medium",
                "rationale": "explicit input/output contract suggests a bounded file transformation task",
            }
        return {
            "task_type": "pipeline_workflow",
            "routing_mode": "planner_dag",
            "confidence": "medium",
            "rationale": "multiple concrete inputs with explicit outputs suggest a fixed pipeline workflow",
        }
    if any(marker in text for marker in ("investigate", "explore", "look into", "先看看", "探索")):
        return {
            "task_type": "exploratory_loop",
            "routing_mode": "planner_loop",
            "confidence": "low",
            "rationale": "task wording suggests discovery before execution",
        }
    return {
        "task_type": "",
        "routing_mode": "",
        "confidence": "low",
        "rationale": "",
    }


def build_skeleton_hint(contract: dict[str, Any], task_archetype: str) -> list[dict[str, Any]]:
    outputs = list(contract.get("explicit_outputs", [])[:4])
    input_candidates = list(contract.get("input_candidates", [])[:4])
    if contract.get("read_only_feedback"):
        return [
            {
                "stage_id": "confirm_completion",
                "title": "Confirm Completion And Preserve Context",
                "depends_on": [],
                "artifact_targets": [],
            }
        ]
    if task_archetype not in {"simple_task", "pipeline_workflow"} or not outputs:
        return []
    stages: list[dict[str, Any]] = []
    if input_candidates:
        stages.append(
            {
                "stage_id": "prepare_inputs",
                "title": "Prepare Inputs",
                "depends_on": [],
                "artifact_targets": [],
            }
        )
    stages.append(
        {
            "stage_id": "produce_artifact",
            "title": "Produce Artifact",
            "depends_on": [stages[-1]["stage_id"]] if stages else [],
            "artifact_targets": outputs,
        }
    )
    stages.append(
        {
            "stage_id": "validate_outputs",
            "title": "Validate Outputs",
            "depends_on": ["produce_artifact"],
            "artifact_targets": outputs,
        }
    )
    return stages
