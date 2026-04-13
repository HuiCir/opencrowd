from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from .models import PlanStage, TaskPlan


def logical_stage_id(value: str) -> str:
    text = str(value or "").strip()
    return re.sub(r"^r\d+_", "", text)


def logicalize_plan(plan: TaskPlan) -> TaskPlan:
    id_map = {stage.stage_id: logical_stage_id(stage.stage_id) for stage in plan.stages}
    stages = [
        replace(
            stage,
            stage_id=id_map[stage.stage_id],
            depends_on=[id_map.get(dep, logical_stage_id(dep)) for dep in stage.depends_on],
        )
        for stage in plan.stages
    ]
    return TaskPlan(
        objective=plan.objective,
        stages=stages,
        planner_notes=plan.planner_notes,
        task_skill_proposal=plan.task_skill_proposal,
    )


def validate_dag_stages(stages: list[PlanStage]) -> list[str]:
    errors: list[str] = []
    ids = [stage.stage_id for stage in stages if stage.stage_id]
    if len(ids) != len(set(ids)):
        errors.append("duplicate_stage_ids")
    stage_ids = {stage.stage_id for stage in stages}
    for stage in stages:
        for dep in stage.depends_on:
            if dep not in stage_ids:
                errors.append(f"missing_dependency:{stage.stage_id}:{dep}")
    temp: set[str] = set()
    done: set[str] = set()
    graph = {stage.stage_id: list(stage.depends_on) for stage in stages}

    def visit(node: str) -> None:
        if node in done or node in temp:
            if node in temp:
                errors.append(f"cycle:{node}")
            return
        temp.add(node)
        for dep in graph.get(node, []):
            visit(dep)
        temp.remove(node)
        done.add(node)

    for stage_id in graph:
        visit(stage_id)
    return list(dict.fromkeys(errors))


def apply_dag_diff(
    *,
    base_plan: TaskPlan,
    operations: list[dict[str, Any]],
    frozen_stage_ids: list[str] | None = None,
) -> TaskPlan:
    frozen = {logical_stage_id(item) for item in (frozen_stage_ids or []) if logical_stage_id(item)}
    stages = {stage.stage_id: replace(stage) for stage in logicalize_plan(base_plan).stages}
    ordered_ids = [stage.stage_id for stage in logicalize_plan(base_plan).stages]

    def parse_stage(raw: dict[str, Any]) -> PlanStage:
        return PlanStage(
            stage_id=logical_stage_id(raw.get("stage_id", "")),
            title=str(raw.get("title", "")).strip() or logical_stage_id(raw.get("stage_id", "")),
            description=str(raw.get("description", "")).strip() or str(raw.get("title", "")).strip(),
            skill_group_id=str(raw.get("skill_group_id", "")).strip(),
            required_skills=[str(item).strip() for item in raw.get("required_skills", []) if str(item).strip()],
            depends_on=[logical_stage_id(item) for item in raw.get("depends_on", []) if str(item).strip()],
            success_criteria=[str(item).strip() for item in raw.get("success_criteria", []) if str(item).strip()],
            skill_query=" ".join(str(raw.get("skill_query", "")).split())[:240],
            artifact_targets=[str(item).strip() for item in raw.get("artifact_targets", []) if str(item).strip()],
        )

    for item in operations:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op", "")).strip().lower()
        if op == "freeze":
            continue
        if op == "drop":
            stage_id = logical_stage_id(item.get("stage_id", ""))
            if not stage_id or stage_id in frozen or stage_id not in stages:
                continue
            stages.pop(stage_id, None)
            ordered_ids = [sid for sid in ordered_ids if sid != stage_id]
            for stage in stages.values():
                stage.depends_on = [dep for dep in stage.depends_on if dep != stage_id]
            continue
        if op == "add":
            raw_stage = item.get("stage")
            if not isinstance(raw_stage, dict):
                continue
            stage = parse_stage(raw_stage)
            if not stage.stage_id or stage.stage_id in stages:
                continue
            after = logical_stage_id(item.get("after_stage_id", ""))
            stages[stage.stage_id] = stage
            if after and after in ordered_ids:
                insert_at = ordered_ids.index(after) + 1
                ordered_ids.insert(insert_at, stage.stage_id)
            else:
                ordered_ids.append(stage.stage_id)
            continue
        if op == "merge":
            merge_ids = [logical_stage_id(value) for value in item.get("stage_ids", []) if logical_stage_id(value)]
            if not merge_ids or any(stage_id in frozen for stage_id in merge_ids):
                continue
            raw_stage = item.get("stage")
            if not isinstance(raw_stage, dict):
                continue
            merged_stage = parse_stage(raw_stage)
            if not merged_stage.stage_id:
                continue
            for stage_id in merge_ids:
                stages.pop(stage_id, None)
            ordered_ids = [sid for sid in ordered_ids if sid not in merge_ids]
            for stage in stages.values():
                stage.depends_on = [dep for dep in stage.depends_on if dep not in merge_ids]
            stages[merged_stage.stage_id] = merged_stage
            ordered_ids.append(merged_stage.stage_id)

    final_stages = [stages[stage_id] for stage_id in ordered_ids if stage_id in stages]
    errors = validate_dag_stages(final_stages)
    if errors:
        raise ValueError(";".join(errors))
    return TaskPlan(
        objective=base_plan.objective,
        stages=final_stages,
        planner_notes=base_plan.planner_notes,
        task_skill_proposal=base_plan.task_skill_proposal,
    )
