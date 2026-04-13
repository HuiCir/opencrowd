from __future__ import annotations

import re
from typing import Any

from .models import DagBlueprint, DagBlueprintStage, TaskSkillProposal


def _output_focus(contract: dict[str, Any]) -> list[str]:
    return [str(path).strip() for path in contract.get("explicit_outputs", []) if str(path).strip()][:4]


def _group_stage_id(prefix: str, group_id: str, index: int) -> str:
    value = str(group_id or "").strip() or f"group_{index}"
    return f"{prefix}_{value}"


def _group_title(group_id: str, proposal: TaskSkillProposal | None, index: int) -> str:
    if proposal is not None:
        for group in proposal.skill_groups:
            if group.group_id == group_id:
                return str(group.title or group_id).strip() or f"Group {index}"
    return (group_id or f"group_{index}").replace("_", " ")


def _proposal_groups(proposal: TaskSkillProposal | None) -> list[str]:
    if proposal is None:
        return []
    return [str(group.group_id).strip() for group in proposal.skill_groups if str(group.group_id).strip()]


def _group_skill_map(proposal: TaskSkillProposal | None) -> dict[str, list[str]]:
    if proposal is None:
        return {}
    mapping: dict[str, list[str]] = {}
    for group in proposal.skill_groups:
        group_id = str(group.group_id).strip()
        if not group_id:
            continue
        mapping[group_id] = [str(skill).strip() for skill in group.skills if str(skill).strip()]
    return mapping


def _path_extensions(paths: list[str]) -> set[str]:
    exts: set[str] = set()
    for raw in paths:
        value = str(raw or "").strip().lower()
        if "." not in value:
            continue
        ext = value.rsplit(".", 1)[-1].strip()
        if ext:
            exts.add(ext)
    return exts


def _skill_matches_extension(skill: str, extension: str) -> bool:
    normalized_skill = str(skill or "").strip().lower()
    normalized_ext = str(extension or "").strip().lower().lstrip(".")
    if not normalized_skill or not normalized_ext:
        return False
    if normalized_skill == normalized_ext:
        return True
    skill_tokens = [token for token in re.split(r"[^a-z0-9]+", normalized_skill) if token]
    return normalized_ext in skill_tokens


def _serial_group_order(
    groups: list[str],
    group_skill_map: dict[str, list[str]],
    *,
    outputs: list[str],
    input_candidates: list[str],
) -> list[str]:
    if len(groups) <= 1:
        return groups

    output_exts = _path_extensions(outputs)
    input_exts = _path_extensions(input_candidates)

    def _bucket(group_id: str, original_index: int) -> tuple[int, int]:
        skills = [str(skill).strip() for skill in group_skill_map.get(group_id, []) if str(skill).strip()]
        matches_output = any(
            _skill_matches_extension(skill, ext)
            for skill in skills
            for ext in output_exts
        )
        matches_input = any(
            _skill_matches_extension(skill, ext)
            for skill in skills
            for ext in input_exts
        )
        if matches_input and not matches_output:
            return (0, original_index)
        if not matches_output:
            return (1, original_index)
        return (2, original_index)

    return [
        group_id
        for original_index, group_id in sorted(
            enumerate(groups),
            key=lambda item: _bucket(item[1], item[0]),
        )
    ]


def _repair_target_group(feedback_context: dict[str, Any] | None, proposal: TaskSkillProposal | None) -> str:
    if not isinstance(feedback_context, dict):
        return ""
    for key in ("preferred_skill_group_id", "blamed_skill_group_id", "repair_skill_group_id"):
        value = str(feedback_context.get(key, "")).strip()
        if value:
            return value
    groups = _proposal_groups(proposal)
    return groups[0] if len(groups) == 1 else ""


def _repair_outputs(
    contract_outputs: list[str],
    feedback_context: dict[str, Any] | None,
) -> list[str]:
    if not isinstance(feedback_context, dict):
        return contract_outputs[:4]
    for key in ("repair_targets", "missing_outputs", "artifact_targets"):
        values = [
            str(path).strip()
            for path in (feedback_context.get(key) or [])
            if str(path).strip()
        ]
        if values:
            return values[:4]
    for item in (feedback_context.get("failed_stage_contracts") or [])[:4]:
        if not isinstance(item, dict):
            continue
        values = [
            str(path).strip()
            for path in (item.get("expected_outputs") or [])
            if str(path).strip()
        ]
        if values:
            return values[:4]
    for item in (feedback_context.get("bundle_feedback") or [])[:4]:
        if not isinstance(item, dict):
            continue
        values = [
            str(path).strip()
            for path in (item.get("expected_outputs") or [])
            if str(path).strip()
        ]
        if values:
            return values[:4]
    return contract_outputs[:4]


def build_dag_blueprint(
    *,
    task_contract: dict[str, Any],
    task_archetype: str,
    planning_policy: dict[str, Any] | None = None,
    task_skill_proposal: TaskSkillProposal | None = None,
    feedback_context: dict[str, Any] | None = None,
) -> DagBlueprint:
    policy = planning_policy or {}
    outputs = _output_focus(task_contract)
    validation_mode = str(policy.get("validation_mode", "standard") or "standard").lower()
    parallel_group_execution = bool(policy.get("parallel_group_execution", False))
    groups = _proposal_groups(task_skill_proposal)
    group_skill_map = _group_skill_map(task_skill_proposal)
    has_inputs = bool(task_contract.get("input_candidates"))
    input_candidates = [str(path).strip() for path in (task_contract.get("input_candidates") or []) if str(path).strip()][:8]
    repair_mode = str((feedback_context or {}).get("mode", "")).strip().lower()
    validate_needed = validation_mode != "none" and bool(outputs or repair_mode)

    if repair_mode == "execution_repair":
        target_group = _repair_target_group(feedback_context, task_skill_proposal)
        repair_outputs = _repair_outputs(outputs, feedback_context)
        stages = [
            DagBlueprintStage(
                stage_id="analyze_violations",
                title="Analyze Violations",
                stage_kind="analysis",
                node_type="analysis_root",
                depends_on=[],
                artifact_targets=repair_outputs,
                preferred_skill_group_id=target_group,
                required_skills=list(group_skill_map.get(target_group, [])),
                resource_profile="analyzer",
                success_focus=["pinpoint the concrete defects and the smallest repair scope"],
            ),
            DagBlueprintStage(
                stage_id="repair_outputs",
                title="Repair Outputs",
                stage_kind="repair",
                node_type="repair_leaf",
                node_depth=1,
                depends_on=["analyze_violations"],
                artifact_targets=repair_outputs,
                preferred_skill_group_id=target_group,
                required_skills=list(group_skill_map.get(target_group, [])),
                resource_profile="repair",
                success_focus=["repair only the blamed defects in the existing outputs"],
            ),
        ]
        if validate_needed:
            stages.append(
                DagBlueprintStage(
                    stage_id="validate_repaired_outputs",
                    title="Validate Repaired Outputs",
                    stage_kind="validation",
                    node_type="validation_leaf",
                    node_depth=2,
                    depends_on=["repair_outputs"],
                    artifact_targets=repair_outputs,
                    preferred_skill_group_id="",
                    resource_profile="validator",
                    success_focus=["confirm the repaired outputs are usable and the original failures are resolved"],
                )
            )
        return DagBlueprint(
            strategy="repair_workflow",
            rationale="code_generated_repair_blueprint",
            stages=stages,
        )

    if task_archetype == "exploratory_loop":
        return DagBlueprint(
            strategy="exploratory_round",
            rationale="code_generated_exploratory_blueprint",
            stages=[
                DagBlueprintStage(
                    stage_id="reduce_uncertainty",
                    title="Reduce Uncertainty",
                    stage_kind="analysis",
                    node_type="analysis_root",
                    depends_on=[],
                    artifact_targets=[],
                    preferred_skill_group_id="",
                    resource_profile="analyzer",
                    success_focus=["gather just enough evidence to define the next concrete step"],
                )
            ],
        )

    if task_archetype == "pipeline_workflow" and len(groups) > 1 and (parallel_group_execution or len(outputs) > 1):
        stages: list[DagBlueprintStage] = []
        for index, group_id in enumerate(groups, start=1):
            stages.append(
                DagBlueprintStage(
                    stage_id=_group_stage_id("execute", group_id, index),
                    title=f"Execute {_group_title(group_id, task_skill_proposal, index)}",
                    stage_kind="group_execute",
                    node_type="skill_execution",
                    node_depth=1,
                    depends_on=[],
                    artifact_targets=[],
                    preferred_skill_group_id=group_id,
                    required_skills=list(group_skill_map.get(group_id, [])),
                    resource_profile="producer",
                    success_focus=["complete the branch-specific work for this skill group and emit a reusable handoff"],
                )
            )
        merge_stage_id = "assemble_outputs"
        stages.append(
            DagBlueprintStage(
                stage_id=merge_stage_id,
                title="Assemble Outputs",
                stage_kind="assembly",
                node_type="integration",
                node_depth=2,
                depends_on=[stage.stage_id for stage in stages],
                artifact_targets=outputs,
                preferred_skill_group_id="",
                resource_profile="integrator",
                success_focus=["merge upstream branch outputs into the requested final artifacts"],
            )
        )
        if validate_needed:
            stages.append(
                DagBlueprintStage(
                    stage_id="validate_outputs",
                    title="Validate Outputs",
                    stage_kind="validation",
                    node_type="validation_leaf",
                    node_depth=3,
                    depends_on=[merge_stage_id],
                    artifact_targets=outputs,
                    preferred_skill_group_id="",
                    resource_profile="validator",
                    success_focus=["confirm the final outputs are basically usable and structurally correct"],
                )
            )
        return DagBlueprint(
            strategy="parallel_group_pipeline",
            rationale="code_generated_parallel_groups_blueprint",
            stages=stages,
        )

    if task_archetype == "pipeline_workflow" and len(groups) > 1:
        ordered_groups = _serial_group_order(
            groups,
            group_skill_map,
            outputs=outputs,
            input_candidates=input_candidates,
        )
        stages = []
        if has_inputs:
            stages.append(
                DagBlueprintStage(
                    stage_id="prepare_inputs",
                    title="Prepare Inputs",
                    stage_kind="prepare",
                    node_type="prepare_root",
                    depends_on=[],
                    artifact_targets=[],
                    preferred_skill_group_id="",
                    required_skills=[],
                    resource_profile="producer",
                    success_focus=["confirm the explicit inputs, constraints, and the ordered downstream skill chain"],
                )
            )

        previous_stage_id = stages[-1].stage_id if stages else ""
        for index, group_id in enumerate(ordered_groups, start=1):
            is_last_group = index == len(ordered_groups)
            stage_id = _group_stage_id("execute", group_id, index)
            stages.append(
                DagBlueprintStage(
                    stage_id=stage_id,
                    title=f"Execute {_group_title(group_id, task_skill_proposal, index)}",
                    stage_kind="produce" if is_last_group else "group_execute",
                    node_type="skill_execution",
                    node_depth=len(stages),
                    depends_on=[previous_stage_id] if previous_stage_id else [],
                    artifact_targets=list(outputs) if is_last_group else [],
                    preferred_skill_group_id=group_id,
                    required_skills=list(group_skill_map.get(group_id, [])),
                    resource_profile="producer",
                    success_focus=(
                        ["create or update the requested final artifacts using upstream handoffs"]
                        if is_last_group
                        else ["emit reusable artifacts and a reusable skill handoff for the next skill group"]
                    ),
                )
            )
            previous_stage_id = stage_id

        if validate_needed:
            stages.append(
                DagBlueprintStage(
                    stage_id="validate_outputs",
                    title="Validate Outputs",
                    stage_kind="validation",
                    node_type="validation_leaf",
                    node_depth=len(stages),
                    depends_on=[previous_stage_id] if previous_stage_id else [],
                    artifact_targets=outputs,
                    preferred_skill_group_id="",
                    resource_profile="validator",
                    success_focus=["confirm the outputs are basically usable and match the requested structure"],
                )
            )
        return DagBlueprint(
            strategy="serial_skill_chain_pipeline",
            rationale="code_generated_serial_skill_chain_blueprint",
            stages=stages,
        )

    stages: list[DagBlueprintStage] = []
    if has_inputs:
        stages.append(
                DagBlueprintStage(
                    stage_id="prepare_inputs",
                    title="Prepare Inputs",
                    stage_kind="prepare",
                    node_type="prepare_root",
                    depends_on=[],
                    artifact_targets=[],
                    preferred_skill_group_id=groups[0] if len(groups) == 1 else "",
                    required_skills=list(group_skill_map.get(groups[0], [])) if len(groups) == 1 else [],
                    resource_profile="producer",
                    success_focus=["confirm the explicit inputs, constraints, and expected outputs"],
                )
            )

    produce_depends = [stages[-1].stage_id] if stages else []
    stages.append(
        DagBlueprintStage(
            stage_id="produce_artifact",
            title="Produce Artifact",
            stage_kind="produce",
            node_type="skill_execution" if groups else "produce_leaf",
            node_depth=1 if stages else 0,
            depends_on=produce_depends,
            artifact_targets=outputs,
            preferred_skill_group_id=groups[0] if groups else "",
            required_skills=list(group_skill_map.get(groups[0], [])) if groups else [],
            resource_profile="producer",
            success_focus=["create or update the requested output artifacts"],
        )
    )
    if validate_needed:
        stages.append(
            DagBlueprintStage(
                stage_id="validate_outputs",
                title="Validate Outputs",
                stage_kind="validation",
                node_type="validation_leaf",
                node_depth=2 if stages else 1,
                depends_on=["produce_artifact"],
                artifact_targets=outputs,
                preferred_skill_group_id="",
                resource_profile="validator",
                success_focus=["confirm the outputs are basically usable and match the requested structure"],
            )
        )
    strategy = "single_group_pipeline" if task_archetype == "pipeline_workflow" else "bounded_simple_task"
    return DagBlueprint(
        strategy=strategy,
        rationale="code_generated_standard_blueprint",
        stages=stages,
    )
