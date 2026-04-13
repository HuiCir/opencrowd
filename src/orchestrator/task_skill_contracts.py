from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .models import SkillGroupProposal, TaskSkillProposal


def compact_selection_strategy(diagnostics: dict[str, Any] | None) -> dict[str, Any]:
    data = diagnostics if isinstance(diagnostics, dict) else {}
    return {
        "primary": str(data.get("primary_strategy", "task2vec") or "task2vec"),
        "fallback_used": bool(data.get("fallback_used", False)),
        "task2vec_top3": [str(item).strip() for item in data.get("task2vec_top3", []) if str(item).strip()][:3],
        "inbase_matches": [str(item).strip() for item in data.get("inbase_matches", []) if str(item).strip()][:4],
        "task_local_hits": [str(item).strip() for item in data.get("task_local_hits", []) if str(item).strip()][:4],
        "heuristic_expansions": [str(item).strip() for item in data.get("heuristic_expansions", []) if str(item).strip()][:4],
        "session_skill_hints": [str(item).strip() for item in data.get("session_skill_hints", []) if str(item).strip()][:4],
    }


def compact_task_skill_proposal(proposal: TaskSkillProposal | None) -> dict[str, Any]:
    if proposal is None:
        return {
            "allowed_skills": [],
            "skill_groups": [],
            "stage_skill_cap": 1,
            "rationale": "",
            "source": "none",
        }
    return {
        "allowed_skills": list(proposal.allowed_skills[:8]),
        "skill_groups": [
            {
                "group_id": str(group.group_id).strip(),
                "title": str(group.title).strip(),
                "skills": list(group.skills[:3]),
                "rationale": str(group.rationale).strip()[:240],
            }
            for group in proposal.skill_groups[:6]
            if str(group.group_id).strip()
        ],
        "stage_skill_cap": max(1, int(proposal.stage_skill_cap or 1)),
        "rationale": str(proposal.rationale or "").strip()[:240],
        "source": str(proposal.source or "model").strip() or "model",
    }


def extract_task_skill_proposal_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    proposal = raw.get("proposal")
    if isinstance(proposal, dict):
        return proposal
    if isinstance(raw.get("allowed_skills"), list) or isinstance(raw.get("skill_groups"), list):
        return raw
    return {}


def task_skill_proposal_record(
    proposal: TaskSkillProposal | None,
    *,
    diagnostics: dict[str, Any] | None = None,
    feedback_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    compact = compact_task_skill_proposal(proposal)
    return {
        "schema_version": "task_skill_proposal.record.v2",
        **compact,
        "proposal": compact,
        "selection_strategy": compact_selection_strategy(diagnostics or (proposal.diagnostics if proposal else {})),
        "feedback_mode": str((feedback_context or {}).get("mode", "")).strip().lower(),
        "group_ids": [str(item.get("group_id", "")).strip() for item in compact.get("skill_groups", []) if str(item.get("group_id", "")).strip()],
    }


def task_skill_proposal_request(
    *,
    session_context: dict[str, Any],
    user_task: str,
    task_contract: dict[str, Any],
    task_archetype: dict[str, Any],
    candidate_skills: list[dict[str, Any]],
    diagnostics: dict[str, Any] | None,
    feedback_context: dict[str, Any] | None,
    previous_record: dict[str, Any] | None,
    max_stage_skill_cap: int,
    task_skill_proposal_limit: int,
) -> dict[str, Any]:
    previous_proposal = extract_task_skill_proposal_dict(previous_record or {})
    previous_scope = {
        "allowed_skills": [str(item).strip() for item in previous_proposal.get("allowed_skills", []) if str(item).strip()][:8],
        "skill_groups": [
            {
                "group_id": str(item.get("group_id", "")).strip(),
                "title": str(item.get("title", "")).strip(),
                "skills": [str(skill).strip() for skill in item.get("skills", []) if str(skill).strip()][:3],
            }
            for item in previous_proposal.get("skill_groups", [])
            if isinstance(item, dict) and str(item.get("group_id", "")).strip()
        ][:6],
        "feedback_mode": str((feedback_context or {}).get("mode", "")).strip().lower(),
    }
    return {
        "schema_version": "task_skill_proposal.request.v2",
        "task_context": {
            "session_context": session_context,
            "user_task": user_task,
            "task_contract": task_contract,
            "task_archetype": task_archetype,
            "feedback_context": feedback_context or {},
        },
        "candidate_pool": {
            "candidate_skills": candidate_skills[:8],
            "selection_strategy": compact_selection_strategy(diagnostics),
            "previous_scope": previous_scope,
        },
        "selection_policy": {
            "max_stage_skill_cap": max(1, int(max_stage_skill_cap or 1)),
            "max_allowed_skills": max(1, int(task_skill_proposal_limit or 1)),
            "preserve_previous_scope": str((feedback_context or {}).get("mode", "")).strip().lower() == "execution_repair",
            "allow_scope_expansion": str((feedback_context or {}).get("mode", "")).strip().lower() == "replan_new_session",
        },
        "required_output_schema": {
            "rationale": "short reason for allowed skill set",
            "allowed_skills": ["skill_name"],
            "skill_groups": [
                {
                    "group_id": "snake_case_group",
                    "title": "short title",
                    "skills": ["skill_name"],
                    "rationale": "why these skills belong together",
                }
            ],
            "stage_skill_cap": "integer 1-2",
        },
    }


def proposal_from_dict(raw: dict[str, Any]) -> TaskSkillProposal:
    data = extract_task_skill_proposal_dict(raw)
    groups = []
    for item in data.get("skill_groups", []):
        if not isinstance(item, dict):
            continue
        groups.append(
            SkillGroupProposal(
                group_id=str(item.get("group_id", "")).strip(),
                title=str(item.get("title", "")).strip(),
                skills=[str(skill).strip() for skill in item.get("skills", []) if str(skill).strip()],
                rationale=str(item.get("rationale", "")).strip(),
            )
        )
    return TaskSkillProposal(
        allowed_skills=[str(skill).strip() for skill in data.get("allowed_skills", []) if str(skill).strip()],
        skill_groups=groups,
        stage_skill_cap=max(1, int(data.get("stage_skill_cap", 1) or 1)),
        rationale=str(data.get("rationale", "")).strip(),
        source=str(data.get("source", "model") or "model"),
        diagnostics={},
    )


def as_runtime_task_skill_context(proposal: TaskSkillProposal | None) -> dict[str, Any]:
    return compact_task_skill_proposal(proposal)
