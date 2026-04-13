from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PlanStage:
    stage_id: str
    title: str
    description: str
    skill_group_id: str = ""
    required_skills: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    skill_query: str = ""
    artifact_targets: list[str] = field(default_factory=list)


@dataclass
class SkillGroupProposal:
    group_id: str
    title: str
    skills: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class TaskSkillProposal:
    allowed_skills: list[str] = field(default_factory=list)
    skill_groups: list[SkillGroupProposal] = field(default_factory=list)
    stage_skill_cap: int = 1
    rationale: str = ""
    source: str = "matcher"
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class DagBlueprintStage:
    stage_id: str
    title: str
    stage_kind: str
    node_type: str = "stage"
    node_depth: int = 0
    depends_on: list[str] = field(default_factory=list)
    artifact_targets: list[str] = field(default_factory=list)
    preferred_skill_group_id: str = ""
    required_skills: list[str] = field(default_factory=list)
    resource_profile: str = "producer"
    success_focus: list[str] = field(default_factory=list)


@dataclass
class DagBlueprint:
    strategy: str
    rationale: str
    stages: list[DagBlueprintStage] = field(default_factory=list)


@dataclass
class TaskPlan:
    objective: str
    stages: list[PlanStage]
    planner_notes: str = ""
    task_skill_proposal: TaskSkillProposal | None = None


@dataclass
class StageOutcome:
    stage_id: str
    worker_id: str
    success: bool
    summary: str
    artifacts: list[str]
    commands: list[str]
    duration_sec: float
    error: str = ""
    handoff: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class TaskResult:
    task_id: str
    session_key: str
    objective: str
    user_task: str
    success: bool
    final_answer: str
    plan: TaskPlan
    stage_outcomes: list[StageOutcome]
    routing_mode: str
    routing_decision: dict[str, Any]
    robustness_stats: dict[str, int]
    started_at: str
    ended_at: str
    agent_contributions: list[dict[str, Any]] = field(default_factory=list)
    session_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanningPreview:
    session_key: str
    user_task: str
    routing_mode: str
    routing_decision: dict[str, Any]
    plan: TaskPlan
    robustness_stats: dict[str, int]


@dataclass
class TaskArchetypeDecision:
    task_type: str
    routing_mode: str
    confidence: str
    rationale: str
    orchestration_pattern: str
    planner_scope: str = ""
    stage_count_hint: int = 0
    validation_mode: str = "standard"
    source: str = "model"


class PlannerHumanReactRequired(RuntimeError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


@dataclass
class SessionWorkerRecord:
    worker_key: str
    worker_id: str
    workspace: str
    skills: list[str] = field(default_factory=list)
    created_at: str = ""
    last_used_at: str = ""
    last_task_id: str = ""
    last_stage_id: str = ""
    last_summary: str = ""
    reuse_count: int = 0
    stage_history: list[str] = field(default_factory=list)
    recent_defects: list[str] = field(default_factory=list)
    codex_execution_mode: str = ""
    codex_parent_thread_id: str = ""
    codex_agent_ref: str = ""
    codex_agent_role: str = ""
    codex_agent_nickname: str = ""
    codex_subagent_thread_id: str = ""
    codex_subagent_status: str = ""
