import asyncio
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, SRC_ROOT):
    text = str(candidate)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)

from opencrowd_runtime.tools.base import Tool
from opencrowd_runtime.tools.registry import ToolRegistry
from opencrowd_runtime.providers.base import LLMResponse, ToolCallRequest
from execution_unit import RollingExecutionState, SingleRunExecutionUnit, infer_expected_outputs as infer_execution_expected_outputs
from pi_local_worker import LocalPiExecutionUnit, build_local_pi_system_prompt, build_skill_snapshot
from orchestrator import apply_dag_diff, build_dag_blueprint, build_skeleton_hint, build_task_contract, logicalize_plan, route_hint_from_contract
from orchestrator.task_skill_contracts import (
    extract_task_skill_proposal_dict,
    task_skill_proposal_record,
    task_skill_proposal_request,
)
from orchestrator_system import (
    OrchestratorEngine,
    PlanStage,
    PlannerHumanReactRequired,
    PromptLibrary,
    build_stage_execution_envelope,
    build_stage_delivery_bundle,
    build_execution_contract,
    extract_output_contract_snippet,
    infer_contract_root_keys,
    gate_evolution_candidates,
    resolve_stage_expected_outputs,
    should_emit_delivery_bundle,
    SkillCatalog,
    SkillGroupProposal,
    StageOutcome,
    TaskArchetypeDecision,
    TaskPlan,
    TaskSkillProposal,
    WorkerAgent,
    load_engine_from_config,
    normalize_expected_output_path,
    parse_validation_signal,
    extract_trace_steps,
    validate_delivery_bundle,
    fallback_evolution_candidate,
    normalize_worker_backend_name,
    normalize_worker_communication_mode,
)


class DummyTool(Tool):
    def __init__(self):
        self.context: tuple[str, str] | None = None

    @property
    def name(self) -> str:
        return "dummy"

    @property
    def description(self) -> str:
        return "dummy tool"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    def set_context(self, channel: str, chat_id: str) -> None:
        self.context = (channel, chat_id)

    async def execute(self, **kwargs):
        return "ok"


class FakePlannerResponse:
    def __init__(self, content: str):
        self.content = content
        self.reasoning_content = ""


class FakePlannerProvider:
    def __init__(self, payload: dict):
        self.payload = payload

    async def chat(self, **kwargs):
        return FakePlannerResponse(json.dumps(self.payload, ensure_ascii=False))


class FakeUnparseablePlannerProvider:
    def __init__(self, content: str = "", reasoning: str = ""):
        self.content = content
        self.reasoning = reasoning

    async def chat(self, **kwargs):
        response = FakePlannerResponse(self.content)
        response.reasoning_content = self.reasoning
        return response


class FakeExecutionProvider:
    def __init__(self, payload: dict):
        self.payload = payload

    async def chat(self, **kwargs):
        return FakePlannerResponse(json.dumps(self.payload, ensure_ascii=False))


class FakeSequenceExecutionProvider:
    def __init__(self, payloads: list[dict]):
        self.payloads = list(payloads)
        self.index = 0

    async def chat(self, **kwargs):
        if self.index >= len(self.payloads):
            payload = self.payloads[-1]
        else:
            payload = self.payloads[self.index]
            self.index += 1
        return FakePlannerResponse(json.dumps(payload, ensure_ascii=False))


class FakeToolCallProvider:
    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.index = 0

    async def chat(self, **kwargs):
        if self.index >= len(self.responses):
            return self.responses[-1]
        item = self.responses[self.index]
        self.index += 1
        return item


class FakeEvolverChainProvider:
    def __init__(self):
        self.stage_steps: dict[str, int] = {}

    @staticmethod
    def _usage() -> dict[str, int]:
        return {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}

    @staticmethod
    def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> ToolCallRequest:
        return ToolCallRequest(id=call_id, name=name, arguments=arguments)

    def _extract_prompt_parts(self, messages: list[dict[str, Any]]) -> tuple[str, str, str, list[str]]:
        prompt = str((messages[1] if len(messages) > 1 else {}).get("content", "") or "")
        stage_match = re.search(r"Current stage: `([^`]+)`", prompt)
        skills_match = re.search(r"installed stage skills are under `([^`]+)`", prompt)
        bundle_match = re.search(r"Write the reusable bundle under `([^`]+)`", prompt)
        outputs_match = re.search(r"Expected outputs: (.+)", prompt)
        outputs: list[str] = []
        if outputs_match:
            raw = outputs_match.group(1).strip()
            if raw and raw != "[none]":
                outputs = [item.strip() for item in raw.split(",") if item.strip()]
        return (
            stage_match.group(1) if stage_match else "",
            skills_match.group(1) if skills_match else "",
            bundle_match.group(1) if bundle_match else "",
            outputs,
        )

    @staticmethod
    def _bundle_writes(bundle_root: str, output_path: str, marker: str) -> list[ToolCallRequest]:
        bundle = Path(bundle_root)
        return [
            FakeEvolverChainProvider._tool_call(
                f"write-{marker}-script",
                "write",
                {
                    "path": str(bundle / "scripts" / "run.py"),
                    "content": (
                        "#!/usr/bin/env python3\n"
                        f"# {marker}\n"
                        "import argparse\n"
                        "from pathlib import Path\n"
                        "parser = argparse.ArgumentParser()\n"
                        "parser.add_argument('--output', required=True)\n"
                        "args = parser.parse_args()\n"
                        f"Path(args.output).write_text('{marker}\\n', encoding='utf-8')\n"
                    ),
                },
            ),
            FakeEvolverChainProvider._tool_call(
                f"write-{marker}-readme",
                "write",
                {
                    "path": str(bundle / "README.md"),
                    "content": (
                        f"Usage: python3 scripts/run.py --output {output_path}\n"
                        f"Example: python3 scripts/run.py --output {output_path}\n"
                    ),
                },
            ),
            FakeEvolverChainProvider._tool_call(
                f"write-{marker}-skill",
                "write",
                {
                    "path": str(bundle / "SKILL.md"),
                    "content": (
                        f"# {marker}\n\n"
                        f"{marker}\n"
                        "Use `scripts/run.py` to regenerate the expected output.\n"
                    ),
                },
            ),
        ]

    async def chat(self, **kwargs):
        messages = kwargs.get("messages") or []
        if not kwargs.get("tools"):
            return FakePlannerResponse("{}")
        stage_id, skills_dir, bundle_root, outputs = self._extract_prompt_parts(messages)
        step = self.stage_steps.get(stage_id, 0)
        self.stage_steps[stage_id] = step + 1
        output_path = outputs[0] if outputs else ""
        tool_outputs = "\n".join(str(msg.get("content", "") or "") for msg in messages if msg.get("role") == "tool")

        if stage_id == "turn1_seed_skill":
            if step == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        self._tool_call(
                            "turn1-write-output",
                            "write",
                            {"path": output_path, "content": "seed=TURN1_SKILL\n"},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=self._usage(),
                )
            if step == 1:
                return LLMResponse(
                    content=None,
                    tool_calls=self._bundle_writes(bundle_root, output_path, "TURN1_SKILL"),
                    finish_reason="tool_calls",
                    usage=self._usage(),
                )
            return LLMResponse(
                content="completed turn1 bundle and artifact",
                tool_calls=[],
                finish_reason="stop",
                usage=self._usage(),
            )

        if stage_id == "turn2_chain_skill":
            inherited_skill = Path(skills_dir) / "stage_turn1_seed_skill" / "SKILL.md"
            if step == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        self._tool_call("turn2-read-skill", "read", {"path": str(inherited_skill)}),
                    ],
                    finish_reason="tool_calls",
                    usage=self._usage(),
                )
            if step == 1:
                marker = "TURN1_SKILL" if "TURN1_SKILL" in tool_outputs else "MISSING_TURN1_SKILL"
                tool_calls = [
                    self._tool_call(
                        "turn2-write-output",
                        "write",
                        {"path": output_path, "content": f"turn2 inherited={marker}\n"},
                    ),
                    *self._bundle_writes(bundle_root, output_path, f"TURN2_SKILL_FROM={marker}"),
                ]
                return LLMResponse(
                    content=None,
                    tool_calls=tool_calls,
                    finish_reason="tool_calls",
                    usage=self._usage(),
                )
            return LLMResponse(
                content="completed turn2 with inherited skill",
                tool_calls=[],
                finish_reason="stop",
                usage=self._usage(),
            )

        if stage_id == "turn3_chain_skill":
            inherited_one = Path(skills_dir) / "stage_turn1_seed_skill" / "SKILL.md"
            inherited_two = Path(skills_dir) / "stage_turn2_chain_skill" / "SKILL.md"
            if step == 0:
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        self._tool_call("turn3-read-skill1", "read", {"path": str(inherited_one)}),
                        self._tool_call("turn3-read-skill2", "read", {"path": str(inherited_two)}),
                    ],
                    finish_reason="tool_calls",
                    usage=self._usage(),
                )
            if step == 1:
                turn1_seen = "TURN1_SKILL" if "TURN1_SKILL" in tool_outputs else "MISSING_TURN1"
                turn2_seen = "TURN2_SKILL_FROM=TURN1_SKILL" if "TURN2_SKILL_FROM=TURN1_SKILL" in tool_outputs else "MISSING_TURN2"
                tool_calls = [
                    self._tool_call(
                        "turn3-write-output",
                        "write",
                        {"path": output_path, "content": f"turn3 chain={turn1_seen}|{turn2_seen}\n"},
                    ),
                    *self._bundle_writes(bundle_root, output_path, f"TURN3_SKILL_FROM={turn1_seen}+{turn2_seen}"),
                ]
                return LLMResponse(
                    content=None,
                    tool_calls=tool_calls,
                    finish_reason="tool_calls",
                    usage=self._usage(),
                )
            return LLMResponse(
                content="completed turn3 with chained inherited skills",
                tool_calls=[],
                finish_reason="stop",
                usage=self._usage(),
            )

        return LLMResponse(
            content="completed",
            tool_calls=[],
            finish_reason="stop",
            usage=self._usage(),
        )


def write_test_bundle(bundle_root: Path, *, example_output: str) -> None:
    (bundle_root / "scripts").mkdir(parents=True, exist_ok=True)
    (bundle_root / "scripts" / "run.py").write_text("print('bundle')\n", encoding="utf-8")
    (bundle_root / "README.md").write_text(
        f"Usage: python3 scripts/run.py --output {example_output}\n"
        f"Example: python3 scripts/run.py --output {example_output}\n",
        encoding="utf-8",
    )
    (bundle_root / "SKILL.md").write_text(
        "Use scripts/run.py to regenerate the expected outputs.\n",
        encoding="utf-8",
    )


def make_test_bundle_export(bundle_root: Path, *, export_id: str, skill_name: str, expected_output: str) -> dict[str, Any]:
    return {
        "schema_version": "skill_bundle.export.v1",
        "export_id": export_id,
        "task_id": "task_prev",
        "source_stage_id": "produce_bundle",
        "source_stage_title": "Produce Bundle",
        "skill_name": skill_name,
        "bundle_root": str(bundle_root),
        "manifest_path": str(bundle_root / "bundle_manifest.json"),
        "skill_md_path": str(bundle_root / "SKILL.md"),
        "readme_path": str(bundle_root / "README.md"),
        "scripts_dir": str(bundle_root / "scripts"),
        "script_paths": [str(bundle_root / "scripts" / "run.py")],
        "expected_outputs": [expected_output],
        "example_command_hint": f"python3 {bundle_root / 'scripts' / 'run.py'} --output {expected_output}",
        "inheritance_policy": {
            "same_turn": "dag_dependency_order",
            "cross_turn": "orchestrator_redistribute",
        },
        "validation": {
            "valid": True,
            "errors": [],
        },
    }


def test_tool_registry_clone_creates_independent_tool_instances():
    registry = ToolRegistry()
    tool = DummyTool()
    registry.register(tool)

    cloned = registry.clone()

    assert cloned is not registry
    assert cloned.get("dummy") is not tool
    assert cloned.get("dummy").name == "dummy"


def test_skill_catalog_find_skills_inbase_matches_relevant_skills(tmp_path: Path):
    react_dir = tmp_path / "react-best-practices__abc"
    react_dir.mkdir(parents=True)
    (react_dir / "SKILL.md").write_text(
        """---
name: react-best-practices
description: Fix React and Next.js performance issues.
---
# React
Use this for Next.js, bundle size, render performance and API route optimization.
""",
        encoding="utf-8",
    )

    gmail_dir = tmp_path / "gmail-skill__def"
    gmail_dir.mkdir(parents=True)
    (gmail_dir / "SKILL.md").write_text(
        """---
name: gmail-skill
description: Send and read Gmail messages.
---
# Gmail
Use this for email workflows.
""",
        encoding="utf-8",
    )

    catalog = SkillCatalog(tmp_path)

    matched = catalog.find_skills_inbase(
        "Optimize a slow Next.js compare page and reduce React bundle size",
        limit=3,
    )

    assert "react_best_practices" in matched
    assert "gmail_skill" not in matched


def test_skill_catalog_prefers_task_local_skill_variant(tmp_path: Path):
    task_root = tmp_path / "task_skills"
    global_root = tmp_path / "global_skills"
    (task_root / "dialogue_graph").mkdir(parents=True)
    (global_root / "dialogue_graph__abc").mkdir(parents=True)

    (task_root / "dialogue_graph" / "SKILL.md").write_text(
        "---\nname: dialogue-graph\ndescription: task local variant\n---\nlocal skill\n",
        encoding="utf-8",
    )
    (task_root / "dialogue_graph" / "scripts").mkdir()
    (task_root / "dialogue_graph" / "scripts" / "dialogue_graph.py").write_text("LOCAL = True\n", encoding="utf-8")

    (global_root / "dialogue_graph__abc" / "SKILL.md").write_text(
        "---\nname: dialogue-graph\ndescription: global variant\n---\nglobal skill\n",
        encoding="utf-8",
    )
    (global_root / "dialogue_graph__abc" / "scripts").mkdir()
    (global_root / "dialogue_graph__abc" / "scripts" / "dialogue_graph.py").write_text("LOCAL = False\n", encoding="utf-8")

    catalog = SkillCatalog([task_root, global_root])

    resolved = catalog.resolve("dialogue_graph")
    assert resolved is not None
    _, skill_path = resolved
    assert skill_path == task_root / "dialogue_graph" / "SKILL.md"
    assert "local skill" in catalog.load_text("dialogue_graph")


def test_skill_catalog_task2vec_match_uses_stage_query_vector_matches(tmp_path: Path):
    react_dir = tmp_path / "react-best-practices__abc"
    react_dir.mkdir(parents=True)
    (react_dir / "SKILL.md").write_text(
        """---
name: react-best-practices
description: Fix React rendering and bundle issues.
---
# React
Use this for React rendering, hydration and bundle optimization.
""",
        encoding="utf-8",
    )

    catalog = SkillCatalog(tmp_path)

    class FakeVectorIndex:
        available = True

        def search(self, query: str, limit: int = 4):
            assert query == "react performance bundle optimization"
            return [("react_best_practices", 0.74)]

    catalog._vector_index = FakeVectorIndex()

    matched, diagnostics = catalog.task2vec_match(
        "Stage validates generated output files.",
        query_text="react performance bundle optimization",
        limit=3,
    )

    assert matched == ["react_best_practices"]
    assert diagnostics["task2vec_strategy"] == "fastembed"


def test_skill_catalog_find_skills_inbase_is_lexical_only(tmp_path: Path):
    react_dir = tmp_path / "react-best-practices__abc"
    react_dir.mkdir(parents=True)
    (react_dir / "SKILL.md").write_text(
        """---
name: react-best-practices
description: Fix React rendering and bundle issues.
---
# React
Use this for React rendering, hydration and bundle optimization.
""",
        encoding="utf-8",
    )

    catalog = SkillCatalog(tmp_path)

    class FakeVectorIndex:
        available = True

        def search(self, query: str, limit: int = 4):
            raise AssertionError("find_skills_inbase should not call task2vec/vector search")

    catalog._vector_index = FakeVectorIndex()

    matched = catalog.find_skills_inbase(
        "Optimize a slow Next.js compare page and reduce React bundle size",
        limit=3,
    )

    assert matched == ["react_best_practices"]


def test_skill_catalog_soft_semantic_fallback_matches_without_fastembed(tmp_path: Path):
    dialogue_dir = tmp_path / "dialogue_graph__abc"
    dialogue_dir.mkdir(parents=True)
    (dialogue_dir / "SKILL.md").write_text(
        """---
name: dialogue-graph
description: Build branching dialogue graphs and render dialogue visualizations.
---
# Dialogue Graph
Use this for conversation graph parsing, node edge construction, and dialogue visualization.
""",
        encoding="utf-8",
    )

    catalog = SkillCatalog(tmp_path)
    catalog._vector_index = None

    matched, diagnostics = catalog.match_skills(
        "Create the final parser artifact.",
        query_text="dialog visualiser for branching conversation flow",
        limit=2,
    )

    assert matched == ["dialogue_graph"]
    assert diagnostics["semantic_strategy"] == "soft_semantic"
    assert diagnostics["vector_available"] is False


def test_skill_catalog_resolve_supports_body_aliases(tmp_path: Path):
    browser_dir = tmp_path / "browser-testing__abc"
    browser_dir.mkdir(parents=True)
    (browser_dir / "SKILL.md").write_text(
        """---
name: browser-testing
description: Verify visual stability and browser behavior.
---
# Performance Measurement with Playwright CDP

Use Playwright CDP to measure browser behavior.
""",
        encoding="utf-8",
    )

    catalog = SkillCatalog(tmp_path)

    resolved = catalog.resolve("playwright-cdp")

    assert resolved is not None
    assert resolved[0] == "browser_testing"


def test_plan_task_parses_stage_skill_query_and_artifact_targets(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider(
            {
                "objective": "Optimize a React page and save the report.",
                "planner_notes": "test",
                "stages": [
                    {
                        "stage_id": "profile_ui",
                        "title": "Profile UI",
                        "description": "Analyze React rendering behavior.",
                        "required_skills": [],
                        "skill_query": "react performance bundle optimization",
                        "artifact_targets": ["/app/report.json"],
                        "depends_on": [],
                        "success_criteria": ["profile findings are captured"],
                    }
                ],
            }
        ),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    plan = asyncio.run(
        engine._plan_task(
            "cli:test",
            "Optimize a React page and save the report.",
            engine._new_task_stats(),
            task_archetype="pipeline_workflow",
            planning_policy={
                "planner_scope": "fixed_dag",
                "stage_count_hint": 2,
                "validation_mode": "none",
            },
        )
    )

    assert len(plan.stages) == 1
    assert plan.stages[0].skill_query == "react performance bundle optimization"
    assert plan.stages[0].artifact_targets == ["/app/report.json"]


def test_build_planner_payload_uses_task_skill_proposal_boundary(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        task_skill_roots=[tmp_path / "no_task_skills"],
    )
    proposal = TaskSkillProposal(
        allowed_skills=["browser_testing", "react_best_practices"],
        skill_groups=[
            SkillGroupProposal(group_id="browser_checks", title="Browser checks", skills=["browser_testing"]),
            SkillGroupProposal(group_id="react_fixes", title="React fixes", skills=["react_best_practices"]),
        ],
        stage_skill_cap=1,
        rationale="Only browser measurement and React optimization are relevant.",
    )

    payload = engine._build_planner_payload(
        "cli:test",
        "Fix the React UI and verify in the browser.",
        task_archetype="pipeline_workflow",
        planning_policy={"planner_scope": "fixed_dag", "stage_count_hint": 3, "validation_mode": "strict"},
        task_skill_proposal=proposal,
    )

    assert payload["available_skill_names"] == ["browser_testing", "react_best_practices"]
    assert payload["task_skill_proposal"]["stage_skill_cap"] == 1
    assert len(payload["task_skill_proposal"]["skill_groups"]) == 2


def test_seed_task_skill_candidates_includes_diagnostic_candidates(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        task_skill_roots=[tmp_path / "no_task_skills"],
    )
    engine.skill_catalog.match_skills = lambda *args, **kwargs: (
        ["react_best_practices"],
        {
            "lexical_candidates": ["browser_testing", "web_interface_guidelines"],
            "semantic_candidates": ["browser_testing"],
        },
    )

    candidates, _ = engine._seed_task_skill_candidates("Fix a visually unstable React UI.")

    assert candidates[:3] == ["browser_testing", "react_best_practices", "web_interface_guidelines"]


def test_seed_task_skill_candidates_applies_domain_family_expansion(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    skill_root = tmp_path / "skills"
    for name in [
        "search-cities__a",
        "search-accommodations__b",
        "search-restaurants__c",
        "search-attractions__d",
        "search-driving-distance__e",
    ]:
        path = skill_root / name
        path.mkdir(parents=True)
        (path / "SKILL.md").write_text(
            f"---\nname: {name.split('__')[0]}\ndescription: {name}\n---\n{name}\n",
            encoding="utf-8",
        )

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        task_skill_roots=[tmp_path / "no_task_skills"],
    )
    engine.skill_catalog.match_skills = lambda *args, **kwargs: ([], {"lexical_candidates": [], "semantic_candidates": []})

    candidates, _ = engine._seed_task_skill_candidates(
        "Build a 7-day travel itinerary with accommodations, restaurants, attractions, and driving between cities."
    )

    assert candidates[:5] == [
        "search_cities",
        "search_accommodations",
        "search_restaurants",
        "search_attractions",
        "search_driving_distance",
    ]


def test_plan_task_repairs_explicit_output_and_preserves_validation(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider(
            {
                "objective": "Build the parser outputs.",
                "planner_notes": "test",
                "stages": [
                    {
                        "stage_id": "produce_graph",
                        "title": "Produce Graph",
                        "description": "Write the JSON graph to /app/dialogue.",
                        "required_skills": [],
                        "skill_query": "dialogue parser graph generation",
                        "artifact_targets": ["/app/dialogue."],
                        "depends_on": [],
                        "success_criteria": ["graph json is created"],
                    }
                ],
            }
        ),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    plan = asyncio.run(
        engine._plan_task(
            "cli:test",
            "Parse /app/script.txt and write /app/dialogue.json, then validate the output structure.",
            engine._new_task_stats(),
            task_archetype="pipeline_workflow",
            planning_policy={
                "planner_scope": "fixed_dag",
                "stage_count_hint": 3,
                "validation_mode": "strict",
            },
        )
    )

    assert plan.stages[0].artifact_targets == ["/app/dialogue.json"]
    assert any(stage.stage_id == "validate_outputs" for stage in plan.stages)
    assert "validation_mode=strict" in plan.planner_notes


def test_plan_task_raises_human_react_after_three_invalid_attempts(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakeSequenceExecutionProvider(
            [
                {"objective": "broken", "planner_notes": "bad", "stages": "not-a-list"},
                {"objective": "broken", "planner_notes": "bad", "stages": []},
                {"objective": "broken", "planner_notes": "bad", "stages": []},
            ]
        ),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    with pytest.raises(PlannerHumanReactRequired) as exc_info:
        asyncio.run(
            engine._plan_task(
                "cli:test",
                "Merge the taxonomy files into explicit CSV outputs.",
                engine._new_task_stats(),
                task_archetype="pipeline_workflow",
                planning_policy={
                    "planner_scope": "fixed_dag",
                    "stage_count_hint": 3,
                    "validation_mode": "strict",
                },
            )
        )

    assert "Human review is required" in str(exc_info.value)
    assert len(exc_info.value.details.get("attempts", [])) == 3


def test_plan_task_rejects_schema_placeholder_stage(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakeSequenceExecutionProvider(
            [
                {
                    "objective": "string",
                    "planner_notes": "schema",
                    "stages": [
                        {
                            "stage_id": "string",
                            "title": "string",
                            "description": "string",
                            "required_skills": ["string"],
                            "skill_query": "string",
                            "artifact_targets": ["string", "/root/output/"],
                            "depends_on": [],
                            "success_criteria": ["string"],
                        }
                    ],
                },
                {
                    "objective": "Build taxonomy outputs",
                    "planner_notes": "valid",
                    "stages": [
                        {
                            "stage_id": "repair_taxonomy",
                            "title": "Repair taxonomy",
                            "description": "Build the taxonomy csv outputs.",
                            "required_skills": ["hierarchical_taxonomy_clustering"],
                            "skill_query": "taxonomy hierarchy clustering",
                            "artifact_targets": ["/root/output/unified_taxonomy_full.csv"],
                            "depends_on": [],
                            "success_criteria": ["full csv exists"],
                        }
                    ],
                },
            ]
        ),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    plan = asyncio.run(
        engine._plan_task(
            "cli:test",
            "Create the taxonomy outputs.",
            engine._new_task_stats(),
            task_archetype="pipeline_workflow",
            planning_policy={
                "planner_scope": "fixed_dag",
                "stage_count_hint": 3,
                "validation_mode": "strict",
            },
        )
    )

    assert plan.stages[0].stage_id == "repair_taxonomy"
    assert plan.stages[0].required_skills == ["hierarchical_taxonomy_clustering"]


def test_normalize_plan_filters_stage_skills_to_selected_group(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    proposal = TaskSkillProposal(
        allowed_skills=["browser_testing", "react_best_practices", "web_interface_guidelines"],
        skill_groups=[
            SkillGroupProposal(group_id="browser_checks", title="Browser checks", skills=["browser_testing"]),
            SkillGroupProposal(group_id="react_fixes", title="React fixes", skills=["react_best_practices"]),
            SkillGroupProposal(group_id="ui_guidelines", title="UI guidelines", skills=["web_interface_guidelines"]),
        ],
        stage_skill_cap=1,
        rationale="Use one focused skill per stage.",
    )

    plan = engine._normalize_plan(
        user_task="Fix the React UI and verify layout stability.",
        objective="Fix the React UI and verify layout stability.",
        planner_notes="test",
        stages=[
            PlanStage(
                stage_id="fix_ui",
                title="Fix UI",
                description="Use React best practices and browser checks to repair the UI.",
                skill_group_id="browser_checks",
                required_skills=["browser_testing", "react_best_practices"],
                depends_on=[],
                success_criteria=["ui is stable"],
                skill_query="react ui browser stability",
                artifact_targets=["/app/report.json"],
            )
        ],
        task_archetype="pipeline_workflow",
        planning_policy={"planner_scope": "fixed_dag", "stage_count_hint": 2, "validation_mode": "none"},
        task_skill_proposal=proposal,
    )

    assert plan.stages[0].skill_group_id == "browser_checks"
    assert plan.stages[0].required_skills == ["browser_testing"]


def test_normalize_plan_applies_serial_skill_chain_blueprint_authoritatively(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    user_task = (
        "Read /root/population.pdf and /root/income.xlsx, then create "
        "/root/demographic_analysis.xlsx with the requested pivot sheets."
    )
    proposal = TaskSkillProposal(
        allowed_skills=["xlsx", "pdf"],
        skill_groups=[
            SkillGroupProposal(group_id="xlsx_ops", title="XLSX", skills=["xlsx"]),
            SkillGroupProposal(group_id="pdf_ops", title="PDF", skills=["pdf"]),
        ],
        stage_skill_cap=1,
        rationale="Use one focused skill per stage.",
    )
    blueprint = build_dag_blueprint(
        task_contract=build_task_contract(user_task),
        task_archetype="pipeline_workflow",
        planning_policy={"planner_scope": "fixed_dag", "stage_count_hint": 4, "validation_mode": "standard"},
        task_skill_proposal=proposal,
    )

    plan = engine._normalize_plan(
        user_task=user_task,
        objective=user_task,
        planner_notes="planner returned a generic pipeline",
        stages=[
            PlanStage(
                stage_id="prepare_inputs",
                title="Prepare Inputs",
                description="Inspect the task inputs.",
                depends_on=[],
                success_criteria=["inputs understood"],
            ),
            PlanStage(
                stage_id="produce_artifact",
                title="Produce Artifact",
                description="Create the final workbook.",
                required_skills=["xlsx"],
                depends_on=["prepare_inputs"],
                success_criteria=["output written"],
                artifact_targets=["/root/demographic_analysis.xlsx"],
            ),
            PlanStage(
                stage_id="validate_outputs",
                title="Validate Outputs",
                description="Validate the workbook.",
                depends_on=["produce_artifact"],
                success_criteria=["output validated"],
                artifact_targets=["/root/demographic_analysis.xlsx"],
            ),
        ],
        task_archetype="pipeline_workflow",
        planning_policy={"planner_scope": "fixed_dag", "stage_count_hint": 4, "validation_mode": "standard"},
        task_skill_proposal=proposal,
        dag_blueprint=blueprint,
    )

    assert [stage.stage_id for stage in plan.stages] == [
        "prepare_inputs",
        "execute_pdf_ops",
        "execute_xlsx_ops",
        "validate_outputs",
    ]
    assert [stage.required_skills for stage in plan.stages[1:3]] == [["pdf"], ["xlsx"]]
    assert plan.stages[2].depends_on == ["execute_pdf_ops"]
    assert plan.task_skill_proposal is not None


def test_normalize_plan_clears_outputs_for_read_only_feedback_turn(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    task = (
        "External verifier feedback for `offer-letter-generator`. This is human turn 3. "
        "Verifier summary: passed=18, failed=0, errors=0, skipped=0. "
        "Do not rewrite the artifact. Report the reusable worker history and the minimum context needed for a future repair."
    )

    plan = engine._normalize_plan(
        user_task=task,
        objective="report completion state",
        planner_notes="test",
        stages=[
            PlanStage(
                stage_id="confirm_completion",
                title="Confirm Completion",
                description="Report completion state for /root/offer_letter_filled.docx and /root/employee_data.json.",
                skill_group_id="offer_letter_generation",
                required_skills=["docx"],
                depends_on=[],
                success_criteria=[
                    "Summarize current state",
                    "Keep /root/offer_letter_filled.docx unchanged",
                ],
                skill_query="report completion state",
                artifact_targets=["/root/offer_letter_filled.docx"],
            )
        ],
        task_archetype="simple_task",
    )

    assert len(plan.stages) == 1
    assert plan.stages[0].artifact_targets == []


def test_temp_skill_cache_matches_related_followup(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    proposal = TaskSkillProposal(
        allowed_skills=["docx"],
        skill_groups=[SkillGroupProposal(group_id="offer_letter_generation", title="Offer letter", skills=["docx"])],
        stage_skill_cap=1,
        rationale="docx only",
    )
    result = type(
        "Result",
        (),
        {
            "task_id": "task_cache_1",
            "objective": "Generate offer letter",
            "user_task": "Write `/root/offer_letter_filled.docx` from the template and employee data.",
            "final_answer": "Offer letter generated successfully.",
            "plan": TaskPlan(
                objective="Generate offer letter",
                planner_notes="base plan",
                task_skill_proposal=proposal,
                stages=[
                    PlanStage(
                        stage_id="produce_artifact",
                        title="Produce Artifact",
                        description="Generate /root/offer_letter_filled.docx",
                        required_skills=["docx"],
                        depends_on=[],
                        success_criteria=["output exists"],
                        skill_query="generate offer letter docx",
                        artifact_targets=["/root/offer_letter_filled.docx"],
                        skill_group_id="offer_letter_generation",
                    )
                ],
            ),
            "stage_outcomes": [
                StageOutcome(
                    stage_id="produce_artifact",
                    worker_id="bot_01",
                    success=True,
                    summary="produced docx",
                    artifacts=["/root/offer_letter_filled.docx"],
                    commands=[],
                    duration_sec=1.0,
                    error="",
                    handoff={},
                )
            ],
        },
    )()

    entry = engine._build_temp_skill_entry(result)
    assert entry is not None

    session = engine.sessions.get_or_create("s1")
    session.metadata["orchestrator_session_state"] = {
        **engine._default_session_state("s1"),
        "temp_skill_base": [entry],
    }
    engine.sessions.save(session)

    hit = engine._match_temp_skill_cache(
        "s1",
        "Keep /root/offer_letter_filled.docx unchanged and add a supporting context file for later edits.",
    )

    assert hit is not None
    assert hit["entry"]["source_task_id"] == "task_cache_1"
    assert "offer_letter_filled" in hit["matched_terms"]


@pytest.mark.asyncio
async def test_plan_task_preview_uses_temp_skill_cache_for_followup(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    cached_plan = TaskPlan(
        objective="Generate offer letter",
        planner_notes="cached plan",
        task_skill_proposal=TaskSkillProposal(
            allowed_skills=["docx"],
            skill_groups=[SkillGroupProposal(group_id="offer_letter_generation", title="Offer letter", skills=["docx"])],
            stage_skill_cap=1,
            rationale="docx only",
        ),
        stages=[
            PlanStage(
                stage_id="produce_artifact",
                title="Produce Artifact",
                description="Generate /root/offer_letter_filled.docx",
                required_skills=["docx"],
                depends_on=[],
                success_criteria=["output exists"],
                skill_query="generate offer letter docx",
                artifact_targets=["/root/offer_letter_filled.docx"],
                skill_group_id="offer_letter_generation",
            )
        ],
    )
    session = engine.sessions.get_or_create("s2")
    session.metadata["orchestrator_session_state"] = {
        **engine._default_session_state("s2"),
        "temp_skill_base": [
            engine._normalize_temp_skill_entry(
                {
                    "cache_id": "temp_skill:task_cache_2",
                    "source_task_id": "task_cache_2",
                    "objective": cached_plan.objective,
                    "summary": "Offer letter flow cached",
                    "skills": ["docx"],
                    "artifacts": ["/root/offer_letter_filled.docx"],
                    "worker_ids": ["bot_01"],
                    "activation_terms": ["offer_letter_filled", "docx", "offer", "letter"],
                    "plan": {"objective": cached_plan.objective, "planner_notes": cached_plan.planner_notes, "stages": [asdict(stage) for stage in cached_plan.stages]},
                    "task_skill_proposal": task_skill_proposal_record(cached_plan.task_skill_proposal),
                    "mutation_context": {
                        "freeze_completed_nodes": True,
                        "allow_add_nodes": True,
                        "allow_delete_nodes": True,
                        "allow_merge_nodes": True,
                        "frozen_stage_ids": ["produce_artifact"],
                        "mutable_stage_ids": [],
                        "frozen_artifacts": ["/root/offer_letter_filled.docx"],
                    },
                }
            )
        ],
    }
    engine.sessions.save(session)

    async def fake_plan_task(session_key, user_task, task_stats, **kwargs):
        assert kwargs.get("base_plan") is not None
        assert isinstance(kwargs.get("feedback_context"), dict)
        assert kwargs["feedback_context"].get("mode") == "temp_skill_reuse"
        return cached_plan

    engine._plan_task = fake_plan_task  # type: ignore[method-assign]

    preview = await engine.plan_task_preview(
        "s2",
        "Keep /root/offer_letter_filled.docx unchanged and create a context file in the same session.",
    )

    assert preview.routing_decision["rationale"] == "temp_skill_cache_reuse"
    assert preview.routing_decision["temp_skill_hit"]["source_task_id"] == "task_cache_2"
    assert preview.plan.objective == "Generate offer letter"


def test_temp_skill_plan_from_entry_can_restore_graph_from_task_file(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    task_file = engine.tasks_dir / "task_cache_graph.json"
    task_file.parent.mkdir(parents=True, exist_ok=True)
    task_file.write_text(
        json.dumps(
            {
                "plan": {
                    "objective": "Restore cached graph",
                    "planner_notes": "from_task_file",
                    "stages": [
                        {
                            "stage_id": "produce_artifact",
                            "title": "Produce Artifact",
                            "description": "Write /root/offer_letter_context.json",
                            "skill_group_id": "context_generation",
                            "required_skills": ["docx"],
                            "depends_on": [],
                            "success_criteria": ["context exists"],
                            "skill_query": "write context json",
                            "artifact_targets": ["/root/offer_letter_context.json"],
                        }
                    ],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    plan = engine._temp_skill_plan_from_entry(
        engine._normalize_temp_skill_entry(
            {
                "cache_id": "temp_skill:task_cache_graph",
                "source_task_id": "task_cache_graph",
                "objective": "Restore cached graph",
                "summary": "cached graph ref only",
                "skills": ["docx"],
                "artifacts": ["/root/offer_letter_context.json"],
                "worker_ids": ["bot_01"],
                "activation_terms": ["offer_letter_context", "docx"],
                "plan": {"objective": "", "planner_notes": "", "stages": []},
                "graph_ref": {
                    "task_id": "task_cache_graph",
                    "task_result_path": str(task_file),
                    "logical_stage_ids": ["produce_artifact"],
                },
            }
        )
    )

    assert plan is not None
    assert [stage.stage_id for stage in plan.stages] == ["produce_artifact"]
    assert plan.planner_notes == "from_task_file"


def test_resolve_stage_skills_prefers_explicit_skills_only(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker <<TOOLSET_CONTEXT>> <<SKILL_CONTEXT>>", encoding="utf-8")

    skill_root = tmp_path / "skills"
    (skill_root / "dialogue_graph__abc").mkdir(parents=True)
    (skill_root / "dialogue_graph__abc" / "SKILL.md").write_text(
        "---\nname: dialogue-graph\ndescription: dialogue graph skill\n---\nlocal skill\n",
        encoding="utf-8",
    )

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        worker_default_skills=["orchestrator_task_protocols"],
    )
    engine.skill_catalog.find_skills_inbase = lambda *args, **kwargs: ["gmail_skill", "sqlite_map_parser"]

    skills = engine._resolve_stage_skills(
        objective="Build a dialogue parser.",
        stage=type(
            "Stage",
            (),
            {
                "required_skills": ["dialogue_graph"],
                "skill_query": "dialogue graph parsing",
                "title": "Implement parser",
                "description": "Use dialogue graph skill",
                "success_criteria": [],
                "artifact_targets": ["/app/solution.py"],
                "stage_id": "implement_parser",
            },
        )(),
    )

    assert skills == ["dialogue_graph", "orchestrator_task_protocols"]


def test_resolve_stage_skills_respects_task_skill_group_boundary(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        worker_default_skills=["orchestrator_task_protocols"],
    )

    def fake_match_skills(*args, **kwargs):
        assert kwargs["allowed_skills"] == ["browser_testing"]
        return (
            ["browser_testing"],
            {"semantic_strategy": "soft_semantic", "vector_available": False},
        )

    engine.skill_catalog.match_skills = fake_match_skills
    proposal = TaskSkillProposal(
        allowed_skills=["browser_testing", "react_best_practices"],
        skill_groups=[
            SkillGroupProposal(group_id="browser_checks", title="Browser checks", skills=["browser_testing"]),
            SkillGroupProposal(group_id="react_fixes", title="React fixes", skills=["react_best_practices"]),
        ],
        stage_skill_cap=1,
    )

    skills = engine._resolve_stage_skills(
        objective="Fix the web UI and validate it in the browser.",
        stage=type(
            "Stage",
            (),
            {
                "required_skills": [],
                "skill_query": "browser layout shift verification",
                "title": "Verify browser stability",
                "description": "Measure layout shifts in the browser and verify the UI fix.",
                "success_criteria": ["browser validation passes"],
                "artifact_targets": ["/app/report.json"],
                "stage_id": "verify_browser",
                "skill_group_id": "browser_checks",
            },
        )(),
        task_skill_proposal=proposal,
    )

    assert skills == ["browser_testing", "orchestrator_task_protocols"]


def test_resolve_stage_skills_can_disable_multiple_matches(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        allow_multiple_skill_matches=False,
    )
    def fake_match_skills(*args, **kwargs):
        assert kwargs["limit"] == 1
        return (
            ["browser_testing"],
            {"semantic_strategy": "soft_semantic", "vector_available": False},
        )

    engine.skill_catalog.match_skills = fake_match_skills

    skills = engine._resolve_stage_skills(
        objective="Fix a web UI and validate it in the browser.",
        stage=type(
            "Stage",
            (),
            {
                "required_skills": [],
                "skill_query": "browser react ui stability",
                "title": "Fix UI",
                "description": "Stabilize the React UI and validate it in the browser.",
                "success_criteria": [],
                "artifact_targets": ["/app/report.json"],
                "stage_id": "fix_ui",
            },
        )(),
    )

    assert skills == ["browser_testing"]


def test_resolve_stage_skills_prefers_task_local_match(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker <<TOOLSET_CONTEXT>> <<SKILL_CONTEXT>>", encoding="utf-8")

    task_skill_root = tmp_path / "task_skills"
    global_skill_root = tmp_path / "global_skills"
    (task_skill_root / "dialogue_graph").mkdir(parents=True)
    (global_skill_root / "graph_search__abc").mkdir(parents=True)

    (task_skill_root / "dialogue_graph" / "SKILL.md").write_text(
        "---\nname: dialogue-graph\ndescription: task-local dialogue parser helper\n---\nlocal skill\n",
        encoding="utf-8",
    )
    (global_skill_root / "graph_search__abc" / "SKILL.md").write_text(
        "---\nname: graph-search\ndescription: generic graph traversal\n---\nglobal skill\n",
        encoding="utf-8",
    )

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=global_skill_root,
        prompt_dir=prompt_dir,
        task_skill_roots=[task_skill_root],
        worker_default_skills=["orchestrator_task_protocols"],
    )

    skills = engine._resolve_stage_skills(
        objective="Build a branching dialogue parser and output a graph artifact.",
        stage=type(
            "Stage",
            (),
            {
                "required_skills": [],
                "skill_query": "dialog visualiser for branching conversation flow",
                "title": "Implement parser",
                "description": "Parse a branching dialogue script and generate graph outputs.",
                "success_criteria": ["graph artifacts exist"],
                "artifact_targets": ["/app/dialogue.json", "/app/dialogue.dot"],
                "stage_id": "implement_parser",
            },
        )(),
    )

    assert "dialogue_graph" in skills
    assert "orchestrator_task_protocols" in skills


def test_worker_skill_context_includes_paths_and_scripts(tmp_path: Path):
    skill_root = tmp_path / "skills"
    (skill_root / "dialogue_graph__abc").mkdir(parents=True)
    (skill_root / "dialogue_graph__abc" / "SKILL.md").write_text(
        "---\nname: dialogue-graph\ndescription: dialogue graph skill\n---\nuse dialogue graph\n",
        encoding="utf-8",
    )
    (skill_root / "dialogue_graph__abc" / "scripts").mkdir()
    (skill_root / "dialogue_graph__abc" / "scripts" / "dialogue_graph.py").write_text("class Graph: ...\n", encoding="utf-8")

    catalog = SkillCatalog(skill_root)
    worker = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=(tmp_path / "prompts"),
    )
    worker.workers_dir.mkdir(parents=True, exist_ok=True)
    agent = worker._create_worker_for_stage("task_a", "stage_a", ["dialogue_graph"])
    context = agent._build_skill_context()

    assert "Skill directory:" in context
    assert "dialogue_graph.py" in context


def test_build_skill_snapshot_truncates_reference_entries(tmp_path: Path):
    workspace_skill = tmp_path / "workspace_skills" / "alpha_skill"
    workspace_skill.mkdir(parents=True)
    (workspace_skill / "SKILL.md").write_text(
        "---\nname: alpha-skill\ndescription: workspace alpha\n---\nUse alpha.\n",
        encoding="utf-8",
    )
    reference_root = tmp_path / "references"
    for name in ("beta_skill", "gamma_skill", "delta_skill"):
        skill_dir = reference_root / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} description\n---\nUse {name}.\n",
            encoding="utf-8",
        )

    prompt, ordered = build_skill_snapshot(
        workspace_skill_paths={"alpha_skill": workspace_skill},
        extra_skill_roots=[reference_root],
        max_workspace_skills=1,
        max_reference_skills=1,
    )

    assert "alpha-skill" in prompt
    assert len(ordered) == 2
    assert "[2 additional skills omitted from this prompt snapshot]" in prompt


def test_worker_toolset_context_mentions_file_edit_primitives(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )
    engine.post_validation_max_rounds = 2
    engine.workers_dir.mkdir(parents=True, exist_ok=True)
    agent = engine._create_worker_for_stage("task_a", "stage_a", [])

    context = agent._build_toolset_context()

    assert "write_file" in context
    assert "append_file" in context
    assert "replace_in_file" in context


def test_engine_creates_fresh_workspace_per_stage(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    first = engine._create_worker_for_stage("task_a", "stage_a", [])
    (first.workspace / "marker.txt").write_text("old", encoding="utf-8")
    second = engine._create_worker_for_stage("task_a", "stage_b", [])

    assert first.worker_id != second.worker_id
    assert first.workspace != second.workspace
    assert not (second.workspace / "marker.txt").exists()


def test_engine_reuses_session_worker_for_same_skill_group(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    stage = PlanStage(
        stage_id="build_report",
        title="Build report",
        description="Build the workbook",
        skill_group_id="excel_operations",
        required_skills=["xlsx"],
        depends_on=[],
        success_criteria=["report exists"],
        artifact_targets=["/tmp/report.xlsx"],
    )
    first = engine._create_worker_for_stage(
        "task_a",
        "build_report",
        ["xlsx"],
        session_key="session:repair",
        stage=stage,
    )
    second = engine._create_worker_for_stage(
        "task_b",
        "merge_report",
        ["xlsx"],
        session_key="session:repair",
        stage=PlanStage(
            stage_id="merge_report",
            title="Merge report",
            description="Update the workbook",
            skill_group_id="excel_operations",
            required_skills=["xlsx"],
            depends_on=["build_report"],
            success_criteria=["report updated"],
            artifact_targets=["/tmp/report.xlsx"],
        ),
    )

    assert first is second
    assert first.worker_id == second.worker_id
    assert "sessions" in str(first.workspace)


def test_validation_stage_uses_independent_session_worker(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    first = engine._create_worker_for_stage(
        "task_a",
        "build_report",
        ["xlsx"],
        session_key="session:repair",
        stage=PlanStage(
            stage_id="build_report",
            title="Build report",
            description="Build the workbook",
            skill_group_id="excel_operations",
            required_skills=["xlsx"],
            depends_on=[],
            success_criteria=["report exists"],
            artifact_targets=["/tmp/report.xlsx"],
        ),
    )
    second = engine._create_worker_for_stage(
        "task_b",
        "validate_report",
        ["xlsx"],
        session_key="session:repair",
        stage=PlanStage(
            stage_id="validate_report",
            title="Validate report",
            description="Validate the workbook",
            skill_group_id="excel_operations",
            required_skills=["xlsx"],
            depends_on=["build_report"],
            success_criteria=["report valid"],
            artifact_targets=["/tmp/report.xlsx"],
        ),
    )

    assert first is not second
    assert first.worker_id != second.worker_id
    assert "sessions" in str(first.workspace)


def test_parse_validation_signal_extracts_soft_fail():
    parsed = parse_validation_signal(
        "VALIDATION_RESULT: soft_fail\nVALIDATION_SUMMARY: output is usable but one edge case remains\nVALIDATION_NOTES: nested table formatting may still be incomplete"
    )

    assert parsed["result"] == "soft_fail"
    assert "usable" in parsed["summary"]
    assert "nested table" in parsed["notes"]


def test_build_task_contract_extracts_inputs_outputs_and_route_hint():
    task = (
        "Read `/root/input.csv` and `/root/lookup.json`, then write `/root/final_report.xlsx` "
        "with the merged result."
    )
    contract = build_task_contract(task)
    hint = route_hint_from_contract(contract, task)

    assert "/root/final_report.xlsx" in contract["explicit_outputs"]
    assert "/root/input.csv" in contract["input_candidates"]
    assert "/root/lookup.json" in contract["input_candidates"]
    assert hint["task_type"] == "pipeline_workflow"
    assert hint["routing_mode"] == "planner_dag"


def test_build_task_contract_extracts_relative_quoted_inputs():
    task = (
        "Fill `offer_letter_template.docx` using `employee_data.json` and save to "
        "`/root/offer_letter_filled.docx`."
    )

    contract = build_task_contract(task)

    assert "offer_letter_template.docx" in contract["input_candidates"]
    assert "employee_data.json" in contract["input_candidates"]
    assert "/root/offer_letter_filled.docx" in contract["explicit_outputs"]


def test_build_task_contract_extracts_bare_relative_inputs():
    task = (
        "Follow the template offer_letter_template.docx. "
        "The required data is in employee_data.json. "
        "Save the result to /root/offer_letter_filled.docx."
    )

    contract = build_task_contract(task)

    assert "offer_letter_template.docx" in contract["input_candidates"]
    assert "employee_data.json" in contract["input_candidates"]


def test_build_task_contract_detects_read_only_feedback_turn():
    task = (
        "External verifier feedback for `offer-letter-generator`. This is human turn 3. "
        "Treat this as feedback on the previous output in the same session.\n\n"
        "Verifier summary: passed=18, failed=0, errors=0, skipped=0.\n\n"
        "The previous output passed external verification. Do not rewrite the artifact. "
        "Report the reusable worker history, recent defects if any, and the minimum context needed for a future repair."
    )

    contract = build_task_contract(task)
    hint = route_hint_from_contract(contract, task)
    skeleton = build_skeleton_hint(contract, "simple_task")

    assert contract["read_only_feedback"] is True
    assert contract["explicit_outputs"] == []
    assert hint["task_type"] == "simple_task"
    assert hint["routing_mode"] == "planner_dag"
    assert hint["confidence"] == "high"
    assert skeleton == [
        {
            "stage_id": "confirm_completion",
            "title": "Confirm Completion And Preserve Context",
            "depends_on": [],
            "artifact_targets": [],
        }
    ]


def test_build_skeleton_hint_produces_standardized_plan_shape():
    contract = {
        "explicit_outputs": ["/root/final_report.xlsx"],
        "input_candidates": ["/root/input.csv", "/root/lookup.json"],
    }

    skeleton = build_skeleton_hint(contract, "pipeline_workflow")

    assert [stage["stage_id"] for stage in skeleton] == [
        "prepare_inputs",
        "produce_artifact",
        "validate_outputs",
    ]
    assert skeleton[-1]["artifact_targets"] == ["/root/final_report.xlsx"]


def test_local_preflight_stage_detection():
    assert OrchestratorEngine._is_local_preflight_stage(
        PlanStage(
            stage_id="prepare_inputs",
            title="Prepare Inputs",
            description="Confirm inputs before execution",
            artifact_targets=[],
        )
    )
    assert not OrchestratorEngine._is_local_preflight_stage(
        PlanStage(
            stage_id="produce_artifact",
            title="Produce Artifact",
            description="Write /root/final_report.xlsx",
            artifact_targets=["/root/final_report.xlsx"],
        )
    )


def test_execute_local_preflight_stage_collects_inputs_and_trace(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    runtime_dir = tmp_path / "runtime"
    input_path = tmp_path / "input.csv"
    input_path.write_text("id,value\n1,2\n", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=runtime_dir,
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    outcome = asyncio.run(
        engine._execute_local_preflight_stage(
            task_id="task_preflight",
            objective=f"Read `{input_path}` and write `/root/final_report.xlsx`.",
            stage=PlanStage(
                stage_id="prepare_inputs",
                title="Prepare Inputs",
                description="Confirm task inputs",
                artifact_targets=[],
            ),
        )
    )

    assert outcome.success is True
    assert outcome.worker_id == "orchestrator_preflight"
    assert str(input_path) in outcome.artifacts
    assert any(step.get("kind") == "input_check" for step in outcome.handoff.get("trace_steps", []))
    assert any(str(input_path) in step.get("detail", "") for step in outcome.handoff.get("trace_steps", []))


def test_execute_local_preflight_stage_keeps_prepare_stage_output_contract_empty(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    runtime_dir = tmp_path / "runtime"
    script_path = Path("/app/script.txt")
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("[Start]\nNarrator: hi\n", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=runtime_dir,
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    engine._current_task_workspace = tmp_path / "session_workspace"
    engine._current_task_workspace.mkdir(parents=True, exist_ok=True)

    outcome = asyncio.run(
        engine._execute_local_preflight_stage(
            task_id="task_preflight",
            objective=(
                "Read /app/script.txt and write /app/dialogue.json, /app/dialogue.dot, "
                "and solution.py in the task workspace."
            ),
            stage=PlanStage(
                stage_id="prepare_inputs",
                title="Prepare Inputs",
                description="Confirm task inputs before production starts.",
                artifact_targets=[],
            ),
        )
    )

    assert outcome.success is True
    assert outcome.handoff["expected_outputs"] == []
    assert str(script_path) in outcome.artifacts


def test_build_dag_blueprint_parallelizes_skill_groups():
    contract = {
        "explicit_outputs": ["/root/final_report_a.xlsx", "/root/final_report_b.xlsx"],
        "input_candidates": ["/root/input_a.csv", "/root/input_b.csv"],
    }
    proposal = TaskSkillProposal(
        allowed_skills=["pdf", "xlsx"],
        skill_groups=[
            SkillGroupProposal(group_id="pdf_ops", title="PDF", skills=["pdf"]),
            SkillGroupProposal(group_id="xlsx_ops", title="XLSX", skills=["xlsx"]),
        ],
        stage_skill_cap=1,
    )

    blueprint = build_dag_blueprint(
        task_contract=contract,
        task_archetype="pipeline_workflow",
        planning_policy={"validation_mode": "standard", "parallel_group_execution": True},
        task_skill_proposal=proposal,
    )

    assert blueprint.strategy == "parallel_group_pipeline"
    assert [stage.stage_id for stage in blueprint.stages] == [
        "execute_pdf_ops",
        "execute_xlsx_ops",
        "assemble_outputs",
        "validate_outputs",
    ]
    assert [stage.required_skills for stage in blueprint.stages[:2]] == [["pdf"], ["xlsx"]]


def test_build_dag_blueprint_serializes_single_output_multiskill_task_by_io_dependency():
    contract = {
        "explicit_outputs": ["/root/demographic_analysis.xlsx"],
        "input_candidates": ["/root/population.pdf", "/root/income.xlsx"],
    }
    proposal = TaskSkillProposal(
        allowed_skills=["pdf", "xlsx"],
        skill_groups=[
            SkillGroupProposal(group_id="xlsx_ops", title="XLSX", skills=["xlsx"]),
            SkillGroupProposal(group_id="pdf_ops", title="PDF", skills=["pdf"]),
        ],
        stage_skill_cap=1,
    )

    blueprint = build_dag_blueprint(
        task_contract=contract,
        task_archetype="pipeline_workflow",
        planning_policy={"validation_mode": "standard"},
        task_skill_proposal=proposal,
    )

    assert blueprint.strategy == "serial_skill_chain_pipeline"
    assert [stage.stage_id for stage in blueprint.stages] == [
        "prepare_inputs",
        "execute_pdf_ops",
        "execute_xlsx_ops",
        "validate_outputs",
    ]
    assert blueprint.stages[1].required_skills == ["pdf"]
    assert blueprint.stages[2].required_skills == ["xlsx"]
    assert blueprint.stages[2].artifact_targets == ["/root/demographic_analysis.xlsx"]
    assert blueprint.stages[2].depends_on == ["execute_pdf_ops"]


def test_planner_payload_includes_dag_blueprint(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    payload = engine._build_planner_payload(
        "cli:test",
        "Read `/root/input.csv` and write `/root/final_report.xlsx`.",
        task_archetype="simple_task",
        planning_policy={
            "planner_scope": "fixed_dag",
            "stage_count_hint": 3,
            "validation_mode": "standard",
        },
    )

    assert payload["dag_blueprint"]["strategy"] == "bounded_simple_task"
    assert payload["dag_blueprint"]["stages"][-1]["stage_id"] == "validate_outputs"


def test_build_dag_blueprint_repair_prefers_feedback_repair_targets():
    proposal = TaskSkillProposal(
        allowed_skills=["dialogue_graph"],
        skill_groups=[SkillGroupProposal(group_id="group_1", title="Dialogue", skills=["dialogue_graph"])],
        stage_skill_cap=1,
    )
    blueprint = build_dag_blueprint(
        task_contract={"explicit_outputs": ["/app/dialogue"], "input_candidates": ["/app/script.txt"]},
        task_archetype="pipeline_workflow",
        planning_policy={"validation_mode": "standard"},
        task_skill_proposal=proposal,
        feedback_context={
            "mode": "execution_repair",
            "repair_targets": ["/app/dialogue.json", "/app/dialogue.dot", "/app/solution.py"],
            "failed_stage_contracts": [
                {
                    "expected_outputs": ["/app/dialogue.json", "/app/dialogue.dot", "/app/solution.py"],
                }
            ],
        },
    )

    assert blueprint.strategy == "repair_workflow"
    assert blueprint.stages[0].artifact_targets == [
        "/app/dialogue.json",
        "/app/dialogue.dot",
        "/app/solution.py",
    ]


def test_plan_task_falls_back_to_dag_blueprint_when_planner_json_is_unparseable(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    for name in (
        "planner_system.md",
        "task_skill_proposal_system.md",
        "session_compact_system.md",
        "worker_system.md",
        "loop_rewrite_system.md",
        "synth_system.md",
    ):
        (prompt_dir / name).write_text(name, encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakeUnparseablePlannerProvider(content="", reasoning="Let me analyze the task first."),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        task_required_skills_only_when_present=True,
    )
    engine._discover_task_runtime_hints = lambda: {
        "required_skills": ["docx"],
        "difficulty": "easy",
        "category": "document",
        "tags": ["docx"],
    }

    proposal = TaskSkillProposal(
        allowed_skills=["docx"],
        skill_groups=[SkillGroupProposal(group_id="group_1", title="docx", skills=["docx"], rationale="required")],
        stage_skill_cap=1,
        rationale="required",
        source="task_runtime_required_skills",
        diagnostics={},
    )
    task_stats = {
        "planner_parse_failures": 0,
        "planner_repair_attempts": 0,
        "planner_repair_success": 0,
        "planner_reasoning_json_fallbacks": 0,
        "planner_llm_timeouts": 0,
    }

    plan = asyncio.run(
        engine._plan_task(
            "session:fallback",
            "Fill offer_letter_template.docx using employee_data.json and write /root/offer_letter_filled.docx.",
            task_stats,
            task_archetype="pipeline_workflow",
            task_skill_proposal=proposal,
        )
    )

    assert [stage.stage_id for stage in plan.stages] == ["prepare_inputs", "produce_artifact", "validate_outputs"]
    assert "planner_fallback=dag_blueprint_deterministic" in plan.planner_notes


def test_task_skill_proposal_request_uses_unified_envelope():
    proposal = TaskSkillProposal(
        allowed_skills=["pdf"],
        skill_groups=[SkillGroupProposal(group_id="pdf_ops", title="PDF", skills=["pdf"])],
        stage_skill_cap=1,
        rationale="pdf task",
    )
    record = task_skill_proposal_record(proposal, feedback_context={"mode": "execution_repair"})
    payload = task_skill_proposal_request(
        session_context={"session_key": "cli:test"},
        user_task="Read /root/a.pdf and write /root/out.xlsx",
        task_contract={"explicit_outputs": ["/root/out.xlsx"]},
        task_archetype={"task_type": "pipeline_workflow"},
        candidate_skills=[{"name": "pdf"}, {"name": "xlsx"}],
        diagnostics={"primary_strategy": "task2vec", "task2vec_top3": ["pdf"], "inbase_matches": []},
        feedback_context={"mode": "execution_repair"},
        previous_record=record,
        max_stage_skill_cap=1,
        task_skill_proposal_limit=8,
    )

    assert payload["schema_version"] == "task_skill_proposal.request.v2"
    assert payload["candidate_pool"]["previous_scope"]["allowed_skills"] == ["pdf"]
    assert payload["selection_policy"]["preserve_previous_scope"] is True


def test_session_task_skill_proposal_reads_record_wrapped_state(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    proposal = TaskSkillProposal(
        allowed_skills=["xlsx"],
        skill_groups=[SkillGroupProposal(group_id="excel_ops", title="Excel", skills=["xlsx"])],
        stage_skill_cap=1,
        rationale="excel task",
    )
    state = engine._default_session_state("cli:test")
    state["last_task_skill_proposal"] = task_skill_proposal_record(proposal)
    engine._session_state_path("cli:test").parent.mkdir(parents=True, exist_ok=True)
    engine._session_state_path("cli:test").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

    loaded = engine._session_task_skill_proposal("cli:test")

    assert loaded is not None
    assert loaded.allowed_skills == ["xlsx"]
    assert extract_task_skill_proposal_dict(state["last_task_skill_proposal"])["allowed_skills"] == ["xlsx"]


def test_build_completed_stage_briefs_include_trace_excerpt(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    briefs = engine._build_completed_stage_briefs(
        {
            "produce_artifact": StageOutcome(
                stage_id="produce_artifact",
                worker_id="bot_01",
                success=True,
                summary="wrote workbook",
                artifacts=["/root/demographic_analysis.xlsx"],
                commands=["cmd"],
                duration_sec=1.2,
                handoff={
                    "trace_steps": [
                        {"kind": "command", "detail": "python3 build_report.py"},
                        {"kind": "artifact", "detail": "/root/demographic_analysis.xlsx"},
                    ]
                },
            )
        }
    )

    assert briefs[0]["trace_excerpt"]
    assert "python3 build_report.py" in briefs[0]["trace_excerpt"][0]


def test_extract_trace_steps_prefers_forwarded_payload_texts():
    raw = json.dumps(
        {
            "payloads": [
                {"text": "Let me inspect the validation failure before fixing the workbook.", "mediaUrl": None},
                {"text": "## Stage Complete: wrote /root/demographic_analysis.xlsx with 2450 rows", "mediaUrl": None},
            ]
        },
        ensure_ascii=False,
    )

    traces = extract_trace_steps(raw)

    assert traces[0]["kind"] == "worker_note"
    assert "validation failure" in traces[0]["detail"]
    assert any(item["kind"] == "artifact" for item in traces)


def test_fallback_task_skill_proposal_prefers_required_skill_hints(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    proposal = engine._fallback_task_skill_proposal(
        "travel itinerary task",
        ["search_cities", "search_accommodations", "search_flights"],
        {
            "required_skill_hints": ["search_cities", "search_accommodations"],
            "task_local_available": ["search_cities", "search_accommodations", "search_flights"],
        },
    )

    assert proposal.allowed_skills == ["search_cities", "search_accommodations"]
    assert proposal.rationale == "fallback_required_skill_hints"


def test_seed_task_skill_candidates_filters_task_local_by_required_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    monkeypatch.setattr(
        engine,
        "_discover_task_runtime_hints",
        lambda: {
            "required_skills": ["search-cities", "search-accommodation"],
            "difficulty": "medium",
            "category": "travel",
            "tags": ["travel"],
        },
    )
    monkeypatch.setattr(engine.skill_catalog, "list_names_by_scope", lambda scope: ["search_cities", "search_accommodations", "search_flights"] if scope == "task" else [])
    monkeypatch.setattr(engine.skill_catalog, "describe_skill", lambda name: {"description": name, "aliases": []})
    monkeypatch.setattr(engine.skill_catalog, "task2vec_match", lambda *args, **kwargs: ([], {"task2vec_strategy": "disabled", "vector_available": False}))
    monkeypatch.setattr(engine.skill_catalog, "find_skills_inbase", lambda *args, **kwargs: [])

    candidates, diagnostics = engine._seed_task_skill_candidates("Build a travel itinerary with no flights")

    assert candidates[0] == "search_cities"
    assert any(name.startswith("search_accommodation") for name in candidates)
    assert "search_flights" not in diagnostics["task_local_available"]


def test_normalize_task_skill_proposal_restores_missing_required_skills(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    proposal = engine._normalize_task_skill_proposal(
        {
            "allowed_skills": ["browser_testing", "react_best_practices"],
            "skill_groups": [
                {"group_id": "diagnose", "skills": ["react_best_practices"]},
                {"group_id": "verify", "skills": ["browser_testing"]},
            ],
            "stage_skill_cap": 1,
        },
        candidate_names=["browser_testing", "react_best_practices", "web_interface_guidelines"],
        diagnostics={"required_skill_hints": ["browser_testing", "react_best_practices", "web_interface_guidelines"]},
    )

    assert proposal.allowed_skills == [
        "browser_testing",
        "react_best_practices",
        "web_interface_guidelines",
    ]
    assert any(group.skills == ["web_interface_guidelines"] for group in proposal.skill_groups)


def test_build_dag_blueprint_creates_explicit_execution_node_per_skill_group():
    proposal = TaskSkillProposal(
        allowed_skills=["search_cities", "search_restaurants", "search_attractions"],
        skill_groups=[
            SkillGroupProposal(group_id="city_search_group", title="City Search", skills=["search_cities"]),
            SkillGroupProposal(group_id="restaurant_search_group", title="Restaurant Search", skills=["search_restaurants"]),
            SkillGroupProposal(group_id="attraction_search_group", title="Attraction Search", skills=["search_attractions"]),
        ],
    )

    blueprint = build_dag_blueprint(
        task_contract={"explicit_outputs": ["/root/itinerary.json"], "input_candidates": ["/root/request.txt"]},
        task_archetype="pipeline_workflow",
        planning_policy={"validation_mode": "strict"},
        task_skill_proposal=proposal,
    )

    execution_nodes = [stage for stage in blueprint.stages if stage.node_type == "skill_execution"]
    assert [stage.stage_id for stage in execution_nodes] == [
        "execute_city_search_group",
        "execute_restaurant_search_group",
        "execute_attraction_search_group",
    ]
    assert [stage.required_skills for stage in execution_nodes] == [
        ["search_cities"],
        ["search_restaurants"],
        ["search_attractions"],
    ]
    assemble = next(stage for stage in blueprint.stages if stage.stage_id == "assemble_outputs")
    assert assemble.depends_on == [stage.stage_id for stage in execution_nodes]


def test_seed_task_skill_candidates_skips_global_noise_when_required_hints_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    monkeypatch.setattr(
        engine,
        "_discover_task_runtime_hints",
        lambda: {
            "required_skills": ["xlsx", "pdf"],
            "difficulty": "medium",
            "category": "analysis",
            "tags": ["spreadsheet"],
        },
    )
    monkeypatch.setattr(engine.skill_catalog, "list_names_by_scope", lambda scope: ["xlsx", "pdf"] if scope == "task" else [])
    monkeypatch.setattr(engine.skill_catalog, "describe_skill", lambda name: {"description": name, "aliases": []})
    monkeypatch.setattr(engine.skill_catalog, "task2vec_match", lambda *args, **kwargs: (["d3_visualization", "obspy_data_api"], {"task2vec_strategy": "mock", "vector_available": True}))
    monkeypatch.setattr(engine.skill_catalog, "find_skills_inbase", lambda *args, **kwargs: ["lab_unit_harmonization"])

    candidates, _ = engine._seed_task_skill_candidates("Build the demographic sales pivot report")

    assert candidates == ["xlsx", "pdf"]


def test_plan_task_preview_escalates_hard_skill_gap_to_human_react(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    for name in ["planner_system.md", "task_skill_proposal_system.md"]:
        (prompt_dir / name).write_text("prompt", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider(
            {
                "rationale": "weak single skill guess",
                "allowed_skills": ["hierarchical_taxonomy_clustering"],
                "skill_groups": [
                    {
                        "group_id": "taxonomy_unification_group",
                        "title": "taxonomy",
                        "skills": ["hierarchical_taxonomy_clustering"],
                        "rationale": "only weak match",
                    }
                ],
                "stage_skill_cap": 1,
            }
        ),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    async def fake_archetype(*args, **kwargs):
        return TaskArchetypeDecision(
            task_type="pipeline_workflow",
            routing_mode="planner_dag",
            confidence="high",
            rationale="test",
            orchestration_pattern="dag",
            planner_scope="fixed_dag",
            stage_count_hint=3,
            validation_mode="strict",
            source="code",
        )

    monkeypatch.setattr(engine, "_classify_task_archetype", fake_archetype)
    monkeypatch.setattr(
        engine,
        "_discover_task_runtime_hints",
        lambda: {
            "required_skills": [],
            "difficulty": "hard",
            "category": "taxonomy",
            "tags": ["merge", "hierarchy"],
        },
    )
    monkeypatch.setattr(engine.skill_catalog, "list_names_by_scope", lambda scope: ["hierarchical_taxonomy_clustering"] if scope == "task" else [])
    monkeypatch.setattr(engine.skill_catalog, "describe_skill", lambda name: {"description": name, "aliases": []})
    monkeypatch.setattr(
        engine.skill_catalog,
        "task2vec_match",
        lambda *args, **kwargs: (["hierarchical_taxonomy_clustering"], {"task2vec_strategy": "mock", "vector_available": True}),
    )
    monkeypatch.setattr(engine.skill_catalog, "find_skills_inbase", lambda *args, **kwargs: [])

    preview = asyncio.run(engine.plan_task_preview("session:hard-gap", "Unify three marketplace taxonomies into a single hierarchy."))

    assert preview.routing_mode == "human_react_required:blocked"
    payload = preview.routing_decision["human_react_required"]
    assert payload["reason"] == "task_skill_gap_hard_case"
    assert payload["skill_creator_placeholder"] is True
    assert payload["placeholder_action"] == "skill_creator_review_placeholder"


def test_round_assessment_tracks_soft_validation_notes_without_hard_failure(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )
    plan = TaskPlan(
        objective="validate doc",
        stages=[
            PlanStage(
                stage_id="validate_outputs",
                title="Validate outputs",
                description="check output",
                required_skills=["docx"],
                artifact_targets=["/tmp/report.docx"],
            )
        ],
    )
    outcomes = [
        StageOutcome(
            stage_id="validate_outputs",
            worker_id="bot_02",
            success=True,
            summary="validator found one ambiguous issue",
            artifacts=["/tmp/report.docx"],
            commands=[],
            duration_sec=1.0,
            handoff={
                "validation": "soft_fail",
                "expected_outputs": ["/tmp/report.docx"],
                "outputs_ready": True,
            },
        )
    ]

    assessment = engine._assess_round_progress(plan, outcomes)

    assert assessment["round_success"] is True
    assert assessment["validation_failures"] == []
    assert assessment["soft_validation_notes"] == ["validate_outputs"]


def test_should_emit_delivery_bundle_skips_terminal_delivery_stage():
    plan_stages = [
        PlanStage(stage_id="prepare_inputs", title="Prepare", description="prepare", artifact_targets=[]),
        PlanStage(stage_id="produce_artifact", title="Produce", description="produce", depends_on=["prepare_inputs"], artifact_targets=["/root/out.xlsx"]),
        PlanStage(stage_id="validate_outputs", title="Validate", description="validate", depends_on=["produce_artifact"], artifact_targets=["/root/out.xlsx"]),
    ]

    assert should_emit_delivery_bundle(plan_stages[1], plan_stages) is False


def test_should_emit_delivery_bundle_keeps_intermediate_artifact_stage():
    plan_stages = [
        PlanStage(stage_id="extract_population", title="Extract", description="extract", artifact_targets=["/root/pop.csv"]),
        PlanStage(stage_id="assemble_outputs", title="Assemble", description="assemble", depends_on=["extract_population"], artifact_targets=["/root/out.xlsx"]),
        PlanStage(stage_id="validate_outputs", title="Validate", description="validate", depends_on=["assemble_outputs"], artifact_targets=["/root/out.xlsx"]),
    ]

    assert should_emit_delivery_bundle(plan_stages[0], plan_stages) is True


def test_should_emit_delivery_bundle_keeps_intermediate_skill_stage_without_explicit_outputs():
    plan_stages = [
        PlanStage(
            stage_id="execute_pdf",
            title="Execute PDF",
            description="extract structured data",
            required_skills=["pdf"],
            artifact_targets=[],
        ),
        PlanStage(
            stage_id="execute_xlsx",
            title="Execute XLSX",
            description="build workbook",
            required_skills=["xlsx"],
            depends_on=["execute_pdf"],
            artifact_targets=["/root/demographic_analysis.xlsx"],
        ),
        PlanStage(
            stage_id="validate_outputs",
            title="Validate",
            description="validate",
            depends_on=["execute_xlsx"],
            artifact_targets=["/root/demographic_analysis.xlsx"],
        ),
    ]

    assert should_emit_delivery_bundle(plan_stages[0], plan_stages) is True


def test_round_assessment_treats_not_required_validation_as_non_blocking(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )
    plan = TaskPlan(
        objective="prepare inputs",
        stages=[
            PlanStage(
                stage_id="prepare_inputs",
                title="Prepare inputs",
                description="confirm the source file exists",
                required_skills=["docx"],
                artifact_targets=[],
            )
        ],
    )
    outcomes = [
        StageOutcome(
            stage_id="prepare_inputs",
            worker_id="orchestrator_preflight",
            success=True,
            summary="validator ready",
            artifacts=["/app/source.txt"],
            commands=[],
            duration_sec=0.2,
            handoff={
                "validation": "not_required",
                "expected_outputs": [],
                "outputs_ready": True,
            },
        )
    ]

    assessment = engine._assess_round_progress(plan, outcomes)

    assert assessment["round_success"] is True
    assert assessment["validation_failures"] == []
    assert assessment["missing_outputs"] == []


def test_build_round_mutation_context_freezes_successful_nodes(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )
    plan = TaskPlan(
        objective="demo",
        stages=[
            PlanStage(stage_id="analyze", title="Analyze", description="analyze"),
            PlanStage(stage_id="repair", title="Repair", description="repair"),
        ],
    )
    outcomes = [
        StageOutcome(stage_id="analyze", worker_id="bot_01", success=True, summary="ok", artifacts=["/tmp/report.md"], commands=[], duration_sec=1.0),
        StageOutcome(stage_id="repair", worker_id="bot_02", success=False, summary="failed", artifacts=[], commands=[], duration_sec=1.0, error="bad"),
    ]
    assessment = engine._assess_round_progress(plan, outcomes)

    mutation = engine._build_round_mutation_context(plan, outcomes, assessment)

    assert mutation["freeze_completed_nodes"] is True
    assert mutation["frozen_stage_ids"] == ["analyze"]
    assert mutation["mutable_stage_ids"] == ["repair"]
    assert "/tmp/report.md" in mutation["frozen_artifacts"]


def test_exploratory_loop_switches_to_pipeline_followup_framework(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        exploratory_loop_max_rounds=3,
    )

    plan_calls: list[tuple[str, dict[str, Any] | None]] = []
    rewrite_count = {"value": 0}

    async def fake_propose(*args, **kwargs):
        return TaskSkillProposal(
            allowed_skills=["react_best_practices"],
            skill_groups=[SkillGroupProposal(group_id="fix_group", title="fix", skills=["react_best_practices"])],
        )

    async def fake_plan(session_key, current_task, task_stats, *, task_archetype, feedback_context=None, **kwargs):
        plan_calls.append((task_archetype, feedback_context))
        if task_archetype == "exploratory_loop":
            return TaskPlan(
                objective=current_task,
                planner_notes="exploratory",
                task_skill_proposal=TaskSkillProposal(allowed_skills=["react_best_practices"]),
                stages=[PlanStage(stage_id="reduce_uncertainty", title="Reduce", description="inspect", required_skills=["react_best_practices"])],
            )
        return TaskPlan(
            objective=current_task,
            planner_notes="pipeline_followup",
            task_skill_proposal=TaskSkillProposal(allowed_skills=["react_best_practices"]),
            stages=[PlanStage(stage_id="repair_outputs", title="Repair", description="repair", required_skills=["react_best_practices"])],
        )

    async def fake_run_plan(task_id, plan, task_stats, session_context=None):
        artifact = "/tmp/report.md" if "reduce_uncertainty" in plan.stages[0].stage_id else "/tmp/fixed.md"
        return [
            StageOutcome(
                stage_id=plan.stages[0].stage_id,
                worker_id="bot_01",
                success=True,
                summary="ok",
                artifacts=[artifact],
                commands=[],
                duration_sec=1.0,
                handoff={"validation": "unknown", "outputs_ready": True},
            )
        ]

    async def fake_rewrite(*args, **kwargs):
        rewrite_count["value"] += 1
        if rewrite_count["value"] == 1:
            return {
                "status": "continue",
                "completion_summary": "need repair",
                "next_task": "Apply the concrete repair.",
                "carry_forward_facts": ["root cause isolated"],
                "open_questions": ["which node to repair"],
            }
        return {
            "status": "complete",
            "completion_summary": "done",
            "next_task": "",
            "carry_forward_facts": [],
            "open_questions": [],
        }

    engine._propose_task_skills = fake_propose  # type: ignore[method-assign]
    engine._plan_task = fake_plan  # type: ignore[method-assign]
    engine._run_plan = fake_run_plan  # type: ignore[method-assign]
    engine._rewrite_loop_task = fake_rewrite  # type: ignore[method-assign]

    plan, outcomes, routing_mode = asyncio.run(
        engine._run_exploratory_loop("task_demo", "session:loop", "Investigate and fix the issue.", engine._new_task_stats())
    )

    assert routing_mode == "planner_dag"
    assert [item[0] for item in plan_calls] == ["exploratory_loop", "pipeline_workflow"]
    second_feedback = plan_calls[1][1]
    assert second_feedback is not None
    assert second_feedback["mutation_context"]["freeze_completed_nodes"] is True
    assert second_feedback["mutation_context"]["frozen_stage_ids"] == ["reduce_uncertainty"]
    assert len(outcomes) == 2


def test_apply_dag_diff_adds_and_drops_nodes_deterministically():
    base_plan = TaskPlan(
        objective="demo",
        stages=[
            PlanStage(stage_id="analyze", title="Analyze", description="analyze"),
            PlanStage(stage_id="validate", title="Validate", description="validate", depends_on=["analyze"]),
        ],
    )

    updated = apply_dag_diff(
        base_plan=base_plan,
        frozen_stage_ids=["analyze"],
        operations=[
            {
                "op": "add",
                "after_stage_id": "analyze",
                "stage": {
                    "stage_id": "repair",
                    "title": "Repair",
                    "description": "repair the defect",
                    "depends_on": ["analyze"],
                    "required_skills": ["xlsx"],
                    "success_criteria": ["fixed"],
                    "skill_query": "repair xlsx issue",
                    "artifact_targets": ["/tmp/out.xlsx"],
                },
            },
            {"op": "drop", "stage_id": "validate"},
        ],
    )

    assert [stage.stage_id for stage in updated.stages] == ["analyze", "repair"]
    assert updated.stages[1].depends_on == ["analyze"]


def test_plan_task_accepts_dag_diff_for_followup(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider(
            {
                "plan_mode": "dag_diff",
                "objective": "repair task",
                "planner_notes": "diff plan",
                "operations": [
                    {
                        "op": "add",
                        "after_stage_id": "analyze",
                        "stage": {
                            "stage_id": "repair_outputs",
                            "title": "Repair Outputs",
                            "description": "repair the artifact",
                            "skill_group_id": "fix_group",
                            "required_skills": ["xlsx"],
                            "depends_on": ["analyze"],
                            "success_criteria": ["artifact repaired"],
                            "skill_query": "repair xlsx artifact",
                            "artifact_targets": ["/tmp/out.xlsx"],
                        },
                    }
                ],
            }
        ),
        model="dummy/model",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )

    base_plan = TaskPlan(
        objective="repair task",
        stages=[PlanStage(stage_id="r1_analyze", title="Analyze", description="analyze issue")],
        planner_notes="base",
    )

    planned = asyncio.run(
        engine._plan_task(
            "session:diff",
            "Repair the output.",
            engine._new_task_stats(),
            task_archetype="pipeline_workflow",
            planning_policy={"planner_scope": "fixed_dag", "stage_count_hint": 3, "validation_mode": "strict"},
            task_skill_proposal=TaskSkillProposal(
                allowed_skills=["xlsx"],
                skill_groups=[SkillGroupProposal(group_id="fix_group", title="fix", skills=["xlsx"])],
            ),
            base_plan=base_plan,
            feedback_context={"mutation_context": {"freeze_completed_nodes": True, "frozen_stage_ids": ["analyze"]}},
        )
    )

    assert [stage.stage_id for stage in logicalize_plan(planned).stages] == ["repair_outputs"]
    assert logicalize_plan(planned).stages[0].depends_on == []


def test_build_planner_payload_hides_frozen_nodes_from_diff_graph(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    base_plan = TaskPlan(
        objective="fix ui stability",
        planner_notes="base",
        stages=[
            PlanStage(
                stage_id="reduce_uncertainty",
                title="Reduce",
                description="Inspect the current UI issue.",
                depends_on=[],
                success_criteria=["root cause identified"],
            ),
            PlanStage(
                stage_id="repair_layout",
                title="Repair",
                description="Repair the layout shift.",
                depends_on=["reduce_uncertainty"],
                success_criteria=["layout stable"],
            ),
        ],
    )

    payload = engine._build_planner_payload(
        "session:a",
        "Fix visual stability in the UI.",
        task_archetype="pipeline_workflow",
        base_plan=base_plan,
        feedback_context={
            "mutation_context": {
                "freeze_completed_nodes": True,
                "frozen_stage_ids": ["reduce_uncertainty"],
                "mutable_stage_ids": ["repair_layout"],
                "frozen_artifacts": ["/root/report.json"],
                "frozen_stage_notes": [
                    {
                        "stage_id": "reduce_uncertainty",
                        "title": "Reduce",
                        "summary": "identified CLS regressions in the header",
                        "artifacts": ["report.json"],
                    }
                ],
            }
        },
    )

    assert payload["planning_mode"] == "dag_diff"
    assert [stage["stage_id"] for stage in payload["current_graph"]["stages"]] == ["repair_layout"]
    assert payload["current_graph"]["stages"][0]["depends_on"] == []
    assert payload["frozen_background"]["frozen_stage_ids"] == ["reduce_uncertainty"]
    assert payload["frozen_background"]["frozen_stage_notes"][0]["summary"].startswith("identified CLS")


def test_build_followup_feedback_context_includes_bundle_feedback(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    plan = TaskPlan(
        objective="produce answer bundle",
        task_skill_proposal=TaskSkillProposal(
            allowed_skills=["json_writer"],
            skill_groups=[SkillGroupProposal(group_id="json_ops", title="JSON", skills=["json_writer"])],
            stage_skill_cap=1,
        ),
        stages=[
            PlanStage(
                stage_id="produce_answer",
                title="Produce answer",
                description="Write /root/answer.json and the bundle files.",
                required_skills=["json_writer"],
                depends_on=[],
                success_criteria=["answer bundle exists"],
                artifact_targets=["/root/answer.json"],
            )
        ],
    )
    outcomes = [
        StageOutcome(
            stage_id="produce_answer",
            worker_id="bot_01",
            success=False,
            summary="answer file missing and bundle incomplete",
            artifacts=["/tmp/runtime/tasks/task_1/produce_answer/scripts/run.py"],
            commands=[],
            duration_sec=0.2,
            error="missing_outputs",
            handoff={
                "expected_outputs": ["/root/answer.json"],
                "outputs_ready": False,
                "validation": "missing",
                "delivery_bundle_validation": {
                    "valid": False,
                    "errors": [
                        "README.md missing usage example",
                        "SKILL.md does not reference scripts/run.py",
                    ],
                },
                "bundle_exports": [
                    {
                        "skill_name": "answer_bundle_skill",
                    }
                ],
            },
        )
    ]

    feedback = engine._build_followup_feedback_context(
        latest_plan=plan,
        latest_outcomes=outcomes,
        round_assessment={"validation_failures": ["produce_answer"]},
        failure_mode={
            "mode": "execution_repair",
            "reasons": ["missing answer bundle"],
            "planning_signals": ["keep the same workflow"],
            "execution_signals": ["answer output not delivered"],
        },
        rewrite={
            "carry_forward_facts": ["input data already parsed"],
            "open_questions": ["should answer.json include metadata"],
        },
        round_framework="pipeline_workflow",
    )

    assert feedback["mode"] == "execution_repair"
    assert feedback["repair_priority"] == "repair_failed_artifact_and_bundle_first"
    assert feedback["failed_stage_contracts"][0]["expected_outputs"] == ["answer.json"]
    assert feedback["failed_stage_contracts"][0]["bundle_errors"][0] == "README.md missing usage example"
    assert feedback["bundle_feedback"][0]["exported_skills"] == ["answer_bundle_skill"]
    assert feedback["bundle_feedback"][0]["expected_outputs"] == ["answer.json"]
    assert feedback["repair_targets"] == ["/root/answer.json"]


def test_build_planner_payload_compacts_execution_repair_feedback(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    proposal = TaskSkillProposal(
        allowed_skills=["json_writer", "validator", "shell", "python", "grep", "unused_skill", "overflow_skill"],
        skill_groups=[SkillGroupProposal(group_id="json_ops", title="JSON", skills=["json_writer"])],
        stage_skill_cap=1,
        rationale="repair the answer artifact",
    )
    base_plan = TaskPlan(
        objective="repair answer output",
        planner_notes="repair only the failed producer",
        stages=[
            PlanStage(
                stage_id="produce_answer",
                title="Produce answer",
                description="Write /root/answer.json",
                required_skills=["json_writer"],
                depends_on=[],
                success_criteria=["answer exists"],
                artifact_targets=["/root/answer.json"],
            )
        ],
    )
    payload = engine._build_planner_payload(
        "session:repair",
        "Repair the missing /root/answer.json output and bundle delivery.",
        task_archetype="pipeline_workflow",
        task_skill_proposal=proposal,
        base_plan=base_plan,
        loop_context=[
            {"round": 1, "task": "round one", "plan": {"stages": [{"stage_id": "a"}]}, "outcomes": []},
            {"round": 2, "task": "round two", "plan": {"stages": [{"stage_id": "b"}]}, "outcomes": [{"stage_id": "b", "success": False}]},
            {"round": 3, "task": "round three", "plan": {"stages": [{"stage_id": "c"}]}, "outcomes": [{"stage_id": "c", "success": False}]},
        ],
        feedback_context={
            "mode": "execution_repair",
            "reasons": ["missing answer output", "bundle invalid"],
            "execution_signals": ["worker never wrote answer.json"],
            "planning_signals": ["preserve the same task skill proposal"],
            "carry_forward_facts": ["source data already available"],
            "open_questions": ["should the bundle export a reusable parser"],
            "repair_targets": ["/root/answer.json", "/root/answer"],
            "previous_task_skill_proposal": {
                "allowed_skills": ["json_writer", "validator", "shell", "python", "grep"],
                "group_ids": ["json_ops", "validation_ops"],
            },
            "failed_stage_contracts": [
                {
                    "stage_id": "produce_answer",
                    "title": "Produce answer",
                    "error": "missing /root/answer.json",
                    "expected_outputs": ["/root/answer.json"],
                    "observed_artifacts": ["/tmp/runtime/tasks/task_1/produce_answer/README.md"],
                    "outputs_ready": False,
                    "validation": "missing",
                    "bundle_valid": False,
                    "bundle_errors": [
                        "README.md missing usage example",
                        "SKILL.md missing script reference",
                    ],
                }
            ],
            "bundle_feedback": [
                {
                    "stage_id": "produce_answer",
                    "bundle_valid": False,
                    "bundle_errors": ["README.md missing usage example"],
                    "exported_skills": ["answer_bundle_skill"],
                    "expected_outputs": ["/root/answer.json"],
                }
            ],
            "mutation_context": {
                "freeze_completed_nodes": True,
                "frozen_stage_ids": ["collect_inputs"],
                "mutable_stage_ids": ["produce_answer"],
                "frozen_artifacts": ["/tmp/runtime/tasks/task_1/collect_inputs/source.json"],
                "frozen_stage_notes": [
                    {
                        "stage_id": "collect_inputs",
                        "summary": "loaded the dataset",
                        "artifacts": ["/tmp/runtime/tasks/task_1/collect_inputs/source.json"],
                    }
                ],
            },
            "round_framework": "pipeline_workflow",
            "irrelevant_blob": "x" * 5000,
        },
        variant="full",
    )

    assert payload["available_skill_names"] == ["json_writer", "validator", "shell", "python", "grep", "unused_skill"]
    assert len(payload["loop_context"]) == 2
    assert payload["feedback_context"]["failed_stage_contracts"][0]["expected_outputs"] == ["answer.json"]
    assert payload["feedback_context"]["bundle_feedback"][0]["exported_skills"] == ["answer_bundle_skill"]
    assert payload["feedback_context"]["repair_targets"] == ["/root/answer.json"]
    assert "irrelevant_blob" not in payload["feedback_context"]
    assert payload["dag_blueprint"]["stages"][0].keys() <= {
        "stage_id",
        "title",
        "stage_kind",
        "depends_on",
        "artifact_targets",
        "preferred_skill_group_id",
        "required_skills",
        "success_focus",
    }


def test_build_planner_messages_caps_guidance_for_execution_repair(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner\n<<PLANNER_GUIDANCE>>", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        planner_guidance_max_chars=9000,
        planner_reference_skills=["planner_ref"],
    )

    captured: list[int] = []

    def fake_load(skill_names: list[str], max_chars: int = 10000) -> str:
        captured.append(max_chars)
        return "repair guidance"

    engine._load_reference_skill_bundle = fake_load  # type: ignore[method-assign]
    messages = engine._build_planner_messages(
        "session:repair",
        "Repair the answer output.",
        task_archetype="pipeline_workflow",
        feedback_context={"mode": "execution_repair"},
        variant="full",
    )

    assert captured == [2200]
    assert messages[0]["role"] == "system"
    assert "repair guidance" in messages[0]["content"]


def test_summarize_agent_contributions_aggregates_usage_and_artifacts(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    engine._current_task_id = "task_test"
    engine._task_actor_metrics["task_test"] = {}
    engine._record_actor_metric(
        "planner",
        actor_type="orchestrator_planner",
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        usage_source="provider",
        summary="built the graph",
    )

    contributions = engine._summarize_agent_contributions(
        [
            StageOutcome(
                stage_id="produce_artifact",
                worker_id="bot_01",
                success=True,
                summary="wrote report",
                artifacts=["/root/report.json"],
                commands=["run"],
                duration_sec=12.0,
                handoff={"usage_source": "estimated_forwarded_cli"},
                usage={"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            ),
            StageOutcome(
                stage_id="validate_outputs",
                worker_id="bot_02",
                success=True,
                summary="validated report",
                artifacts=[],
                commands=["pytest"],
                duration_sec=4.0,
                handoff={"usage_source": "estimated_forwarded_cli"},
                usage={"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            ),
        ]
    )

    assert any(item["actor_id"] == "planner" and item["usage"]["total_tokens"] == 120 for item in contributions)
    assert any(item["actor_id"] == "bot_01" and item["artifact_count"] == 1 for item in contributions)
    assert any(item["actor_id"] == "bot_02" and item["usage"]["total_tokens"] == 25 for item in contributions)


def test_validation_failure_triggers_targeted_redo_and_retry(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    calls: list[dict[str, object]] = []

    class FakeWorker:
        def __init__(self, worker_id: str):
            self.worker_id = worker_id
            self.skills = []
            self.inherited_skill_names = []
            self.workspace = tmp_path / worker_id

        async def execute_stage(self, *, task_id, objective, stage, upstream_outputs, session_context, worker_max_turns, command_timeout_sec, task_stats):
            calls.append(
                {
                    "stage_id": stage.stage_id,
                    "depends_on": list(stage.depends_on),
                    "upstream": sorted(upstream_outputs.keys()),
                    "remediation_feedback": session_context.get("remediation_feedback"),
                }
            )
            if stage.stage_id == "build_report":
                return StageOutcome(
                    stage_id=stage.stage_id,
                    worker_id=self.worker_id,
                    success=True,
                    summary="built initial report",
                    artifacts=["/tmp/report.xlsx"],
                    commands=[],
                    duration_sec=0.1,
                    handoff={"validation": "passed", "expected_outputs": ["/tmp/report.xlsx"], "outputs_ready": True},
                )
            if stage.stage_id == "validate_report":
                return StageOutcome(
                    stage_id=stage.stage_id,
                    worker_id=self.worker_id,
                    success=False,
                    summary="pivot cache missing",
                    artifacts=["/tmp/report.xlsx"],
                    commands=[],
                    duration_sec=0.1,
                    error="pivot cache missing",
                    handoff={"validation": "failed", "expected_outputs": ["/tmp/report.xlsx"], "outputs_ready": True},
                )
            if stage.stage_id == "build_report__redo1":
                feedback = session_context.get("remediation_feedback") or {}
                assert feedback.get("blamed_stage_id") == "build_report"
                return StageOutcome(
                    stage_id=stage.stage_id,
                    worker_id=self.worker_id,
                    success=True,
                    summary="rebuilt report with pivot cache",
                    artifacts=["/tmp/report.xlsx"],
                    commands=[],
                    duration_sec=0.1,
                    handoff={"validation": "passed", "expected_outputs": ["/tmp/report.xlsx"], "outputs_ready": True},
                )
            if stage.stage_id == "validate_report__retry1":
                return StageOutcome(
                    stage_id=stage.stage_id,
                    worker_id=self.worker_id,
                    success=True,
                    summary="validation passed after redo",
                    artifacts=["/tmp/report.xlsx"],
                    commands=[],
                    duration_sec=0.1,
                    handoff={"validation": "passed", "expected_outputs": ["/tmp/report.xlsx"], "outputs_ready": True},
                )
            raise AssertionError(f"unexpected stage {stage.stage_id}")

    worker_seq = {"count": 0}

    def fake_create_worker(task_id: str, stage_id: str, resolved_skills: list[str], **kwargs):
        worker_seq["count"] += 1
        return FakeWorker(f"bot_{worker_seq['count']:02d}")

    engine._create_worker_for_stage = fake_create_worker  # type: ignore[method-assign]
    engine._discover_validation_context = lambda: {  # type: ignore[method-assign]
        "mode": "lightweight",
        "command": "",
        "cwd": "/root",
        "source": "",
        "max_runtime_sec": 45,
    }

    plan = TaskPlan(
        objective="build report",
        stages=[
            PlanStage(
                stage_id="build_report",
                title="Build report",
                description="Create /tmp/report.xlsx",
                required_skills=[],
                depends_on=[],
                success_criteria=["report exists"],
                artifact_targets=["/tmp/report.xlsx"],
            ),
            PlanStage(
                stage_id="validate_report",
                title="Validate report",
                description="Validate /tmp/report.xlsx",
                required_skills=[],
                depends_on=["build_report"],
                success_criteria=["report passes validation"],
                artifact_targets=["/tmp/report.xlsx"],
            ),
        ],
        planner_notes="test",
    )

    outcomes = asyncio.run(
        engine._run_plan(
            task_id="task_redo",
            plan=plan,
            task_stats={},
            session_context={},
        )
    )

    stage_ids = [out.stage_id for out in outcomes]
    assert "build_report__redo1" in stage_ids
    assert "validate_report__retry1" in stage_ids
    assert any(call["stage_id"] == "build_report__redo1" and call["remediation_feedback"] for call in calls)
    retry_call = next(call for call in calls if call["stage_id"] == "validate_report__retry1")
    assert retry_call["depends_on"] == ["build_report__redo1"]


def test_run_plan_serial_skill_chain_passes_pdf_bundle_to_xlsx_evolver(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    created: list[dict[str, Any]] = []

    class FakeWorker:
        def __init__(self, worker_id: str):
            self.worker_id = worker_id
            self.skills = []
            self.inherited_skill_names = []
            self.workspace = tmp_path / worker_id

        async def execute_stage(self, *, task_id, objective, stage, upstream_outputs, session_context, worker_max_turns, command_timeout_sec, task_stats):
            if stage.stage_id == "execute_pdf_ops":
                return StageOutcome(
                    stage_id=stage.stage_id,
                    worker_id=self.worker_id,
                    success=True,
                    summary="extracted structured population data",
                    artifacts=["/root/work/population_extracted.csv"],
                    commands=[],
                    duration_sec=0.1,
                    handoff={
                        "validation": "passed",
                        "expected_outputs": [],
                        "outputs_ready": True,
                        "bundle_exports": [
                            {
                                "export_id": "task_sales:execute_pdf_ops:stage_execute_pdf_ops",
                                "task_id": "task_sales",
                                "source_stage_id": "execute_pdf_ops",
                                "skill_name": "stage_execute_pdf_ops",
                                "bundle_root": str(tmp_path / "pdf_bundle"),
                                "manifest_path": str(tmp_path / "pdf_bundle" / "bundle_manifest.json"),
                                "skill_md_path": str(tmp_path / "pdf_bundle" / "SKILL.md"),
                                "readme_path": str(tmp_path / "pdf_bundle" / "README.md"),
                                "scripts_dir": str(tmp_path / "pdf_bundle" / "scripts"),
                                "script_paths": [str(tmp_path / "pdf_bundle" / "scripts" / "run.py")],
                                "validation": {"valid": True, "errors": []},
                            }
                        ],
                    },
                )
            if stage.stage_id == "execute_xlsx_ops":
                return StageOutcome(
                    stage_id=stage.stage_id,
                    worker_id=self.worker_id,
                    success=True,
                    summary="built workbook from pdf handoff and xlsx source",
                    artifacts=["/root/demographic_analysis.xlsx"],
                    commands=[],
                    duration_sec=0.1,
                    handoff={
                        "validation": "passed",
                        "expected_outputs": ["/root/demographic_analysis.xlsx"],
                        "outputs_ready": True,
                    },
                )
            raise AssertionError(f"unexpected stage {stage.stage_id}")

    worker_seq = {"count": 0}

    def fake_create_worker(task_id: str, stage_id: str, resolved_skills: list[str], **kwargs):
        worker_seq["count"] += 1
        created.append(
            {
                "stage_id": stage_id,
                "resolved_skills": list(resolved_skills),
                "inherited_bundle_exports": list(kwargs.get("inherited_bundle_exports") or []),
            }
        )
        return FakeWorker(f"bot_{worker_seq['count']:02d}")

    engine._create_worker_for_stage = fake_create_worker  # type: ignore[method-assign]

    plan = TaskPlan(
        objective="Build /root/demographic_analysis.xlsx from /root/population.pdf and /root/income.xlsx.",
        stages=[
            PlanStage(
                stage_id="execute_pdf_ops",
                title="Execute PDF",
                description="Extract structured population data and emit a reusable handoff.",
                skill_group_id="pdf_ops",
                required_skills=["pdf"],
                depends_on=[],
                success_criteria=["structured population data is extracted"],
                skill_query="extract data from population pdf",
                artifact_targets=[],
            ),
            PlanStage(
                stage_id="execute_xlsx_ops",
                title="Execute XLSX",
                description="Use the inherited PDF handoff plus income.xlsx to build the final workbook.",
                skill_group_id="xlsx_ops",
                required_skills=["xlsx"],
                depends_on=["execute_pdf_ops"],
                success_criteria=["final workbook exists"],
                skill_query="build demographic workbook with pivot tables",
                artifact_targets=["/root/demographic_analysis.xlsx"],
            ),
        ],
        planner_notes="serial skill chain",
    )

    outcomes = asyncio.run(
        engine._run_plan(
            task_id="task_sales",
            plan=plan,
            task_stats={},
            session_context={"session_key": "session:sales"},
        )
    )

    assert [out.stage_id for out in outcomes] == ["execute_pdf_ops", "execute_xlsx_ops"]
    assert created[0]["stage_id"] == "execute_pdf_ops"
    assert created[0]["resolved_skills"] == ["pdf"]
    assert created[0]["inherited_bundle_exports"] == []
    assert created[1]["stage_id"] == "execute_xlsx_ops"
    assert created[1]["resolved_skills"] == ["xlsx"]
    assert created[1]["inherited_bundle_exports"][0]["skill_name"] == "stage_execute_pdf_ops"


def test_global_context_payload_omits_skill_diagnostics(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )
    plan = TaskPlan(
        objective="generate document",
        planner_notes="compact-plan",
        stages=[
            PlanStage(
                stage_id="produce_artifact",
                title="Produce Artifact",
                description="Create /root/out.docx",
                skill_group_id="word_document_processing",
                required_skills=["docx"],
                artifact_targets=["/root/out.docx"],
            )
        ],
        task_skill_proposal=TaskSkillProposal(
            allowed_skills=["docx"],
            skill_groups=[SkillGroupProposal(group_id="word_document_processing", title="Word Docs", skills=["docx"])],
            rationale="docx is enough",
            source="model",
            diagnostics={"large": ["x" * 500]},
        ),
    )
    payload = engine._build_global_context_payload(
        session_key="s",
        task_id="t",
        plan=plan,
        outcomes={},
        current_stage=plan.stages[0],
    )
    assert payload["task_contract"]["task_skill_proposal"]["allowed_skills"] == ["docx"]
    assert "diagnostics" not in json.dumps(payload, ensure_ascii=False)


def test_forwarded_prompt_is_compact_and_points_to_payload_file(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_root = tmp_path / "skills"
    docx_dir = skill_root / "docx"
    docx_dir.mkdir(parents=True)
    (docx_dir / "SKILL.md").write_text("---\nname: docx\ndescription: docx ops\n---\nUse python-docx safely.\n", encoding="utf-8")

    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="kimi-k2.5",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(skill_root),
        requested_skills=["docx"],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        execution_backend="eva",
        forwarded_command_template="echo ok",
    )
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Fill placeholders and write /root/out.docx",
        required_skills=["docx"],
        artifact_targets=["/root/out.docx"],
        success_criteria=["output exists", "placeholders are replaced"],
    )
    prompt = worker._build_forwarded_cli_prompt(
        objective="Fill a docx template with employee data and save the output.",
        stage=stage,
        session_context={
            "global_context": {
                "task_contract": {
                    "objective": "Fill the template",
                    "planner_notes": "notes",
                    "task_skill_proposal": {"diagnostics": {"huge": "x" * 1000}},
                },
                "completed_stage_briefs": [],
                "current_stage_position": {"stage_id": "produce_artifact", "depends_on": []},
            }
        },
        dependency_handoffs=[],
        stage_dir=tmp_path / "stage",
    )
    assert "Execution payload:" not in prompt
    assert "Payload file:" in prompt
    assert "diagnostics" not in prompt
    assert "minimal reusable skill-style bundle" in prompt
    assert "README.md" in prompt
    assert "SKILL.md" in prompt


def test_extract_output_contract_snippet_and_root_keys() -> None:
    objective = """
Write your answer of all questions to '/root/answer.json'.
The content of the output file should be in the following format:
{
    "q1": {"answer": "xxx", "tokens": "xxx"},
    "q2": {"answer": "xxx", "tokens": "xxx"},
    "q3": {"answer": "xxx", "tokens": "xxx"}
}
""".strip()

    snippet = extract_output_contract_snippet(objective)
    keys = infer_contract_root_keys(snippet)
    contract = build_execution_contract(
        objective=objective,
        expected_outputs=["/root/answer.json"],
        delivery_bundle={"bundle_root": "/tmp/bundle"},
        validation_context={"command": "python3 -m pytest -q /tmp/test_outputs.py"},
    )

    assert '"q1"' in snippet
    assert keys[:3] == ["q1", "q2", "q3"]
    assert contract["root_keys_hint"][:3] == ["q1", "q2", "q3"]
    assert contract["validator_command"] == "python3 -m pytest -q /tmp/test_outputs.py"


def test_claude_forwarded_prompt_enforces_task_contract_over_skill_schema(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_root = tmp_path / "skills"
    skill_dir = skill_root / "enterprise_artifact_search"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: enterprise-artifact-search\ndescription: structured evidence search\n---\n"
        "Return a richer object with evidence and reviewer fields.\n",
        encoding="utf-8",
    )

    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="glm-5",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(skill_root),
        requested_skills=["enterprise_artifact_search"],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        execution_backend="forwarded_cli",
        forwarded_command_template='claude -p "$(cat {prompt_file_q})"',
    )
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Read /root/DATA and write /root/answer.json",
        required_skills=["enterprise_artifact_search"],
        artifact_targets=["/root/answer.json"],
        success_criteria=["answer exists", "json is valid"],
    )
    prompt = worker._build_forwarded_cli_prompt(
        objective=(
            "Write your answer to /root/answer.json. "
            "The content of the output file should be in the following format:\n"
            '{\n  "q1": {"answer": "xxx", "tokens": "xxx"},\n'
            '  "q2": {"answer": "xxx", "tokens": "xxx"}\n}'
        ),
        stage=stage,
        session_context={
            "validation_context": {
                "command": "python3 -m pytest -q /tmp/test_outputs.py",
                "source": "/tmp/test_outputs.py",
                "mode": "script",
            }
        },
        dependency_handoffs=[],
        stage_dir=tmp_path / "stage",
    )

    assert "The task contract overrides any richer intermediate schema suggested by loaded skills." in prompt
    assert "Do not add wrapper objects such as `answers`" in prompt
    assert "q1, q2" in prompt
    assert "Read the payload file first." in prompt
    assert "Use Evolver model hint `glm-5`" in prompt
    assert "run the authoritative verifier once" in prompt
    assert "session_context.evolution_context lists inherited bundle skills" in prompt


def test_worker_backend_alias_pi_agent_local_maps_to_eva() -> None:
    assert normalize_worker_backend_name("pi_agent_local") == "eva"
    assert normalize_worker_backend_name("eva") == "eva"
    assert normalize_worker_communication_mode("", backend="pi_agent_local") == "native_multi_agent"
    assert normalize_worker_communication_mode("", backend="forwarded_cli") == "third_party_collab"
    assert normalize_worker_backend_name("codex_thread") == "codex_thread"


def test_worker_collects_resolved_environment_roots_from_dependency_inputs(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    data_dir = tmp_path / "task_env" / "DATA"
    data_dir.mkdir(parents=True)
    link_dir = tmp_path / "root_DATA"
    link_dir.symlink_to(data_dir, target_is_directory=True)

    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="kimi-k2.5",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(skill_root),
        requested_skills=[],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        execution_backend="pi_agent_local",
    )
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description=f"Read {link_dir} and write /root/answer.json",
        required_skills=[],
        artifact_targets=["/root/answer.json"],
        success_criteria=["answer exists"],
    )

    roots = worker._collect_stage_environment_roots(
        stage=stage,
        expected_outputs=["/root/answer.json"],
        dependency_handoffs=[{"next_inputs": [str(link_dir)]}],
    )

    assert link_dir.resolve() in roots
    assert data_dir.resolve() in roots


def test_build_stage_delivery_bundle_uses_skill_style_layout(tmp_path: Path):
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Write /root/out.docx",
        artifact_targets=["/root/out.docx"],
    )
    bundle = build_stage_delivery_bundle(stage, tmp_path / "stage", ["/root/out.docx"])

    assert bundle["mode"] == "skill_bundle"
    assert bundle["skill_name"] == "stage_produce_artifact"
    assert bundle["bundle_root"].endswith("/delivery_skill/produce_artifact")
    assert bundle["readme_path"].endswith("/delivery_skill/produce_artifact/README.md")
    assert bundle["skill_md_path"].endswith("/delivery_skill/produce_artifact/SKILL.md")
    assert bundle["scripts_dir"].endswith("/delivery_skill/produce_artifact/scripts")
    assert "README.md with what the tool produces" in " | ".join(bundle["requirements"])
    assert "scripts/run.py" in " | ".join(bundle["requirements"])


def test_build_stage_delivery_bundle_supports_intermediate_skill_handoff_without_expected_outputs(tmp_path: Path):
    stage = PlanStage(
        stage_id="execute_pdf_ops",
        title="Execute PDF",
        description="Extract structured data and emit a reusable handoff.",
        required_skills=["pdf"],
        artifact_targets=[],
    )
    bundle = build_stage_delivery_bundle(stage, tmp_path / "stage", [])

    assert bundle["mode"] == "skill_bundle"
    assert bundle["skill_name"] == "stage_execute_pdf_ops"
    assert bundle["expected_outputs"] == []
    assert bundle["example_command_hint"].endswith("/scripts/run.py")


def test_validate_delivery_bundle_checks_usage_example_and_scripts(tmp_path: Path):
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Write /root/out.docx",
        artifact_targets=["/root/out.docx"],
    )
    bundle = build_stage_delivery_bundle(stage, tmp_path / "stage", ["/root/out.docx"])

    invalid = validate_delivery_bundle(bundle)
    assert invalid["valid"] is False
    assert "bundle scripts directory has no executable file" in invalid["errors"]
    assert "README.md is missing usage instructions" in invalid["errors"]

    write_test_bundle(Path(bundle["bundle_root"]), example_output="/root/out.docx")
    valid = validate_delivery_bundle(bundle)
    assert valid["valid"] is True
    assert valid["script_paths"]
    assert valid["readme_has_usage"] is True
    assert valid["readme_has_example"] is True
    assert valid["skill_mentions_scripts"] is True


def test_validate_delivery_bundle_accepts_quick_start_as_usage(tmp_path: Path):
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Write /root/out.docx",
        artifact_targets=["/root/out.docx"],
    )
    bundle = build_stage_delivery_bundle(stage, tmp_path / "stage", ["/root/out.docx"])
    bundle_root = Path(bundle["bundle_root"])
    bundle_root.mkdir(parents=True, exist_ok=True)
    scripts_dir = bundle_root / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")
    Path(bundle["readme_path"]).write_text(
        "# Tool\n\n## Quick Start\n\n```bash\npython3 scripts/run.py --output /root/out.docx\n```\n",
        encoding="utf-8",
    )
    Path(bundle["skill_md_path"]).write_text(
        "# Skill\n\nUse `scripts/run.py` to regenerate `/root/out.docx`.\n",
        encoding="utf-8",
    )

    valid = validate_delivery_bundle(bundle)

    assert valid["valid"] is True
    assert valid["readme_has_usage"] is True


def test_feedback_repair_turn_bypasses_simple_route(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    session_key = "real:repair-feedback"
    session = engine.sessions.get_or_create(session_key)
    session.metadata["orchestrator_session_state"] = {
        "session_key": session_key,
        "recent_task_briefs": [
            {
                "task_id": "task_prev",
                "user_task": "Create demographic_analysis.xlsx",
                "success": True,
                "summary": "Created workbook",
                "artifacts": ["/root/demographic_analysis.xlsx"],
                "follow_up_hints": [],
            }
        ],
        "worker_registry": [
            {
                "worker_key": "group:excel_operations:xlsx",
                "worker_id": "bot_02",
                "workspace": "/tmp/bot_02",
                "skills": ["xlsx"],
                "created_at": "2026-03-15T10:00:00+00:00",
                "last_used_at": "2026-03-15T10:05:00+00:00",
                "last_task_id": "task_prev",
                "last_stage_id": "build_report",
                "reuse_count": 2,
                "stage_history": ["build_report ok"],
                "recent_defects": [],
            }
        ],
        "last_task_skill_proposal": {
            "allowed_skills": ["xlsx"],
            "skill_groups": [
                {
                    "group_id": "excel_operations",
                    "title": "Excel",
                    "skills": ["xlsx"],
                    "rationale": "repair workbook",
                }
            ],
            "stage_skill_cap": 1,
            "rationale": "repair workbook",
            "source": "session_history",
        },
    }
    engine.sessions.save(session)

    async def fail_if_router(*args, **kwargs):
        raise AssertionError("router should be bypassed for feedback repair turns")

    async def fail_if_propose(*args, **kwargs):
        raise AssertionError("feedback repair with prior session proposal should not re-run task skill proposal")

    async def fake_plan(*args, **kwargs):
        proposal = kwargs.get("task_skill_proposal")
        assert proposal is not None
        assert proposal.allowed_skills == ["xlsx"]
        assert kwargs.get("feedback_context", {}).get("mode") == "execution_repair"
        return TaskPlan(
            objective="repair workbook",
            stages=[
                PlanStage(
                    stage_id="repair_xlsx",
                    title="Repair workbook",
                    description="Fix workbook validation failures",
                    skill_group_id="excel_operations",
                    required_skills=["xlsx"],
                    depends_on=[],
                    success_criteria=["workbook repaired"],
                    artifact_targets=["/root/demographic_analysis.xlsx"],
                )
            ],
            planner_notes="repair",
        )

    async def fake_run_plan(*args, **kwargs):
        return [
            StageOutcome(
                stage_id="repair_xlsx",
                worker_id="bot_02",
                success=True,
                summary="repaired workbook",
                artifacts=["/root/demographic_analysis.xlsx"],
                commands=[],
                duration_sec=0.1,
            )
        ]

    async def fake_followups(*, base_plan, base_outcomes, **kwargs):
        return base_plan, base_outcomes, {"final_status": "complete", "rounds": []}

    async def fake_synth(*args, **kwargs):
        return "ok"

    async def fake_compact(*args, **kwargs):
        return {}

    engine._classify_task_archetype = fail_if_router  # type: ignore[method-assign]
    engine._propose_task_skills = fail_if_propose  # type: ignore[method-assign]
    engine._plan_task = fake_plan  # type: ignore[method-assign]
    engine._run_plan = fake_run_plan  # type: ignore[method-assign]
    engine._run_followup_rounds = fake_followups  # type: ignore[method-assign]
    engine._synthesize_answer = fake_synth  # type: ignore[method-assign]
    engine._compact_session_context = fake_compact  # type: ignore[method-assign]
    engine._update_memory = lambda *args, **kwargs: None  # type: ignore[method-assign]

    result = asyncio.run(
        engine.run_task(
            session_key,
            "Your previous output did not pass external verification. Please update the existing `/root/demographic_analysis.xlsx` to satisfy the verifier.",
        )
    )

    assert result.routing_mode == "planner_dag:high"
    assert result.routing_decision["feedback_repair_turn"] is True
    assert result.routing_decision["source"] == "code"
    assert result.routing_decision["feedback_context"]["mode"] == "execution_repair"
    assert result.plan.stages[0].stage_id == "repair_xlsx"


def test_run_task_returns_human_react_block_when_planner_escalates(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    async def fake_archetype(*args, **kwargs):
        return TaskArchetypeDecision(
            task_type="pipeline_workflow",
            routing_mode="planner_dag",
            confidence="high",
            rationale="test",
            orchestration_pattern="dag",
            planner_scope="fixed_dag",
            stage_count_hint=3,
            validation_mode="strict",
            source="code",
        )

    async def fake_propose(*args, **kwargs):
        return TaskSkillProposal(allowed_skills=["xlsx"], rationale="test")

    async def fake_plan(*args, **kwargs):
        raise PlannerHumanReactRequired(
            "Need human clarification",
            details={"attempts": [{"reason": "planner_output_not_parseable"}]},
        )

    async def fake_compact(*args, **kwargs):
        return {}

    engine._classify_task_archetype = fake_archetype  # type: ignore[method-assign]
    engine._propose_task_skills = fake_propose  # type: ignore[method-assign]
    engine._plan_task = fake_plan  # type: ignore[method-assign]
    engine._compact_session_context = fake_compact  # type: ignore[method-assign]
    engine._update_memory = lambda *args, **kwargs: None  # type: ignore[method-assign]

    result = asyncio.run(engine.run_task("session:block", "Repair the taxonomy outputs."))

    assert result.success is False
    assert result.routing_mode == "human_react_required:blocked"
    assert result.routing_decision["human_react_required"]["message"] == "Need human clarification"
    assert result.final_answer.startswith("Planning is blocked")
    assert result.plan.stages == []


def test_merge_session_state_preserves_worker_registry_and_last_skill_proposal(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    previous_state = engine._default_session_state("session:test")
    previous_state["worker_registry"] = [
        {
            "worker_key": "group:excel:xlsx",
            "worker_id": "bot_02",
            "workspace": "/tmp/bot_02",
            "skills": ["xlsx"],
            "created_at": "2026-03-15T10:00:00+00:00",
            "last_used_at": "2026-03-15T10:05:00+00:00",
            "last_task_id": "task_prev",
            "last_stage_id": "repair_xlsx",
            "reuse_count": 2,
            "stage_history": ["repair_xlsx"],
            "recent_defects": ["quarter values invalid"],
        }
    ]

    result = type(
        "Result",
        (),
        {
            "task_id": "task_now",
            "user_task": "Repair workbook",
            "success": False,
            "final_answer": "repair failed",
            "plan": TaskPlan(
                objective="repair workbook",
                planner_notes="repair",
                task_skill_proposal=TaskSkillProposal(
                    allowed_skills=["xlsx"],
                    skill_groups=[SkillGroupProposal(group_id="excel_operations", title="Excel", skills=["xlsx"])],
                    stage_skill_cap=1,
                    rationale="repair workbook",
                    source="session_history",
                ),
                stages=[],
            ),
            "stage_outcomes": [],
        },
    )()

    merged = engine._merge_session_state(
        "session:test",
        previous_state,
        {"task_brief": {"task_id": "task_now", "summary": "repair failed"}},
        result,
    )

    assert merged["worker_registry"]
    assert merged["worker_registry"][0]["worker_id"] == "bot_02"
    assert merged["last_task_skill_proposal"]["allowed_skills"] == ["xlsx"]


def test_followup_failure_mode_distinguishes_planning_restart_from_execution_repair(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    plan = TaskPlan(
        objective="create artifact",
        stages=[
            PlanStage(
                stage_id="produce_graph",
                title="Produce graph",
                description="Write /app/dialogue.",
                required_skills=["dialogue_graph"],
                depends_on=[],
                success_criteria=["dialogue artifact exists"],
                artifact_targets=["/app/dialogue."],
            )
        ],
    )

    planning_assessment = {
        "round_success": False,
        "made_progress": True,
        "missing_stage_ids": [],
        "failed_stages": [],
        "validation_failures": [],
        "missing_outputs": ["/app/dialogue."],
        "unexpected_artifacts": ["/app/dialogue.json"],
    }
    planning_mode = engine._classify_followup_failure_mode(plan, [], planning_assessment)
    assert planning_mode["mode"] == "replan_new_session"

    restart_key, summary = engine._spawn_followup_restart_session(
        base_session_key="real:dialogue",
        original_task="Create the dialogue graph outputs",
        current_task="Repair the broken output",
        round_assessment=planning_assessment,
        failure_mode=planning_mode,
    )
    restart_state = engine._load_session_state(restart_key)
    assert restart_state["worker_registry"] == []
    assert any("Avoid repeat:" in item for item in restart_state["open_loops"])
    assert "Planning restart due to:" in summary

    execution_assessment = {
        "round_success": False,
        "made_progress": True,
        "missing_stage_ids": [],
        "failed_stages": ["build_report"],
        "validation_failures": ["validate_report"],
        "missing_outputs": [],
        "unexpected_artifacts": [],
    }
    execution_mode = engine._classify_followup_failure_mode(plan, [], execution_assessment)
    assert execution_mode["mode"] == "execution_repair"


def test_build_stage_failure_contracts_skips_successful_valid_bundle_stage(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )
    plan = TaskPlan(
        objective="write outputs",
        stages=[
            PlanStage(
                stage_id="produce_artifact",
                title="Produce artifact",
                description="write /app/dialogue.json",
                required_skills=["dialogue_graph"],
                artifact_targets=["/app/dialogue.json"],
            )
        ],
    )
    outcomes = [
        StageOutcome(
            stage_id="produce_artifact",
            worker_id="bot_01",
            success=True,
            summary="artifact written",
            artifacts=["/app/dialogue.json"],
            commands=[],
            duration_sec=1.0,
            handoff={
                "validation": "passed",
                "expected_outputs": ["/app/dialogue.json"],
                "outputs_ready": True,
                "delivery_bundle_validation": {
                    "valid": True,
                    "errors": [],
                },
            },
        )
    ]

    contracts = engine._build_stage_failure_contracts(
        latest_plan=plan,
        latest_outcomes=outcomes,
        round_assessment={
            "validation_failures": [],
            "failed_stages": [],
            "missing_outputs": [],
        },
    )

    assert contracts == []


def test_normalize_expected_output_path_resolves_task_environment_file(tmp_path: Path):
    env_dir = Path("/app/environment")
    env_dir.mkdir(parents=True, exist_ok=True)
    target = env_dir / "offer_letter_template.docx"
    if not target.exists():
        try:
            target.write_text("template", encoding="utf-8")
        except OSError as exc:
            pytest.skip(f"/app/environment is not writable in this environment: {exc}")

    normalized = normalize_expected_output_path("offer_letter_template.docx")

    assert normalized == str(target)


def test_simple_plan_uses_task_skill_proposal(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    proposal = TaskSkillProposal(
        allowed_skills=["docx"],
        skill_groups=[SkillGroupProposal(group_id="offer_letter_generation", title="Docx", skills=["docx"])],
        stage_skill_cap=1,
        rationale="use the task-local docx workflow",
        source="test",
    )

    plan = engine._simple_plan(
        "Fill the template and save /root/offer_letter_filled.docx",
        "short_single_intent",
        task_skill_proposal=proposal,
    )

    assert plan.task_skill_proposal == proposal
    assert plan.stages[0].skill_group_id == "offer_letter_generation"
    assert plan.stages[0].required_skills == ["docx"]


def test_followup_execution_repair_keeps_pipeline_workflow(tmp_path: Path):
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "loop_rewrite_system.md").write_text("loop", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    base_plan = TaskPlan(
        objective="repair artifact",
        stages=[
            PlanStage(
                stage_id="validate_inputs",
                title="Validate inputs",
                description="Check the source file.",
                required_skills=["docx"],
                depends_on=[],
                success_criteria=["input file is available"],
                artifact_targets=["offer_letter_template.docx"],
            )
        ],
    )
    base_outcomes = [
        StageOutcome(
            stage_id="validate_inputs",
            worker_id="bot_01",
            success=False,
            summary="validated file but path tracking was wrong",
            artifacts=["/app/environment/offer_letter_template.docx"],
            commands=[],
            duration_sec=0.1,
            error="missing_outputs",
            handoff={
                "expected_outputs": ["offer_letter_template.docx"],
                "outputs_ready": False,
                "validation": "missing",
            },
        )
    ]

    async def fake_rewrite(*args, **kwargs):
        return {
            "status": "continue",
            "completion_summary": "repair missing output tracking",
            "next_task": "Use the validated template file and continue the document generation workflow.",
            "carry_forward_facts": [],
            "open_questions": [],
            "followup_mode": "execution_repair",
        }

    async def fail_if_router(*args, **kwargs):
        raise AssertionError("router should not downgrade execution repair followups")

    async def fake_propose(*args, **kwargs):
        return TaskSkillProposal(
            allowed_skills=["docx"],
            skill_groups=[SkillGroupProposal(group_id="offer_letter_generation", title="Docx", skills=["docx"])],
            stage_skill_cap=1,
            rationale="repair the document workflow",
            source="test",
        )

    async def fake_plan(*args, **kwargs):
        assert kwargs["task_archetype"] == "pipeline_workflow"
        return TaskPlan(
            objective="repair artifact",
            stages=[
                PlanStage(
                    stage_id="repair_docx",
                    title="Repair docx",
                    description="Repair the docx workflow.",
                    skill_group_id="offer_letter_generation",
                    required_skills=["docx"],
                    depends_on=[],
                    success_criteria=["offer letter written"],
                    artifact_targets=["/root/offer_letter_filled.docx"],
                )
            ],
            planner_notes="repair",
        )

    async def fake_run_plan(*args, **kwargs):
        return [
            StageOutcome(
                stage_id="r2_repair_docx",
                worker_id="bot_01",
                success=True,
                summary="repaired",
                artifacts=["/root/offer_letter_filled.docx"],
                commands=[],
                duration_sec=0.1,
            )
        ]

    engine._rewrite_loop_task = fake_rewrite  # type: ignore[method-assign]
    engine._classify_task_archetype = fail_if_router  # type: ignore[method-assign]
    engine._propose_task_skills = fake_propose  # type: ignore[method-assign]
    engine._plan_task = fake_plan  # type: ignore[method-assign]
    engine._run_plan = fake_run_plan  # type: ignore[method-assign]

    aggregate_plan, aggregate_outcomes, meta = asyncio.run(
        engine._run_followup_rounds(
            task_id="task_repair",
            session_key="session:repair",
            original_task="Generate the offer letter.",
            base_plan=base_plan,
            base_outcomes=base_outcomes,
            task_stats=engine._new_task_stats(),
        )
    )

    assert any(stage.stage_id == "r2_repair_docx" for stage in aggregate_plan.stages)
    assert aggregate_outcomes[-1].success is True
    assert meta["final_status"] == "complete"


def test_validation_runtime_fault_skips_blame_targets(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    validate_stage = PlanStage(
        stage_id="validate_outputs",
        title="Validate",
        description="Validate outputs",
        required_skills=["testing_python"],
        depends_on=["produce_artifact"],
        success_criteria=["tests pass"],
        artifact_targets=["/root/output.csv"],
    )
    stage_lookup = {
        "produce_artifact": PlanStage(
            stage_id="produce_artifact",
            title="Produce",
            description="Produce output",
            required_skills=["xlsx"],
            depends_on=[],
            success_criteria=["output exists"],
            artifact_targets=["/root/output.csv"],
        ),
        "validate_outputs": validate_stage,
    }
    outcomes = {
        "produce_artifact": StageOutcome(
            stage_id="produce_artifact",
            worker_id="bot_01",
            success=True,
            summary="created output",
            artifacts=["/root/output.csv"],
            commands=[],
            duration_sec=0.1,
        ),
    }
    validation_outcome = StageOutcome(
        stage_id="validate_outputs",
        worker_id="bot_02",
        success=False,
        summary="runtime crashed",
        artifacts=[],
        commands=[],
        duration_sec=0.1,
        error="runtime_fault: openclaw agents list --json heap out of memory",
    )

    blame = engine._pick_validation_blame_targets(
        validation_stage=validate_stage,
        validation_outcome=validation_outcome,
        stage_lookup=stage_lookup,
        outcomes=outcomes,
    )

    assert blame == []


def test_load_engine_from_config_supports_separate_worker_model(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_dir = tmp_path / "skills"
    skill_dir.mkdir(parents=True)
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True)

    llm_cfg = tmp_path / "config.yaml"
    llm_cfg.write_text(
        '\n'.join(
            [
                'api_key: "test-key"',
                'base_url: "https://example.invalid/v1"',
                'model: "glm-5"',
                'model_backup_kimi: "kimi-k2.5"',
                'model_backup_minimax: "minimax-m2.5"',
            ]
        ),
        encoding="utf-8",
    )
    system_cfg = tmp_path / "system_config.yaml"
    system_cfg.write_text(
        '\n'.join(
            [
                'llm_config_path: ./config.yaml',
                'runtime_dir: ./runtime',
                'skillbase_dir: ./skills',
                'prompt_dir: ./prompts',
                'worker_model_key: model_backup_kimi',
            ]
        ),
        encoding="utf-8",
    )

    engine = load_engine_from_config(system_cfg)

    assert engine.model == "glm-5"
    assert engine.worker_model == "kimi-k2.5"
    assert engine.selected_model_key == "model"
    assert engine.worker_selected_model_key == "model_backup_kimi"


def test_load_engine_from_config_applies_task_workspace_override(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_dir = tmp_path / "skills"
    skill_dir.mkdir(parents=True)
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True)
    workspace_dir = tmp_path / "chosen_workspace"

    llm_cfg = tmp_path / "config.yaml"
    llm_cfg.write_text(
        '\n'.join(
            [
                'api_key: "test-key"',
                'base_url: "https://example.invalid/v1"',
                'model: "glm-5"',
            ]
        ),
        encoding="utf-8",
    )
    system_cfg = tmp_path / "system_config.yaml"
    system_cfg.write_text(
        '\n'.join(
            [
                'llm_config_path: ./config.yaml',
                'runtime_dir: ./runtime',
                'skillbase_dir: ./skills',
                'prompt_dir: ./prompts',
            ]
        ),
        encoding="utf-8",
    )

    engine = load_engine_from_config(system_cfg, task_workspace=workspace_dir)

    assert engine.task_workspace == workspace_dir.resolve()


def test_worker_forwarded_cli_backend_executes_stage_with_installed_skills(tmp_path: Path):
    skill_root = tmp_path / "skills"
    (skill_root / "dialogue_graph__abc").mkdir(parents=True)
    (skill_root / "dialogue_graph__abc" / "SKILL.md").write_text(
        "---\nname: dialogue-graph\ndescription: dialogue graph skill\n---\nuse dialogue graph\n",
        encoding="utf-8",
    )
    (skill_root / "dialogue_graph__abc" / "scripts").mkdir()
    (skill_root / "dialogue_graph__abc" / "scripts" / "dialogue_graph.py").write_text("class Graph: ...\n", encoding="utf-8")
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        worker_backend="forwarded_cli",
        worker_forward_command_template=(
            "python3 -c 'from pathlib import Path; "
            "prompt=Path(r\"{prompt_file}\"); "
            "skills=Path(r\"{skills_dir}\"); "
            "out=Path(r\"{primary_output}\"); "
            "bundle=Path(r\"{stage_dir}\") / \"delivery_skill\" / \"implement_parser\"; "
            "assert prompt.exists(); "
            "assert skills.exists(); "
            "(bundle / \"scripts\").mkdir(parents=True, exist_ok=True); "
            "(bundle / \"scripts\" / \"run.py\").write_text(\"print(\\\"bundle\\\")\\n\", encoding=\"utf-8\"); "
            "(bundle / \"README.md\").write_text(\"Usage: python3 scripts/run.py --output {primary_output}\\nExample: python3 scripts/run.py --output {primary_output}\\n\", encoding=\"utf-8\"); "
            "(bundle / \"SKILL.md\").write_text(\"Use scripts/run.py to regenerate the output.\\n\", encoding=\"utf-8\"); "
            "out.write_text(\"ok\\n\", encoding=\"utf-8\"); "
            "print(\"forwarded complete\")'"
        ),
    )

    stage = PlanStage(
        stage_id="implement_parser",
        title="Implement parser",
        description="Write the solution artifact.",
        required_skills=["dialogue_graph"],
        depends_on=[],
        success_criteria=["solution exists"],
        skill_query="dialogue graph parser implementation",
        artifact_targets=[str(tmp_path / "solution.py")],
    )
    worker = engine._create_worker_for_stage("task_forwarded", "implement_parser", ["dialogue_graph"])

    result = asyncio.run(
        worker.execute_stage(
            task_id="task_forwarded",
            objective="Implement the parser.",
            stage=stage,
            upstream_outputs={},
            session_context={},
            worker_max_turns=4,
            command_timeout_sec=10,
            task_stats={},
        )
    )

    prompt_file = worker.workspace / "runs" / "task_forwarded" / "implement_parser" / "forwarded_prompt.md"
    assert result.success is True
    assert (tmp_path / "solution.py").read_text(encoding="utf-8") == "ok\n"
    assert "forwarded complete" in result.summary


def test_forwarded_cli_third_party_mode_does_not_require_bundle(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        worker_backend="forwarded_cli",
        worker_forward_command_template=(
            "python3 -c 'from pathlib import Path; "
            "out=Path(r\"{primary_output}\"); "
            "out.write_text(\"ok\\n\", encoding=\"utf-8\"); "
            "print(\"forwarded complete\")'"
        ),
    )

    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Write the solution artifact.",
        required_skills=[],
        depends_on=[],
        success_criteria=["solution exists"],
        skill_query="artifact generation",
        artifact_targets=[str(tmp_path / "solution.py")],
    )
    worker = engine._create_worker_for_stage("task_forwarded", "produce_artifact", [])

    result = asyncio.run(
        worker.execute_stage(
            task_id="task_forwarded",
            objective="Implement the artifact.",
            stage=stage,
            upstream_outputs={},
            session_context={},
            worker_max_turns=4,
            command_timeout_sec=10,
            task_stats={},
        )
    )

    assert worker.communication_mode == "third_party_collab"
    assert result.success is True
    assert (tmp_path / "solution.py").read_text(encoding="utf-8") == "ok\n"
    assert result.handoff["validation"] == "passed"


def test_worker_local_pi_backend_executes_tool_call_loop_and_writes_artifact(tmp_path: Path):
    skill_root = tmp_path / "skills"
    (skill_root / "dialogue_graph__abc").mkdir(parents=True)
    (skill_root / "dialogue_graph__abc" / "SKILL.md").write_text(
        "---\nname: dialogue-graph\ndescription: dialogue graph skill\n---\nuse dialogue graph\n",
        encoding="utf-8",
    )
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    output_path = tmp_path / "solution.py"
    provider = FakeToolCallProvider([])

    engine = OrchestratorEngine(
        provider=provider,
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        worker_backend="pi_agent_local",
    )

    stage = PlanStage(
        stage_id="implement_parser",
        title="Implement parser",
        description="Write the solution artifact.",
        required_skills=["dialogue_graph"],
        depends_on=[],
        success_criteria=["solution exists"],
        skill_query="dialogue graph parser implementation",
        artifact_targets=[str(output_path)],
    )
    worker = engine._create_worker_for_stage("task_local_pi", "implement_parser", ["dialogue_graph"])
    bundle_root = worker.workspace / "runs" / "task_local_pi" / "implement_parser" / "delivery_skill" / "implement_parser"
    provider.responses = [
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="call_write",
                    name="write",
                    arguments={"path": str(output_path), "content": "print('ok')\n"},
                )
            ],
            finish_reason="tool_calls",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        ),
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="call_bundle_script",
                    name="write",
                    arguments={"path": str(bundle_root / "scripts" / "run.py"), "content": "print('bundle')\n"},
                )
            ],
            finish_reason="tool_calls",
            usage={"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        ),
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="call_bundle_readme",
                    name="write",
                    arguments={
                        "path": str(bundle_root / "README.md"),
                        "content": "# README\n\nUsage: python3 scripts/run.py --output /app/solution.py\nExample: python3 scripts/run.py --output /app/solution.py\n",
                    },
                )
            ],
            finish_reason="tool_calls",
            usage={"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        ),
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="call_bundle_skill",
                    name="write",
                    arguments={
                        "path": str(bundle_root / "SKILL.md"),
                        "content": "# Implement Parser\n\nUse `scripts/run.py` to regenerate the solution artifact.\n",
                    },
                )
            ],
            finish_reason="tool_calls",
            usage={"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        ),
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="call_exec",
                    name="exec",
                    arguments={"command": f"python3 -S -m py_compile {output_path}"},
                )
            ],
            finish_reason="tool_calls",
            usage={"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        ),
        LLMResponse(
            content="completed: wrote and validated solution.py",
            tool_calls=[],
            finish_reason="stop",
            usage={"prompt_tokens": 6, "completion_tokens": 6, "total_tokens": 12},
        ),
    ]

    result = asyncio.run(
        worker.execute_stage(
            task_id="task_local_pi",
            objective="Implement the parser.",
            stage=stage,
            upstream_outputs={},
            session_context={},
            worker_max_turns=6,
            command_timeout_sec=10,
            task_stats={},
        )
    )

    assert result.success is True
    assert output_path.read_text(encoding="utf-8") == "print('ok')\n"
    assert result.summary == "completed: wrote and validated solution.py"
    assert result.handoff["usage_source"] == "provider"
    assert any(step.get("kind") == "write" for step in result.handoff["trace_steps"])
    assert any(step.get("kind") == "exec" for step in result.handoff["trace_steps"])
    assert any(path.endswith("/README.md") for path in result.artifacts)
    assert any(path.endswith("/SKILL.md") for path in result.artifacts)


@pytest.mark.asyncio
async def test_worker_codex_thread_backend_executes_stage_and_writes_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "worker_system.md").write_text("worker", encoding="utf-8")
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    demo_skill_dir = skill_root / "demo_skill"
    demo_skill_dir.mkdir(parents=True)
    (demo_skill_dir / "SKILL.md").write_text(
        "---\nname: demo_skill\ndescription: Demo skill\n---\nUse the demo skill.\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "report.md"

    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="gpt-5.4",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(skill_root),
        requested_skills=["demo_skill"],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        execution_backend="codex_thread",
        codex_thread_model="gpt-5.4",
    )

    class FakeUsage:
        def model_dump(self, mode: str = "json") -> dict[str, int]:
            return {"input_tokens": 12, "output_tokens": 8}

    class FakeItem:
        def __init__(self, item_type: str, **extra: Any):
            payload = {"type": item_type, **extra}
            self.root = type("Root", (), payload)()

    seen_inputs: list[Any] = []

    class FakeThread:
        id = "thread_demo_1"

        def run(self, prompt: Any):
            seen_inputs.append(prompt)
            output_path.write_text("# Demo Report\n\n- one\n- two\n", encoding="utf-8")
            payload = {
                "success": True,
                "summary": "wrote markdown report",
                "artifacts": [str(output_path)],
                "commands": ["write report.md"],
                "error": "",
            }
            return type(
                "FakeRunResult",
                (),
                {
                    "final_response": json.dumps(payload, ensure_ascii=False),
                    "usage": FakeUsage(),
                    "items": [
                        FakeItem(
                            "collabAgentToolCall",
                            tool="spawnAgent",
                            status="completed",
                            receiver_thread_ids=["child_thread_1"],
                            prompt="child: do work",
                        ),
                        FakeItem("webSearch"),
                        FakeItem("agentMessage"),
                    ],
                },
            )()

        def read(self, *, include_turns: bool = False):
            turn = type("Turn", (), {"items": [object(), object()]})()
            thread = type("ThreadPayload", (), {"turns": [turn] if include_turns else []})()
            return type("ReadResponse", (), {"thread": thread})()

    class FakeTextInput:
        def __init__(self, text: str):
            self.text = text

    class FakeSkillInput:
        def __init__(self, name: str, path: str):
            self.name = name
            self.path = path

    monkeypatch.setattr(
        "orchestrator_system.load_openai_codex_sdk_components",
        lambda: {
            "Codex": object,
            "AppServerConfig": object,
            "Thread": object,
            "TextInput": FakeTextInput,
            "SkillInput": FakeSkillInput,
            "SkillsListResponse": object,
            "ThreadMetadataUpdateResponse": object,
        },
    )
    monkeypatch.setattr(worker, "_ensure_codex_thread", lambda *, cwd: FakeThread())

    result = await worker.execute_stage(
        task_id="task_codex_thread",
        objective="write a markdown report",
        stage=PlanStage(
            stage_id="write_report",
            title="Write Report",
            description=f"Write {output_path}",
            artifact_targets=[str(output_path)],
            success_criteria=["report exists"],
        ),
        upstream_outputs={},
        session_context={"delivery_bundle_enabled": False},
        worker_max_turns=2,
        command_timeout_sec=30,
        task_stats={},
    )

    assert result.success is True
    assert output_path.exists()
    assert result.summary == "wrote markdown report"
    assert result.commands == ["write report.md"]
    assert result.handoff["usage_source"] == "provider"
    assert any(step.get("kind") == "codex_thread" for step in result.handoff["trace_steps"])
    assert any(step.get("kind") == "collab" for step in result.handoff["trace_steps"])
    assert result.handoff["execution_envelope"]["schema_version"] == "stage_execution_envelope.v1"
    assert result.handoff["execution_envelope"]["allowed_skills"] == ["demo_skill"]
    assert isinstance(seen_inputs[0], list)
    assert any(getattr(item, "name", "") == "demo_skill" for item in seen_inputs[0])
    assert "spawn_agent" in getattr(seen_inputs[0][0], "text", "")
    assert worker.codex_worker_mapping_state()["subagent_thread_id"] == "child_thread_1"


def test_session_state_persists_codex_context(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="gpt-5.4",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        worker_backend="codex_thread",
    )
    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="gpt-5.4",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(tmp_path / "skills"),
        requested_skills=[],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        execution_backend="codex_thread",
        codex_session_key="session:codex",
        codex_thread_id="thread_123",
    )
    worker._codex_resume_count = 2
    worker._codex_compact_count = 1
    worker._codex_last_compacted_at = "2026-04-12T00:00:00+00:00"
    worker._codex_thread_cwd = str(tmp_path)
    worker.configure_codex_worker_mapping(
        worker_key="group:research",
        stage=PlanStage(stage_id="research", title="Research", description="Research the issue"),
        resolved_skills=["demo_skill"],
        session_thread_id="thread_123",
    )

    engine._sync_session_codex_context("session:codex", worker)
    state = engine._load_session_state("session:codex")

    assert state["codex_context"]["session_thread_id"] == "thread_123"
    assert state["codex_context"]["resume_count"] == 2
    assert state["codex_context"]["compact_count"] == 1
    assert state["codex_context"]["thread_model"] == "gpt-5.4"
    assert state["codex_context"]["orchestrator_binding_mode"] == "session_thread_root"
    assert state["codex_context"]["worker_binding_mode"] == "subagent_reference"


def test_build_stage_execution_envelope_includes_skill_and_bundle_policy(tmp_path: Path):
    stage = PlanStage(
        stage_id="write_report",
        title="Write Report",
        description="Write /root/report.md",
        skill_group_id="reporting",
        depends_on=["research_market"],
        success_criteria=["report exists"],
        artifact_targets=[str(tmp_path / "report.md")],
    )
    delivery_bundle = build_stage_delivery_bundle(stage, tmp_path / "stage", [str(tmp_path / "report.md")])
    execution_contract = build_execution_contract(
        objective="write the report",
        expected_outputs=[str(tmp_path / "report.md")],
        delivery_bundle=delivery_bundle,
        validation_context={},
    )
    envelope = build_stage_execution_envelope(
        objective="write the report",
        stage=stage,
        expected_outputs=[str(tmp_path / "report.md")],
        resolved_skills=["docx", "reporting"],
        inherited_bundle_exports=[],
        dependency_handoffs=[{"stage_id": "research_market", "summary": "done", "artifacts": [], "bundle_exports": []}],
        delivery_bundle=delivery_bundle,
        execution_contract=execution_contract,
        capability_spec={"resume_policy": "resume_same_agent_ref"},
        worker_mapping={"agent_role": "reporting", "agent_ref": "worker:write_report"},
    )

    assert envelope["schema_version"] == "stage_execution_envelope.v1"
    assert envelope["allowed_skills"] == ["docx", "reporting"]
    assert envelope["bundle_policy"]["skill_name"] == delivery_bundle["skill_name"]
    assert envelope["execution_contract"]["primary_output"] == str(tmp_path / "report.md")
    assert envelope["capability_spec"]["resume_policy"] == "resume_same_agent_ref"


def test_worker_codex_thread_resumes_existing_thread_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeThread:
        def __init__(self, thread_id: str):
            self.id = thread_id

        def set_name(self, name: str):
            return None

        def read(self, *, include_turns: bool = False):
            thread = type("ThreadPayload", (), {"turns": []})()
            return type("ReadResponse", (), {"thread": thread})()

    class FakeThreadWrapper(FakeThread):
        def __init__(self, client: Any, thread_id: str):
            super().__init__(thread_id)
            self.client = client

    class FakeClient:
        def thread_resume(self, thread_id: str, payload: dict[str, Any]):
            calls.append(("resume", dict(payload)))
            return type("ResumeResponse", (), {"thread": type("ThreadMeta", (), {"id": thread_id})()})()

        def thread_start(self, payload: dict[str, Any]):
            calls.append(("start", dict(payload)))
            return type("StartResponse", (), {"thread": type("ThreadMeta", (), {"id": "thread_new"})()})()

        def request(self, method: str, payload: dict[str, Any], response_model: Any):
            calls.append((method, dict(payload)))
            if method == "skills/list":
                skill = type("Skill", (), {"name": "demo_skill"})()
                entry = type("Entry", (), {"cwd": payload["cwds"][0], "skills": [skill]})()
                return type("SkillsListResponse", (), {"data": [entry]})()
            return type("ThreadMetadataUpdateResponse", (), {})()

    class FakeCodex:
        def __init__(self, config=None):
            self.config = config
            self._client = FakeClient()

        def close(self):
            return None

    class FakeAppServerConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(
        "orchestrator_system.load_openai_codex_sdk_components",
        lambda: {
            "Codex": FakeCodex,
            "AppServerConfig": FakeAppServerConfig,
            "Thread": FakeThreadWrapper,
            "TextInput": object,
            "SkillInput": object,
            "SkillsListResponse": object,
            "ThreadMetadataUpdateResponse": object,
        },
    )

    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="gpt-5.4",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(skill_root),
        requested_skills=[],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        execution_backend="codex_thread",
        codex_session_key="session:resume",
        codex_thread_id="thread_existing",
    )

    thread = worker._ensure_codex_thread(cwd=tmp_path)

    assert thread.id == "thread_existing"
    assert calls[0][0] == "resume"
    assert calls[0][1]["threadId"] == "thread_existing"
    assert calls[0][1]["persistExtendedHistory"] is True
    assert any(item[0] == "skills/list" for item in calls)
    assert worker.codex_thread_id == "thread_existing"


def test_finalize_delivery_bundle_blocks_invalid_bundle_exports(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)

    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="kimi-k2.5",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(skill_root),
        requested_skills=[],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
    )
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Write /root/out.txt",
        artifact_targets=[str(tmp_path / "out.txt")],
        success_criteria=["output exists"],
    )
    bundle = build_stage_delivery_bundle(stage, tmp_path / "stage", [str(tmp_path / "out.txt")])
    outcome = StageOutcome(
        stage_id="produce_artifact",
        worker_id="bot_01",
        success=True,
        summary="produced output",
        artifacts=[str(tmp_path / "out.txt")],
        commands=[],
        duration_sec=0.1,
        handoff={},
    )

    finalized = worker._finalize_delivery_bundle(
        task_id="task_invalid_bundle",
        stage=stage,
        outcome=outcome,
        delivery_bundle=bundle,
    )

    assert finalized.success is False
    assert finalized.handoff["bundle_exports"] == []
    assert finalized.handoff["delivery_bundle_validation"]["valid"] is False
    assert Path(bundle["manifest_path"]).exists()
    assert finalized.error.startswith("evolution_gate_failed:")


def test_gate_evolution_candidates_accepts_only_matching_bundle(tmp_path: Path):
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Write /root/out.txt",
        artifact_targets=[str(tmp_path / "out.txt")],
        success_criteria=["output exists"],
    )
    bundle = build_stage_delivery_bundle(stage, tmp_path / "stage", [str(tmp_path / "out.txt")])
    for path in bundle["required_paths"]:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        if path_obj.name == "README.md":
            path_obj.write_text("Usage\n\nExample: python3 scripts/run.py\n", encoding="utf-8")
        elif path_obj.name == "SKILL.md":
            path_obj.write_text("Use scripts/run.py\n", encoding="utf-8")
        else:
            path_obj.mkdir(parents=True, exist_ok=True)
    (Path(bundle["scripts_dir"]) / "run.py").write_text("print('ok')\n", encoding="utf-8")
    validation = validate_delivery_bundle(bundle)
    accepted = fallback_evolution_candidate(
        delivery_bundle=bundle,
        stage=stage,
        task_id="task_valid_bundle",
    )
    rejected = {
        "candidate_id": "bad",
        "source_stage_id": stage.stage_id,
        "skill_name": "other_skill",
        "bundle_root": str(tmp_path / "other"),
        "changed_files": [],
        "why_reusable": "no",
        "compatibility_notes": "",
        "expected_outputs": [],
        "source": "child_reported",
    }

    gate = gate_evolution_candidates(
        candidates=[accepted, rejected],  # type: ignore[list-item]
        delivery_bundle=bundle,
        validation=validation,
        stage=stage,
    )

    assert len(gate["accepted"]) == 1
    assert gate["accepted"][0]["skill_name"] == bundle["skill_name"]
    assert len(gate["rejected"]) == 1
    assert "bundle_root_mismatch" in gate["rejected"][0]["errors"]


def test_collect_inherited_bundle_exports_uses_dependency_order_then_session_registry(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    dep_b_root = tmp_path / "exports" / "dep_b"
    dep_a_root = tmp_path / "exports" / "dep_a"
    prior_root = tmp_path / "exports" / "prior"
    write_test_bundle(dep_b_root, example_output="/tmp/dep_b.txt")
    write_test_bundle(dep_a_root, example_output="/tmp/dep_a.txt")
    write_test_bundle(prior_root, example_output="/tmp/prior.txt")
    dep_b_export = make_test_bundle_export(dep_b_root, export_id="dep-b", skill_name="dep_bundle_b", expected_output="/tmp/dep_b.txt")
    dep_a_export = make_test_bundle_export(dep_a_root, export_id="dep-a", skill_name="dep_bundle_a", expected_output="/tmp/dep_a.txt")
    prior_export = make_test_bundle_export(prior_root, export_id="prior", skill_name="prior_bundle", expected_output="/tmp/prior.txt")

    session_key = "session:bundle-order"
    session = engine.sessions.get_or_create(session_key)
    state = engine._default_session_state(session_key)
    state["bundle_registry"] = [prior_export]
    session.metadata["orchestrator_session_state"] = state
    engine.sessions.save(session)

    stage = PlanStage(
        stage_id="consume_bundle",
        title="Consume Bundle",
        description="Use upstream tools",
        depends_on=["dep_b", "dep_a"],
    )
    upstream_outputs = {
        "dep_a": StageOutcome(
            stage_id="dep_a",
            worker_id="bot_01",
            success=True,
            summary="a",
            artifacts=[],
            commands=[],
            duration_sec=0.1,
            handoff={"bundle_exports": [dep_a_export]},
        ),
        "dep_b": StageOutcome(
            stage_id="dep_b",
            worker_id="bot_02",
            success=True,
            summary="b",
            artifacts=[],
            commands=[],
            duration_sec=0.1,
            handoff={"bundle_exports": [dep_b_export]},
        ),
    }

    exports = engine._collect_inherited_bundle_exports(
        stage=stage,
        upstream_outputs=upstream_outputs,
        session_key=session_key,
    )

    assert [item["export_id"] for item in exports] == ["dep-b", "dep-a", "prior"]


def test_create_worker_for_stage_installs_bundle_export_as_native_skill(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    bundle_root = tmp_path / "exports" / "native_skill"
    write_test_bundle(bundle_root, example_output="/tmp/out.txt")
    bundle_export = make_test_bundle_export(
        bundle_root,
        export_id="bundle-native",
        skill_name="native_bundle_skill",
        expected_output="/tmp/out.txt",
    )

    worker = engine._create_worker_for_stage(
        "task_native_skill",
        "consume_bundle",
        [],
        inherited_bundle_exports=[bundle_export],
    )

    assert "native_bundle_skill" in worker.skills
    assert (worker.workspace / "skills" / "native_bundle_skill" / "SKILL.md").exists()
    assert "native_bundle_skill" in worker._build_skill_context()
    assert "Origin: inherited_bundle" in worker._build_skill_context()


def test_reused_session_worker_syncs_new_inherited_bundle_skill(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    stage = PlanStage(
        stage_id="consume_bundle",
        title="Consume Bundle",
        description="Use the inherited bundle",
        skill_group_id="bundle_consumer",
        required_skills=[],
    )
    session_key = "session:reuse-bundle"
    first = engine._create_worker_for_stage(
        "task_one",
        stage.stage_id,
        [],
        session_key=session_key,
        stage=stage,
        inherited_bundle_exports=[],
    )
    bundle_root = tmp_path / "exports" / "reused_skill"
    write_test_bundle(bundle_root, example_output="/tmp/reused.txt")
    bundle_export = make_test_bundle_export(
        bundle_root,
        export_id="bundle-reused",
        skill_name="reused_bundle_skill",
        expected_output="/tmp/reused.txt",
    )

    second = engine._create_worker_for_stage(
        "task_two",
        stage.stage_id,
        [],
        session_key=session_key,
        stage=stage,
        inherited_bundle_exports=[bundle_export],
    )

    assert second is first
    assert "reused_bundle_skill" in second.skills
    assert (second.workspace / "skills" / "reused_bundle_skill" / "SKILL.md").exists()


def test_build_session_context_payload_includes_evolution_context_from_bundle_registry(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    bundle_root = tmp_path / "exports" / "evolution"
    write_test_bundle(bundle_root, example_output="/tmp/out.txt")
    bundle_export = make_test_bundle_export(
        bundle_root,
        export_id="bundle-evolution",
        skill_name="evolution_bundle_skill",
        expected_output="/tmp/out.txt",
    )
    session_key = "session:evolution-context"
    session = engine.sessions.get_or_create(session_key)
    state = engine._default_session_state(session_key)
    state["bundle_registry"] = [bundle_export]
    session.metadata["orchestrator_session_state"] = state
    engine.sessions.save(session)

    payload = engine._build_session_context_payload(session_key)

    assert payload["evolution_context"]["mode"] == "inherit_and_evolve"
    assert payload["evolution_context"]["available_bundle_skills"][0]["skill_name"] == "evolution_bundle_skill"
    assert payload["evolution_context"]["available_bundle_skills"][0]["scripts"] == ["run.py"]


def test_worker_session_context_tracks_inherited_skills(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
    )
    stage = PlanStage(
        stage_id="consume_bundle",
        title="Consume Bundle",
        description="Use inherited skill",
        skill_group_id="bundle_consumer",
        required_skills=[],
    )
    bundle_root = tmp_path / "exports" / "tracked"
    write_test_bundle(bundle_root, example_output="/tmp/tracked.txt")
    bundle_export = make_test_bundle_export(
        bundle_root,
        export_id="bundle-tracked",
        skill_name="tracked_bundle_skill",
        expected_output="/tmp/tracked.txt",
    )

    worker = engine._create_worker_for_stage(
        "task_tracked",
        stage.stage_id,
        [],
        session_key="session:tracked-worker",
        stage=stage,
        inherited_bundle_exports=[bundle_export],
    )
    worker.configure_codex_worker_mapping(
        worker_key=engine._worker_registry_key(stage, []),
        stage=stage,
        resolved_skills=[],
        session_thread_id="thread_session_root",
    )
    context = engine._build_worker_session_context("session:tracked-worker", engine._worker_registry_key(stage, []), worker)

    assert context["inherited_skills"] == ["tracked_bundle_skill"]
    assert context["codex_mapping"]["parent_thread_id"] == "thread_session_root"
    assert context["codex_mapping"]["agent_role"] == "bundle_consumer"
    assert context["codex_mapping"]["subagent_status"] == "mapped"


def test_subagent_registry_persists_capability_spec(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="gpt-5.4",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=tmp_path / "skills",
        prompt_dir=prompt_dir,
        worker_backend="codex_thread",
    )
    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="gpt-5.4",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(tmp_path / "skills"),
        requested_skills=["demo_skill"],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        execution_backend="codex_thread",
        codex_session_key="session:subagent",
        codex_thread_id="thread_root",
    )
    stage = PlanStage(stage_id="write_report", title="Write Report", description="Write report", skill_group_id="reporting")
    worker_key = engine._worker_registry_key(stage, ["demo_skill"])
    worker.configure_codex_worker_mapping(
        worker_key=worker_key,
        stage=stage,
        resolved_skills=["demo_skill"],
        session_thread_id="thread_root",
    )
    capability_spec = engine._compile_subagent_capability_spec(
        stage=stage,
        resolved_skills=["demo_skill"],
        worker=worker,
        inherited_bundle_exports=[],
        expected_outputs=[str(tmp_path / "report.md")],
    )
    engine._upsert_subagent_record(
        "session:subagent",
        worker_key=worker_key,
        stage=stage,
        worker=worker,
        capability_spec=capability_spec,
    )

    state = engine._load_session_state("session:subagent")
    assert state["subagent_registry"][0]["agent_ref"] == worker.codex_worker_mapping_state()["agent_ref"]
    assert state["subagent_registry"][0]["capability_spec"]["allowed_skills"] == ["demo_skill"]
    assert state["subagent_registry"][0]["capability_spec"]["resume_policy"] == "resume_same_agent_ref"


def test_compact_forwarded_session_context_keeps_evolution_context_small(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    skill_root = tmp_path / "skills"
    skill_root.mkdir(parents=True)
    worker = WorkerAgent(
        worker_id="bot_01",
        provider=FakePlannerProvider({}),
        model="glm-5",
        workspace=tmp_path / "worker",
        skill_catalog=SkillCatalog(skill_root),
        requested_skills=[],
        default_skills=[],
        max_tokens=1000,
        temperature=None,
        llm_timeout_sec=30,
        prompt_library=PromptLibrary(prompt_dir),
        worker_protocol_text="protocol",
        inherited_bundle_exports=[],
        execution_backend="eva",
    )

    compact = worker._compact_forwarded_session_context(
        {
            "session_key": "session:test",
            "worker_context": {
                "worker_id": "bot_01",
                "skills": ["crm_data_hygiene", "stage_turn1_build_profile"],
                "inherited_skills": ["stage_turn1_build_profile"],
                "recent_defects": ["x" * 300],
                "stage_history": ["build_profile", "score_profile", "report_profile"],
            },
            "evolution_context": {
                "mode": "inherit_and_evolve",
                "installed_inherited_skills": [
                    "stage_turn1_build_profile",
                    "stage_turn2_build_and_score",
                    "stage_turn3_expand_and_report",
                    "stage_turn4_extra",
                    "stage_turn5_extra",
                ],
                "available_bundle_skills": [
                    {
                        "skill_name": "stage_turn1_build_profile",
                        "source_stage_id": "turn1_build_profile",
                        "scripts": ["run.py", "helper.py", "extra.py"],
                        "expected_outputs": ["lead_a.json", "lead_b.json", "lead_c.json"],
                        "example_command_hint": "python3 scripts/run.py --input lead.txt --output lead.json",
                    },
                    {
                        "skill_name": "stage_turn2_build_and_score",
                        "source_stage_id": "turn2_build_and_score",
                        "scripts": ["run.py"],
                        "expected_outputs": ["score_a.json", "score_b.json"],
                        "example_command_hint": "python3 scripts/run.py --input profile.json --output score.json",
                    },
                ],
            },
        }
    )

    assert compact["worker_context"]["inherited_skills"] == ["stage_turn1_build_profile"]
    assert len(compact["evolution_context"]["installed_inherited_skills"]) == 4
    assert compact["evolution_context"]["available_bundle_skills"][0]["scripts"] == ["run.py", "helper.py"]


def test_eva_three_turn_serial_evolver_bundle_inheritance(tmp_path: Path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")
    (prompt_dir / "session_compact_system.md").write_text("compact", encoding="utf-8")
    skill_root = tmp_path / "skills"
    base_skill = skill_root / "chain_base__seed"
    base_skill.mkdir(parents=True)
    (base_skill / "SKILL.md").write_text(
        "---\nname: chain-base\ndescription: stable shared skill for chained worker reuse\n---\nUse this skill to keep the same Evolver lineage.\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    provider = FakeEvolverChainProvider()
    engine = OrchestratorEngine(
        provider=provider,
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        worker_backend="eva",
        task_workspace=workspace,
    )

    async def fake_archetype(*args, **kwargs):
        return TaskArchetypeDecision(
            task_type="pipeline_workflow",
            routing_mode="planner_dag",
            confidence="high",
            rationale="serial_evolver_chain",
            orchestration_pattern="fixed_dag",
            planner_scope="fixed_dag",
            stage_count_hint=1,
            validation_mode="strict",
            source="code",
        )

    async def fake_propose(*args, **kwargs):
        return TaskSkillProposal(
            allowed_skills=["chain_base"],
            skill_groups=[SkillGroupProposal(group_id="evolver_chain", title="Evolver Chain", skills=["chain_base"], rationale="reuse same worker lineage")],
            stage_skill_cap=1,
            rationale="deterministic test",
            source="code",
        )

    async def fake_plan(session_key, user_task, task_stats, **kwargs):
        if "Turn 1/3" in user_task:
            stage_id = "turn1_seed_skill"
            artifact_target = str(workspace / "turn1" / "profile.txt")
            title = "Turn 1 Seed Skill"
        elif "Turn 2/3" in user_task:
            stage_id = "turn2_chain_skill"
            artifact_target = str(workspace / "turn2" / "reuse.txt")
            title = "Turn 2 Chain Skill"
        else:
            stage_id = "turn3_chain_skill"
            artifact_target = str(workspace / "turn3" / "summary.txt")
            title = "Turn 3 Chain Skill"
        return TaskPlan(
            objective=user_task,
            planner_notes="deterministic_evolver_chain",
            task_skill_proposal=await fake_propose(),
            stages=[
                PlanStage(
                    stage_id=stage_id,
                    title=title,
                    description="Create the requested artifact and package it as a reusable bundle for the next Evolver turn.",
                    skill_group_id="evolver_chain",
                    required_skills=["chain_base"],
                    success_criteria=["artifact exists", "bundle exists"],
                    artifact_targets=[artifact_target],
                )
            ],
        )

    async def fake_followups(*, base_plan, base_outcomes, **kwargs):
        return base_plan, base_outcomes, {"final_status": "complete", "rounds": []}

    async def fake_synth(user_task, plan, outcomes, task_stats):
        return f"completed {plan.stages[0].stage_id}"

    async def fake_compact(session_key, result, task_stats):
        session = engine.sessions.get_or_create(session_key)
        previous_state = engine._load_session_state(session_key, session)
        compact_update = engine._fallback_session_compaction(previous_state, result)
        next_state = engine._merge_session_state(session_key, previous_state, compact_update, result)
        session.metadata["orchestrator_session_state"] = next_state
        engine.sessions.save(session)
        engine._session_state_path(session_key).write_text(
            json.dumps(next_state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return next_state

    engine._classify_task_archetype = fake_archetype  # type: ignore[method-assign]
    engine._propose_task_skills = fake_propose  # type: ignore[method-assign]
    engine._plan_task = fake_plan  # type: ignore[method-assign]
    engine._run_followup_rounds = fake_followups  # type: ignore[method-assign]
    engine._synthesize_answer = fake_synth  # type: ignore[method-assign]
    engine._compact_session_context = fake_compact  # type: ignore[method-assign]
    engine._update_memory = lambda *args, **kwargs: None  # type: ignore[method-assign]

    session_key = "session:evolver-chain"
    turn1 = asyncio.run(
        engine.run_task(
            session_key,
            "Turn 1/3: 产出 turn1/profile.txt，并把生成逻辑打包成临时 skill，供下一轮 Evolver 继承。",
        )
    )
    turn2 = asyncio.run(
        engine.run_task(
            session_key,
            "Turn 2/3: 继承上一轮临时 skill，产出 turn2/reuse.txt，并继续交付新的临时 skill。",
        )
    )
    turn3 = asyncio.run(
        engine.run_task(
            session_key,
            "Turn 3/3: 继承前两轮临时 skill，产出 turn3/summary.txt，验证链式继承结果。",
        )
    )

    assert turn1.success is True
    assert turn2.success is True
    assert turn3.success is True
    assert turn1.stage_outcomes[0].worker_id == turn2.stage_outcomes[0].worker_id == turn3.stage_outcomes[0].worker_id

    assert (workspace / "turn1" / "profile.txt").read_text(encoding="utf-8") == "seed=TURN1_SKILL\n"
    assert (workspace / "turn2" / "reuse.txt").read_text(encoding="utf-8") == "turn2 inherited=TURN1_SKILL\n"
    assert (workspace / "turn3" / "summary.txt").read_text(encoding="utf-8") == "turn3 chain=TURN1_SKILL|TURN2_SKILL_FROM=TURN1_SKILL\n"

    bundle_registry = engine._session_bundle_registry(session_key)
    assert [item["skill_name"] for item in bundle_registry[:3]] == [
        "stage_turn3_chain_skill",
        "stage_turn2_chain_skill",
        "stage_turn1_seed_skill",
    ]

    registry = engine._session_worker_registry(session_key)
    assert len(registry) == 1
    worker = next(iter(registry.values()))
    assert "chain_base" in worker.skills
    assert "stage_turn1_seed_skill" in worker.skills
    assert "stage_turn2_chain_skill" in worker.skills
    assert (worker.workspace / "skills" / "stage_turn1_seed_skill" / "SKILL.md").exists()
    assert (worker.workspace / "skills" / "stage_turn2_chain_skill" / "SKILL.md").exists()


def test_local_pi_execution_unit_includes_web_tools(tmp_path: Path):
    unit = LocalPiExecutionUnit(
        provider=object(),
        model="glm-5",
        system_prompt="worker",
        workspace=tmp_path / "worker",
        default_cwd=tmp_path,
        expected_outputs=[],
        delivery_contract={},
        max_turns=2,
        max_tokens=400,
        temperature=None,
        llm_timeout_sec=5,
        command_timeout_sec=5,
        worker_id="bot_01",
    )

    assert "web_search" in unit.tool_names()
    assert "web_fetch" in unit.tool_names()
    assert "session_status" in unit.tool_names()


def test_local_pi_execution_unit_treats_delivery_bundle_as_required(tmp_path: Path):
    output_path = tmp_path / "out.txt"
    output_path.write_text("ok\n", encoding="utf-8")
    bundle_root = tmp_path / "delivery"
    unit = LocalPiExecutionUnit(
        provider=object(),
        model="glm-5",
        system_prompt="worker",
        workspace=tmp_path / "worker",
        default_cwd=tmp_path,
        expected_outputs=[str(output_path)],
        delivery_contract={
            "bundle_root": str(bundle_root),
            "required_paths": [
                str(bundle_root / "README.md"),
                str(bundle_root / "SKILL.md"),
                str(bundle_root / "scripts"),
            ],
        },
        max_turns=2,
        max_tokens=400,
        temperature=None,
        llm_timeout_sec=5,
        command_timeout_sec=5,
        worker_id="bot_01",
    )

    assert unit._outputs_ready([str(output_path)]) is True
    assert unit._bundle_ready() is False

    (bundle_root / "scripts").mkdir(parents=True)
    (bundle_root / "README.md").write_text("usage\n", encoding="utf-8")
    (bundle_root / "SKILL.md").write_text("skill\n", encoding="utf-8")

    assert unit._outputs_ready([str(output_path)]) is True
    assert unit._bundle_ready() is True


def test_local_pi_assess_completion_reports_bundle_missing_after_outputs_exist(tmp_path: Path):
    output_path = tmp_path / "report.json"
    output_path.write_text("{}", encoding="utf-8")
    bundle_root = tmp_path / "delivery"
    unit = LocalPiExecutionUnit(
        provider=object(),
        model="glm-5",
        system_prompt="worker",
        workspace=tmp_path / "worker",
        default_cwd=tmp_path,
        expected_outputs=[str(output_path)],
        delivery_contract={
            "bundle_root": str(bundle_root),
            "required_paths": [
                str(bundle_root / "README.md"),
                str(bundle_root / "SKILL.md"),
                str(bundle_root / "scripts"),
            ],
        },
        max_turns=2,
        max_tokens=400,
        temperature=None,
        llm_timeout_sec=5,
        command_timeout_sec=5,
        worker_id="bot_01",
    )

    success, summary, error, validation_status = unit._assess_completion(
        final_text="The report file is written.",
        known_artifacts=[str(output_path)],
        is_validation_stage=False,
    )

    assert success is False
    assert "delivery_bundle_missing" in error
    assert validation_status == "passed"


def test_local_pi_system_prompt_uses_stable_baseline_sections():
    prompt = build_local_pi_system_prompt(
        workspace_dir=Path("/tmp/worker"),
        tool_names=["read", "write", "exec", "web_search", "web_fetch", "session_status"],
        tool_summaries={},
        skills_prompt="<available_skills>\n  <skill>\n    <name>demo</name>\n    <description>demo skill</description>\n    <location>/tmp/demo/SKILL.md</location>\n  </skill>\n</available_skills>",
        runtime_info={"agent_id": "bot_01", "model": "glm-5", "default_model": "glm-5", "shell": "bash", "thinking": "off"},
        worker_protocol_text="# Protocol\n- keep checks short\n- stop after focused validation",
        worker_skill_context="[Skill:demo]\nvery long repeated context should not be eagerly expanded",
    )

    assert "## Tooling" in prompt
    assert "web_search" in prompt
    assert "web_fetch" in prompt
    assert "## OpenCrowd Worker Protocol" in prompt
    assert "## Loaded Worker Skill Context" in prompt
    assert "delivery bundle" in prompt.lower()


def test_execution_unit_infers_app_expected_outputs():
    outputs = infer_execution_expected_outputs("Write the final graph to /app/dialogue.json.")
    assert outputs == ["/app/dialogue.json"]


def test_execution_unit_ignores_input_paths_when_inferring_expected_outputs():
    outputs = infer_execution_expected_outputs(
        "You will be given /app/script.txt and should output /app/dialogue.json and /app/dialogue.dot."
    )
    assert outputs == ["/app/dialogue.json", "/app/dialogue.dot"]


def test_execution_unit_treats_artifact_targets_as_required_outputs(tmp_path: Path):
    unit = SingleRunExecutionUnit(
        worker_id="bot_test",
        provider=FakeExecutionProvider(
            {
                "analysis": "finish",
                "action_type": "finish",
                "command": "",
                "result": "completed",
                "artifacts": [],
            }
        ),
        model="dummy/model",
        system_prompt="worker",
        max_tokens=200,
        temperature=0.0,
        llm_timeout_sec=5,
        log_fn=lambda text: None,
        root_cwd=tmp_path,
    )

    result = asyncio.run(
        unit.run(
            objective="Create a report artifact.",
            stage={
                "stage_id": "write_report",
                "title": "Write Report",
                "description": "Produce the final report artifact.",
                "success_criteria": ["report exists"],
                "artifact_targets": [str(tmp_path / "report.json")],
            },
            session_context={},
            dependency_handoffs=[],
            broadcasts=[],
            worker_max_turns=1,
            command_timeout_sec=5,
            task_stats={
                "worker_llm_timeouts": 0,
                "worker_reasoning_json_fallbacks": 0,
                "worker_parse_failures": 0,
                "worker_repair_attempts": 0,
                "worker_repair_success": 0,
                "worker_command_extract_fallbacks": 0,
                "worker_raw_text_fallbacks": 0,
            },
        )
    )

    assert result.success is False
    assert "expected_outputs_missing" in result.error


def test_execution_unit_payload_compacts_session_and_upstream_context(tmp_path: Path):
    unit = SingleRunExecutionUnit(
        worker_id="bot_01",
        provider=FakeExecutionProvider({"action_type": "finish", "result": "done", "artifacts": []}),
        model="glm-5",
        system_prompt="worker",
        max_tokens=400,
        temperature=None,
        llm_timeout_sec=5,
        log_fn=lambda *_args, **_kwargs: None,
    )

    payload = unit._build_user_payload(
        objective="A" * 600,
        stage={
            "stage_id": "produce_report",
            "title": "Produce report",
            "description": "Write /tmp/deep/path/output/report.json",
            "required_skills": ["alpha", "beta", "gamma", "delta"],
            "depends_on": ["prep", "clean"],
            "success_criteria": ["validate report contents", "write artifact"],
            "artifact_targets": ["/tmp/deep/path/output/report.json"],
        },
        session_context={
            "session_key": "session:test",
            "snapshot": {
                "current_focus": "B" * 240,
                "active_facts": ["fact one", "fact two", "fact three", "fact four"],
                "open_loops": ["loop one", "loop two", "loop three", "loop four"],
                "recent_task_briefs": [
                    {
                        "task_id": "task_prev",
                        "summary": "summary " * 40,
                        "artifacts": ["/tmp/deep/path/output/report.json"],
                    }
                ],
                "worker_briefs": [
                    {
                        "worker_id": "bot_prev",
                        "skills": ["alpha"],
                        "recent_defects": ["defect " * 20],
                    }
                ],
            },
            "recent_turns": [
                {"role": "user", "content": "C" * 300},
                {"role": "assistant", "content": "D" * 300},
                {"role": "user", "content": "E" * 300},
            ],
        },
        dependency_handoffs=[
            {
                "stage_id": "prep",
                "success": True,
                "summary": "prepared data",
                "artifacts": ["/tmp/deep/path/data/source.csv"],
                "bundle_exports": [{"skill_name": "prep_bundle"}],
                "handoff": {"validation": "passed"},
            }
        ],
        broadcasts=[
            {
                "task_id": "task_other",
                "stage_id": "broadcast_stage",
                "summary": "broadcast summary",
                "artifacts": ["/tmp/deep/path/output/other.json"],
            }
        ],
        expected_outputs=["/tmp/deep/path/output/report.json"],
        requires_artifact=True,
        state=RollingExecutionState(),
        turn=1,
        max_turns=4,
        delivery_contract={},
    )

    assert payload["stage"]["artifact_targets"] == ["/tmp/deep/path/output/report.json"]
    assert payload["session_context"]["snapshot"]["recent_task_briefs"][0]["artifacts"] == ["report.json"]
    assert payload["upstream_context"]["dependency_handoffs"][0]["artifacts"] == ["source.csv"]
    assert payload["upstream_context"]["dependency_handoffs"][0]["bundle_skills"] == ["prep_bundle"]
    assert len(payload["session_context"]["recent_turns"]) == 2


def test_resolve_stage_expected_outputs_anchors_relative_targets_to_stage_workspace():
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Generate /app/dialogue.json and /app/dialogue.dot, and implement parse_script in solution.py.",
        required_skills=["dialogue_graph"],
        depends_on=["prepare_inputs"],
        success_criteria=["solution.py contains parse_script", "/app/dialogue.json is created"],
        skill_query="implement dialogue parser",
        artifact_targets=["/app/dialogue.json", "/app/dialogue.dot", "solution.py"],
    )

    assert resolve_stage_expected_outputs(stage) == [
        "/app/dialogue.json",
        "/app/dialogue.dot",
        "/app/solution.py",
    ]


def test_resolve_stage_expected_outputs_drops_ambiguous_artifact_noise():
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Write /app/dialogue. and implement parse_script in solution.py, while preserving /app/dialogue.json and /app/dialogue.dot.",
        required_skills=["dialogue_graph"],
        depends_on=["prepare_inputs"],
        success_criteria=["/app/dialogue is generated", "solution.py contains parse_script"],
        skill_query="implement dialogue parser",
        artifact_targets=["/app/dialogue.json", "/app/dialogue.dot", "solution.py"],
    )

    assert resolve_stage_expected_outputs(stage) == [
        "/app/dialogue.json",
        "/app/dialogue.dot",
        "/app/solution.py",
    ]


def test_resolve_stage_expected_outputs_keeps_prepare_stage_read_only():
    stage = PlanStage(
        stage_id="prepare_inputs",
        title="Prepare Inputs",
        description="Read /root/DATA and /root/question.txt to understand constraints and confirm the final output format for /root/answer.json.",
        required_skills=["enterprise_artifact_search"],
        depends_on=[],
        success_criteria=[
            "Catalog the source data",
            "Confirm the output format requirements for /root/answer.json",
        ],
        skill_query="prepare enterprise search inputs",
        artifact_targets=[],
    )

    assert resolve_stage_expected_outputs(stage) == []


def test_resolve_stage_expected_outputs_uses_workspace_for_relative_outputs(tmp_path: Path):
    workspace = tmp_path / "task_workspace"
    stage = PlanStage(
        stage_id="produce_artifact",
        title="Produce Artifact",
        description="Generate report.json and summary.md in the workspace.",
        required_skills=["reporting"],
        depends_on=["prepare_inputs"],
        success_criteria=["report.json is created", "summary.md is created"],
        skill_query="write report artifacts",
        artifact_targets=["report.json", "summary.md"],
    )

    assert resolve_stage_expected_outputs(stage, workspace=workspace) == [
        str((workspace / "report.json").resolve()),
        str((workspace / "summary.md").resolve()),
    ]


def test_execution_unit_supports_file_edit_primitives(tmp_path: Path):
    target = tmp_path / "solution.py"
    unit = SingleRunExecutionUnit(
        worker_id="bot_test",
        provider=FakeSequenceExecutionProvider(
            [
                {
                    "analysis": "write",
                    "action_type": "write_file",
                    "path": str(target),
                    "content": "print('hello')\n",
                    "command": "",
                    "result": "wrote base file",
                    "artifacts": [str(target)],
                },
                {
                    "analysis": "write",
                    "action_type": "append_file",
                    "path": str(target),
                    "content": "print('tail')\n",
                    "command": "",
                    "result": "appended tail",
                    "artifacts": [str(target)],
                },
                {
                    "analysis": "write",
                    "action_type": "replace_in_file",
                    "path": str(target),
                    "old_text": "hello",
                    "new_text": "planet",
                    "command": "",
                    "result": "replaced greeting",
                    "artifacts": [str(target)],
                },
                {
                    "analysis": "validate",
                    "action_type": "shell",
                    "command": f"grep -q 'planet' {target}",
                    "result": "validated final file",
                    "artifacts": [str(target)],
                },
                {
                    "analysis": "finish",
                    "action_type": "finish",
                    "command": "",
                    "result": "completed",
                    "artifacts": [str(target)],
                },
            ]
        ),
        model="dummy/model",
        system_prompt="worker",
        max_tokens=200,
        temperature=0.0,
        llm_timeout_sec=5,
        log_fn=lambda text: None,
        root_cwd=tmp_path,
    )

    result = asyncio.run(
        unit.run(
            objective="Create a source file artifact.",
            stage={
                "stage_id": "write_source",
                "title": "Write Source",
                "description": "Produce the final source file artifact.",
                "success_criteria": ["source file exists", "source file is validated"],
                "artifact_targets": [str(target)],
            },
            session_context={},
            dependency_handoffs=[],
            broadcasts=[],
            worker_max_turns=5,
            command_timeout_sec=5,
            task_stats={
                "worker_llm_timeouts": 0,
                "worker_reasoning_json_fallbacks": 0,
                "worker_parse_failures": 0,
                "worker_repair_attempts": 0,
                "worker_repair_success": 0,
                "worker_command_extract_fallbacks": 0,
                "worker_raw_text_fallbacks": 0,
            },
        )
    )

    assert result.success is True
    assert target.read_text(encoding="utf-8") == "print('planet')\nprint('tail')\n"
    assert any(command.startswith("write_file ") for command in result.commands)
    assert any(command.startswith("append_file ") for command in result.commands)
    assert any(command.startswith("replace_in_file ") for command in result.commands)


def test_propose_task_skills_uses_task_required_skills_only_when_present(tmp_path: Path):
    skill_root = tmp_path / "skills"
    prompt_dir = tmp_path / "prompts"
    skill_root.mkdir(parents=True)
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "task_skill_proposal_system.md").write_text("prompt", encoding="utf-8")

    class FailIfCalledProvider:
        async def chat(self, **kwargs):
            raise AssertionError("provider should not be called when task required skills are enforced")

    engine = OrchestratorEngine(
        provider=FailIfCalledProvider(),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        task_required_skills_only_when_present=True,
    )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        engine,
        "_discover_task_runtime_hints",
        lambda: {
            "task_id": "offer-letter-generator",
            "difficulty": "easy",
            "category": "document-generation",
            "tags": ["docx"],
            "required_skills": ["docx"],
            "distractor_skills": [],
        },
    )
    monkeypatch.setattr(engine.skill_catalog, "list_names_by_scope", lambda scope: ["docx"] if scope == "task" else [])
    monkeypatch.setattr(
        engine.skill_catalog,
        "task2vec_match",
        lambda *args, **kwargs: ([], {"task2vec_strategy": "mock", "vector_available": False}),
    )
    monkeypatch.setattr(engine.skill_catalog, "find_skills_inbase", lambda *args, **kwargs: [])

    proposal = asyncio.run(
        engine._propose_task_skills(
            "cli:test",
            "Fill the offer letter template.",
            {"task_skill_timeouts": 0, "task_skill_parse_failures": 0, "task_skill_repair_attempts": 0, "task_skill_repair_success": 0},
            task_archetype="pipeline_workflow",
        )
    )

    monkeypatch.undo()

    assert proposal.allowed_skills == ["docx"]
    assert proposal.source == "task_runtime_required_skills"
    assert proposal.skill_groups[0].skills == ["docx"]


def test_resolve_stage_skills_skips_dynamic_match_when_task_required_skills_are_enforced(tmp_path: Path):
    skill_root = tmp_path / "skills"
    prompt_dir = tmp_path / "prompts"
    skill_root.mkdir(parents=True)
    prompt_dir.mkdir(parents=True)

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
        task_required_skills_only_when_present=True,
    )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        engine.skill_catalog,
        "match_skills",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dynamic skill matching should be skipped")),
    )

    stage = PlanStage(
        stage_id="fill_doc",
        title="Fill offer letter",
        description="Use the task-provided template skill.",
        required_skills=[],
        success_criteria=["document generated"],
        artifact_targets=["/root/offer_letter_filled.docx"],
        skill_query="fill offer letter docx template",
    )
    proposal = TaskSkillProposal(
        allowed_skills=["docx"],
        skill_groups=[SkillGroupProposal(group_id="group_1", title="docx", skills=["docx"], rationale="task skill")],
        stage_skill_cap=1,
        rationale="task runtime required skills",
        source="task_runtime_required_skills",
    )

    resolved = engine._resolve_stage_skills(
        objective="Write the filled offer letter to disk.",
        stage=stage,
        task_skill_proposal=proposal,
    )

    monkeypatch.undo()

    assert resolved == ["docx"]


def test_build_task_contract_strips_trailing_path_punctuation():
    contract = build_task_contract(
        "The data file is located at /root/DATA. The retrieval question is located at /root/question.txt."
    )

    assert "/root/DATA" in contract["input_candidates"]
    assert "/root/DATA." not in contract["input_candidates"]


def test_build_task_contract_ignores_email_domains_and_hyphen_suffix_file_fragments():
    contract = build_task_contract(
        "Fill /root/sc100-blank.pdf and contact he1998@gmail.com if needed."
    )

    assert "/root/sc100-blank.pdf" in contract["referenced_paths"]
    assert "blank.pdf" not in contract["referenced_paths"]
    assert "gmail.com" not in contract["referenced_paths"]


def test_orchestrator_only_simple_preview_bypasses_router_module(tmp_path: Path):
    skill_root = tmp_path / "skills"
    prompt_dir = tmp_path / "prompts"
    skill_root.mkdir(parents=True)
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    engine = OrchestratorEngine(
        provider=FakePlannerProvider({"objective": "", "planner_notes": "", "stages": []}),
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    async def fake_propose(*args, **kwargs):
        return TaskSkillProposal(
            allowed_skills=["docx"],
            skill_groups=[SkillGroupProposal(group_id="group_1", title="docx", skills=["docx"], rationale="task skill")],
            stage_skill_cap=1,
            rationale="test",
            source="test",
        )

    engine._propose_task_skills = fake_propose  # type: ignore[method-assign]

    preview = asyncio.run(
        engine.plan_task_preview(
            "cli:test",
            "Summarize the planner-worker difference in one sentence.",
        )
    )

    assert preview.routing_decision["source"] in {"code", "heuristic"}
    assert preview.routing_decision["task_type"] == "simple_task"
    assert [stage.stage_id for stage in preview.plan.stages] == ["prepare_inputs", "execute_task", "validate_outputs"]


def test_orchestrator_only_pipeline_preview_uses_planner_without_router_module(tmp_path: Path):
    skill_root = tmp_path / "skills"
    prompt_dir = tmp_path / "prompts"
    skill_root.mkdir(parents=True)
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "planner_system.md").write_text("planner", encoding="utf-8")

    class CountingPlannerProvider:
        def __init__(self):
            self.calls: list[dict[str, Any]] = []

        async def chat(self, **kwargs):
            self.calls.append(kwargs)
            return FakePlannerResponse(
                json.dumps(
                    {
                        "objective": "build the merged report",
                        "planner_notes": "pipeline plan",
                        "stages": [
                            {
                                "stage_id": "prepare_inputs",
                                "title": "Prepare Inputs",
                                "description": "Inspect both csv files.",
                                "required_skills": [],
                                "depends_on": [],
                                "success_criteria": ["inputs confirmed"],
                                "skill_query": "inspect csv inputs",
                                "artifact_targets": [],
                            },
                            {
                                "stage_id": "produce_artifact",
                                "title": "Produce Report",
                                "description": "Merge the two csv files and write the final report.",
                                "required_skills": [],
                                "depends_on": ["prepare_inputs"],
                                "success_criteria": ["report created"],
                                "skill_query": "merge csv files write json report",
                                "artifact_targets": ["/root/report.json"],
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
            )

    provider = CountingPlannerProvider()
    engine = OrchestratorEngine(
        provider=provider,
        model="glm-5",
        runtime_dir=tmp_path / "runtime",
        skillbase_dir=skill_root,
        prompt_dir=prompt_dir,
    )

    async def fake_propose(*args, **kwargs):
        return TaskSkillProposal(
            allowed_skills=["xlsx"],
            skill_groups=[SkillGroupProposal(group_id="group_1", title="xlsx", skills=["xlsx"], rationale="task skill")],
            stage_skill_cap=1,
            rationale="test",
            source="test",
        )

    engine._propose_task_skills = fake_propose  # type: ignore[method-assign]

    preview = asyncio.run(
        engine.plan_task_preview(
            "cli:test",
            "Read /root/a.csv and /root/b.csv, generate /root/report.json, and validate the merged output.",
        )
    )

    assert preview.routing_decision["source"] in {"code", "heuristic"}
    assert preview.routing_decision["task_type"] == "pipeline_workflow"
    assert provider.calls
    assert len(provider.calls) == 1
    assert preview.plan.stages[0].stage_id == "prepare_inputs"
    assert any(stage.stage_id == "produce_artifact" for stage in preview.plan.stages)
