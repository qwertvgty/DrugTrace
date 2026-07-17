from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from drugtrace.gateway_tools import TOOL_IDS, TOOL_REGISTRY
from drugtrace.hermes import AgentRunner, HermesInvocation


class ResolvedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=300)
    type: Literal["target", "disease"]
    canonical_id: str = Field(min_length=1, max_length=100)


class ResearchSubtask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
    objective: str = Field(min_length=1, max_length=500)
    tool_id: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list, max_length=20)


class ResearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resolved_entity: ResolvedEntity
    subtasks: list[ResearchSubtask] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_graph_and_tools(self) -> ResearchPlan:
        task_ids = [task.task_id for task in self.subtasks]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("subtask task_id values must be unique")
        known = set(task_ids)
        graph: dict[str, list[str]] = {}
        for task in self.subtasks:
            if task.tool_id not in TOOL_IDS:
                raise ValueError(f"tool is not allowlisted: {task.tool_id}")
            unknown = set(task.depends_on) - known
            if unknown:
                raise ValueError(f"{task.task_id} has unknown dependencies: {sorted(unknown)}")
            if task.task_id in task.depends_on:
                raise ValueError(f"{task.task_id} cannot depend on itself")
            spec = TOOL_REGISTRY[task.tool_id]
            task.arguments = spec.arguments_model.model_validate(task.arguments).model_dump(
                mode="json", exclude_none=True
            )
            if (
                task.tool_id
                in {
                    "get_target_disease_associations",
                    "get_known_drugs",
                }
                and task.arguments["target_id"] != self.resolved_entity.canonical_id
            ):
                raise ValueError(f"{task.task_id} uses an unverified target identifier")
            graph[task.task_id] = task.depends_on

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> None:
            if task_id in visiting:
                raise ValueError("subtask dependency graph contains a cycle")
            if task_id in visited:
                return
            visiting.add(task_id)
            for dependency in graph[task_id]:
                visit(dependency)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in task_ids:
            visit(task_id)
        return self


@dataclass(frozen=True)
class PlanGeneration:
    plan: ResearchPlan
    invocations: list[HermesInvocation]
    repair_count: int


class Planner(Protocol):
    async def generate(
        self,
        *,
        query: str,
        query_type: str,
        research_focus: list[str],
        candidates: list[dict[str, Any]],
        remaining_tool_budget: int,
    ) -> PlanGeneration: ...


class PlannerOutputError(ValueError):
    pass


def extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if fenced:
        stripped = fenced.group(1)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise PlannerOutputError(f"Planner returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise PlannerOutputError("Planner output must be a JSON object")
    return value


class HermesPlanner:
    def __init__(
        self,
        runner: AgentRunner,
        profile: str,
        model: str | None = None,
        max_repairs: int = 1,
    ) -> None:
        self.runner = runner
        self.profile = profile
        self.model = model
        self.max_repairs = max_repairs

    async def generate(
        self,
        *,
        query: str,
        query_type: str,
        research_focus: list[str],
        candidates: list[dict[str, Any]],
        remaining_tool_budget: int,
    ) -> PlanGeneration:
        prompt = self._prompt(query, query_type, research_focus, candidates, remaining_tool_budget)
        invocations: list[HermesInvocation] = []
        last_error = ""
        previous = ""
        for attempt in range(self.max_repairs + 1):
            current_prompt = prompt
            if attempt:
                current_prompt += (
                    "\n\nYour previous output failed validation. Return a corrected JSON "
                    "object only."
                    f"\nValidation error: {last_error}\nPrevious output:\n{previous}"
                )
            invocation = await self.runner.run(self.profile, current_prompt, self.model)
            invocations.append(invocation)
            previous = invocation.stdout
            try:
                plan = ResearchPlan.model_validate(extract_json(invocation.stdout))
                if len(plan.subtasks) > remaining_tool_budget:
                    raise PlannerOutputError(
                        f"plan needs {len(plan.subtasks)} calls but budget is "
                        f"{remaining_tool_budget}"
                    )
                return PlanGeneration(plan=plan, invocations=invocations, repair_count=attempt)
            except (ValueError, PlannerOutputError) as exc:
                last_error = str(exc)
        raise PlannerOutputError(f"Planner schema repair failed: {last_error}")

    @staticmethod
    def _prompt(
        query: str,
        query_type: str,
        research_focus: list[str],
        candidates: list[dict[str, Any]],
        remaining_tool_budget: int,
    ) -> str:
        tools = {
            tool_id: spec.arguments_model.model_json_schema()
            for tool_id, spec in TOOL_REGISTRY.items()
            if tool_id != "resolve_biomedical_entity"
        }
        return (
            "You are the DrugTrace Planner. Decompose a biomedical research query into a bounded "
            "DAG of calls to the provided allowlisted tools. Do not write medical conclusions. "
            "Use only canonical identifiers present in resolved_candidates; never invent URLs, "
            "PMIDs, NCT IDs, ChEMBL IDs, or database identifiers. Return JSON only, matching the "
            "ResearchPlan schema exactly. Independent tasks should have empty depends_on lists.\n\n"
            f"query={json.dumps(query, ensure_ascii=False)}\n"
            f"query_type={json.dumps(query_type)}\n"
            f"research_focus={json.dumps(research_focus)}\n"
            f"resolved_candidates={json.dumps(candidates, ensure_ascii=False)}\n"
            f"remaining_tool_budget={remaining_tool_budget}\n"
            f"available_tools={json.dumps(tools, ensure_ascii=False)}\n"
            "research_plan_schema="
            f"{json.dumps(ResearchPlan.model_json_schema(), ensure_ascii=False)}"
        )
