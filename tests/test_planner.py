from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from drugtrace.config import Settings
from drugtrace.hermes import HermesInvocation, HermesRunner
from drugtrace.planner import HermesPlanner, ResearchPlan

VALID_PLAN = {
    "resolved_entity": {
        "name": "KRAS",
        "type": "target",
        "canonical_id": "ENSG00000133703",
    },
    "subtasks": [
        {
            "task_id": "associations",
            "objective": "Collect target-disease associations",
            "tool_id": "get_target_disease_associations",
            "arguments": {"target_id": "ENSG00000133703", "limit": 5},
            "depends_on": [],
        },
        {
            "task_id": "literature",
            "objective": "Collect PubMed literature",
            "tool_id": "search_pubmed",
            "arguments": {"query": "KRAS", "limit": 5},
            "depends_on": ["associations"],
        },
    ],
}


class SequencedRunner:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.prompts: list[str] = []

    async def run(self, profile: str, prompt: str, model: str | None = None) -> HermesInvocation:
        self.prompts.append(prompt)
        output = self.outputs.pop(0)
        return HermesInvocation(
            profile=profile,
            model=model,
            prompt=prompt,
            stdout=output,
            stderr="",
            exit_code=0,
            duration_ms=1,
            input_tokens=10,
            output_tokens=10,
            total_tokens=20,
            token_usage_estimated=False,
        )


async def test_planner_repairs_invalid_json_once() -> None:
    runner = SequencedRunner(["not json", json.dumps(VALID_PLAN)])
    planner = HermesPlanner(runner, "drugtrace-planner", max_repairs=1)
    generated = await planner.generate(
        query="KRAS",
        query_type="target",
        research_focus=["disease_association", "literature"],
        candidates=[VALID_PLAN["resolved_entity"]],
        remaining_tool_budget=5,
    )
    assert generated.repair_count == 1
    assert len(generated.invocations) == 2
    assert "failed validation" in runner.prompts[1]


def test_plan_rejects_unverified_target_id_and_cycles() -> None:
    invalid = json.loads(json.dumps(VALID_PLAN))
    invalid["subtasks"][0]["arguments"]["target_id"] = "ENSG_FAKE"
    invalid["subtasks"][0]["depends_on"] = ["literature"]
    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(invalid)


def test_disease_plan_accepts_verified_entity_and_search_tools() -> None:
    plan = ResearchPlan.model_validate(
        {
            "resolved_entity": {
                "name": "lung cancer",
                "type": "disease",
                "canonical_id": "EFO_0001071",
            },
            "subtasks": [
                {
                    "task_id": "trials",
                    "objective": "Collect disease trials",
                    "tool_id": "search_clinical_trials",
                    "arguments": {"query": "lung cancer", "page_size": 5},
                    "depends_on": [],
                },
                {
                    "task_id": "literature",
                    "objective": "Collect disease literature",
                    "tool_id": "search_pubmed",
                    "arguments": {"query": "lung cancer", "limit": 5},
                    "depends_on": [],
                },
            ],
        }
    )
    assert plan.resolved_entity.type == "disease"


def test_hermes_runner_builds_wsl_native_and_docker_commands() -> None:
    wsl = HermesRunner(Settings(hermes_use_wsl=True, hermes_wsl_distro="Ubuntu-24.04"))
    assert wsl.command("drugtrace-planner", "{}", "model-x") == [
        "wsl.exe",
        "--distribution",
        "Ubuntu-24.04",
        "--exec",
        "hermes",
        "--profile",
        "drugtrace-planner",
        "-z",
        "{}",
        "-t",
        "memory",
        "--model",
        "model-x",
    ]
    native = HermesRunner(Settings(hermes_use_wsl=False, hermes_cli="/usr/bin/hermes"))
    assert native.command("drugtrace-reviewer", "review", None)[0] == "/usr/bin/hermes"
    docker = HermesRunner(Settings(hermes_docker_container="hermes-agent"))
    assert docker.command("drugtrace-planner", "plan", None) == [
        "docker",
        "exec",
        "-e",
        "HERMES_HOME=/home/oa/.hermes/profiles/drugtrace-planner",
        "hermes-agent",
        "hermes",
        "-z",
        "plan",
        "-t",
        "memory",
    ]
