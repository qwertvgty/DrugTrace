from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select

from drugtrace.config import Settings
from drugtrace.db import Database
from drugtrace.hermes import HermesInvocation
from drugtrace.models import LlmCall, RunStatus, Task, TaskStatus
from drugtrace.planner import HermesPlanner
from drugtrace.repository import WorkflowRepository
from drugtrace.reviewer import AdditionalSearchRequest, ReviewerOutput, ReviewGeneration
from drugtrace.schemas import RunCreate
from drugtrace.tool_gateway import EmptyToolGateway
from drugtrace.worker import Worker
from tests.conftest import ApiHarness


def _plan_json() -> str:
    return json.dumps(
        {
            "resolved_entity": {
                "name": "KRAS",
                "type": "target",
                "canonical_id": "ENSG00000133703",
            },
            "subtasks": [
                {
                    "task_id": "association",
                    "objective": "disease associations",
                    "tool_id": "get_target_disease_associations",
                    "arguments": {"target_id": "ENSG00000133703", "limit": 3},
                    "depends_on": [],
                },
                {
                    "task_id": "drugs",
                    "objective": "known drugs",
                    "tool_id": "get_known_drugs",
                    "arguments": {"target_id": "ENSG00000133703", "limit": 3},
                    "depends_on": [],
                },
                {
                    "task_id": "trials",
                    "objective": "clinical trials",
                    "tool_id": "search_clinical_trials",
                    "arguments": {"query": "KRAS", "page_size": 3},
                    "depends_on": [],
                },
                {
                    "task_id": "pubmed",
                    "objective": "PubMed literature",
                    "tool_id": "search_pubmed",
                    "arguments": {"query": "KRAS", "limit": 3},
                    "depends_on": [],
                },
                {
                    "task_id": "europe",
                    "objective": "Europe PMC literature",
                    "tool_id": "search_europe_pmc",
                    "arguments": {"query": "KRAS", "limit": 3},
                    "depends_on": [],
                },
                {
                    "task_id": "chembl",
                    "objective": "ChEMBL compounds",
                    "tool_id": "search_chembl",
                    "arguments": {"query": "KRAS", "limit": 3},
                    "depends_on": ["drugs"],
                },
            ],
        }
    )


class StubAgentRunner:
    async def run(self, profile: str, prompt: str, model: str | None = None) -> HermesInvocation:
        output = _plan_json()
        return HermesInvocation(
            profile=profile,
            model=model,
            prompt=prompt,
            stdout=output,
            stderr="",
            exit_code=0,
            duration_ms=5,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            token_usage_estimated=False,
        )


class StubReviewer:
    async def review(
        self,
        *,
        report: dict[str, Any],
        evidence: list[dict[str, Any]],
        allow_additional_search: bool,
    ) -> ReviewGeneration:
        return ReviewGeneration(
            output=ReviewerOutput(
                decision="PASS",
                claim_reviews=[],
                conflicts=[],
                additional_search_requests=[],
                summary="All persisted claims are supported.",
            ),
            invocations=[],
            repair_count=0,
        )


class SupplementalReviewer:
    def __init__(self) -> None:
        self.calls = 0

    async def review(
        self,
        *,
        report: dict[str, Any],
        evidence: list[dict[str, Any]],
        allow_additional_search: bool,
    ) -> ReviewGeneration:
        self.calls += 1
        requests = (
            [
                AdditionalSearchRequest(
                    objective="Find evidence about KRAS resistance",
                    tool_id="search_pubmed",
                    arguments={"query": "KRAS resistance", "limit": 3},
                )
            ]
            if self.calls == 1
            else []
        )
        return ReviewGeneration(
            output=ReviewerOutput(
                decision="REVIEW" if requests else "PASS",
                claim_reviews=[],
                conflicts=[],
                additional_search_requests=requests,
                summary="Supplemental review pass.",
            ),
            invocations=[],
            repair_count=0,
        )


class TrackingGateway:
    def __init__(self, failing_tools: set[str] | None = None) -> None:
        self.tool_ids: list[str] = []
        self.active = 0
        self.max_active = 0
        self.failing_tools = failing_tools or set()

    async def invoke(self, run_id: str, tool_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.tool_ids.append(tool_id)
        if tool_id == "resolve_biomedical_entity":
            return {
                "tool_call_id": "resolve-1",
                "tool_id": tool_id,
                "data": [
                    {
                        "source_record_id": "ENSG00000133703",
                        "object": "KRAS",
                    }
                ],
            }
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.01)
            if tool_id in self.failing_tools:
                raise RuntimeError(f"simulated {tool_id} outage")
        finally:
            self.active -= 1
        return {
            "tool_call_id": f"{tool_id}-1",
            "tool_id": tool_id,
            "data": [{"source_record_id": f"{tool_id}-record"}],
        }


async def test_api_to_worker_to_empty_report(api: ApiHarness) -> None:
    created = await api.client.post("/v1/runs", json={"query": "KRAS"})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    settings = Settings(database_url="sqlite+aiosqlite://", worker_id="test-worker")
    gateway = TrackingGateway()
    planner = HermesPlanner(StubAgentRunner(), "drugtrace-planner")
    worker = Worker(api.database, settings, gateway, planner, reviewer=StubReviewer())
    for _ in range(8):
        assert await worker.run_once()
    status = await api.client.get(f"/v1/runs/{run_id}")
    assert status.json()["status"] == "COMPLETED"
    report = await api.client.get(f"/v1/runs/{run_id}/report")
    assert report.status_code == 200
    assert report.json()["report_json"]["claims"] == []
    assert report.json()["html"].startswith("<!doctype html>")
    assert gateway.max_active >= 2, gateway.tool_ids
    assert gateway.max_active <= 4
    assert "search_europe_pmc" in gateway.tool_ids
    assert "search_chembl" in gateway.tool_ids

    async with api.database.sessions() as session:
        run = await WorkflowRepository(session).get_run(run_id)
        assert run is not None
        assert run.tool_calls_used == 7
        assert len(run.plan_json["subtasks"]) == 6
        tasks = await WorkflowRepository(session).list_research_tasks(run_id)
        assert all(task.status == TaskStatus.COMPLETED for task in tasks)
        llm_calls = list((await session.scalars(select(LlmCall))).all())
        assert llm_calls[0].payload["total_tokens"] == 150


async def test_single_source_failure_does_not_abort_independent_tasks(api: ApiHarness) -> None:
    created = await api.client.post("/v1/runs", json={"query": "KRAS"})
    run_id = created.json()["run_id"]
    settings = Settings(database_url="sqlite+aiosqlite://", worker_id="fault-worker")
    gateway = TrackingGateway({"search_europe_pmc"})
    planner = HermesPlanner(StubAgentRunner(), "drugtrace-planner")
    worker = Worker(api.database, settings, gateway, planner, reviewer=StubReviewer())

    for _ in range(8):
        assert await worker.run_once()

    status = await api.client.get(f"/v1/runs/{run_id}")
    assert status.json()["status"] == "WAITING_APPROVAL"
    async with api.database.sessions() as session:
        tasks = await WorkflowRepository(session).list_research_tasks(run_id)
    failed = [task for task in tasks if task.status == TaskStatus.FAILED]
    assert [task.tool_id for task in failed] == ["search_europe_pmc"]
    assert sum(task.status == TaskStatus.COMPLETED for task in tasks) == 5


async def test_reviewer_can_trigger_exactly_one_supplemental_search(api: ApiHarness) -> None:
    created = await api.client.post("/v1/runs", json={"query": "KRAS"})
    run_id = created.json()["run_id"]
    settings = Settings(database_url="sqlite+aiosqlite://", worker_id="review-worker")
    gateway = TrackingGateway()
    reviewer = SupplementalReviewer()
    planner = HermesPlanner(StubAgentRunner(), "drugtrace-planner")
    worker = Worker(api.database, settings, gateway, planner, reviewer=reviewer)

    for _ in range(8):
        assert await worker.run_once()

    status = await api.client.get(f"/v1/runs/{run_id}")
    assert status.json()["status"] == "COMPLETED"
    assert reviewer.calls == 2
    assert gateway.tool_ids.count("search_pubmed") == 2

    async with api.database.sessions() as session:
        repository = WorkflowRepository(session)
        run = await repository.get_run(run_id)
        tasks = await repository.list_research_tasks(run_id)
    assert run is not None
    assert run.supplemental_searches_used == 1
    assert run.tool_calls_used == 8
    supplemental = [task for task in tasks if task.is_supplemental]
    assert len(supplemental) == 1
    assert supplemental[0].status == TaskStatus.COMPLETED


async def test_expired_lease_is_reclaimed_and_resumes(database: Database) -> None:
    async with database.sessions() as session:
        repository = WorkflowRepository(session)
        run = await repository.create_run(RunCreate(query="EGFR"))
        first = await repository.claim_task("worker-that-died", lease_seconds=60)
        assert first is not None
        first.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await session.commit()

    settings = Settings(database_url="sqlite+aiosqlite://", worker_id="replacement-worker")
    replacement = Worker(database, settings, EmptyToolGateway())
    assert await replacement.run_once()

    async with database.sessions() as session:
        refreshed = await WorkflowRepository(session).get_run(run.id)
        assert refreshed is not None
        assert refreshed.status == RunStatus.PLANNING
        task = (await session.scalars(select(Task).where(Task.run_id == run.id))).one()
        assert task.status == TaskStatus.PENDING
        assert task.attempts == 2
        assert task.lease_owner is None


async def test_task_idempotency_key_is_stable(database: Database) -> None:
    async with database.sessions() as session:
        run = await WorkflowRepository(session).create_run(RunCreate(query="BRAF"))
        task = (await session.scalars(select(Task).where(Task.run_id == run.id))).one()
        assert task.idempotency_key == f"{run.id}:pipeline:{task.canonical_args_hash}"


async def test_tool_budget_and_single_supplemental_search_are_enforced(
    database: Database,
) -> None:
    async with database.sessions() as session:
        repository = WorkflowRepository(session)
        run = await repository.create_run(RunCreate(query="BRAF"), tool_call_budget=3)
        assert await repository.reserve_tool_calls(run.id, 1) == 2
        assert await repository.reserve_supplemental_search(run.id, 2) == 0
        with pytest.raises(ValueError, match="supplemental-search limit"):
            await repository.reserve_supplemental_search(run.id, 1)
