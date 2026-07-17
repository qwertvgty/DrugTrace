from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from drugtrace.config import Settings
from drugtrace.evaluation import ReplayEvaluator, load_dataset, write_report
from drugtrace.faults import FaultEvent, FaultInjectingBackend, FaultMode
from drugtrace.gateway_service import GatewayService, ReplayStore
from drugtrace.gateway_tools import TOOL_REGISTRY, ToolSpec
from drugtrace.hermes import HermesInvocation
from drugtrace.models import LlmCall
from drugtrace.planner import HermesPlanner
from drugtrace.worker import Worker
from tests.conftest import ApiHarness
from tests.test_gateway import REPLAY_DIR, TOOL_ARGUMENTS
from tests.test_workflow import StubReviewer, TrackingGateway, _plan_json

DATASET_PATH = Path(__file__).parents[1] / "evaluation" / "golden_dataset.json"


class ReplayFixtureBackend:
    async def execute(self, spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
        fixture = json.loads((REPLAY_DIR / f"{spec.tool_id}.json").read_text(encoding="utf-8"))
        return fixture["raw_response"]


class Day6PlannerRunner:
    async def run(self, profile: str, prompt: str, model: str | None = None) -> HermesInvocation:
        return HermesInvocation(
            profile=profile,
            model=model,
            prompt=prompt,
            stdout=_plan_json(),
            stderr="",
            exit_code=0,
            duration_ms=2,
            input_tokens=50,
            output_tokens=25,
            total_tokens=75,
            token_usage_estimated=False,
        )


def test_golden_dataset_has_eight_balanced_queries_and_all_claim_classes() -> None:
    dataset = load_dataset(DATASET_PATH)
    assert len(dataset.golden_queries) == 8
    assert sum(item.query_type == "disease" for item in dataset.golden_queries) == 4
    assert sum(item.query_type == "target" for item in dataset.golden_queries) == 4
    assert {item.kind for item in dataset.claim_cases} == {
        "supported",
        "unsourced",
        "conflict",
        "stale",
    }


def test_replay_evaluation_is_repeatable_and_passes_hard_gates(tmp_path: Path) -> None:
    first_json = tmp_path / "first.json"
    first_markdown = tmp_path / "first.md"
    second_json = tmp_path / "second.json"
    second_markdown = tmp_path / "second.md"
    first = write_report(DATASET_PATH, first_json, first_markdown)
    second = write_report(DATASET_PATH, second_json, second_markdown)
    assert first == second
    assert first_json.read_bytes() == second_json.read_bytes()
    assert first_markdown.read_bytes() == second_markdown.read_bytes()
    assert first["passed"] is True
    assert first["external_api_calls"] == 0
    metrics = first["metrics"]
    assert isinstance(metrics, dict)
    assert all(item["passed"] for item in metrics.values())
    assert "Samples" in ReplayEvaluator.markdown(first)


@pytest.mark.parametrize("mode", ["429", "500", "timeout", "invalid_json"])
async def test_fault_injection_recovers_with_bounded_retry(mode: FaultMode) -> None:
    tool_id = "search_pubmed"
    backend = FaultInjectingBackend(
        ReplayFixtureBackend(),
        [FaultEvent(tool_id=tool_id, mode=mode)],
    )

    async def no_sleep(_: float) -> None:
        return None

    service = GatewayService(
        backend,
        ReplayStore(REPLAY_DIR),
        max_retries=1,
        total_timeout_seconds=1,
        sleep=no_sleep,
    )
    spec = TOOL_REGISTRY[tool_id]
    arguments = spec.arguments_model.model_validate(TOOL_ARGUMENTS[tool_id]).model_dump(
        mode="json", exclude_none=True
    )
    raw, retries = await service._execute_with_retry(spec, arguments)
    assert raw["articles"][0]["pmid"] == "34096690"
    assert retries == 1
    assert backend.attempts[tool_id] == 2


async def test_all_planned_sources_failing_marks_run_failed(api: ApiHarness) -> None:
    created = await api.client.post("/v1/runs", json={"query": "KRAS"})
    run_id = created.json()["run_id"]
    failing_tools = {
        "get_target_disease_associations",
        "get_known_drugs",
        "search_clinical_trials",
        "search_pubmed",
        "search_europe_pmc",
        "search_chembl",
    }
    worker = Worker(
        api.database,
        Settings(database_url="sqlite+aiosqlite://", worker_id="all-fail-worker"),
        TrackingGateway(failing_tools),
        HermesPlanner(Day6PlannerRunner(), "drugtrace-planner"),
        reviewer=StubReviewer(),
    )
    assert await worker.run_once()
    assert await worker.run_once()
    assert await worker.run_once()
    status = await api.client.get(f"/v1/runs/{run_id}")
    assert status.json()["status"] == "FAILED"
    assert "all planned data-source calls failed" in status.json()["last_error"]
    async with api.database.sessions() as session:
        llm_call = (await session.scalars(select(LlmCall).where(LlmCall.run_id == run_id))).one()
    assert llm_call.payload["model"] == "unknown"
    assert llm_call.payload["estimated_cost_usd"] == 0.0
    assert llm_call.payload["total_tokens"] == 75
    assert llm_call.payload["duration_ms"] == 2


async def test_prometheus_endpoint_exposes_real_metric_families(api: ApiHarness) -> None:
    await api.client.post("/v1/runs", json={"query": "BRAF"})
    response = await api.client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "drugtrace_runs_total" in response.text
    assert "drugtrace_tool_calls_total" in response.text
    assert "drugtrace_llm_tokens_total" in response.text
