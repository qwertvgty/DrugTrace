from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from drugtrace.config import Settings
from drugtrace.gateway import create_app
from drugtrace.gateway_service import GatewayService, GatewayUpstreamError, ReplayStore
from drugtrace.gateway_tools import TOOL_REGISTRY, ToolSpec
from drugtrace.models import EvidenceItem, RawArtifact, Run, ToolCall

REPLAY_DIR = Path(__file__).parents[1] / "src" / "drugtrace" / "replay"

TOOL_ARGUMENTS: dict[str, dict[str, Any]] = {
    "resolve_biomedical_entity": {"query": "KRAS"},
    "get_target_disease_associations": {"target_id": "ENSG00000133703"},
    "get_known_drugs": {"target_id": "ENSG00000133703"},
    "search_clinical_trials": {"query": "KRAS G12C"},
    "search_pubmed": {"query": "KRAS G12C"},
    "fetch_pubmed_articles": {"pmids": ["34096690"]},
    "search_europe_pmc": {"query": "KRAS G12C"},
    "search_chembl": {"query": "sotorasib"},
}


class FixtureBackend:
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        fixture = json.loads((REPLAY_DIR / f"{spec.tool_id}.json").read_text(encoding="utf-8"))
        return fixture["raw_response"]


class FailingBackend:
    def __init__(self, status_code: int = 503) -> None:
        self.calls = 0
        self.status_code = status_code

    async def execute(self, spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        raise GatewayUpstreamError("temporary outage", self.status_code)


class FlakyBackend(FixtureBackend):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    async def execute(self, spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.calls <= self.failures:
            raise GatewayUpstreamError("temporary outage", 503)
        fixture = json.loads((REPLAY_DIR / f"{spec.tool_id}.json").read_text(encoding="utf-8"))
        return fixture["raw_response"]


async def _gateway_client(tmp_path: Path, backend: Any) -> tuple[Any, AsyncClient]:
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'gateway.db'}",
        auto_create_schema=True,
        gateway_replay_dir=REPLAY_DIR,
        gateway_max_retries=0,
    )
    app = create_app(settings, backend)
    context = app.router.lifespan_context(app)
    await context.__aenter__()
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    return (app, context), client


async def _create_run(app: Any, cache_mode: str = "live_only") -> str:
    async with app.state.database.sessions() as session:
        run = Run(query="KRAS G12C", query_type="target", cache_mode=cache_mode)
        session.add(run)
        await session.commit()
        return run.id


@pytest.mark.parametrize("tool_id", sorted(TOOL_REGISTRY))
async def test_each_allowlisted_tool_has_a_valid_replay_contract(tool_id: str) -> None:
    spec = TOOL_REGISTRY[tool_id]
    arguments = spec.arguments_model.model_validate(TOOL_ARGUMENTS[tool_id]).model_dump(
        mode="json", exclude_none=True
    )
    raw, _ = ReplayStore(REPLAY_DIR).load(tool_id, arguments)
    evidence = spec.normalizer(raw, arguments)
    assert evidence, f"{tool_id} fixture produced no EvidenceItem"
    for item in evidence:
        assert item.source_record_id
        assert item.source_url.startswith("https://")
        assert item.subject and item.predicate and item.object


async def test_gateway_rejects_non_allowlisted_tool(tmp_path: Path) -> None:
    (app, context), client = await _gateway_client(tmp_path, FixtureBackend())
    try:
        response = await client.post(
            "/internal/v1/tools/arbitrary_python:invoke",
            headers={"x-internal-token": "change-me"},
            json={"run_id": "run-1", "arguments": {}},
        )
        assert response.status_code == 404
    finally:
        await client.aclose()
        await context.__aexit__(None, None, None)


async def test_gateway_rejects_unknown_arguments_before_backend_call(tmp_path: Path) -> None:
    backend = FixtureBackend()
    (app, context), client = await _gateway_client(tmp_path, backend)
    try:
        run_id = await _create_run(app)
        response = await client.post(
            "/internal/v1/tools/search_pubmed:invoke",
            headers={"x-internal-token": "change-me"},
            json={"run_id": run_id, "arguments": {"query": "KRAS", "url": "file:///etc"}},
        )
        assert response.status_code == 422
        assert backend.calls == 0
    finally:
        await client.aclose()
        await context.__aexit__(None, None, None)


async def test_core_source_invocations_persist_raw_and_normalized_evidence(tmp_path: Path) -> None:
    backend = FixtureBackend()
    (app, context), client = await _gateway_client(tmp_path, backend)
    try:
        run_id = await _create_run(app)
        for tool_id in (
            "get_target_disease_associations",
            "search_clinical_trials",
            "search_pubmed",
        ):
            response = await client.post(
                f"/internal/v1/tools/{tool_id}:invoke",
                headers={"x-internal-token": "change-me"},
                json={"run_id": run_id, "arguments": TOOL_ARGUMENTS[tool_id]},
            )
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["tooluniverse_version"] == "1.3.1"
            assert len(payload["raw_sha256"]) == 64
            assert payload["data"]

        async with app.state.database.sessions() as session:
            calls = await session.scalar(select(func.count()).select_from(ToolCall))
            artifacts = await session.scalar(select(func.count()).select_from(RawArtifact))
            evidence = list((await session.scalars(select(EvidenceItem))).all())
        assert calls == artifacts == 3
        assert {item.source for item in evidence} == {
            "open_targets",
            "clinicaltrials_gov",
            "pubmed",
        }
        assert all(item.raw_sha256 and item.raw_artifact_id for item in evidence)
    finally:
        await client.aclose()
        await context.__aexit__(None, None, None)


async def test_live_preferred_falls_back_to_matching_replay(tmp_path: Path) -> None:
    backend = FailingBackend()
    (app, context), client = await _gateway_client(tmp_path, backend)
    try:
        run_id = await _create_run(app, "live_preferred")
        response = await client.post(
            "/internal/v1/tools/search_pubmed:invoke",
            headers={"x-internal-token": "change-me"},
            json={"run_id": run_id, "arguments": TOOL_ARGUMENTS["search_pubmed"]},
        )
        assert response.status_code == 200
        assert response.json()["replayed"] is True
        assert backend.calls == 1
    finally:
        await client.aclose()
        await context.__aexit__(None, None, None)


async def test_live_preferred_uses_fresh_cache_on_second_call(tmp_path: Path) -> None:
    backend = FixtureBackend()
    (app, context), client = await _gateway_client(tmp_path, backend)
    try:
        run_id = await _create_run(app, "live_preferred")
        responses = []
        for _ in range(2):
            responses.append(
                await client.post(
                    "/internal/v1/tools/search_pubmed:invoke",
                    headers={"x-internal-token": "change-me"},
                    json={"run_id": run_id, "arguments": TOOL_ARGUMENTS["search_pubmed"]},
                )
            )
        assert all(response.status_code == 200 for response in responses)
        assert responses[0].json()["cache_hit"] is False
        assert responses[1].json()["cache_hit"] is True
        assert backend.calls == 1
    finally:
        await client.aclose()
        await context.__aexit__(None, None, None)


async def test_retryable_errors_use_bounded_retry_with_noop_backoff() -> None:
    backend = FlakyBackend(failures=2)

    async def no_sleep(_: float) -> None:
        return None

    service = GatewayService(backend, ReplayStore(REPLAY_DIR), max_retries=3, sleep=no_sleep)
    spec = TOOL_REGISTRY["search_pubmed"]
    arguments = spec.arguments_model.model_validate(TOOL_ARGUMENTS["search_pubmed"]).model_dump(
        mode="json", exclude_none=True
    )
    raw, retries = await service._execute_with_retry(spec, arguments)
    assert raw["articles"][0]["pmid"] == "34096690"
    assert retries == 2
    assert backend.calls == 3


async def test_non_retryable_4xx_is_not_retried_or_replayed(tmp_path: Path) -> None:
    backend = FailingBackend(status_code=400)
    (app, context), client = await _gateway_client(tmp_path, backend)
    try:
        run_id = await _create_run(app, "live_preferred")
        response = await client.post(
            "/internal/v1/tools/search_pubmed:invoke",
            headers={"x-internal-token": "change-me"},
            json={"run_id": run_id, "arguments": TOOL_ARGUMENTS["search_pubmed"]},
        )
        assert response.status_code == 502
        assert backend.calls == 1
    finally:
        await client.aclose()
        await context.__aexit__(None, None, None)
