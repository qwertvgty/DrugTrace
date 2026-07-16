from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from drugtrace.gateway import app


async def test_gateway_rejects_non_allowlisted_tool() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/internal/v1/tools/arbitrary_python:invoke",
            headers={"x-internal-token": "change-me"},
            json={"run_id": "run-1", "arguments": {}},
        )
    assert response.status_code == 404


async def test_gateway_returns_empty_fake_response() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/internal/v1/tools/search_pubmed:invoke",
            headers={"x-internal-token": "change-me"},
            json={"run_id": "run-1", "arguments": {"query": "KRAS"}},
        )
    assert response.status_code == 200
    assert response.json()["data"] == []
