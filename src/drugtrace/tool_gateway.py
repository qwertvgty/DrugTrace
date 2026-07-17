from __future__ import annotations

from typing import Any, Protocol

import httpx
from opentelemetry.propagate import inject


class ToolGateway(Protocol):
    async def invoke(
        self, run_id: str, tool_id: str, arguments: dict[str, Any]
    ) -> dict[str, Any]: ...


class HttpToolGateway:
    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    async def invoke(self, run_id: str, tool_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=60) as client:
            headers = {"x-internal-token": self.token}
            inject(headers)
            response = await client.post(
                f"{self.base_url}/internal/v1/tools/{tool_id}:invoke",
                headers=headers,
                json={"run_id": run_id, "arguments": arguments},
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            return payload


class EmptyToolGateway:
    """In-process fake used only by deterministic tests."""

    async def invoke(self, run_id: str, tool_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "tool_call_id": f"test-{run_id}",
            "tool_id": tool_id,
            "replayed": False,
            "data": [],
        }
