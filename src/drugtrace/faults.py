from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from drugtrace.gateway_service import GatewayUpstreamError, ToolBackend
from drugtrace.gateway_tools import ToolSpec

FaultMode = Literal["429", "500", "timeout", "invalid_json"]


@dataclass(frozen=True)
class FaultEvent:
    tool_id: str
    mode: FaultMode


class FaultInjectingBackend:
    """Deterministic test/demo wrapper around a real or fixture ToolBackend."""

    def __init__(self, delegate: ToolBackend, events: Iterable[FaultEvent]) -> None:
        self.delegate = delegate
        self._events: dict[str, deque[FaultMode]] = defaultdict(deque)
        self.attempts: dict[str, int] = defaultdict(int)
        for event in events:
            self._events[event.tool_id].append(event.mode)

    async def execute(self, spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
        self.attempts[spec.tool_id] += 1
        events = self._events[spec.tool_id]
        if not events:
            return await self.delegate.execute(spec, arguments)
        mode = events.popleft()
        if mode == "timeout":
            raise TimeoutError("injected upstream timeout")
        if mode == "invalid_json":
            raise GatewayUpstreamError("injected non-JSON upstream response")
        raise GatewayUpstreamError(f"injected HTTP {mode}", int(mode))
