from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from drugtrace.gateway_tools import TOOL_REGISTRY, EvidenceDraft, ToolSpec
from drugtrace.models import EvidenceItem, RawArtifact, Run, ToolCall, utcnow
from drugtrace.observability import record_tool_call, tracer

TOOLUNIVERSE_VERSION = "1.3.1"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


class GatewayUpstreamError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_count = 0

    @property
    def retryable(self) -> bool:
        return self.status_code is None or self.status_code in RETRYABLE_STATUS_CODES


class ToolBackend(Protocol):
    async def execute(self, spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]: ...


class ToolUniverseBackend:
    """Narrow adapter: only registry-selected ToolUniverse functions can be executed."""

    def __init__(self, workspace: Path) -> None:
        self._tool_universe: Any | None = None
        self.workspace = workspace
        installed = version("tooluniverse")
        if installed != TOOLUNIVERSE_VERSION:
            raise RuntimeError(
                f"ToolUniverse version drift: expected {TOOLUNIVERSE_VERSION}, got {installed}"
            )

    def _instance(self) -> Any:
        if self._tool_universe is None:
            from tooluniverse import ToolUniverse
            from tooluniverse.default_config import default_tool_files

            os.environ.setdefault("TOOLUNIVERSE_CACHE_DIR", str(self.workspace / "cache"))
            selected_categories = {
                name: default_tool_files[name]
                for name in ("opentarget", "clinical_trials", "pubmed", "EuropePMC", "ChEMBL")
            }
            self._tool_universe = ToolUniverse(
                tool_files=selected_categories,
                keep_default_tools=False,
                workspace=str(self.workspace),
            )
            # Profiles can eagerly load whole categories; reset before applying
            # the exact name allowlist exposed by this gateway.
            self._tool_universe.all_tools = []
            self._tool_universe.all_tool_dict = {}
            self._tool_universe.tool_category_dicts = {}
            self._tool_universe.callable_functions = {}
            names = [spec.tooluniverse_name for spec in TOOL_REGISTRY.values()]
            self._tool_universe.load_tools(include_tools=names, quiet=True)
        return self._tool_universe

    async def execute(self, spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
        upstream_arguments = spec.argument_adapter(arguments)

        def run() -> Any:
            return self._instance().run_one_function(
                {"name": spec.tooluniverse_name, "arguments": upstream_arguments}
            )

        try:
            result = await asyncio.to_thread(run)
        except GatewayUpstreamError:
            raise
        except Exception as exc:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
            raise GatewayUpstreamError(
                f"ToolUniverse execution failed: {exc}",
                status_code if isinstance(status_code, int) else None,
            ) from exc
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError as exc:
                raise GatewayUpstreamError("ToolUniverse returned non-JSON output") from exc
        if not isinstance(result, dict):
            result = {"data": result if isinstance(result, list) else [result]}
        if result.get("error"):
            status = result.get("status_code")
            raise GatewayUpstreamError(
                str(result["error"]), status if isinstance(status, int) else None
            )
        return result


class ReplayStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def load(self, tool_id: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], datetime]:
        path = self.directory / f"{tool_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"no replay fixture for {tool_id}")
        fixture = json.loads(path.read_text(encoding="utf-8"))
        if fixture.get("tool_id") != tool_id or fixture.get("arguments") != arguments:
            raise FileNotFoundError(f"no replay fixture matching arguments for {tool_id}")
        if fixture.get("tooluniverse_version") != TOOLUNIVERSE_VERSION:
            raise ValueError(f"replay fixture version mismatch for {tool_id}")
        snapshot_at = datetime.fromisoformat(fixture["retrieved_at"].replace("Z", "+00:00"))
        raw = fixture.get("raw_response")
        if not isinstance(raw, dict):
            raise ValueError(f"invalid replay fixture for {tool_id}")
        return raw, snapshot_at


class GatewayService:
    def __init__(
        self,
        backend: ToolBackend,
        replay_store: ReplayStore,
        *,
        total_timeout_seconds: float = 60,
        max_retries: int = 3,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.backend = backend
        self.replay_store = replay_store
        self.total_timeout_seconds = total_timeout_seconds
        self.max_retries = max_retries
        self.sleep = sleep

    async def invoke(
        self,
        session: AsyncSession,
        run_id: str,
        tool_id: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        spec = TOOL_REGISTRY[tool_id]
        normalized = spec.arguments_model.model_validate(arguments).model_dump(
            mode="json", exclude_none=True
        )
        run = await session.get(Run, run_id)
        if run is None:
            raise LookupError("run not found")

        tool_call = ToolCall(
            id=str(uuid.uuid4()),
            run_id=run_id,
            tool_id=tool_id,
            normalized_arguments=normalized,
            status="RUNNING",
            tooluniverse_version=TOOLUNIVERSE_VERSION,
        )
        tool_call_id = tool_call.id
        session.add(tool_call)
        await session.commit()

        replayed = False
        metric_status = "FAILED"
        started_at = perf_counter()
        span = tracer("gateway").start_span("gateway.tool.invoke")
        span.set_attribute("drugtrace.run_id", run_id)
        span.set_attribute("drugtrace.tool_id", tool_id)
        cache_hit = False
        snapshot_at: datetime | None = None
        raw: dict[str, Any]
        try:
            cached = None
            if run.cache_mode == "live_preferred":
                cached = await self._fresh_cache(session, spec, normalized, tool_call.id)
            if cached is not None:
                raw, snapshot_at = cached
                cache_hit = True
            elif run.cache_mode == "replay_only":
                raw, snapshot_at = self.replay_store.load(tool_id, normalized)
                replayed = True
            else:
                try:
                    raw, retry_count = await self._execute_with_retry(spec, normalized)
                    tool_call.retry_count = retry_count
                except GatewayUpstreamError as exc:
                    tool_call.retry_count = exc.retry_count
                    if run.cache_mode != "live_preferred" or not exc.retryable:
                        raise
                    raw, snapshot_at = self.replay_store.load(tool_id, normalized)
                    replayed = True
            drafts = spec.normalizer(raw, normalized)
            response_hash = hashlib.sha256(canonical_json(raw)).hexdigest()
            artifact = RawArtifact(
                id=str(uuid.uuid4()),
                tool_call_id=tool_call.id,
                sha256=response_hash,
                payload=raw,
            )
            session.add(artifact)
            await session.flush()
            evidence = self._persist_evidence(
                session, run_id, tool_call.id, artifact.id, response_hash, drafts
            )
            tool_call.status = "SUCCEEDED"
            tool_call.response_sha256 = response_hash
            tool_call.replayed = replayed
            tool_call.replay_snapshot_at = snapshot_at if replayed else None
            tool_call.finished_at = utcnow()
            await session.commit()
            metric_status = "SUCCEEDED"
            span.set_attribute("drugtrace.replayed", replayed)
            span.set_attribute("drugtrace.cache_hit", cache_hit)
            return {
                "tool_call_id": tool_call.id,
                "tool_id": tool_id,
                "replayed": replayed,
                "cache_hit": cache_hit,
                "raw_sha256": response_hash,
                "tooluniverse_version": TOOLUNIVERSE_VERSION,
                "data": evidence,
            }
        except Exception as exc:
            span.record_exception(exc)
            retry_count = exc.retry_count if isinstance(exc, GatewayUpstreamError) else 0
            await session.rollback()
            persisted = await session.get(ToolCall, tool_call_id)
            if persisted is not None:
                persisted.status = "FAILED"
                persisted.retry_count = retry_count
                persisted.finished_at = utcnow()
                await session.commit()
            raise
        finally:
            record_tool_call(tool_id, metric_status, replayed, started_at)
            span.set_attribute("drugtrace.status", metric_status)
            span.end()

    async def _fresh_cache(
        self,
        session: AsyncSession,
        spec: ToolSpec,
        arguments: dict[str, Any],
        current_call_id: str,
    ) -> tuple[dict[str, Any], datetime] | None:
        cutoff = datetime.now(UTC) - timedelta(seconds=spec.ttl_seconds)
        statement = (
            select(RawArtifact, ToolCall)
            .join(ToolCall, RawArtifact.tool_call_id == ToolCall.id)
            .where(
                ToolCall.id != current_call_id,
                ToolCall.tool_id == spec.tool_id,
                ToolCall.normalized_arguments == arguments,
                ToolCall.status == "SUCCEEDED",
                ToolCall.finished_at >= cutoff,
            )
            .order_by(ToolCall.finished_at.desc())
            .limit(1)
        )
        row = (await session.execute(statement)).first()
        if row is None:
            return None
        artifact, call = row
        return artifact.payload, call.finished_at

    async def _execute_with_retry(
        self, spec: ToolSpec, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], int]:
        retries = 0
        while True:
            try:
                raw = await asyncio.wait_for(
                    self.backend.execute(spec, arguments), timeout=self.total_timeout_seconds
                )
                return raw, retries
            except TimeoutError as exc:
                error = GatewayUpstreamError("upstream tool timed out")
                error.__cause__ = exc
            except GatewayUpstreamError as exc:
                error = exc
            if not error.retryable or retries >= self.max_retries:
                error.retry_count = retries
                raise error
            delay = min(8.0, 0.5 * (2**retries)) + random.uniform(0, 0.25)
            retries += 1
            await self.sleep(delay)

    @staticmethod
    def _persist_evidence(
        session: AsyncSession,
        run_id: str,
        tool_call_id: str,
        artifact_id: str,
        raw_sha256: str,
        drafts: list[EvidenceDraft],
    ) -> list[dict[str, Any]]:
        retrieved_at = utcnow()
        persisted: list[dict[str, Any]] = []
        for draft in drafts:
            evidence_id = str(uuid.uuid4())
            session.add(
                EvidenceItem(
                    id=evidence_id,
                    run_id=run_id,
                    raw_artifact_id=artifact_id,
                    raw_sha256=raw_sha256,
                    tool_call_id=tool_call_id,
                    retrieved_at=retrieved_at,
                    **draft.model_dump(),
                )
            )
            persisted.append(
                {
                    "evidence_id": evidence_id,
                    "retrieved_at": retrieved_at.isoformat(),
                    "raw_artifact_id": artifact_id,
                    "raw_sha256": raw_sha256,
                    "tool_call_id": tool_call_id,
                    **draft.model_dump(mode="json"),
                }
            )
        return persisted
