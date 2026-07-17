from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import ValidationError

from drugtrace.config import Settings, get_settings
from drugtrace.db import Database
from drugtrace.gateway_service import (
    GatewayService,
    GatewayUpstreamError,
    ReplayStore,
    ToolBackend,
    ToolUniverseBackend,
)
from drugtrace.gateway_tools import TOOL_IDS
from drugtrace.models import ToolCall
from drugtrace.observability import configure_telemetry, metrics_payload
from drugtrace.schemas import ToolInvokeRequest, ToolInvokeResponse


def create_app(
    settings: Settings | None = None,
    backend: ToolBackend | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    database = Database(app_settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        if app_settings.auto_create_schema:
            await database.create_schema()
        app.state.gateway_service = GatewayService(
            backend or ToolUniverseBackend(app_settings.tooluniverse_workspace),
            ReplayStore(app_settings.gateway_replay_dir),
            total_timeout_seconds=app_settings.gateway_total_timeout_seconds,
            max_retries=app_settings.gateway_max_retries,
        )
        yield
        await database.dispose()

    app = FastAPI(title="DrugTrace Restricted Tool Gateway", version="0.2.0", lifespan=lifespan)
    app.state.database = database
    configure_telemetry(app, database.engine, app_settings, "drugtrace-tool-gateway")

    def authenticate(x_internal_token: str = Header(default="")) -> None:
        if x_internal_token != app_settings.gateway_token:
            raise HTTPException(status_code=401, detail="invalid internal token")

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "tool-gateway",
            "mode": "restricted-live-with-replay",
            "tooluniverse_version": "1.3.1",
            "tools": sorted(TOOL_IDS),
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        payload, media_type = metrics_payload()
        return Response(payload, media_type=media_type)

    @app.post(
        "/internal/v1/tools/{tool_id}:invoke",
        response_model=ToolInvokeResponse,
        dependencies=[Depends(authenticate)],
    )
    async def invoke(tool_id: str, request: ToolInvokeRequest) -> ToolInvokeResponse:
        if tool_id not in TOOL_IDS:
            raise HTTPException(status_code=404, detail="tool is not allowlisted")
        try:
            async with database.sessions() as session:
                result = await app.state.gateway_service.invoke(
                    session, request.run_id, tool_id, request.arguments
                )
            return ToolInvokeResponse.model_validate(result)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=424, detail=str(exc)) from exc
        except GatewayUpstreamError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/internal/v1/tool-calls/{tool_call_id}", dependencies=[Depends(authenticate)])
    async def tool_call(tool_call_id: str) -> dict[str, object]:
        async with database.sessions() as session:
            call = await session.get(ToolCall, tool_call_id)
        if call is None:
            raise HTTPException(status_code=404, detail="tool call not found")
        return {
            "tool_call_id": call.id,
            "status": call.status,
            "tool_id": call.tool_id,
            "retry_count": call.retry_count,
            "replayed": call.replayed,
            "response_sha256": call.response_sha256,
        }

    return app


app = create_app()
