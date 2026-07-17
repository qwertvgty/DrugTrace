from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from drugtrace.config import Settings, get_settings
from drugtrace.db import Database
from drugtrace.models import Approval, EvidenceItem, Review, RunStatus
from drugtrace.observability import (
    configure_telemetry,
    metrics_payload,
    record_run_status,
)
from drugtrace.rag import RagPipeline
from drugtrace.reporting import ReportComposer
from drugtrace.repository import WorkflowRepository
from drugtrace.schemas import (
    ApprovalRequest,
    EvidenceRead,
    ReportRead,
    RunAccepted,
    RunCreate,
    RunRead,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()
    database = Database(app_settings.database_url)
    report_composer = ReportComposer(database, RagPipeline(database, app_settings))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        if app_settings.auto_create_schema:
            await database.create_schema()
        yield
        await database.dispose()

    app = FastAPI(title="DrugTrace Control Plane", version="0.1.0", lifespan=lifespan)
    app.state.database = database
    configure_telemetry(app, database.engine, app_settings, "drugtrace-api")

    async def session_dependency() -> AsyncIterator[AsyncSession]:
        async with database.sessions() as session:
            yield session

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "api"}

    @app.post("/v1/runs", response_model=RunAccepted, status_code=status.HTTP_202_ACCEPTED)
    async def create_run(
        request: RunCreate, session: Annotated[AsyncSession, Depends(session_dependency)]
    ) -> RunAccepted:
        run = await WorkflowRepository(session).create_run(
            request, tool_call_budget=app_settings.max_tool_calls_per_run
        )
        record_run_status(str(run.status))
        return RunAccepted(run_id=run.id, status=RunStatus(run.status))

    @app.get("/v1/runs/{run_id}", response_model=RunRead)
    async def get_run(
        run_id: str, session: Annotated[AsyncSession, Depends(session_dependency)]
    ) -> RunRead:
        run = await WorkflowRepository(session).get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return RunRead.model_validate(run)

    @app.get("/v1/runs/{run_id}/report", response_model=ReportRead)
    async def get_report(
        run_id: str, session: Annotated[AsyncSession, Depends(session_dependency)]
    ) -> ReportRead:
        report = await WorkflowRepository(session).get_report(run_id)
        if report is None:
            raise HTTPException(status_code=404, detail="report not available")
        return ReportRead.model_validate(report)

    @app.get("/v1/runs/{run_id}/evidence")
    async def get_evidence(
        run_id: str, session: Annotated[AsyncSession, Depends(session_dependency)]
    ) -> dict[str, object]:
        evidence = list(
            (await session.scalars(select(EvidenceItem).where(EvidenceItem.run_id == run_id))).all()
        )
        return {
            "run_id": run_id,
            "items": [
                EvidenceRead.model_validate(item).model_dump(mode="json") for item in evidence
            ],
        }

    @app.get("/v1/runs/{run_id}/evidence/{evidence_id}", response_model=EvidenceRead)
    async def get_evidence_item(
        run_id: str,
        evidence_id: str,
        session: Annotated[AsyncSession, Depends(session_dependency)],
    ) -> EvidenceRead:
        item = await session.get(EvidenceItem, evidence_id)
        if item is None or item.run_id != run_id:
            raise HTTPException(status_code=404, detail="evidence not found")
        return EvidenceRead.model_validate(item)

    @app.post("/v1/runs/{run_id}/approval", status_code=status.HTTP_202_ACCEPTED)
    async def approve(
        run_id: str,
        request: ApprovalRequest,
        session: Annotated[AsyncSession, Depends(session_dependency)],
    ) -> dict[str, str]:
        try:
            run = await WorkflowRepository(session).apply_approval(
                run_id, request.model_dump(mode="json")
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if request.action != "REQUEST_MORE_EVIDENCE":
            await report_composer.refresh(run_id)
        record_run_status(str(run.status))
        return {"run_id": run_id, "status": str(run.status)}

    @app.get("/v1/runs/{run_id}/reviews")
    async def get_reviews(
        run_id: str, session: Annotated[AsyncSession, Depends(session_dependency)]
    ) -> dict[str, object]:
        items = list(
            (
                await session.scalars(
                    select(Review).where(Review.run_id == run_id).order_by(Review.created_at)
                )
            ).all()
        )
        return {
            "run_id": run_id,
            "items": [
                {"review_id": item.id, "created_at": item.created_at, **item.payload}
                for item in items
            ],
        }

    @app.get("/v1/runs/{run_id}/approvals")
    async def get_approvals(
        run_id: str, session: Annotated[AsyncSession, Depends(session_dependency)]
    ) -> dict[str, object]:
        items = list(
            (
                await session.scalars(
                    select(Approval).where(Approval.run_id == run_id).order_by(Approval.created_at)
                )
            ).all()
        )
        return {
            "run_id": run_id,
            "items": [
                {"approval_id": item.id, "created_at": item.created_at, **item.payload}
                for item in items
            ],
        }

    @app.post("/v1/runs/{run_id}/cancel", response_model=RunRead)
    async def cancel(
        run_id: str, session: Annotated[AsyncSession, Depends(session_dependency)]
    ) -> RunRead:
        try:
            run = await WorkflowRepository(session).cancel(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return RunRead.model_validate(run)

    @app.get("/metrics")
    async def metrics() -> Response:
        payload, media_type = metrics_payload()
        return Response(payload, media_type=media_type)

    return app


app = create_app()
