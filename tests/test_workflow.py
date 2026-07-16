from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from drugtrace.config import Settings
from drugtrace.db import Database
from drugtrace.models import RunStatus, Task, TaskStatus
from drugtrace.repository import WorkflowRepository
from drugtrace.schemas import RunCreate
from drugtrace.tool_gateway import EmptyToolGateway
from drugtrace.worker import Worker
from tests.conftest import ApiHarness


async def test_api_to_worker_to_empty_report(api: ApiHarness) -> None:
    created = await api.client.post("/v1/runs", json={"query": "KRAS G12C"})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    settings = Settings(database_url="sqlite+aiosqlite://", worker_id="test-worker")
    worker = Worker(api.database, settings, EmptyToolGateway())
    for _ in range(8):
        assert await worker.run_once()
    status = await api.client.get(f"/v1/runs/{run_id}")
    assert status.json()["status"] == "COMPLETED"
    report = await api.client.get(f"/v1/runs/{run_id}/report")
    assert report.status_code == 200
    assert report.json()["report_json"]["claims"] == []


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
        assert task.idempotency_key == f"{run.id}:fake_pipeline:{task.canonical_args_hash}"
