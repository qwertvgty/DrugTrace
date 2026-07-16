from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from drugtrace.models import (
    RawArtifact,
    Report,
    Run,
    RunStatus,
    Task,
    TaskStatus,
    ToolCall,
    new_id,
    utcnow,
)
from drugtrace.schemas import RunCreate
from drugtrace.state_machine import assert_transition


def canonical_hash(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


class WorkflowRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_run(self, request: RunCreate) -> Run:
        run = Run(id=new_id(), **request.model_dump())
        task_hash = canonical_hash(request.model_dump())
        run.tasks.append(
            Task(
                task_type="fake_pipeline",
                canonical_args_hash=task_hash,
                idempotency_key=f"{run.id}:fake_pipeline:{task_hash}",
            )
        )
        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def get_run(self, run_id: str) -> Run | None:
        return await self.session.get(Run, run_id)

    async def get_report(self, run_id: str) -> Report | None:
        result = await self.session.execute(select(Report).where(Report.run_id == run_id))
        return result.scalar_one_or_none()

    async def claim_task(self, worker_id: str, lease_seconds: int) -> Task | None:
        now = datetime.now(UTC)
        claimable = or_(
            Task.status == TaskStatus.PENDING,
            and_(Task.status == TaskStatus.RUNNING, Task.lease_expires_at < now),
        )
        statement = (
            select(Task)
            .where(claimable)
            .order_by(Task.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        result = await self.session.execute(statement)
        task = result.scalar_one_or_none()
        if task is None:
            await self.session.rollback()
            return None
        task.status = TaskStatus.RUNNING
        task.lease_owner = worker_id
        task.heartbeat_at = now
        task.lease_expires_at = now + timedelta(seconds=lease_seconds)
        task.attempts += 1
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def heartbeat(self, task_id: str, worker_id: str, lease_seconds: int) -> bool:
        task = await self.session.get(Task, task_id)
        if task is None or task.lease_owner != worker_id or task.status != TaskStatus.RUNNING:
            return False
        now = datetime.now(UTC)
        task.heartbeat_at = now
        task.lease_expires_at = now + timedelta(seconds=lease_seconds)
        await self.session.commit()
        return True

    async def record_tool_call(
        self,
        run_id: str,
        tool_id: str,
        arguments: dict[str, object],
        response: dict[str, object],
    ) -> None:
        encoded = json.dumps(response, sort_keys=True, separators=(",", ":")).encode()
        response_hash = hashlib.sha256(encoded).hexdigest()
        tool_call = ToolCall(
            id=str(response["tool_call_id"]),
            run_id=run_id,
            tool_id=tool_id,
            normalized_arguments=arguments,
            status="SUCCEEDED",
            response_sha256=response_hash,
            finished_at=utcnow(),
        )
        self.session.add(tool_call)
        # Persist the FK parent first; the models deliberately avoid a bidirectional
        # relationship because raw artifacts are append-only audit records.
        await self.session.flush()
        self.session.add(
            RawArtifact(
                tool_call_id=tool_call.id,
                sha256=response_hash,
                payload=response,
            )
        )
        await self.session.commit()

    async def checkpoint(self, task_id: str, worker_id: str, target: RunStatus) -> Run:
        statement = (
            select(Task)
            .options(selectinload(Task.run).selectinload(Run.report))
            .where(Task.id == task_id)
        )
        task = (await self.session.execute(statement)).scalar_one()
        if task.lease_owner != worker_id or task.status != TaskStatus.RUNNING:
            raise PermissionError("task lease is not owned by this worker")
        run = task.run
        current = RunStatus(run.status)
        assert_transition(current, target)
        run.status = target
        run.version += 1
        task.lease_owner = None
        task.lease_expires_at = None
        task.heartbeat_at = None
        if target == RunStatus.COMPLETED:
            task.status = TaskStatus.COMPLETED
            run.completed_at = datetime.now(UTC)
            if run.report is None:
                self.session.add(
                    Report(
                        run_id=run.id,
                        report_json={
                            "run_id": run.id,
                            "query": run.query,
                            "claims": [],
                            "evidence": [],
                            "notice": (
                                "Day 1 fake-gateway report; no biomedical conclusions generated."
                            ),
                        },
                        markdown=(
                            f"# DrugTrace report: {run.query}\n\n"
                            "Day 1 empty report. No biomedical conclusions were generated.\n"
                        ),
                    )
                )
        else:
            task.status = TaskStatus.PENDING
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def cancel(self, run_id: str) -> Run | None:
        statement = select(Run).options(selectinload(Run.tasks)).where(Run.id == run_id)
        run = (await self.session.execute(statement)).scalar_one_or_none()
        if run is None:
            return None
        current = RunStatus(run.status)
        assert_transition(current, RunStatus.CANCELLED)
        run.status = RunStatus.CANCELLED
        for task in run.tasks:
            if task.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
                task.status = TaskStatus.CANCELLED
                task.lease_owner = None
                task.lease_expires_at = None
        await self.session.commit()
        await self.session.refresh(run)
        return run
