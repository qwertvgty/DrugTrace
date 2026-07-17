from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from drugtrace.models import (
    LlmCall,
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

    async def create_run(self, request: RunCreate, tool_call_budget: int = 20) -> Run:
        run = Run(id=new_id(), tool_call_budget=tool_call_budget, **request.model_dump())
        task_hash = canonical_hash(request.model_dump())
        run.tasks.append(
            Task(
                task_type="pipeline",
                canonical_args_hash=task_hash,
                idempotency_key=f"{run.id}:pipeline:{task_hash}",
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
            .where(claimable, Task.task_type.in_(("pipeline", "fake_pipeline")))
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

    async def save_resolved_entity(self, run_id: str, entity: dict[str, Any]) -> None:
        run = await self.session.get(Run, run_id)
        if run is None:
            raise LookupError("run not found")
        run.resolved_entity_json = entity
        await self.session.commit()

    async def reserve_tool_calls(self, run_id: str, count: int) -> int:
        statement = select(Run).where(Run.id == run_id).with_for_update()
        run = (await self.session.execute(statement)).scalar_one()
        if count < 0 or run.tool_calls_used + count > run.tool_call_budget:
            raise ValueError(
                f"tool-call budget exceeded: {run.tool_calls_used}+{count}>{run.tool_call_budget}"
            )
        run.tool_calls_used += count
        await self.session.commit()
        return run.tool_call_budget - run.tool_calls_used

    async def reserve_supplemental_search(
        self,
        run_id: str,
        count: int,
        max_supplemental_searches: int = 1,
    ) -> int:
        statement = select(Run).where(Run.id == run_id).with_for_update()
        run = (await self.session.execute(statement)).scalar_one()
        if run.supplemental_searches_used >= max_supplemental_searches:
            raise ValueError("supplemental-search limit exceeded")
        if count < 1 or run.tool_calls_used + count > run.tool_call_budget:
            raise ValueError("tool-call budget exceeded by supplemental search")
        run.supplemental_searches_used += 1
        run.tool_calls_used += count
        await self.session.commit()
        return run.tool_call_budget - run.tool_calls_used

    async def save_plan(
        self,
        run_id: str,
        plan: dict[str, Any],
        repair_count: int,
    ) -> None:
        run = await self.session.get(Run, run_id)
        if run is None:
            raise LookupError("run not found")
        if run.plan_json:
            return
        subtasks = plan.get("subtasks", [])
        await self.reserve_tool_calls(run_id, len(subtasks))
        run = await self.session.get(Run, run_id)
        assert run is not None
        run.plan_json = plan
        run.planner_repair_count = repair_count
        for subtask in subtasks:
            arguments = subtask["arguments"]
            task_hash = canonical_hash({"tool_id": subtask["tool_id"], "arguments": arguments})
            self.session.add(
                Task(
                    run_id=run_id,
                    task_type="tool",
                    planner_task_id=subtask["task_id"],
                    objective=subtask["objective"],
                    tool_id=subtask["tool_id"],
                    arguments=arguments,
                    depends_on=subtask["depends_on"],
                    canonical_args_hash=task_hash,
                    idempotency_key=f"{run_id}:{subtask['task_id']}:{task_hash}",
                )
            )
        await self.session.commit()

    async def list_research_tasks(self, run_id: str) -> list[Task]:
        statement = (
            select(Task)
            .where(Task.run_id == run_id, Task.task_type == "tool")
            .order_by(Task.created_at, Task.planner_task_id)
        )
        return list((await self.session.scalars(statement)).all())

    async def set_research_task_running(self, task_id: str) -> Task:
        task = await self.session.get(Task, task_id)
        if task is None or task.task_type != "tool":
            raise LookupError("research task not found")
        task.status = TaskStatus.RUNNING
        task.attempts += 1
        task.error = None
        await self.session.commit()
        return task

    async def finish_research_task(
        self,
        task_id: str,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        task = await self.session.get(Task, task_id)
        if task is None:
            raise LookupError("research task not found")
        task.status = TaskStatus.COMPLETED if error is None else TaskStatus.FAILED
        task.result = result or {}
        task.error = error
        await self.session.commit()

    async def record_llm_call(self, run_id: str, payload: dict[str, Any]) -> None:
        self.session.add(LlmCall(run_id=run_id, payload=payload))
        await self.session.commit()

    async def fail_pipeline_task(self, task_id: str, worker_id: str, error: str) -> None:
        statement = select(Task).options(selectinload(Task.run)).where(Task.id == task_id)
        task = (await self.session.execute(statement)).scalar_one()
        if task.lease_owner != worker_id:
            raise PermissionError("task lease is not owned by this worker")
        task.status = TaskStatus.FAILED
        task.error = error[:4000]
        task.lease_owner = None
        task.lease_expires_at = None
        task.run.status = RunStatus.FAILED
        task.run.last_error = error[:4000]
        await self.session.commit()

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
                            "resolved_entity": run.resolved_entity_json,
                            "plan": run.plan_json,
                            "claims": [],
                            "evidence": [],
                            "notice": (
                                "Day 3 retrieval completed; structured report composition "
                                "is scheduled for Day 4."
                            ),
                        },
                        markdown=(
                            f"# DrugTrace report: {run.query}\n\n"
                            "Day 3 retrieval completed. No biomedical conclusions were generated; "
                            "report composition is scheduled for Day 4.\n"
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
