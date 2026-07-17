from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from drugtrace.gateway_tools import TOOL_REGISTRY
from drugtrace.models import (
    Approval,
    Claim,
    ClaimEvidence,
    LlmCall,
    RawArtifact,
    Report,
    Review,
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
        *,
        commit: bool = True,
    ) -> int:
        statement = select(Run).where(Run.id == run_id).with_for_update()
        run = (await self.session.execute(statement)).scalar_one()
        if run.supplemental_searches_used >= max_supplemental_searches:
            raise ValueError("supplemental-search limit exceeded")
        if count < 1 or run.tool_calls_used + count > run.tool_call_budget:
            raise ValueError("tool-call budget exceeded by supplemental search")
        run.supplemental_searches_used += 1
        run.tool_calls_used += count
        if commit:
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

    async def record_review(self, run_id: str, payload: dict[str, Any]) -> None:
        self.session.add(Review(run_id=run_id, payload=payload))
        await self.session.commit()

    async def latest_review_payload(
        self, run_id: str, purpose: str = "reviewer"
    ) -> dict[str, Any] | None:
        statement = select(Review).where(Review.run_id == run_id).order_by(Review.created_at.desc())
        for review in (await self.session.scalars(statement)).all():
            if review.payload.get("purpose") == purpose:
                output = review.payload.get("output")
                return output if isinstance(output, dict) else None
        return None

    async def mark_claims_for_review(self, run_id: str, claim_ids: set[str]) -> None:
        if not claim_ids:
            return
        claims = list(
            (
                await self.session.scalars(
                    select(Claim).where(Claim.run_id == run_id, Claim.id.in_(claim_ids))
                )
            ).all()
        )
        for claim in claims:
            claim.status = "PENDING_REVIEW"
        await self.session.commit()

    async def add_supplemental_tasks(self, run_id: str, requests: list[dict[str, Any]]) -> None:
        run = await self.session.get(Run, run_id)
        if run is None:
            raise LookupError("run not found")
        for index, request in enumerate(requests, start=1):
            tool_id = str(request["tool_id"])
            arguments = request["arguments"]
            if tool_id not in TOOL_REGISTRY:
                raise ValueError(f"supplemental tool is not allowed: {tool_id}")
            validated = (
                TOOL_REGISTRY[tool_id]
                .arguments_model.model_validate(arguments)
                .model_dump(mode="json", exclude_none=True)
            )
            task_hash = canonical_hash({"tool_id": tool_id, "arguments": validated})
            task_id = f"reviewer-supplemental-{run.supplemental_searches_used}-{index}"
            self.session.add(
                Task(
                    run_id=run_id,
                    task_type="tool",
                    planner_task_id=task_id,
                    objective=str(request["objective"]),
                    tool_id=tool_id,
                    arguments=validated,
                    depends_on=[],
                    canonical_args_hash=task_hash,
                    idempotency_key=f"{run_id}:{task_id}:{task_hash}",
                    is_supplemental=True,
                )
            )
        await self.session.commit()

    async def clear_synthesis_artifacts(self, run_id: str, *, commit: bool = True) -> None:
        await self.session.execute(
            delete(ClaimEvidence).where(
                ClaimEvidence.claim_id.in_(select(Claim.id).where(Claim.run_id == run_id))
            )
        )
        await self.session.execute(delete(Claim).where(Claim.run_id == run_id))
        await self.session.execute(delete(Report).where(Report.run_id == run_id))
        if commit:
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
                                "Pipeline completed without a synthesis artifact; no factual "
                                "claims were generated."
                            ),
                        },
                        markdown=(
                            f"# DrugTrace report: {run.query}\n\n"
                            "No synthesis artifact was available, so no factual claims were "
                            "generated.\n"
                        ),
                        html="",
                    )
                )
        elif target == RunStatus.WAITING_APPROVAL:
            task.status = TaskStatus.COMPLETED
        elif target == RunStatus.FAILED:
            task.status = TaskStatus.FAILED
            run.last_error = run.last_error or "deterministic validation failed"
        else:
            task.status = TaskStatus.PENDING
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def apply_approval(self, run_id: str, payload: dict[str, Any]) -> Run:
        statement = select(Run).options(selectinload(Run.tasks)).where(Run.id == run_id)
        run = (await self.session.execute(statement)).scalar_one_or_none()
        if run is None:
            raise LookupError("run not found")
        if RunStatus(run.status) != RunStatus.WAITING_APPROVAL:
            raise ValueError("run is not waiting for approval")
        action = str(payload["action"])
        claim_id = payload.get("claim_id")
        claim = await self.session.get(Claim, claim_id) if claim_id else None
        if claim_id and claim is None:
            raise ValueError("claim not found")
        if claim is not None and claim.run_id != run_id:
            raise ValueError("claim belongs to another run")
        audit_payload = dict(payload)
        run.version += 1
        audit_payload["run_version"] = run.version
        if action == "ACCEPT":
            if claim is not None:
                claim.status = "APPROVED"
            else:
                flagged = list(
                    (
                        await self.session.scalars(
                            select(Claim).where(
                                Claim.run_id == run_id,
                                Claim.status.in_(("PENDING_REVIEW", "CONFLICT")),
                            )
                        )
                    ).all()
                )
                for item in flagged:
                    item.status = "APPROVED"
        elif action == "EDIT":
            if claim is None or not payload.get("edited_text"):
                raise ValueError("EDIT requires claim_id and edited_text")
            audit_payload["previous_text"] = claim.text
            claim.text = str(payload["edited_text"])
            claim.status = "EDITED"
        elif action == "REJECT":
            if claim is None:
                raise ValueError("REJECT requires claim_id")
            claim.status = "REJECTED"
        elif action == "REQUEST_MORE_EVIDENCE":
            tool_id = str(payload.get("tool_id") or "")
            arguments = payload.get("arguments")
            objective = str(payload.get("objective") or "Human-requested supplemental evidence")
            if not tool_id or not isinstance(arguments, dict):
                raise ValueError("REQUEST_MORE_EVIDENCE requires tool_id and arguments")
            if tool_id not in TOOL_REGISTRY:
                raise ValueError(f"supplemental tool is not allowed: {tool_id}")
            arguments = (
                TOOL_REGISTRY[tool_id]
                .arguments_model.model_validate(arguments)
                .model_dump(mode="json", exclude_none=True)
            )
            audit_payload["arguments"] = arguments
            await self.reserve_supplemental_search(run_id, 1, commit=False)
            task_hash = canonical_hash({"tool_id": tool_id, "arguments": arguments})
            self.session.add(
                Task(
                    run_id=run_id,
                    task_type="tool",
                    planner_task_id=f"supplemental-{run.supplemental_searches_used}",
                    objective=objective,
                    tool_id=tool_id,
                    arguments=arguments,
                    depends_on=[],
                    canonical_args_hash=task_hash,
                    idempotency_key=(
                        f"{run_id}:supplemental-{run.supplemental_searches_used}:{task_hash}"
                    ),
                    is_supplemental=True,
                )
            )
            await self.clear_synthesis_artifacts(run_id, commit=False)
            pipeline = next(
                task for task in run.tasks if task.task_type in {"pipeline", "fake_pipeline"}
            )
            pipeline.status = TaskStatus.PENDING
            pipeline.error = None
            assert_transition(RunStatus.WAITING_APPROVAL, RunStatus.RETRIEVING)
            run.status = RunStatus.RETRIEVING
        else:
            raise ValueError(f"unsupported approval action: {action}")

        self.session.add(Approval(run_id=run_id, payload=audit_payload))
        if action != "REQUEST_MORE_EVIDENCE":
            remaining = await self.session.scalar(
                select(Claim.id)
                .where(
                    Claim.run_id == run_id,
                    Claim.status.in_(("PENDING_REVIEW", "CONFLICT")),
                )
                .limit(1)
            )
            if remaining is None:
                assert_transition(RunStatus.WAITING_APPROVAL, RunStatus.COMPLETED)
                run.status = RunStatus.COMPLETED
                run.completed_at = datetime.now(UTC)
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
