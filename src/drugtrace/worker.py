from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from time import perf_counter
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from prometheus_client import start_http_server
from sqlalchemy import select

from drugtrace.config import Settings, get_settings
from drugtrace.db import Database
from drugtrace.hermes import HermesRunner
from drugtrace.models import EvidenceItem, Report, Run, RunStatus, Task, TaskStatus
from drugtrace.observability import (
    configure_tracing,
    record_llm_call,
    record_run_status,
    record_stage,
    tracer,
)
from drugtrace.planner import HermesPlanner, Planner
from drugtrace.rag import RagPipeline
from drugtrace.reporting import ReportComposer
from drugtrace.repository import WorkflowRepository
from drugtrace.reviewer import HermesReviewer, Reviewer, ReviewerOutput
from drugtrace.schemas import EvidenceRead
from drugtrace.state_machine import next_fake_status
from drugtrace.tool_gateway import HttpToolGateway, ToolGateway
from drugtrace.validator import DeterministicValidator

logger = logging.getLogger(__name__)

SOURCE_BY_TOOL = {
    "resolve_biomedical_entity": "open_targets",
    "get_target_disease_associations": "open_targets",
    "get_known_drugs": "open_targets",
    "search_clinical_trials": "clinicaltrials_gov",
    "search_pubmed": "pubmed",
    "fetch_pubmed_articles": "pubmed",
    "search_europe_pmc": "europe_pmc",
    "search_chembl": "chembl",
}


class Worker:
    def __init__(
        self,
        database: Database,
        settings: Settings,
        gateway: ToolGateway | None = None,
        planner: Planner | None = None,
        rag: RagPipeline | None = None,
        composer: ReportComposer | None = None,
        reviewer: Reviewer | None = None,
        validator: DeterministicValidator | None = None,
    ) -> None:
        self.database = database
        self.settings = settings
        self.gateway = gateway or HttpToolGateway(settings.gateway_url, settings.gateway_token)
        self.planner = planner or HermesPlanner(
            HermesRunner(settings),
            settings.hermes_planner_profile,
            settings.hermes_planner_model,
            settings.max_planner_repairs,
        )
        self.rag = rag or RagPipeline(database, settings)
        self.composer = composer or ReportComposer(database, self.rag)
        self.reviewer = reviewer or HermesReviewer(
            HermesRunner(settings),
            settings.hermes_reviewer_profile,
            settings.hermes_reviewer_model,
            settings.max_reviewer_repairs,
        )
        self.validator = validator or DeterministicValidator(database)
        self._global_tools = asyncio.Semaphore(settings.max_parallel_tools)
        self._source_tools = {
            source: asyncio.Semaphore(settings.max_parallel_per_source)
            for source in set(SOURCE_BY_TOOL.values())
        }

    async def _maintain_lease(self, task_id: str, stop: asyncio.Event) -> None:
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.settings.heartbeat_seconds)
                return
            except TimeoutError:
                async with self.database.sessions() as session:
                    renewed = await WorkflowRepository(session).heartbeat(
                        task_id,
                        self.settings.worker_id,
                        self.settings.lease_seconds,
                    )
                if not renewed:
                    logger.warning("lost lease for task=%s", task_id)
                    return

    async def run_once(self) -> bool:
        async with self.database.sessions() as session:
            repository = WorkflowRepository(session)
            task = await repository.claim_task(self.settings.worker_id, self.settings.lease_seconds)
            if task is None:
                return False
            run = await repository.get_run(task.run_id)
            if run is None:
                raise RuntimeError(f"task {task.id} references missing run {task.run_id}")
            stop_heartbeat = asyncio.Event()
            heartbeat = asyncio.create_task(self._maintain_lease(task.id, stop_heartbeat))
            current = RunStatus(run.status)
            started_at = perf_counter()
            span = tracer("worker").start_span("worker.run_stage")
            span_token = otel_context.attach(otel_trace.set_span_in_context(span))
            span.set_attribute("drugtrace.run_id", run.id)
            span.set_attribute("drugtrace.stage", current.value)
            try:
                if self.settings.stage_delay_seconds:
                    await asyncio.sleep(self.settings.stage_delay_seconds)
                if current == RunStatus.PLANNING:
                    await self._plan_run(repository, run)
                elif current == RunStatus.RETRIEVING:
                    await self._execute_plan(run.id)
                elif current == RunStatus.NORMALIZING:
                    await self.rag.normalize(run.id)
                elif current == RunStatus.INDEXING:
                    await self.rag.index(run.id)
                elif current == RunStatus.SYNTHESIZING:
                    await self.composer.compose(run.id)
                elif current == RunStatus.REVIEWING:
                    await self._review_run(repository, run)
                target = (
                    await self._validation_target(repository, run)
                    if current == RunStatus.VALIDATING
                    else next_fake_status(current)
                )
                logger.info("checkpointing run=%s %s -> %s", run.id, run.status, target)
                await repository.checkpoint(task.id, self.settings.worker_id, target)
                record_stage(current.value, "success", started_at)
                record_run_status(target.value)
                span.set_attribute("drugtrace.target_status", target.value)
                return True
            except Exception as exc:
                record_stage(current.value, "failure", started_at)
                record_run_status(RunStatus.FAILED.value)
                span.record_exception(exc)
                logger.exception("pipeline task failed run=%s task=%s", run.id, task.id)
                await repository.fail_pipeline_task(task.id, self.settings.worker_id, str(exc))
                return True
            finally:
                stop_heartbeat.set()
                await heartbeat
                otel_context.detach(span_token)
                span.end()

    async def _plan_run(self, repository: WorkflowRepository, run: Run) -> None:
        entity = run.resolved_entity_json
        if not entity:
            await repository.reserve_tool_calls(run.id, 1)
            response = await self.gateway.invoke(
                run.id,
                "resolve_biomedical_entity",
                {"query": run.query, "entity_type": run.query_type},
            )
            entity = self._resolved_entity(response, run.query_type)
            await repository.save_resolved_entity(run.id, entity)

        refreshed = await repository.get_run(run.id)
        if refreshed is None:
            raise LookupError("run not found")
        if refreshed.plan_json:
            return
        remaining_budget = refreshed.tool_call_budget - refreshed.tool_calls_used
        generation = await self.planner.generate(
            query=refreshed.query,
            query_type=refreshed.query_type,
            research_focus=refreshed.research_focus,
            candidates=[entity],
            remaining_tool_budget=remaining_budget,
        )
        for invocation in generation.invocations:
            record_llm_call("planner", invocation)
            await repository.record_llm_call(
                run.id,
                {
                    "purpose": "planner",
                    **asdict(invocation),
                    "model": invocation.model or "unknown",
                    "estimated_cost_usd": 0.0,
                },
            )
        await repository.save_plan(
            run.id,
            generation.plan.model_dump(mode="json"),
            generation.repair_count,
        )

    @staticmethod
    def _resolved_entity(response: dict[str, Any], query_type: str) -> dict[str, str]:
        items = response.get("data")
        if not isinstance(items, list) or not items or not isinstance(items[0], dict):
            raise ValueError("entity resolution returned no candidates")
        candidate = items[0]
        canonical_id = str(candidate.get("source_record_id") or "")
        name = str(candidate.get("object") or candidate.get("title") or "")
        if not canonical_id or not name:
            raise ValueError("entity resolution candidate is missing canonical fields")
        entity_type = query_type
        if entity_type == "auto":
            entity_type = "target" if canonical_id.startswith("ENSG") else "disease"
        if entity_type not in {"target", "disease"}:
            raise ValueError(f"unsupported resolved entity type: {entity_type}")
        return {"name": name, "type": entity_type, "canonical_id": canonical_id}

    async def _execute_plan(self, run_id: str) -> None:
        while True:
            async with self.database.sessions() as session:
                tasks = await WorkflowRepository(session).list_research_tasks(run_id)
            pending = [
                task for task in tasks if task.status in {TaskStatus.PENDING, TaskStatus.RUNNING}
            ]
            if not pending:
                break
            completed = {
                task.planner_task_id
                for task in tasks
                if task.status == TaskStatus.COMPLETED and task.planner_task_id
            }
            failed = {
                task.planner_task_id
                for task in tasks
                if task.status == TaskStatus.FAILED and task.planner_task_id
            }
            dependency_blocked = [
                task for task in pending if set(task.depends_on).intersection(failed)
            ]
            for task in dependency_blocked:
                async with self.database.sessions() as session:
                    await WorkflowRepository(session).finish_research_task(
                        task.id, error="dependency failed"
                    )
            ready = [
                task
                for task in pending
                if task not in dependency_blocked and set(task.depends_on).issubset(completed)
            ]
            if not ready and not dependency_blocked:
                raise RuntimeError("research task DAG made no progress")
            if ready:
                for task in ready:
                    async with self.database.sessions() as session:
                        await WorkflowRepository(session).set_research_task_running(task.id)
                await asyncio.gather(*(self._execute_research_task(task) for task in ready))

        async with self.database.sessions() as session:
            finished = await WorkflowRepository(session).list_research_tasks(run_id)
        if not any(task.status == TaskStatus.COMPLETED for task in finished):
            raise RuntimeError("all planned data-source calls failed")

    async def _execute_research_task(self, planned: Task) -> None:
        if planned.tool_id is None:
            async with self.database.sessions() as session:
                await WorkflowRepository(session).finish_research_task(
                    planned.id, error="planned task has no tool_id"
                )
            return
        source = SOURCE_BY_TOOL[planned.tool_id]
        try:
            async with self._global_tools, self._source_tools[source]:
                response = await self.gateway.invoke(
                    planned.run_id,
                    planned.tool_id,
                    planned.arguments,
                )
        except Exception as exc:
            async with self.database.sessions() as session:
                await WorkflowRepository(session).finish_research_task(
                    planned.id, error=str(exc)[:4000]
                )
            return
        async with self.database.sessions() as session:
            await WorkflowRepository(session).finish_research_task(planned.id, result=response)

    async def _review_inputs(self, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        async with self.database.sessions() as session:
            report = (
                await session.execute(select(Report).where(Report.run_id == run_id))
            ).scalar_one_or_none()
            if report is None:
                raise LookupError("report not found")
            evidence = list(
                (
                    await session.scalars(select(EvidenceItem).where(EvidenceItem.run_id == run_id))
                ).all()
            )
        return report.report_json, [
            EvidenceRead.model_validate(item).model_dump(mode="json") for item in evidence
        ]

    async def _invoke_reviewer(
        self,
        repository: WorkflowRepository,
        run_id: str,
        *,
        allow_additional_search: bool,
        iteration: int,
    ) -> ReviewerOutput:
        report, evidence = await self._review_inputs(run_id)
        generation = await self.reviewer.review(
            report=report,
            evidence=evidence,
            allow_additional_search=allow_additional_search,
        )
        for invocation in generation.invocations:
            record_llm_call("reviewer", invocation)
            await repository.record_llm_call(
                run_id,
                {
                    "purpose": "reviewer",
                    "iteration": iteration,
                    **asdict(invocation),
                    "model": invocation.model or "unknown",
                    "estimated_cost_usd": 0.0,
                },
            )
        output = generation.output.model_dump(mode="json")
        await repository.record_review(
            run_id,
            {
                "purpose": "reviewer",
                "iteration": iteration,
                "repair_count": generation.repair_count,
                "output": output,
            },
        )
        return generation.output

    async def _review_run(self, repository: WorkflowRepository, run: Run) -> None:
        allow_search = run.supplemental_searches_used < self.settings.max_supplemental_searches
        output = await self._invoke_reviewer(
            repository,
            run.id,
            allow_additional_search=allow_search,
            iteration=1,
        )
        requests = [item.model_dump(mode="json") for item in output.additional_search_requests]
        if requests:
            await repository.reserve_supplemental_search(
                run.id,
                len(requests),
                self.settings.max_supplemental_searches,
            )
            await repository.add_supplemental_tasks(run.id, requests)
            await self._execute_plan(run.id)
            await self.rag.normalize(run.id)
            await self.rag.index(run.id)
            await repository.clear_synthesis_artifacts(run.id)
            await self.composer.compose(run.id)
            output = await self._invoke_reviewer(
                repository,
                run.id,
                allow_additional_search=False,
                iteration=2,
            )
        flagged = {
            item.claim_id
            for item in output.claim_reviews
            if item.decision in {"UNSUPPORTED", "CONFLICT"}
        }
        flagged.update(claim_id for conflict in output.conflicts for claim_id in conflict.claim_ids)
        await repository.mark_claims_for_review(run.id, flagged)
        if flagged:
            await self.composer.refresh(run.id)

    async def _validation_target(self, repository: WorkflowRepository, run: Run) -> RunStatus:
        reviewer_payload = await repository.latest_review_payload(run.id)
        result = await self.validator.validate(run.id, reviewer_payload)
        await repository.record_review(
            run.id,
            {"purpose": "validator", "output": result.model_dump()},
        )
        if result.decision == "PASS":
            return RunStatus.COMPLETED
        if result.decision == "FAIL":
            return RunStatus.FAILED
        flagged = {issue.claim_id for issue in result.issues if issue.claim_id}
        await repository.mark_claims_for_review(run.id, flagged)
        if flagged:
            await self.composer.refresh(run.id)
        return RunStatus.WAITING_APPROVAL

    async def run_forever(self) -> None:
        while True:
            worked = await self.run_once()
            await asyncio.sleep(0 if worked else self.settings.poll_seconds)


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    configure_tracing(settings, "drugtrace-worker")
    start_http_server(settings.metrics_port)
    database = Database(settings.database_url)
    try:
        await Worker(database, settings).run_forever()
    finally:
        await database.dispose()


if __name__ == "__main__":
    asyncio.run(main())
